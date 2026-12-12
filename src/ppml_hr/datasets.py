"""Loaders that turn public wearable datasets into ``UserData``.

A signal the dataset does not record is all-NaN, the same encoding the
synthetic generator uses for a missing day. Raw files are read from a local
cache; nothing here is committed to the repository.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from .data import SIGNALS, UserData


# PMData's own site (datasets.simula.no) is not always reachable, so we read a
# Hugging Face mirror pinned to one commit: a commit hash names immutable
# content, so pinning it is what makes runs reproducible. The dataset's own
# license.txt says CC BY-NC 4.0 (the mirror's card says CC BY 4.0).
PMDATA_REVISION = "2c97bcd6713edd075e1d88fa8401ca0b881c9464"
_PMDATA_URL = "https://huggingface.co/datasets/aai530-group6/pmdata/resolve/{rev}/{path}"
_PMDATA_PARTICIPANTS = [f"p{i:02d}" for i in range(1, 17)]
_PMDATA_FILES = ["sleep_score.csv", "sleep.json", "steps.json", "very_active_minutes.json"]

Downloader = Callable[[str, Path], None]


def _urlretrieve(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)  # a killed download never leaves a truncated file behind


def fetch_pmdata(cache: Path, *, download: Downloader = _urlretrieve) -> Path:
    """Download the PMData files the loader reads into ``cache``; skip ones already there."""
    for pid in _PMDATA_PARTICIPANTS:
        for name in _PMDATA_FILES:
            dest = Path(cache) / pid / "fitbit" / name
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            download(_PMDATA_URL.format(rev=PMDATA_REVISION, path=f"{pid}/fitbit/{name}"), dest)
    return Path(cache)


def load_pmdata(root: Path) -> list[UserData]:
    """Load PMData (Thambawita et al., 2020; Fitbit Versa 2) from ``root/pNN/fitbit/``.

    Day ``d`` follows the synthetic convention: overnight metrics come from
    the main sleep that ended on the morning of ``d`` (Fitbit's
    ``dateOfSleep``), daytime metrics from day ``d`` itself.

    RHR is the night's value from ``sleep_score.csv``, not Fitbit's daily
    ``resting_heart_rate.json``: the daily figure is a smoothed estimate that
    barely moves from one day to the next, while the task (and the synthetic
    generator) is about tonight's RHR. The nightly value is in whole bpm.
    """
    users = []
    for uid, pdir in enumerate(sorted(p for p in Path(root).iterdir() if (p / "fitbit").is_dir())):
        days: dict[date, dict[str, float]] = defaultdict(dict)
        f = pdir / "fitbit"

        # Fitbit sometimes splits one night into several main-sleep logs; add
        # them up. Naps are not the night's sleep. "classic" logs (short or
        # interrupted sleep) carry no stage breakdown, so that night has none.
        nights: dict[date, list[dict]] = defaultdict(list)
        night_of_log: dict[int, date] = {}
        for log in _read_json(f / "sleep.json"):
            if log["mainSleep"]:
                d = date.fromisoformat(log["dateOfSleep"])
                nights[d].append(log)
                night_of_log[log["logId"]] = d
        for d, logs in nights.items():
            asleep = sum(log["minutesAsleep"] for log in logs)
            row = days[d]
            row["sleep_hours"] = asleep / 60
            row["sleep_efficiency"] = asleep / sum(log["timeInBed"] for log in logs)
            staged = all(log["type"] == "stages" for log in logs)
            for stage in ("deep", "rem"):
                row[f"{stage}_sleep_min"] = (
                    float(sum(log["levels"]["summary"][stage]["minutes"] for log in logs)) if staged else np.nan
                )

        # A score names its sleep log, which dates it exactly. A score whose
        # log is not in sleep.json cannot be dated reliably and is dropped.
        for row in _read_csv(f / "sleep_score.csv"):
            d = night_of_log.get(int(row["sleep_log_entry_id"]))
            if d is not None:
                days[d]["rhr"] = float(row["resting_heart_rate"])

        steps: dict[date, int] = defaultdict(int)
        for rec in _read_json(f / "steps.json"):
            steps[_day(rec["dateTime"])] += int(rec["value"])
        for d, n in steps.items():
            days[d]["steps"] = float(n)

        for rec in _read_json(f / "very_active_minutes.json"):
            days[_day(rec["dateTime"])]["hi_intensity_min"] = float(rec["value"])

        if days:  # a participant with no records at all has no days to load
            users.append(_to_user(uid, days))
    return users


def _to_user(user_id: int, days: dict[date, dict[str, float]]) -> UserData:
    first, last = min(days), max(days)
    n = (last - first).days + 1
    signals = {k: np.full(n, np.nan) for k in SIGNALS}
    for d, row in days.items():
        for k, v in row.items():
            signals[k][(d - first).days] = v
    return UserData(user_id=user_id, signals=signals, start_weekday=first.weekday())


def _day(timestamp: str) -> date:
    return date.fromisoformat(timestamp[:10])


def _read_json(path: Path) -> list:
    """Records in ``path``; none if the participant has no such file."""
    if not path.exists():
        return []
    with open(path) as fh:
        return json.load(fh)


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Rows of ``path``; none if the participant has no such file."""
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> None:
    """``python -m ppml_hr.datasets fetch pmdata [cache_dir]``"""
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3) or args[:2] != ["fetch", "pmdata"]:
        sys.exit("usage: python -m ppml_hr.datasets fetch pmdata [cache_dir]")
    cache = Path(args[2]) if len(args) == 3 else Path("data/pmdata")
    users = load_pmdata(fetch_pmdata(cache))
    for u in users:
        n_rhr = int(np.sum(~np.isnan(u.signals["rhr"])))
        print(f"user {u.user_id:2d}: {u.n_days:3d} days, {n_rhr:3d} with RHR")


if __name__ == "__main__":
    main()
