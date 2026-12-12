"""Loaders that turn public wearable datasets into ``UserData``.

A signal the dataset does not record is all-NaN, the same encoding the
synthetic generator uses for a missing day. Raw files are read from a local
cache; nothing here is committed to the repository.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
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


_LIFESNAPS_CSV = "daily_fitbit_sema_df_unprocessed.csv"
# LifeSnaps v4 on Zenodo, CC BY 4.0. The zip is 615 MB, almost all of it a
# MongoDB dump; the loader needs only the 2 MB daily CSV inside it.
_LIFESNAPS_URL = "https://zenodo.org/api/records/7229547/files/rais_anonymized.zip/content"
LIFESNAPS_MD5 = "726afe263ab4b900a721eac19b2ca13a"  # as published by Zenodo
_LIFESNAPS_MEMBER = f"rais_anonymized/csv_rais_anonymized/{_LIFESNAPS_CSV}"


def fetch_lifesnaps(cache: Path, *, download: Downloader = _urlretrieve, md5: str = LIFESNAPS_MD5) -> Path:
    """Download LifeSnaps, check it against Zenodo's checksum, and keep only the daily CSV."""
    cache = Path(cache)
    if (cache / _LIFESNAPS_CSV).exists():
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / "rais_anonymized.zip"
    try:
        download(_LIFESNAPS_URL, zpath)
        if _md5(zpath) != md5:
            raise ValueError(f"LifeSnaps download does not match its published checksum {md5}")
        with zipfile.ZipFile(zpath) as z, z.open(_LIFESNAPS_MEMBER) as src, open(cache / _LIFESNAPS_CSV, "wb") as dst:
            shutil.copyfileobj(src, dst)
    finally:
        zpath.unlink(missing_ok=True)
    return cache


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
# LifeSnaps column -> our signal. Sleep stages are given only as unexplained
# ratios and calories as total (not active) energy, so neither is mapped.
_LIFESNAPS_SIGNALS = {
    "rmssd": "hrv",
    "full_sleep_breathing_rate": "resp_rate",
    "spo2": "spo2",
    "steps": "steps",
    "very_active_minutes": "hi_intensity_min",
}
# Nightly readings Fitbit writes as 0 when it has none; 0 is not a possible value.
_LIFESNAPS_ZERO_IS_MISSING = {"rhr", "hrv", "resp_rate"}


def load_lifesnaps(root: Path) -> list[UserData]:
    """Load LifeSnaps (Yfantidou et al., 2022; Fitbit Sense) from its daily CSV in ``root``.

    RHR is ``nremhr``, the night's average heart rate in non-REM sleep. Like
    PMData, LifeSnaps' ``resting_hr`` is Fitbit's smoothed daily estimate;
    ``nremhr`` is the nightly reading. It runs a few bpm below RHR, which does
    not matter because the model predicts deviations from a personal baseline.
    """
    by_user: dict[str, dict[date, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in _read_csv(Path(root) / _LIFESNAPS_CSV):
        row = by_user[r["id"]][date.fromisoformat(r["date"])]
        for col, signal in [("nremhr", "rhr"), *_LIFESNAPS_SIGNALS.items()]:
            v = _float(r[col])
            if v is not None and not (v == 0 and signal in _LIFESNAPS_ZERO_IS_MISSING):
                row[signal] = v
        asleep, in_bed_ms = _float(r["minutesAsleep"]), _float(r["sleep_duration"])
        if asleep is not None and in_bed_ms:
            row["sleep_hours"] = asleep / 60
            row["sleep_efficiency"] = asleep / (in_bed_ms / 60_000)
        if (temp := _float(r["nightly_temperature"])) is not None:
            row["skin_temp_dev"] = temp  # absolute for now; made relative below
    users = [_to_user(uid, by_user[pid]) for uid, pid in enumerate(sorted(by_user))]
    for u in users:
        u.signals["skin_temp_dev"] = _deviation_from_past(u.signals["skin_temp_dev"])
    return users


def _deviation_from_past(x: np.ndarray, window: int = 28, min_nights: int = 7) -> np.ndarray:
    """``x`` minus the mean of up to ``window`` earlier nights.

    Fitbit reports absolute wrist temperature, while the signal is a deviation
    from the user's own baseline. Only earlier nights form that baseline, so
    no value depends on the future.
    """
    dev = np.full_like(x, np.nan)
    for t in range(len(x)):
        past = x[max(0, t - window) : t]
        if np.isfinite(past).sum() >= min_nights:
            dev[t] = x[t] - np.nanmean(past)
    return dev


def _float(text: str) -> float | None:
    """A CSV cell as a number; None when it is empty."""
    return float(text) if text not in ("", "nan") else None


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


# name -> (fetch into a cache directory, load from it)
DATASETS: dict[str, tuple[Callable[[Path], Path], Callable[[Path], list[UserData]]]] = {
    "pmdata": (fetch_pmdata, load_pmdata),
    "lifesnaps": (fetch_lifesnaps, load_lifesnaps),
}


def main(argv: list[str] | None = None) -> None:
    """``python -m ppml_hr.datasets fetch <dataset> [cache_dir]``"""
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3) or args[0] != "fetch" or args[1] not in DATASETS:
        sys.exit(f"usage: python -m ppml_hr.datasets fetch {{{','.join(DATASETS)}}} [cache_dir]")
    fetch, load = DATASETS[args[1]]
    cache = Path(args[2]) if len(args) == 3 else Path("data") / args[1]
    for u in load(fetch(cache)):
        n_rhr = int(np.sum(~np.isnan(u.signals["rhr"])))
        print(f"user {u.user_id:2d}: {u.n_days:3d} days, {n_rhr:3d} with RHR")


if __name__ == "__main__":
    main()
