"""Loaders that turn public wearable datasets into ``UserData``.

A signal the dataset does not record is all-NaN, the same encoding the
synthetic generator uses for a missing day.

Each loader reads a dataset's files into a daily table (participant -> date
-> signal values), then turns that into users. The daily tables are
committed in ``real_data/`` (``export_daily`` writes them, ``load_daily``
reads them), so the real datasets work without a download.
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
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta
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
    return _pmdata_users(_pmdata_daily(root))


# participant -> date -> signal values
Daily = dict[str, dict[date, dict[str, float]]]


def _pmdata_daily(root: Path) -> Daily:
    out: Daily = {}
    for pdir in sorted(p for p in Path(root).iterdir() if (p / "fitbit").is_dir()):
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
            out[pdir.name] = days
    return out


def _pmdata_users(daily: Daily) -> list[UserData]:
    return [_to_user(uid, daily[pid]) for uid, pid in enumerate(sorted(daily))]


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
    return _lifesnaps_users(_lifesnaps_daily(root))


def _lifesnaps_daily(root: Path) -> Daily:
    by_user: Daily = defaultdict(lambda: defaultdict(dict))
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
            row["skin_temp"] = temp  # absolute; _lifesnaps_users makes it a deviation
    return by_user


def _lifesnaps_users(daily: Daily) -> list[UserData]:
    def relabel(row: dict[str, float]) -> dict[str, float]:
        return {("skin_temp_dev" if k == "skin_temp" else k): v for k, v in row.items()}

    users = [_to_user(uid, {d: relabel(row) for d, row in daily[pid].items()})
             for uid, pid in enumerate(sorted(daily))]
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


# Mishra et al. (2020), "Pre-symptomatic detection of COVID-19 from smartwatch
# data": minute-level heart rate, steps and sleep, mostly Fitbit. The paper
# names no licence. Dates are shifted for de-identification, so weekdays are
# not real; clock times are local (people are stillest 00:00-05:00).
_STANFORD_URL = "https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19/COVID-19-Wearables.zip"
STANFORD_MD5 = "ab7ace0f744c2f190373e7ba03eb91fa"  # as published by Google Cloud Storage
_STANFORD_CSV = "stanford_daily.csv"
_STANFORD_COLUMNS = ["rhr", "steps", "sleep_hours", "sleep_efficiency", "deep_sleep_min", "rem_sleep_min"]
_REST_MINUTES = 12  # at rest = no steps in the 12 minutes up to a reading (Mishra et al.)
_NIGHT_END_HOUR = 6  # the night's RHR uses readings from 00:00 to 05:59
_MIN_REST_READINGS = 30  # fewer readings at rest than this: no RHR that night
_EPOCH = datetime(1970, 1, 1)


def fetch_stanford(cache: Path, *, download: Downloader = _urlretrieve, md5: str = STANFORD_MD5) -> Path:
    """Download the Stanford wearables zip (378 MB, 3.6 GB unpacked), check it, and reduce
    its minute-level data to one row per participant-day. Only that table is kept."""
    cache = Path(cache)
    if (cache / _STANFORD_CSV).exists():
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / "COVID-19-Wearables.zip"
    try:
        download(_STANFORD_URL, zpath)
        if _md5(zpath) != md5:
            raise ValueError(f"Stanford download does not match its published checksum {md5}")
        with zipfile.ZipFile(zpath) as z, open(cache / _STANFORD_CSV, "w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["user", "date", *_STANFORD_COLUMNS])
            for user, members in sorted(_stanford_members(z).items()):
                days = _stanford_days(z, members)
                for d in sorted(days):
                    w.writerow([user, d.isoformat(), *("" if np.isnan(v) else v for v in
                                                       (days[d].get(c, np.nan) for c in _STANFORD_COLUMNS))])
    finally:
        zpath.unlink(missing_ok=True)
    return cache


def load_stanford(root: Path) -> list[UserData]:
    """Load the daily table ``fetch_stanford`` derived. RHR is nightly, at rest (see there)."""
    return _stanford_users(_stanford_daily(root))


def _stanford_daily(root: Path) -> Daily:
    by_user: Daily = defaultdict(dict)
    for r in _read_csv(Path(root) / _STANFORD_CSV):
        by_user[r["user"]][date.fromisoformat(r["date"])] = {
            c: v for c in _STANFORD_COLUMNS if (v := _float(r[c])) is not None
        }
    return by_user


def _stanford_users(daily: Daily) -> list[UserData]:
    users = []
    for uid, pid in enumerate(sorted(daily)):
        days = {d: dict(row) for d, row in daily[pid].items()}  # cleaning must not edit the table
        _drop_impossible_nights(days)
        users.append(_to_user(uid, days))
    return users


_SLEEP_COLUMNS = ("sleep_hours", "sleep_efficiency", "deep_sleep_min", "rem_sleep_min")
_MAX_RHR_ABOVE_MEDIAN = 50.0  # bpm; a night's RHR further above its owner's median is not at rest


def _drop_impossible_nights(days: dict[date, dict[str, float]]) -> None:
    """Blank values that cannot be real. Done at load time, so caches fetched
    earlier are cleaned too.

    Two participants' sleep files (A3OU183, AS2MVDL) stamp every interval with
    one date, stacking months of nights onto a day or two (up to 691 h).

    A few nights' RHR "at rest" is 130-154 bpm, 64-73 bpm above the person's
    median, with a clear gap below them (the next is +47.5). Raised nights
    under the limit stay: in this COVID dataset some are real illness.
    """
    rhr = [row["rhr"] for row in days.values() if "rhr" in row]
    limit = float(np.median(rhr)) + _MAX_RHR_ABOVE_MEDIAN if rhr else np.inf
    for row in days.values():
        if row.get("rhr", 0.0) > limit:
            del row["rhr"]
        in_bed = row.get("sleep_hours", 0.0) / row.get("sleep_efficiency", 1.0)
        if in_bed > 24:
            for c in _SLEEP_COLUMNS:
                row.pop(c, None)


def _stanford_members(z: zipfile.ZipFile) -> dict[str, dict[str, list[str]]]:
    """Files per participant and kind. Some participants have several recording
    periods (``X_1_hr.csv``, ``X_hr_longterm.csv``); their rows are merged."""
    out: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for name in z.namelist():
        base = name.rsplit("/", 1)[-1]
        for kind in ("hr", "steps", "sleep"):
            if f"_{kind}" in base and base.endswith(".csv"):
                out[base.split("_")[0]][kind].append(name)
    return out


def _rows(z: zipfile.ZipFile, names: list[str]) -> Iterator[list[str]]:
    """Fields of every data row; the files are simple enough to split by hand, which
    matters at 3.6 GB."""
    for name in names:
        with z.open(name) as fh:
            lines = iter(fh)
            next(lines, None)  # header
            for line in lines:
                yield [f.strip('"') for f in line.decode().rstrip().split(",")]


def _minute(ts: str) -> int:
    return int((datetime.fromisoformat(ts[:16]) - _EPOCH).total_seconds()) // 60


def _stanford_days(z: zipfile.ZipFile, members: dict[str, list[str]]) -> dict[date, dict[str, float]]:
    days: dict[date, dict[str, float]] = defaultdict(dict)

    still: set[int] = set()  # minutes recorded with zero steps
    steps: dict[date, int] = defaultdict(int)
    for _, ts, n in _rows(z, members["steps"]):
        steps[date.fromisoformat(ts[:10])] += int(n)
        if n == "0":
            still.add(_minute(ts))
    for d, n in steps.items():
        days[d]["steps"] = float(n)

    at_rest: dict[date, list[float]] = defaultdict(list)
    for _, ts, bpm in _rows(z, members["hr"]):
        if int(ts[11:13]) < _NIGHT_END_HOUR:
            m = _minute(ts)
            if all(m - k in still for k in range(_REST_MINUTES)):
                at_rest[date.fromisoformat(ts[:10])].append(float(bpm))
    for d, bpms in at_rest.items():
        if len(bpms) >= _MIN_REST_READINGS:
            days[d]["rhr"] = float(np.median(bpms))

    _add_stanford_sleep(days, _rows(z, members["sleep"]))
    return days


def _add_stanford_sleep(days: dict[date, dict[str, float]], rows: Iterator[list[str]]) -> None:
    """Sleep-stage intervals, grouped into the night that ends on each morning.

    Staged logs use wake/light/deep/rem; classic logs use awake/restless/asleep,
    where Fitbit counts restless as awake. Only fully staged nights get stage minutes.
    """
    seconds: dict[date, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for _, ts, duration, stage in rows:
        night = (datetime.fromisoformat(ts) + timedelta(hours=12)).date()  # noon to noon
        seconds[night][stage] += float(duration)
    for d, sec in seconds.items():
        asleep = sec["light"] + sec["deep"] + sec["rem"] + sec["asleep"]
        awake = sec["wake"] + sec["awake"] + sec["restless"]
        if asleep == 0:
            continue
        row = days[d]
        row["sleep_hours"] = asleep / 3600
        row["sleep_efficiency"] = asleep / (asleep + awake)
        staged = sec["asleep"] == 0 and sec["restless"] == 0 and sec["awake"] == 0
        row["deep_sleep_min"] = sec["deep"] / 60 if staged else np.nan
        row["rem_sleep_min"] = sec["rem"] / 60 if staged else np.nan


# Credit for each dataset, carried into the presets fitted to it.
SOURCES: dict[str, str] = {
    "pmdata": "Thambawita et al., PMData: a sports logging dataset, MMSys 2020 (CC BY-NC 4.0)",
    "lifesnaps": "Yfantidou et al., LifeSnaps, Scientific Data 9:663, 2022 (CC BY 4.0)",
    "stanford": "Mishra et al., Pre-symptomatic detection of COVID-19 from smartwatch data, "
    "Nature Biomedical Engineering 4:1208, 2020 (no licence stated)",
}

# name -> (fetch into a cache directory, load from it)
DATASETS: dict[str, tuple[Callable[[Path], Path], Callable[[Path], list[UserData]]]] = {
    "pmdata": (fetch_pmdata, load_pmdata),
    "lifesnaps": (fetch_lifesnaps, load_lifesnaps),
    "stanford": (fetch_stanford, load_stanford),
}


# name -> (read a fetched copy into a daily table, turn a daily table into users)
_DAILY: dict[str, tuple[Callable[[Path], Daily], Callable[[Daily], list[UserData]]]] = {
    "pmdata": (_pmdata_daily, _pmdata_users),
    "lifesnaps": (_lifesnaps_daily, _lifesnaps_users),
    "stanford": (_stanford_daily, _stanford_users),
}
REAL_DATA_DIR = Path(__file__).parent / "real_data"


def export_daily(name: str, root: Path, path: Path | None = None) -> Path:
    """Write the daily table of the copy fetched into ``root`` as JSON (default:
    the committed ``real_data/<name>.json``): per participant, its dates and one
    array per signal, null where a day has no value."""
    daily = _DAILY[name][0](Path(root))
    path = Path(path) if path else REAL_DATA_DIR / f"{name}.json"
    participants = []
    for pid in sorted(daily):
        dates = sorted(daily[pid])
        signals = sorted({k for row in daily[pid].values() for k in row})
        cols: dict[str, list] = {"dates": [d.isoformat() for d in dates]}
        for k in signals:
            vals = (daily[pid][d].get(k) for d in dates)
            cols[k] = [None if v is None or np.isnan(v) else v for v in vals]
        participants.append(f"  {json.dumps(pid)}: {json.dumps(cols, separators=(',', ':'))}")
    # One participant per line keeps the file diffable.
    head = json.dumps({"dataset": name, "source": SOURCES[name], "participants": "@"}, indent=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head.replace('"@"', "{\n" + ",\n".join(participants) + "\n }") + "\n")
    return path


def load_daily(name: str, path: Path | None = None) -> list[UserData]:
    """Users from an exported daily table (default: the committed one)."""
    doc = json.loads((Path(path) if path else REAL_DATA_DIR / f"{name}.json").read_text())
    daily: Daily = {}
    for pid, cols in doc["participants"].items():
        signals = [k for k in cols if k != "dates"]
        daily[pid] = {
            date.fromisoformat(d): {k: v for k in signals if (v := cols[k][i]) is not None}
            for i, d in enumerate(cols["dates"])
        }
    return _DAILY[name][1](daily)


def load_dataset(name: str, data_dir: Path | None = None) -> list[UserData]:
    """A real dataset's users: from a copy fetched into ``data_dir``, or by
    default from its committed daily table."""
    if data_dir is None:
        return load_daily(name)
    if not Path(data_dir).is_dir():
        raise SystemExit(f"{data_dir} not found; fetch it first: python -m ppml_hr.datasets fetch {name} {data_dir}")
    return DATASETS[name][1](Path(data_dir))


def main(argv: list[str] | None = None) -> None:
    """``python -m ppml_hr.datasets fetch <dataset> [cache_dir]``: download and summarise.
    ``python -m ppml_hr.datasets export <dataset> [cache_dir]``: rewrite its committed daily table."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3) or args[0] not in ("fetch", "export") or args[1] not in DATASETS:
        sys.exit(f"usage: python -m ppml_hr.datasets {{fetch,export}} {{{','.join(DATASETS)}}} [cache_dir]")
    fetch, load = DATASETS[args[1]]
    cache = Path(args[2]) if len(args) == 3 else Path("data") / args[1]
    if args[0] == "export":
        print(f"wrote {export_daily(args[1], cache)}")
        return
    for u in load(fetch(cache)):
        n_rhr = int(np.sum(~np.isnan(u.signals["rhr"])))
        print(f"user {u.user_id:2d}: {u.n_days:3d} days, {n_rhr:3d} with RHR")


if __name__ == "__main__":
    main()
