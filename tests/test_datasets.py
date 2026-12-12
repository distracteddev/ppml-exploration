"""Loaders for public wearable datasets.

Each fixture is a tiny hand-written copy of the dataset's real file format,
with expected values worked out by hand from the fixture.
"""

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ppml_hr.data import SIGNALS
from ppml_hr.datasets import (
    PMDATA_REVISION, fetch_lifesnaps, fetch_pmdata, fetch_stanford, load_lifesnaps, load_pmdata, load_stanford,
)


def _write_pmdata_participant(root: Path, pid: str, *, scores, sleeps, steps, very_active) -> None:
    """``scores`` are (sleep log id, nightly RHR) rows of sleep_score.csv."""
    d = root / pid / "fitbit"
    d.mkdir(parents=True)
    (d / "sleep_score.csv").write_text(
        "timestamp,sleep_log_entry_id,overall_score,composition_score,revitalization_score,"
        "duration_score,deep_sleep_in_minutes,resting_heart_rate,restlessness\n"
        + "".join(f"2019-11-01T06:00:00Z,{log_id},80,20,20,40,60,{bpm},0.05\n" for log_id, bpm in scores)
    )
    (d / "sleep.json").write_text(json.dumps(sleeps))
    (d / "steps.json").write_text(json.dumps([
        {"dateTime": ts, "value": str(v)} for ts, v in steps
    ]))
    (d / "very_active_minutes.json").write_text(json.dumps([
        {"dateTime": f"{day} 00:00:00", "value": str(v)} for day, v in very_active
    ]))


def _sleep(date, asleep, in_bed, deep=None, rem=None, main=True, log_id=0):
    log = {"logId": log_id, "dateOfSleep": date, "mainSleep": main, "minutesAsleep": asleep, "timeInBed": in_bed}
    if deep is None:
        log |= {"type": "classic", "levels": {"summary": {"asleep": {"minutes": asleep}}}}
    else:
        log |= {"type": "stages", "levels": {"summary": {
            "deep": {"minutes": deep}, "rem": {"minutes": rem}, "light": {"minutes": asleep - deep - rem}}}}
    return log


def test_pmdata_day_maps_to_signals(tmp_path):
    # 2019-11-01 was a Friday.
    _write_pmdata_participant(
        tmp_path, "p01",
        scores=[(111, 53)],
        sleeps=[_sleep("2019-11-01", asleep=420, in_bed=480, deep=60, rem=90, log_id=111)],
        steps=[("2019-11-01 08:00:00", 1000), ("2019-11-01 08:01:00", 234)],
        very_active=[("2019-11-01", 25)],
    )

    [user] = load_pmdata(tmp_path)

    s = user.signals
    assert set(s) == set(SIGNALS)
    assert user.n_days == 1
    assert user.start_weekday == 4
    assert s["rhr"][0] == 53  # the night's RHR, from that night's sleep score
    assert s["sleep_hours"][0] == 7.0
    assert s["sleep_efficiency"][0] == 0.875
    assert s["deep_sleep_min"][0] == 60
    assert s["rem_sleep_min"][0] == 90
    assert s["steps"][0] == 1234
    assert s["hi_intensity_min"][0] == 25
    for absent in ("hrv", "resp_rate", "skin_temp_dev", "spo2", "active_kcal", "alcohol"):
        assert np.isnan(s[absent]).all(), absent


def test_pmdata_unscored_nights_and_unmatched_scores_are_missing(tmp_path):
    _write_pmdata_participant(
        tmp_path, "p01",
        scores=[(1, 53), (4, 55), (99, 60)],  # 99 matches no sleep log: dropped
        sleeps=[
            _sleep("2019-11-01", asleep=420, in_bed=480, log_id=1),
            _sleep("2019-11-02", asleep=420, in_bed=480, log_id=2),  # no score
            _sleep("2019-11-04", asleep=420, in_bed=480, log_id=4),
        ],
        steps=[], very_active=[],
    )

    [user] = load_pmdata(tmp_path)

    np.testing.assert_array_equal(user.signals["rhr"], [53.0, np.nan, np.nan, 55.0])


def test_pmdata_split_nights_add_up_naps_ignored_classic_has_no_stages(tmp_path):
    _write_pmdata_participant(
        tmp_path, "p01",
        scores=[],
        sleeps=[
            # Night ending 11-01, split by Fitbit into two main-sleep logs.
            _sleep("2019-11-01", asleep=180, in_bed=200, deep=30, rem=40),
            _sleep("2019-11-01", asleep=240, in_bed=280, deep=20, rem=50),
            _sleep("2019-11-01", asleep=60, in_bed=70, deep=10, rem=0, main=False),  # nap
            _sleep("2019-11-02", asleep=360, in_bed=400),  # classic: no stages
        ],
        steps=[], very_active=[],
    )

    [user] = load_pmdata(tmp_path)
    s = user.signals

    np.testing.assert_array_equal(s["sleep_hours"], [7.0, 6.0])
    np.testing.assert_array_equal(s["sleep_efficiency"], [420 / 480, 0.9])
    np.testing.assert_array_equal(s["deep_sleep_min"], [50, np.nan])
    np.testing.assert_array_equal(s["rem_sleep_min"], [90, np.nan])


def test_fetch_pmdata_downloads_pinned_files_once(tmp_path):
    fetched = []

    def fake_download(url: str, dest: Path) -> None:
        fetched.append(url)
        dest.write_text("[]")

    fetch_pmdata(tmp_path, download=fake_download)
    first_run = len(fetched)
    fetch_pmdata(tmp_path, download=fake_download)

    assert first_run == 16 * 4  # p01..p16, four files each
    assert len(fetched) == first_run  # second run finds everything cached
    assert all(f"/resolve/{PMDATA_REVISION}/" in url for url in fetched)
    assert (tmp_path / "p16" / "fitbit" / "sleep.json").exists()



_LIFESNAPS_COLUMNS = [
    "", "id", "date", "nremhr", "rmssd", "minutesAsleep", "sleep_duration", "full_sleep_breathing_rate",
    "nightly_temperature", "spo2", "steps", "very_active_minutes", "resting_hr", "calories",
]


def _write_lifesnaps(root: Path, rows: list[dict]) -> Path:
    """Write the daily CSV in LifeSnaps' layout; columns a row leaves out are empty."""
    path = root / "daily_fitbit_sema_df_unprocessed.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_LIFESNAPS_COLUMNS, restval="")
        w.writeheader()
        for i, row in enumerate(rows):
            w.writerow({"": i} | row)
    return path


def test_lifesnaps_day_maps_to_signals(tmp_path):
    # 2021-05-24 was a Monday.
    _write_lifesnaps(tmp_path, [
        {"id": "bbb", "date": "2021-05-24", "nremhr": "57.5", "rmssd": "89.6", "minutesAsleep": "450.0",
         "sleep_duration": "32400000.0",  # 540 min in bed
         "full_sleep_breathing_rate": "14.8", "spo2": "97.7", "steps": "8833.0", "very_active_minutes": "33",
         "resting_hr": "62.07", "calories": "2351.6"},
        {"id": "aaa", "date": "2021-06-01", "nremhr": "60.0"},
    ])

    users = load_lifesnaps(tmp_path)

    assert [u.n_days for u in users] == [1, 1]  # ordered by participant id: aaa, bbb
    s = users[1].signals
    assert users[1].start_weekday == 0
    assert s["rhr"][0] == 57.5  # nightly NREM heart rate, not the smoothed daily resting_hr
    assert s["hrv"][0] == 89.6
    assert s["sleep_hours"][0] == 7.5
    assert s["sleep_efficiency"][0] == 450 / 540
    assert s["resp_rate"][0] == 14.8
    assert s["spo2"][0] == 97.7
    assert s["steps"][0] == 8833
    assert s["hi_intensity_min"][0] == 33
    for absent in ("deep_sleep_min", "rem_sleep_min", "active_kcal", "alcohol"):
        assert np.isnan(s[absent]).all(), absent


def test_lifesnaps_skin_temperature_is_relative_to_the_previous_nights(tmp_path):
    # Nights 0-6 at 34.0 C build a baseline; a baseline needs 7 earlier nights.
    temps = [34.0] * 7 + [34.5, 33.9]
    _write_lifesnaps(tmp_path, [
        {"id": "a", "date": f"2021-06-{d + 1:02d}", "nightly_temperature": str(t)} for d, t in enumerate(temps)
    ])

    [user] = load_lifesnaps(tmp_path)
    dev = user.signals["skin_temp_dev"]

    assert np.isnan(dev[:7]).all()
    assert dev[7] == pytest.approx(0.5)
    assert dev[8] == pytest.approx(33.9 - (34.0 * 7 + 34.5) / 8)  # today's own value never counts


def _fake_lifesnaps_zip(tmp_path: Path) -> bytes:
    csv_path = _write_lifesnaps(tmp_path, [{"id": "a", "date": "2021-06-01", "nremhr": "60.0"}])
    zpath = tmp_path / "fake.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.write(csv_path, "rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv")
        z.writestr("rais_anonymized/mongo_rais_anonymized/fitbit.bson", b"not needed")
    return zpath.read_bytes()


def test_fetch_lifesnaps_keeps_only_the_daily_csv_of_a_verified_download(tmp_path):
    blob = _fake_lifesnaps_zip(tmp_path)
    cache, fetched = tmp_path / "cache", []

    def fake_download(url: str, dest: Path) -> None:
        fetched.append(url)
        dest.write_bytes(blob)

    for _ in range(2):
        fetch_lifesnaps(cache, download=fake_download, md5=hashlib.md5(blob).hexdigest())

    assert len(fetched) == 1  # the second run finds the CSV cached
    assert sorted(p.name for p in cache.iterdir()) == ["daily_fitbit_sema_df_unprocessed.csv"]
    [user] = load_lifesnaps(cache)
    assert user.signals["rhr"][0] == 60.0


def test_fetch_lifesnaps_rejects_a_download_with_the_wrong_checksum(tmp_path):
    blob = _fake_lifesnaps_zip(tmp_path)
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match="checksum"):
        fetch_lifesnaps(cache, download=lambda url, dest: dest.write_bytes(blob), md5="0" * 32)

    assert not any(cache.iterdir())


def test_lifesnaps_zero_readings_are_missing(tmp_path):
    _write_lifesnaps(tmp_path, [
        {"id": "a", "date": "2021-06-01", "nremhr": "0.0", "rmssd": "0.0", "full_sleep_breathing_rate": "0.0",
         "steps": "0.0", "very_active_minutes": "0"},
    ])

    [user] = load_lifesnaps(tmp_path)
    s = user.signals

    # Fitbit writes 0 when it has no nightly reading; a heart rate of 0 is impossible.
    for signal in ("rhr", "hrv", "resp_rate"):
        assert np.isnan(s[signal][0]), signal
    # Zero steps or exercise minutes are possible days, so they stay.
    assert s["steps"][0] == 0 and s["hi_intensity_min"][0] == 0


def _minutes(start: str, n: int, value) -> list[tuple[str, int]]:
    """``n`` per-minute readings from ``start`` (YYYY-MM-DD HH:MM), all equal to ``value``."""
    from datetime import datetime, timedelta
    t0 = datetime.fromisoformat(start)
    return [((t0 + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S"), value) for i in range(n)]


def _stanford_zip(tmp_path: Path, files: dict[str, str]) -> bytes:
    zpath = tmp_path / "fake.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for name, text in files.items():
            z.writestr(f"COVID-19-Wearables/{name}", text)
    return zpath.read_bytes()


def _csv_text(header: str, user: str, rows) -> str:
    return header + "\n" + "".join(f'"{user}","{ts}",' + ",".join(str(v) for v in vals) + "\n" for ts, *vals in rows)


def _fetch_stanford(tmp_path: Path, files: dict[str, str]) -> Path:
    blob = _stanford_zip(tmp_path, files)
    cache = tmp_path / "cache"
    fetch_stanford(cache, download=lambda url, dest: dest.write_bytes(blob), md5=hashlib.md5(blob).hexdigest())
    return cache


def test_stanford_nightly_rhr_is_the_median_heart_rate_at_rest_between_midnight_and_six(tmp_path):
    hr = (
        _minutes("2024-01-01 23:00", 60, 70)  # before midnight: not part of the night
        + _minutes("2024-01-02 00:00", 60, 55)  # still, in the window: counts
        + _minutes("2024-01-02 01:00", 120, 80)  # walking: excluded
        + _minutes("2024-01-02 07:00", 60, 40)  # after 06:00: excluded
        + _minutes("2024-01-03 00:00", 20, 50)  # next night: only 20 readings at rest, too few
    )
    steps = (
        _minutes("2024-01-01 23:00", 120, 0)
        + _minutes("2024-01-02 01:00", 120, 10)
        + _minutes("2024-01-02 03:00", 60 * 45, 0)
    )
    cache = _fetch_stanford(tmp_path, {
        "AAA_hr.csv": _csv_text('"user","datetime","heartrate"', "AAA", hr),
        "AAA_steps.csv": _csv_text('"user","datetime","steps"', "AAA", steps),
    })

    [user] = load_stanford(cache)
    s = user.signals

    np.testing.assert_array_equal(s["rhr"], [np.nan, 55.0, np.nan])  # 2024-01-01, -02, -03
    np.testing.assert_array_equal(s["steps"], [0, 1200, 0])
    assert np.isnan(s["sleep_hours"]).all()  # this participant has no sleep file


def test_stanford_sleep_stages_make_up_the_night_that_ends_each_morning(tmp_path):
    header = '"user","datetime","stage_duration","stage"'
    sleep = [
        # Staged night ending 2024-01-02: 2 h asleep, 10 min awake.
        ("2024-01-01 22:00:00", 3600, '"light"'), ("2024-01-01 23:00:00", 1800, '"deep"'),
        ("2024-01-01 23:30:00", 600, '"wake"'), ("2024-01-01 23:40:00", 1800, '"rem"'),
        # Classic night ending 2024-01-03: 1 h asleep; restless counts as awake.
        ("2024-01-03 01:00:00", 3600, '"asleep"'), ("2024-01-03 02:00:00", 600, '"restless"'),
        ("2024-01-03 02:10:00", 300, '"awake"'),
    ]
    cache = _fetch_stanford(tmp_path, {
        "AAA_hr.csv": _csv_text('"user","datetime","heartrate"', "AAA", []),
        "AAA_steps.csv": _csv_text('"user","datetime","steps"', "AAA", []),
        "AAA_sleep.csv": _csv_text(header, "AAA", sleep),
    })

    [user] = load_stanford(cache)
    s = user.signals

    np.testing.assert_array_equal(s["sleep_hours"], [2.0, 1.0])
    np.testing.assert_allclose(s["sleep_efficiency"], [7200 / 7800, 3600 / 4500])
    np.testing.assert_array_equal(s["deep_sleep_min"], [30, np.nan])
    np.testing.assert_array_equal(s["rem_sleep_min"], [30, np.nan])


def test_stanford_merges_a_participants_recording_periods(tmp_path):
    steps_header = '"user","datetime","steps"'
    cache = _fetch_stanford(tmp_path, {
        "BBB_1_steps.csv": _csv_text(steps_header, "BBB", _minutes("2024-01-01 12:00", 10, 5)),
        "BBB_steps_longterm.csv": _csv_text(steps_header, "BBB", _minutes("2024-01-02 12:00", 10, 7)),
        "BBB_1_hr.csv": _csv_text('"user","datetime","heartrate"', "BBB", []),
    })

    [user] = load_stanford(cache)

    np.testing.assert_array_equal(user.signals["steps"], [50, 70])


def test_fetch_stanford_rejects_a_download_with_the_wrong_checksum(tmp_path):
    blob = _stanford_zip(tmp_path, {"AAA_hr.csv": ""})
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match="checksum"):
        fetch_stanford(cache, download=lambda url, dest: dest.write_bytes(blob), md5="0" * 32)

    assert not any(cache.iterdir())


def _write_stanford_daily(root: Path, rows: list[dict]) -> Path:
    cols = ["user", "date", "rhr", "steps", "sleep_hours", "sleep_efficiency", "deep_sleep_min", "rem_sleep_min"]
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "stanford_daily.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in cols} for r in rows)
    return root


def test_stanford_drops_nights_longer_than_a_day(tmp_path):
    # Two participants' sleep files stamp every interval with the same date, which
    # stacks months of nights onto one (up to 691 h); no real night exceeds 24 h.
    rows = [
        {"user": "AAA", "date": "2024-01-01", "rhr": 60, "sleep_hours": 7.0, "sleep_efficiency": 0.9,
         "deep_sleep_min": 60, "rem_sleep_min": 90},
        {"user": "AAA", "date": "2024-01-02", "rhr": 61, "sleep_hours": 23.0, "sleep_efficiency": 0.9,
         "deep_sleep_min": 200, "rem_sleep_min": 300},  # 25.6 h in bed
    ]

    [user] = load_stanford(_write_stanford_daily(tmp_path, rows))
    s = user.signals

    np.testing.assert_array_equal(s["sleep_hours"], [7.0, np.nan])
    for k in ("sleep_efficiency", "deep_sleep_min", "rem_sleep_min"):
        assert np.isnan(s[k][1]) and not np.isnan(s[k][0])
    np.testing.assert_array_equal(s["rhr"], [60, 61])  # the rest of that day stays


def test_stanford_drops_rhr_far_above_the_persons_own_median(tmp_path):
    # 130-154 bpm "at rest" nights sit 64-73 bpm above their owner's median, with a
    # gap below them; under 50 bpm above it, raised nights may be real illness.
    rhr = [60.0] * 9 + [111.0, 110.0]  # median 60: more than +50 goes
    rows = [{"user": "AAA", "date": f"2024-01-{d + 1:02d}", "rhr": v, "steps": 5000} for d, v in enumerate(rhr)]

    [user] = load_stanford(_write_stanford_daily(tmp_path, rows))
    s = user.signals

    np.testing.assert_array_equal(s["rhr"], [60.0] * 9 + [np.nan, 110.0])
    assert s["steps"][9] == 5000  # the rest of that day stays
