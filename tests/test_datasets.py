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
from ppml_hr.datasets import PMDATA_REVISION, fetch_lifesnaps, fetch_pmdata, load_lifesnaps, load_pmdata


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
