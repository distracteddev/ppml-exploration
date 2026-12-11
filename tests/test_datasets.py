"""Loaders for public wearable datasets.

Each fixture is a tiny hand-written copy of the dataset's real file format,
with expected values worked out by hand from the fixture.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ppml_hr.data import SIGNALS
from ppml_hr.datasets import PMDATA_REVISION, fetch_pmdata, load_pmdata


def _write_pmdata_participant(root: Path, pid: str, *, rhr, sleeps, steps, very_active) -> None:
    d = root / pid / "fitbit"
    d.mkdir(parents=True)
    (d / "resting_heart_rate.json").write_text(json.dumps([
        {"dateTime": f"{day} 00:00:00", "value": {"date": "", "value": v, "error": 6.8}} for day, v in rhr
    ]))
    (d / "sleep.json").write_text(json.dumps(sleeps))
    (d / "steps.json").write_text(json.dumps([
        {"dateTime": ts, "value": str(v)} for ts, v in steps
    ]))
    (d / "very_active_minutes.json").write_text(json.dumps([
        {"dateTime": f"{day} 00:00:00", "value": str(v)} for day, v in very_active
    ]))


def _sleep(date, asleep, in_bed, deep=None, rem=None, main=True):
    log = {"dateOfSleep": date, "mainSleep": main, "minutesAsleep": asleep, "timeInBed": in_bed}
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
        rhr=[("2019-11-01", 53.5)],
        sleeps=[_sleep("2019-11-01", asleep=420, in_bed=480, deep=60, rem=90)],
        steps=[("2019-11-01 08:00:00", 1000), ("2019-11-01 08:01:00", 234)],
        very_active=[("2019-11-01", 25)],
    )

    [user] = load_pmdata(tmp_path)

    s = user.signals
    assert set(s) == set(SIGNALS)
    assert user.n_days == 1
    assert user.start_weekday == 4
    assert s["rhr"][0] == 53.5
    assert s["sleep_hours"][0] == 7.0
    assert s["sleep_efficiency"][0] == 0.875
    assert s["deep_sleep_min"][0] == 60
    assert s["rem_sleep_min"][0] == 90
    assert s["steps"][0] == 1234
    assert s["hi_intensity_min"][0] == 25
    for absent in ("hrv", "resp_rate", "skin_temp_dev", "spo2", "active_kcal", "alcohol"):
        assert np.isnan(s[absent]).all(), absent


def test_pmdata_gaps_and_zero_rhr_are_missing(tmp_path):
    _write_pmdata_participant(
        tmp_path, "p01",
        rhr=[("2019-11-01", 53.0), ("2019-11-02", 0), ("2019-11-04", 55.0)],
        sleeps=[], steps=[], very_active=[],
    )

    [user] = load_pmdata(tmp_path)

    np.testing.assert_array_equal(user.signals["rhr"], [53.0, np.nan, np.nan, 55.0])


def test_pmdata_split_nights_add_up_naps_ignored_classic_has_no_stages(tmp_path):
    _write_pmdata_participant(
        tmp_path, "p01",
        rhr=[("2019-11-01", 53.0), ("2019-11-02", 54.0)],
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

    assert first_run == 16 * 4 - 2  # p01..p16, four files each; p12, p13 have no RHR file
    assert len(fetched) == first_run  # second run finds everything cached
    assert all(f"/resolve/{PMDATA_REVISION}/" in url for url in fetched)
    assert (tmp_path / "p16" / "fitbit" / "sleep.json").exists()


def test_pmdata_participant_without_rhr_file_has_all_missing_rhr(tmp_path):
    _write_pmdata_participant(
        tmp_path, "p12", rhr=[], sleeps=[_sleep("2019-11-01", asleep=420, in_bed=480, deep=60, rem=90)],
        steps=[], very_active=[],
    )
    (tmp_path / "p12" / "fitbit" / "resting_heart_rate.json").unlink()

    [user] = load_pmdata(tmp_path)

    assert np.isnan(user.signals["rhr"]).all()
    assert user.signals["sleep_hours"][0] == 7.0
