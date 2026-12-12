"""Calibration recovers the settings that generated a population."""

import json

import numpy as np
import pytest

from ppml_hr.calibrate import calibrate, load_preset, save_preset
from ppml_hr.data import GeneratorSettings, generate_population


def test_calibration_recovers_known_settings():
    truth = GeneratorSettings(
        rhr_mean=66.0, rhr_sd=5.0,
        ar_coef=(0.6, 0.95), ar_sd=(1.05, 2.4),
        sleep_need_mean=7.0, sleep_need_sd=0.6, sleep_night_sd=1.0,
        steps_median=11000.0, steps_person_sd=0.5, steps_day_sd=0.5,
        missing_rate=0.15, effect_scale=0.5,
    )
    # The "real" population uses its own seed, unrelated to calibration's simulations.
    observed = generate_population(200, n_days=150, seed=123, settings=truth)

    fitted = calibrate(observed).settings

    assert fitted.rhr_mean == pytest.approx(truth.rhr_mean, abs=1.0)
    assert fitted.rhr_sd == pytest.approx(truth.rhr_sd, abs=1.0)
    assert np.mean(fitted.ar_coef) == pytest.approx(np.mean(truth.ar_coef), abs=0.07)
    assert np.mean(fitted.ar_sd) == pytest.approx(np.mean(truth.ar_sd), rel=0.15)
    assert fitted.sleep_need_mean == pytest.approx(truth.sleep_need_mean, abs=0.2)
    assert fitted.sleep_need_sd == pytest.approx(truth.sleep_need_sd, abs=0.15)
    assert fitted.sleep_night_sd == pytest.approx(truth.sleep_night_sd, rel=0.15)
    assert fitted.steps_median == pytest.approx(truth.steps_median, rel=0.1)
    assert fitted.steps_person_sd == pytest.approx(truth.steps_person_sd, rel=0.2)
    assert fitted.steps_day_sd == pytest.approx(truth.steps_day_sd, rel=0.15)
    assert fitted.missing_rate == pytest.approx(truth.missing_rate, abs=0.02)
    assert fitted.effect_scale == pytest.approx(truth.effect_scale, abs=0.15)


def test_calibration_reports_statistics_it_cannot_match():
    # RHR that alternates high and low every night has a lag-1 autocorrelation
    # near -1; the generator's day-to-day persistence cannot go below 0.
    observed = generate_population(100, n_days=150, seed=3)
    for u in observed:
        swing = np.where(np.arange(u.n_days) % 2 == 0, 3.0, -3.0)
        u.signals["rhr"] = np.where(np.isnan(u.signals["rhr"]), np.nan, 60.0 + u.user_id % 10 + swing)

    result = calibrate(observed)

    assert "rhr_autocorr" in result.unmatched
    assert "sleep_level_median" not in result.unmatched


def test_calibration_records_the_signals_a_dataset_lacks():
    observed = generate_population(60, n_days=100, seed=4)
    for u in observed:
        u.signals["spo2"][:] = np.nan

    assert calibrate(observed).settings.absent_signals == ("spo2",)


def test_a_saved_preset_loads_back_as_the_same_settings(tmp_path):
    observed = generate_population(60, n_days=100, seed=6)
    for u in observed:
        u.signals["alcohol"][:] = np.nan
    result = calibrate(observed)
    path = tmp_path / "demo.json"

    save_preset(result, path, source="Demo et al. (2026)", n_users=len(observed))

    assert load_preset(path) == result.settings
    saved = json.loads(path.read_text())
    assert saved["source"] == "Demo et al. (2026)" and saved["users"] == 60
    assert saved["settings"]["absent_signals"] == ["alcohol"]


@pytest.mark.parametrize("name", ["pmdata", "lifesnaps", "stanford"])
def test_each_dataset_has_a_committed_preset_that_generates(name):
    from ppml_hr.calibrate import PRESETS_DIR

    settings = load_preset(PRESETS_DIR / f"{name}.json")
    users = generate_population(3, n_days=40, seed=0, settings=settings)

    for signal in settings.absent_signals:
        assert all(np.isnan(u.signals[signal]).all() for u in users)


def test_the_pooled_population_mixes_the_presets_by_their_user_counts():
    from ppml_hr.calibrate import PRESETS_DIR, pooled_population

    presets = [json.loads((PRESETS_DIR / f"{n}.json").read_text()) for n in ("pmdata", "lifesnaps", "stanford")]
    n_real = sum(p["users"] for p in presets)
    expected_missing = sum(p["users"] * p["settings"]["missing_rate"] for p in presets) / n_real

    users = pooled_population(10 * n_real, n_days=120, seed=0)

    assert len(users) == 10 * n_real
    assert sorted(u.user_id for u in users) == list(range(len(users)))
    assert not any(np.isnan(u.signals[k]).all() for u in users for k in ("hrv", "spo2", "alcohol"))
    missing = np.mean([np.isnan(u.signals["rhr"]).mean() for u in users])
    assert missing == pytest.approx(expected_missing, abs=0.01)
