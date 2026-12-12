"""Verification that the model learns what the generator actually put in the data.

The data is synthetic, so the generator's ground truth gives expected values
that do not come from the code under test.
"""

import dataclasses
import hashlib

import numpy as np
import pytest

from ppml_hr import model
from ppml_hr.client import Device
from ppml_hr.data import SIGNALS, generate_population
from ppml_hr.features import build_examples
from ppml_hr.server import Coordinator, FedConfig
from ppml_hr.simulate import centralised_baseline, main
from ppml_hr.verify import effect_bpm, noise_floor_mae

# sha256 of generate_population(4, n_days=60, seed=0) signals, recorded before
# ground-truth recording was added: recording must not change the data.
PINNED_SIGNALS_SHA256 = "760201114017646e9bedab699e5dc6607685fc4d49b93458c9aeeb001330d8e6"


def _signals_digest(users) -> str:
    h = hashlib.sha256()
    for u in users:
        for k in SIGNALS:
            h.update(np.ascontiguousarray(u.signals[k]).tobytes())
    return h.hexdigest()


# ---- Ground truth --------------------------------------------------------------

def test_generated_data_is_unchanged_for_a_fixed_seed():
    assert _signals_digest(generate_population(4, n_days=60, seed=0)) == PINNED_SIGNALS_SHA256


def test_truth_reconstructs_resting_heart_rate():
    _assert_truth_reconstructs_rhr(generate_population(5, n_days=80, seed=11))


def test_truth_reconstructs_resting_heart_rate_with_calibrated_effect_sizes():
    from ppml_hr.calibrate import PRESETS_DIR, load_preset

    settings = load_preset(PRESETS_DIR / "stanford.json")
    assert settings.effect_scale != 1.0  # otherwise this test shows nothing
    _assert_truth_reconstructs_rhr(generate_population(5, n_days=80, seed=11, settings=settings))


def test_the_pooled_population_keeps_its_ground_truth():
    from ppml_hr.calibrate import pooled_population

    _assert_truth_reconstructs_rhr(pooled_population(12, n_days=80, seed=11))


def _assert_truth_reconstructs_rhr(users):
    for u in users:
        g = u.truth
        t = np.arange(u.n_days)
        prev_alcohol = np.concatenate([[0.0], g.alcohol[:-1]])
        prev_hi = np.concatenate([[0.0], g.hi_intensity_min[:-1]])
        rhr = (
            g.base_rhr
            + g.fitness_drift * t / u.n_days
            + g.ar
            + g.sens_alcohol * prev_alcohol
            + g.sens_load * prev_hi
            + g.sens_sleep * g.sleep_debt
            + 4.0 * g.ill_rhr
        )
        seen = ~np.isnan(u.signals["rhr"])
        np.testing.assert_allclose(rhr[seen], u.signals["rhr"][seen], rtol=1e-12)
        # The AR state is driven by the recorded innovations.
        np.testing.assert_allclose(g.ar[1:], g.ar_coef * g.ar[:-1] + g.innovation[1:], rtol=1e-12)


def test_devices_never_depend_on_truth():
    for u in generate_population(3, n_days=90, seed=12):
        with_truth = build_examples(u)
        without = build_examples(dataclasses.replace(u, truth=None))
        for f in ("X", "y", "baseline", "rhr_today", "rhr_next", "day"):
            np.testing.assert_array_equal(getattr(with_truth, f), getattr(without, f))


# ---- Noise floor -----------------------------------------------------------------

def test_noise_floor_matches_gaussian_closed_form():
    # The oracle misses only tomorrow's AR innovation, drawn N(0, ar_sd^2) with
    # ar_sd ~ U(0.7, 1.6) in the generator spec, and E|N(0, s^2)| = s * sqrt(2 / pi).
    users = generate_population(300, n_days=150, seed=13)
    expected = (0.7 + 1.6) / 2 * np.sqrt(2 / np.pi)
    assert noise_floor_mae(users) == pytest.approx(expected, rel=0.05)


def test_noise_floor_needs_truth():
    user = generate_population(1, n_days=60, seed=14)[0]
    with pytest.raises(ValueError):
        noise_floor_mae([dataclasses.replace(user, truth=None)])


# ---- Effect recovery ---------------------------------------------------------------
# Expected effects come from the generator spec (data.py), never from the model:
#   alcohol tonight:        sens_alcohol ~ U(2, 7) bpm          -> population mean 4.5 bpm
#   vigorous exercise today: sens_load ~ U(0.01, 0.05) bpm/min  -> 1 h = 60 min -> 1.8 bpm
#   sleep debt, illness lead: direction only.
# Illness moves several signals at once, so it is tested as the generator's
# signature at severity 1 (temperature +0.45 C, respiration +1.4/min, SpO2 -1%):
# models split credit between these correlated features arbitrarily.
ALCOHOL_BPM = (2.0 + 7.0) / 2
VIGOROUS_1H_BPM = (0.01 + 0.05) / 2 * 60
INTERVENTIONS = {  # name: {feature: (low, high) in raw units}
    "alcohol": {"alcohol": (0.0, 1.0)},
    "vigorous_1h": {"hi_intensity_h": (0.0, 1.0)},
    "sleep_debt_1h": {"sleep_debt_7d": (0.5, 1.5)},
    "illness_signature": {"skin_temp_dev": (0.0, 0.45), "resp_rate_dev": (0.0, 1.4), "spo2_dev": (0.0, -1.0)},
}


@pytest.fixture(scope="module")
def small_private_run():
    devices = [Device(u, seed=u.user_id) for u in generate_population(150, n_days=150, seed=7)]
    coord = Coordinator(devices, FedConfig(sampling_rate=0.3, min_participants=20, noise_multiplier=0.8))
    for r in range(15):
        coord.train_round(r)
    return coord.params, devices


@pytest.mark.parametrize("effect", INTERVENTIONS)
def test_private_model_learns_the_direction_of_each_effect(small_private_run, effect):
    params, devices = small_private_run
    assert effect_bpm(params, devices, INTERVENTIONS[effect]) > 0


def test_effect_of_a_feature_the_model_ignores_is_zero():
    # Worked example: with all-zero parameters the network outputs a constant,
    # so no intervention can change its prediction.
    devices = [Device(u, seed=u.user_id) for u in generate_population(3, n_days=90, seed=15)]
    params = np.zeros(model.n_params())
    assert effect_bpm(params, devices, INTERVENTIONS["illness_signature"]) == 0.0


def test_effect_rejects_unknown_feature():
    devices = [Device(generate_population(1, n_days=90, seed=16)[0])]
    with pytest.raises(KeyError):
        effect_bpm(model.init_params(0), devices, {"caffeine": (0.0, 1.0)})


# ---- Default-size run (slow) -----------------------------------------------------------

@pytest.fixture(scope="module")
def default_federated_run():
    """The run `ppml-hr` does with default settings: 500 users, 240 days, 60 rounds, no DP."""
    users = generate_population(500, 240, seed=0)
    devices = [Device(u, seed=u.user_id) for u in users]
    coord = Coordinator(devices, FedConfig())
    for r in range(1, 61):
        coord.train_round(r)
    return coord, devices, users


@pytest.mark.slow
def test_federated_model_recovers_alcohol_effect_size(default_federated_run):
    coord, devices, _ = default_federated_run
    assert effect_bpm(coord.params, devices, INTERVENTIONS["alcohol"]) == pytest.approx(ALCOHOL_BPM, rel=0.4)


@pytest.mark.slow
def test_federated_model_recovers_vigorous_exercise_effect_size(default_federated_run):
    coord, devices, _ = default_federated_run
    assert effect_bpm(coord.params, devices, INTERVENTIONS["vigorous_1h"]) == pytest.approx(VIGOROUS_1H_BPM, rel=0.5)


@pytest.mark.slow
@pytest.mark.parametrize("effect", ["sleep_debt_1h", "illness_signature"])
def test_federated_model_learns_direction_at_default_size(default_federated_run, effect):
    coord, devices, _ = default_federated_run
    assert effect_bpm(coord.params, devices, INTERVENTIONS[effect]) > 0


# Provisional thresholds: measured ratios at default settings (no DP) were 1.36-1.40x
# (federated) and 1.30-1.32x (centralised) over seeds 0-2, plus a margin. They
# guard against regressions; they are not derived from theory.
MAX_FEDERATED_FLOOR_RATIO = 1.45
MAX_CENTRALISED_FLOOR_RATIO = 1.40


@pytest.mark.slow
def test_federated_model_is_within_threshold_of_noise_floor(default_federated_run):
    coord, _, users = default_federated_run
    assert coord.evaluate().mae_model / noise_floor_mae(users) <= MAX_FEDERATED_FLOOR_RATIO


@pytest.mark.slow
def test_centralised_model_is_within_threshold_of_noise_floor(default_federated_run):
    _, devices, users = default_federated_run
    assert centralised_baseline(devices, seed=0) / noise_floor_mae(users) <= MAX_CENTRALISED_FLOOR_RATIO


# ---- CLI report ------------------------------------------------------------------------

def test_cli_verify_prints_floor_and_effects(capsys):
    main(["--users", "60", "--days", "90", "--rounds", "2", "--eval-every", "2", "--min-participants", "5", "--verify"])
    out = capsys.readouterr().out
    assert "Verification against the generator's ground truth" in out
    assert "noise floor (oracle)" in out
    for effect in ("alcohol tonight", "1 h vigorous exercise", "+1 h sleep debt", "illness signature"):
        assert effect in out


def test_the_built_in_effects_are_scaled_like_the_population_that_was_generated():
    from ppml_hr.calibrate import PRESETS_DIR, load_preset
    from ppml_hr.verify import built_in_effects

    stanford = load_preset(PRESETS_DIR / "stanford.json")
    # The generator's means (comment above): alcohol 4.5 bpm, an hour of vigorous exercise 1.8 bpm.
    for settings, scale in ((None, 1.0), (stanford, stanford.effect_scale)):
        kw = {} if settings is None else {"settings": settings}
        effects = built_in_effects(generate_population(20, n_days=40, seed=0, **kw))
        assert effects["alcohol tonight"] == pytest.approx(4.5 * scale)
        assert effects["1 h vigorous exercise"] == pytest.approx(1.8 * scale)
        assert effects["+1 h sleep debt"] is None
        # Independently of verify.py: the sensitivities the generator actually drew.
        many = generate_population(4000, n_days=2, seed=1, **kw)
        assert effects["alcohol tonight"] == pytest.approx(np.mean([u.truth.sens_alcohol for u in many]), rel=0.02)
        assert effects["1 h vigorous exercise"] == pytest.approx(60 * np.mean([u.truth.sens_load for u in many]), rel=0.02)
