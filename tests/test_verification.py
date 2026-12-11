"""Verification that the model learns what the generator actually put in the data.

The data is synthetic, so the generator's ground truth gives expected values
that do not come from the code under test.
"""

import dataclasses
import hashlib

import numpy as np
import pytest

from ppml_hr.data import SIGNALS, generate_population
from ppml_hr.features import build_examples
from ppml_hr.verify import noise_floor_mae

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
    for u in generate_population(5, n_days=80, seed=11):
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
