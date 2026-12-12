"""The synthetic generator."""

import hashlib

import numpy as np

from ppml_hr.data import SIGNALS, GeneratorSettings, generate_population


def _digest(users) -> str:
    h = hashlib.sha256()
    for u in users:
        h.update(np.int64(u.start_weekday).tobytes())
        for k in SIGNALS:
            h.update(np.ascontiguousarray(u.signals[k]).tobytes())
    return h.hexdigest()


def test_default_settings_reproduce_the_hand_set_generator_exactly():
    # Golden master, recorded before the generator's constants became settings:
    # the defaults must keep every published number (README) reproducible.
    users = generate_population(20, n_days=100, seed=11)
    assert _digest(users) == "9acf7f18c3a455a3480c5123b00e6c44367f560417de11c9ade674aab5e8abb7"


def test_settings_change_what_is_generated():
    users = generate_population(50, n_days=200, seed=1, settings=GeneratorSettings(missing_rate=0.5))
    missing = np.mean([np.isnan(u.signals["rhr"]).mean() for u in users])
    assert abs(missing - 0.5) < 0.02
