"""Verification of what the model learned, against the generator's ground truth.

Simulation-only: everything here reads ``UserData.truth`` or a device's
examples directly, which no party in the protocol could do. It answers "is the
model good, and is it good for the right reasons?", not "is it private?".
"""

from __future__ import annotations

import numpy as np

from . import model
from .client import Device
from .data import UserData
from .features import FEATURE_SPECS, TARGET_SCALE

_SPECS = {f.name: (i, f) for i, f in enumerate(FEATURE_SPECS)}


def noise_floor_mae(users: list[UserData], test_fraction: float = 0.2) -> float:
    """MAE (bpm) of an oracle on the same held-out days the devices evaluate on.

    The oracle knows every user's traits and hidden state, including the night
    being predicted, except that night's fresh AR noise. Given everything else
    that noise is a zero-mean Gaussian, so the oracle's best guess is off by
    exactly the noise. Knowing more than any real predictor could only lowers
    its error, so this is a true lower bound on the MAE (a slightly loose one).
    """
    abs_err, n = 0.0, 0
    for u in users:
        if u.truth is None:
            raise ValueError(f"user {u.user_id} has no ground truth; generate it with generate_population")
        _, test = Device(u, test_fraction=test_fraction)._simulation_only_examples()
        abs_err += float(np.abs(u.truth.innovation[test.day + 1]).sum())
        n += len(test)
    return abs_err / n


def effect_bpm(params: np.ndarray, devices: list[Device], change: dict[str, tuple[float, float]]) -> float:
    """Mean change (bpm) in the predicted next-day RHR when each feature in ``change`` moves from low to high.

    An intervention on the model, not a correlation in the data: every
    held-out day is scored twice, identical except for the changed features
    (raw units, as in ``FEATURE_SPECS``). If the model learned the generator's
    mechanism, this matches the effect the generator built in. Change
    features together when the generator moves them together (illness raises
    temperature and respiration at once), since a model may split the credit
    between correlated features arbitrarily.
    """
    cols = [(_SPECS[name], low, high) for name, (low, high) in change.items()]
    diffs = []
    for d in devices:
        _, test = d._simulation_only_examples()
        if len(test) == 0:
            continue
        X_low, X_high = test.X.copy(), test.X.copy()
        for (i, spec), low, high in cols:
            X_low[:, i] = (low - spec.center) / spec.scale
            X_high[:, i] = (high - spec.center) / spec.scale
        diffs.append(TARGET_SCALE * (model.predict(params, X_high) - model.predict(params, X_low)))
    return float(np.mean(np.concatenate(diffs)))


# What the hand-set generator builds in (data.py), for the report. Expected bpm
# is the population mean of the per-user sensitivity, or None where only the
# direction is meaningful (the feature only approximates the generator's term).
# A calibrated population scales these; see built_in_effects.
REPORTED_EFFECTS: tuple[tuple[str, dict[str, tuple[float, float]], float | None], ...] = (
    ("alcohol tonight", {"alcohol": (0.0, 1.0)}, (2.0 + 7.0) / 2),
    ("1 h vigorous exercise", {"hi_intensity_h": (0.0, 1.0)}, (0.01 + 0.05) / 2 * 60),
    ("+1 h sleep debt", {"sleep_debt_7d": (0.5, 1.5)}, None),
    ("illness signature", {"skin_temp_dev": (0.0, 0.45), "resp_rate_dev": (0.0, 1.4), "spo2_dev": (0.0, -1.0)}, None),
)


def built_in_effects(users: list[UserData]) -> dict[str, float | None]:
    """REPORTED_EFFECTS' expected bpm for this population: calibrated settings
    scale every behavioural effect by ``effect_scale``."""
    scale = float(np.mean([u.truth.effect_scale for u in users]))
    return {name: None if want is None else want * scale for name, _, want in REPORTED_EFFECTS}


def report(params: np.ndarray, devices: list[Device], users: list[UserData], maes: dict[str, float]) -> str:
    """A plain-text table: each predictor's MAE against the noise floor, then each effect against the generator."""
    floor = noise_floor_mae(users)
    lines = ["=== Verification against the generator's ground truth (simulation-only) ===",
             f"  {'predictor':32s} {'MAE':>6} {'x floor':>8}",
             f"  {'noise floor (oracle)':32s} {floor:6.3f} {1.0:8.2f}"]
    lines += [f"  {name:32s} {mae:6.3f} {mae / floor:8.2f}" for name, mae in maes.items()]
    lines += ["", f"  {'effect on tomorrow’s RHR (bpm)':32s} {'model':>6} {'built in':>8}"]
    built_in = built_in_effects(users)
    for name, change, _ in REPORTED_EFFECTS:
        expected = built_in[name]
        want = f"{expected:8.2f}" if expected is not None else f"{'> 0':>8}"
        lines.append(f"  {name:32s} {effect_bpm(params, devices, change):6.2f} {want}")
    return "\n".join(lines)
