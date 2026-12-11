"""Verification of what the model learned, against the generator's ground truth.

Simulation-only: everything here reads ``UserData.truth`` or a device's
examples directly, which no party in the protocol could do. It answers "is the
model good, and is it good for the right reasons?", not "is it private?".
"""

from __future__ import annotations

import numpy as np

from .client import Device
from .data import UserData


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
