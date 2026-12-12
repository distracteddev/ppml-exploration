"""The device: a user's phone/watch/ring app.

A ``Device`` holds the user's raw data and derived examples. Nothing in its
public interface returns them. What it hands to the outside world is:

* protocol messages for secure aggregation (public keys, ciphertexts it
  encrypted for other devices, a masked vector, secret shares), and
* nothing else.

The value inside the masked vector is either a model update (clipped to norm
``C`` and with a share of DP noise added *before* it leaves the device) or a
small vector of evaluation sums.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

import numpy as np

from . import model
from .data import UserData
from .dp import clip_l2
from .features import Examples, build_examples, to_bpm
from .secagg import KeyAdvert, SecAggClient, UnmaskResponse, encode

EVAL_FIELDS = ("n", "sae_model", "sse_model", "sae_persistence", "sse_persistence", "sae_baseline", "sse_baseline")


@dataclass(frozen=True)
class TrainTask:
    """What the server broadcasts to participants in a training round. All public."""

    params: np.ndarray
    local_epochs: int
    batch_size: int
    lr: float
    clip: float
    noise_std: float  # std of the Gaussian noise *this device* adds to its clipped update
    threshold: int  # secure-aggregation threshold for this round
    max_rounds_per_device: int  # devices refuse further training rounds after this many


class Device:
    def __init__(self, user: UserData, test_fraction: float = 0.2, seed: int | None = None):
        """``seed`` makes local SGD reproducible. DP noise never uses it (see ``_noise_rng``)."""
        self.id = user.user_id
        ex = build_examples(user)
        cut = int(len(ex) * (1 - test_fraction))
        # Temporal split: train on the past, evaluate on the most recent days.
        self.__train: Examples = ex.subset(np.arange(len(ex)) < cut)
        self.__test: Examples = ex.subset(np.arange(len(ex)) >= cut)
        self._rng = np.random.default_rng(seed)  # SGD shuffling only
        # DP noise must be unpredictable to the operator, so it is seeded from OS
        # entropy and never from a public or reproducible seed.
        self._noise_rng = np.random.default_rng(secrets.randbits(128))
        self._rounds_joined = 0
        self._agg: SecAggClient | None = None

    # ---- Local computation ------------------------------------------------

    def _local_update(self, task: TrainTask) -> np.ndarray:
        X, y = self.__train.X, self.__train.y
        theta = task.params.copy()
        if len(y) > 0:
            for _ in range(task.local_epochs):
                order = self._rng.permutation(len(y))
                for i in range(0, len(y), task.batch_size):
                    idx = order[i : i + task.batch_size]
                    _, g = model.loss_and_grad(theta, X[idx], y[idx])
                    theta -= task.lr * g
        delta = theta - task.params
        if not np.isfinite(delta).all():
            # Local SGD can blow up on unusual data (several large features at
            # once). A non-finite update would poison the sum or fail to encode;
            # contributing nothing this round is safe and is still clipped and noised.
            delta = np.zeros_like(delta)
        delta = clip_l2(delta, task.clip)
        if task.noise_std > 0:
            delta = delta + self._noise_rng.normal(0.0, task.noise_std, size=delta.shape)
        return delta

    def _local_eval(self, params: np.ndarray) -> np.ndarray:
        t = self.__test
        if len(t) == 0:
            return np.zeros(len(EVAL_FIELDS))
        pred = to_bpm(model.predict(params, t.X), t.baseline)
        e_model = pred - t.rhr_next
        e_persist = t.rhr_today - t.rhr_next  # "tomorrow will be like today"
        e_base = t.baseline - t.rhr_next  # "tomorrow will be my 28-day average"
        return np.array([
            len(t),
            np.abs(e_model).sum(), (e_model**2).sum(),
            np.abs(e_persist).sum(), (e_persist**2).sum(),
            np.abs(e_base).sum(), (e_base**2).sum(),
        ])

    # ---- What the server can ask for --------------------------------------

    def join_training(self, task: TrainTask) -> bool:
        """Train locally, then get ready to submit the (clipped, noised) update via secure aggregation.

        Returns False, and does nothing, once this device has used up its participation cap:
        that cap is what bounds the privacy cost against an operator who sees who takes part.
        """
        if self._rounds_joined >= task.max_rounds_per_device:
            return False
        self._rounds_joined += 1
        self._agg = SecAggClient(self.id, encode(self._local_update(task)), task.threshold)
        return True

    def join_evaluation(self, params: np.ndarray, threshold: int) -> None:
        """Evaluate locally on held-out days; submit only the error sums, via secure aggregation."""
        self._agg = SecAggClient(self.id, encode(self._local_eval(params)), threshold)

    def advertise(self) -> KeyAdvert:
        return self._agg.advertise()

    def share_keys(self, roster: dict[int, KeyAdvert]) -> dict[int, bytes]:
        return self._agg.share_keys(roster)

    def masked_input(self, u2: list[int], inbox: dict[int, bytes]) -> np.ndarray:
        return self._agg.masked_input(u2, inbox)

    def unmask(self, u3: list[int]) -> UnmaskResponse:
        resp = self._agg.unmask(u3)
        self._agg = None
        return resp

    # ---- Simulation-only access ---------------------------------------------

    def _simulation_only_examples(self) -> tuple[Examples, Examples]:
        """Used only by the centralised *comparison* baseline, which deliberately breaks privacy."""
        return self.__train, self.__test
