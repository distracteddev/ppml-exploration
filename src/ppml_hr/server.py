"""The coordinator: the part run by the service operator.

It holds the global model, picks participants, relays protocol messages, and
applies the aggregated update. Everything it receives is recorded in a
``Transcript``: that is the operator's full view of the system, and the place
to look when checking what an administrator could learn.

Device-to-server communication is simulated with method calls. ``dropout``
simulates devices that go offline mid-round (a real-world constant for
phones and wearables); secure aggregation has to cope with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import model
from .client import EVAL_FIELDS, Device, TrainTask
from .dp import RDPAccountant, noise_share_std
from .secagg import ProtocolError, SecAggServer, Transcript, decode


@dataclass
class FedConfig:
    sampling_rate: float = 0.1  # q: chance each device is asked to take part in a round
    clip: float = 0.25  # C: max L2 norm of a device's update
    noise_multiplier: float = 1.0  # sigma: total noise std is sigma*C on the sum (0 disables DP)
    min_participants: int = 20  # rounds with fewer surviving devices are abandoned
    local_epochs: int = 2
    batch_size: int = 16
    lr: float = 0.05
    server_lr: float = 1.0
    server_momentum: float = 0.5
    dropout: float = 0.05  # simulated: chance a device vanishes at each protocol step
    delta: float = 1e-5
    eval_cohort: int = 50  # evaluation runs secure aggregation in cohorts of this size
    seed: int = 0


@dataclass
class RoundLog:
    round: int
    sampled: int
    survivors: int
    status: str
    epsilon: float
    update_norm: float = float("nan")


@dataclass
class EvalResult:
    n: int
    mae_model: float
    mae_persistence: float
    mae_baseline: float
    rmse_model: float
    rmse_persistence: float
    rmse_baseline: float


class Coordinator:
    def __init__(self, devices: list[Device], cfg: FedConfig):
        self._devices = devices
        self.cfg = cfg
        self.params = model.init_params(seed=cfg.seed)
        self._velocity = np.zeros_like(self.params)
        self._rng = np.random.default_rng(cfg.seed + 1)  # participant selection
        self._net_rng = np.random.default_rng(cfg.seed + 2)  # simulated network failures
        self.transcript = Transcript()
        self.accountant = RDPAccountant(cfg.sampling_rate, cfg.noise_multiplier)
        self.history: list[RoundLog] = []

    # ---- Secure aggregation driver ----------------------------------------

    def _online(self, ids: list[int], simulate_dropout: bool) -> list[int]:
        if not simulate_dropout or self.cfg.dropout == 0:
            return ids
        return [i for i in ids if self._net_rng.random() >= self.cfg.dropout]

    def _secure_sum(self, devices: list[Device], vector_len: int, threshold: int, simulate_dropout: bool) -> tuple[np.ndarray, int]:
        """Run one secure aggregation over ``devices`` (which already hold their inputs)."""
        by_id = {d.id: d for d in devices}
        server = SecAggServer(vector_len, threshold, self.transcript)

        alive = self._online(list(by_id), simulate_dropout)
        roster = server.receive_adverts([by_id[i].advertise() for i in alive])

        alive = self._online(list(roster), simulate_dropout)
        u2, inboxes = server.route_shares({i: by_id[i].share_keys(roster) for i in alive})

        alive = self._online(u2, simulate_dropout)
        u3 = server.receive_masked({i: by_id[i].masked_input(u2, inboxes[i]) for i in alive})

        alive = self._online(u3, simulate_dropout)
        total = server.finalize([by_id[i].unmask(u3) for i in alive])
        return decode(total), len(u3)

    # ---- Training ----------------------------------------------------------

    def train_round(self, r: int) -> RoundLog:
        cfg = self.cfg
        sampled = [d for d in self._devices if self._rng.random() < cfg.sampling_rate]
        dp_on = cfg.noise_multiplier > 0
        # Threshold: at least min_participants (so the DP noise is all there),
        # and a majority of the sampled devices.
        threshold = max(cfg.min_participants, len(sampled) // 2 + 1)
        task = TrainTask(
            params=self.params.copy(),
            local_epochs=cfg.local_epochs,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            clip=cfg.clip,
            noise_std=noise_share_std(cfg.noise_multiplier, cfg.clip, cfg.min_participants) if dp_on else 0.0,
            threshold=threshold,
        )
        # Every round in which devices computed updates counts against the
        # privacy budget, even if it is later abandoned (conservative).
        self.accountant.step()
        eps = self.accountant.epsilon(cfg.delta) if dp_on else math.inf

        if len(sampled) < threshold:
            log = RoundLog(r, len(sampled), 0, "skipped: too few sampled", eps)
            self.history.append(log)
            return log

        for d in sampled:
            d.join_training(task)
        try:
            total, survivors = self._secure_sum(sampled, len(self.params), threshold, simulate_dropout=True)
        except ProtocolError as e:
            log = RoundLog(r, len(sampled), 0, f"aborted: {e}", eps)
            self.history.append(log)
            return log

        # Fixed denominator q*N (with DP); plain mean of survivors without DP.
        denom = cfg.sampling_rate * len(self._devices) if dp_on else survivors
        update = total / denom
        self._velocity = cfg.server_momentum * self._velocity + update
        self.params = self.params + cfg.server_lr * self._velocity
        log = RoundLog(r, len(sampled), survivors, "ok", eps, float(np.linalg.norm(update)))
        self.history.append(log)
        return log

    # ---- Federated evaluation ----------------------------------------------

    def evaluate(self) -> EvalResult:
        """Every device scores the current model on its own held-out days; only sums are revealed."""
        order = list(self._devices)
        k = max(1, math.ceil(len(order) / self.cfg.eval_cohort))
        totals = np.zeros(len(EVAL_FIELDS))
        for cohort in np.array_split(np.array(order, dtype=object), k):
            cohort = list(cohort)
            threshold = len(cohort) // 2 + 1
            for d in cohort:
                d.join_evaluation(self.params, threshold)
            s, _ = self._secure_sum(cohort, len(EVAL_FIELDS), threshold, simulate_dropout=False)
            totals += s
        f = dict(zip(EVAL_FIELDS, totals))
        n = f["n"]
        return EvalResult(
            n=int(round(n)),
            mae_model=f["sae_model"] / n,
            mae_persistence=f["sae_persistence"] / n,
            mae_baseline=f["sae_baseline"] / n,
            rmse_model=math.sqrt(f["sse_model"] / n),
            rmse_persistence=math.sqrt(f["sse_persistence"] / n),
            rmse_baseline=math.sqrt(f["sse_baseline"] / n),
        )
