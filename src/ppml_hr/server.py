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
from .dp import RDPAccountant, guaranteed_honest_others, noise_share_std, operator_epsilon
from .secagg import ProtocolError, SecAggServer, Transcript, decode


@dataclass
class FedConfig:
    sampling_rate: float = 0.1  # q: chance each device is asked to take part in a round
    clip: float = 0.25  # C: max L2 norm of a device's update
    noise_multiplier: float = 0.0  # sigma: total noise std is sigma*C on the sum; 0 (default) = no DP
    min_participants: int = 20  # rounds with fewer surviving devices are abandoned
    max_colluders: int = 3  # c: devices assumed willing to collude with the operator
    max_rounds_per_device: int = 12  # devices refuse to train in more rounds than this
    local_epochs: int = 2
    batch_size: int = 16
    lr: float = 0.05
    server_lr: float = 1.0
    server_momentum: float = 0.5
    dropout: float = 0.05  # simulated: chance a device vanishes at each protocol step
    delta: float = 1e-5
    eval_cohort: int = 50  # evaluation runs secure aggregation in cohorts of this size
    seed: int = 0

    def __post_init__(self) -> None:
        checks = {
            "sampling_rate must be in (0, 1]": 0 < self.sampling_rate <= 1,
            "clip must be positive": self.clip > 0 and math.isfinite(self.clip),
            "noise_multiplier must be finite and >= 0 (0 disables DP)": 0 <= self.noise_multiplier < math.inf,
            "max_colluders must be >= 0": self.max_colluders >= 0,
            "min_participants must leave at least one honest device besides the protected user": guaranteed_honest_others(self.min_participants, self.max_colluders) >= 1,
            "max_rounds_per_device must be >= 1": self.max_rounds_per_device >= 1,
            "dropout must be in [0, 1)": 0 <= self.dropout < 1,
            "delta must be in (0, 1)": 0 < self.delta < 1,
            "eval_cohort must exceed max_colluders + 1": self.eval_cohort >= self.max_colluders + 2,
        }
        bad = [msg for msg, ok in checks.items() if not ok]
        if bad:
            raise ValueError("; ".join(bad))

    @property
    def dp_enabled(self) -> bool:
        return self.noise_multiplier > 0


@dataclass
class RoundLog:
    round: int
    sampled: int
    survivors: int
    status: str
    epsilon: float  # against observers of the released model (sampling hidden)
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

    def release_epsilon(self) -> float:
        """Epsilon against anyone who sees only the published model."""
        return self.accountant.epsilon(self.cfg.delta) if self.cfg.dp_enabled else math.inf

    def operator_epsilon(self) -> float:
        """Epsilon against the operator, who knows which rounds each device joined."""
        if not self.cfg.dp_enabled:
            return math.inf
        return operator_epsilon(self.cfg.noise_multiplier, self.cfg.max_rounds_per_device, self.cfg.delta)

    def _threshold(self, n_devices: int, min_inputs: int) -> int:
        # At least min_inputs survivors (so the DP noise is all there), a majority of
        # the devices, and more than max_colluders + 1, so that every sum the operator
        # sees mixes in at least two honest inputs.
        return max(min_inputs, n_devices // 2 + 1, self.cfg.max_colluders + 2)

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
        dp_on = cfg.dp_enabled
        threshold = self._threshold(len(sampled), cfg.min_participants)
        task = TrainTask(
            params=self.params.copy(),
            local_epochs=cfg.local_epochs,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            clip=cfg.clip,
            noise_std=noise_share_std(cfg.noise_multiplier, cfg.clip, cfg.min_participants, cfg.max_colluders) if dp_on else 0.0,
            threshold=threshold,
            max_rounds_per_device=cfg.max_rounds_per_device,
        )
        # Every round in which devices computed updates counts against the
        # privacy budget, even if it is later abandoned (conservative).
        self.accountant.step()
        eps = self.release_epsilon()

        if len(sampled) < threshold:
            log = RoundLog(r, len(sampled), 0, "skipped: too few sampled", eps)
            self.history.append(log)
            return log

        sampled = [d for d in sampled if d.join_training(task)]  # devices at their cap decline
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
        # Round the cohort count down so every cohort has at least eval_cohort devices.
        k = max(1, len(order) // self.cfg.eval_cohort)
        totals = np.zeros(len(EVAL_FIELDS))
        for cohort in np.array_split(np.array(order, dtype=object), k):
            cohort = list(cohort)
            threshold = self._threshold(len(cohort), 1)
            for d in cohort:
                d.join_evaluation(self.params, threshold)
            s, _ = self._secure_sum(cohort, len(EVAL_FIELDS), threshold, simulate_dropout=False)
            totals += s
        f = dict(zip(EVAL_FIELDS, totals))
        n = f["n"]
        if n < 1:
            raise ValueError("no held-out examples on any device")
        return EvalResult(
            n=int(round(n)),
            mae_model=f["sae_model"] / n,
            mae_persistence=f["sae_persistence"] / n,
            mae_baseline=f["sae_baseline"] / n,
            rmse_model=math.sqrt(f["sse_model"] / n),
            rmse_persistence=math.sqrt(f["sse_persistence"] / n),
            rmse_baseline=math.sqrt(f["sse_baseline"] / n),
        )
