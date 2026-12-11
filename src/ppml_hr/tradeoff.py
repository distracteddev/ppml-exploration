"""The privacy/utility trade-off: one population trained at several DP settings, over several seeds.

Simulation-only, like ``verify``: it scores each model against the
generator's ground truth. One run is too noisy to choose a setting from
(seed-to-seed MAE spread is about half the cost of sigma = 1 at 500 users),
so every setting is trained on several seeds and reported as mean and range.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from .client import Device
from .data import UserData
from .server import Coordinator, FedConfig
from .verify import REPORTED_EFFECTS, effect_bpm, noise_floor_mae


@dataclass(frozen=True)
class Setting:
    sigma: float
    rounds: int
    max_rounds_per_device: int


# The settings the README reports: more noise needs more rounds to converge,
# and a tighter per-device cap to keep the operator's epsilon in check.
_GRID = {0: Setting(0, 60, 12), 1: Setting(1, 60, 12), 2: Setting(2, 80, 8), 3: Setting(3, 80, 8)}


def setting_for(sigma: float) -> Setting:
    """The grid's rounds and per-device cap for sigma; off-grid values use the strong-DP schedule."""
    return _GRID.get(sigma, Setting(sigma, 80, 8))


@dataclass(frozen=True)
class Run:
    seed: int
    mae: float
    floor_ratio: float  # MAE as a multiple of the noise floor: 1.0 is the best any predictor can do
    effects: dict[str, float]  # learned effect (bpm) per REPORTED_EFFECTS name
    release_epsilon: float
    operator_epsilon: float


@dataclass(frozen=True)
class Row:
    setting: Setting
    runs: tuple[Run, ...]

    @property
    def release_epsilon(self) -> float:
        # Epsilon depends only on the schedule, never on the seed.
        return self.runs[0].release_epsilon

    @property
    def operator_epsilon(self) -> float:
        return self.runs[0].operator_epsilon


def _run(setting: Setting, seed: int, population: Callable[..., list[UserData]], base: FedConfig) -> Run:
    users = population(seed=seed)
    # Same device seeding as `ppml-hr --seed`, so any single run can be reproduced from the CLI.
    devices = [Device(u, seed=seed * 100_003 + u.user_id) for u in users]
    cfg = dataclasses.replace(base, noise_multiplier=setting.sigma,
                              max_rounds_per_device=setting.max_rounds_per_device, seed=seed)
    coord = Coordinator(devices, cfg)
    for r in range(1, setting.rounds + 1):
        coord.train_round(r)
    mae = coord.evaluate().mae_model
    effects = {name: effect_bpm(coord.params, devices, change) for name, change, _ in REPORTED_EFFECTS}
    return Run(seed, mae, mae / noise_floor_mae(users), effects, coord.release_epsilon(), coord.operator_epsilon())


def tradeoff(sigmas: Sequence[float], seeds: int, population: Callable[..., list[UserData]],
             base: FedConfig = FedConfig(), processes: int | None = None) -> list[Row]:
    """Train every sigma on seeds 0..seeds-1 in parallel; one Row per sigma, in the order given.

    ``population(seed=k)`` must return the users for seed k. It is called in a
    worker process, so it must be picklable (a module-level function or a
    ``functools.partial`` of one).
    """
    settings = [setting_for(s) for s in sigmas]
    jobs = [(st, k) for st in settings for k in range(seeds)]
    with ProcessPoolExecutor(processes or os.cpu_count()) as pool:
        futures = [pool.submit(_run, st, k, population, base) for st, k in jobs]
        runs = [f.result() for f in futures]
    return [Row(st, tuple(runs[i * seeds:(i + 1) * seeds])) for i, st in enumerate(settings)]
