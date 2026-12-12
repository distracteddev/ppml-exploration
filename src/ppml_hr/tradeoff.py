"""The privacy/utility trade-off: one population trained at several DP settings, over several seeds.

Simulation-only, like ``verify``: it scores each model against the
generator's ground truth. The MAE cost of light DP is about the size of the
seed-to-seed spread, so one run cannot choose a setting: every setting is
trained on several seeds and reported as mean and range, which shows
whether two settings actually differ.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .client import Device
from .data import UserData
from .server import Coordinator, FedConfig
from .verify import REPORTED_EFFECTS, built_in_effects, effect_bpm, noise_floor_mae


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
    built_in: dict[str, float | None] | None = None  # expected effect per name; None = the hand-set values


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
    return Run(seed, mae, mae / noise_floor_mae(users), effects, coord.release_epsilon(), coord.operator_epsilon(),
               built_in_effects(users))


def tradeoff(sigmas: Sequence[float], seeds: int, population: Callable[..., list[UserData]],
             base: FedConfig = FedConfig(), processes: int | None = None) -> list[Row]:
    """Train every sigma on seeds 0..seeds-1 in parallel; one Row per sigma, in the order given.

    ``population(seed=k)`` must return the users for seed k. It is called in a
    worker process, so it must be picklable (a module-level function or a
    ``functools.partial`` of one).
    """
    if not sigmas or seeds < 1:
        raise ValueError("a sweep needs at least one sigma and at least one seed")
    settings = [setting_for(s) for s in sigmas]
    jobs = [(st, k) for st in settings for k in range(seeds)]
    # None lets the executor pick its own size, which respects platform limits (61 workers on Windows).
    with ProcessPoolExecutor(processes) as pool:
        futures = [pool.submit(_run, st, k, population, base) for st, k in jobs]
        runs = [f.result() for f in futures]
    return [Row(st, tuple(runs[i * seeds:(i + 1) * seeds])) for i, st in enumerate(settings)]


def _mean_range(xs: Sequence[float], fmt: str) -> str:
    # " to ", not "-": effects can be negative, and "-1.25--0.50" is hard to read.
    return f"{sum(xs) / len(xs):{fmt}} [{min(xs):{fmt}} to {max(xs):{fmt}}]"


def format_table(rows: Sequence[Row], title: str) -> str:
    """One line per setting: both epsilons, then mean [min to max] across seeds of each score."""
    n = len(rows[0].runs)
    header = ["setting", "eps hold", "eps oper", "MAE (bpm)", "x noise floor", *(name for name, _, _ in REPORTED_EFFECTS)]
    runs = [r for row in rows for r in row.runs]

    def expected(name: str, want: float | None) -> str:
        if want is None:
            return "> 0"
        # Each seed draws its own population; show their mean.
        return f"{np.mean([r.built_in[name] if r.built_in else want for r in runs]):.2f}"

    built_in = ["built into the data", "", "", "", "", *(expected(name, want) for name, _, want in REPORTED_EFFECTS)]
    body = []
    for row in rows:
        st, runs = row.setting, row.runs
        dp = st.sigma != 0
        cells = [f"no DP, {st.rounds} rounds" if not dp else f"sigma {st.sigma:g}, {st.rounds} rounds, <= {st.max_rounds_per_device}",
                 f"{row.release_epsilon:.2f}" if dp else "-", f"{row.operator_epsilon:.2f}" if dp else "-",
                 _mean_range([r.mae for r in runs], ".3f"), _mean_range([r.floor_ratio for r in runs], ".2f")]
        for name, _, want in REPORTED_EFFECTS:
            cells.append(_mean_range([r.effects[name] for r in runs], ".2f") if want is not None
                         else f"{sum(r.effects[name] > 0 for r in runs)}/{n}")
        body.append(cells)
    # Size every column to its widest cell so off-grid labels and negative ranges cannot shift the rest.
    widths = [max(len(line[i]) for line in (header, built_in, *body)) for i in range(len(header))]
    numeric = {1, 2}  # epsilons read best right-aligned

    def fmt(cells: list[str]) -> str:
        return "  " + "  ".join(c.rjust(w) if i in numeric else c.ljust(w)
                                for i, (c, w) in enumerate(zip(cells, widths))).rstrip()

    lines = [f"=== {title} ===",
             "  mean [min to max] over seeds. Effects in bpm; for the last two, the seeds where the effect is positive.",
             fmt(header), fmt(built_in), *(fmt(c) for c in body),
             "  DP noise comes from OS entropy, so DP rows vary slightly between invocations."]
    return "\n".join(lines)
