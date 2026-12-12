"""Fit the synthetic generator's settings to a real dataset.

Indirect inference: compute summary statistics of the real users, generate a
synthetic population, compute the same statistics on it, and nudge each
setting until its statistic matches. Because both sides use the same
statistic, it need not be an unbiased estimate of the setting. That matters
here: real day-to-day RHR variation contains alcohol, sleep debt and illness,
which the generator adds on top of its own AR(1) wobble.

Settings whose statistic the dataset cannot supply keep their defaults.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import SIGNALS, GeneratorSettings, UserData, generate_population

MIN_VALUES = 30  # a user contributes to a statistic only with this many values
_SIM_USERS = 300
_ITERATIONS = 25
MATCH_TOLERANCE = 0.05  # a statistic is matched when within 5% of its target,
MATCH_FLOOR = 0.01  # or within this much, for targets near zero


def _per_user(users: list[UserData], signal: str, f: Callable[[np.ndarray], float]) -> np.ndarray:
    vals = [f(x) for u in users if np.isfinite(x := u.signals[signal]).sum() >= MIN_VALUES]
    return np.array([v for v in vals if np.isfinite(v)])


def _lag1_autocorr(x: np.ndarray) -> float:
    d = x - np.nanmean(x)
    ok = np.isfinite(d[1:]) & np.isfinite(d[:-1])
    return float(np.corrcoef(d[1:][ok], d[:-1][ok])[0, 1]) if ok.sum() >= MIN_VALUES // 2 else np.nan


def _change_sd(x: np.ndarray) -> float:
    dx = np.diff(x)
    return float(np.nanstd(dx)) if np.isfinite(dx).sum() >= MIN_VALUES // 2 else np.nan


def _sleep_debt_slope(u: UserData) -> float:
    """How much RHR rises per hour of mean nightly shortfall below 8 h over the last 7 nights."""
    sleep, rhr = u.signals["sleep_hours"], u.signals["rhr"]
    if len(sleep) < 7:
        return np.nan
    windows = np.lib.stride_tricks.sliding_window_view(np.clip(8.0 - sleep, 0, None), 7)
    enough = np.isfinite(windows).sum(axis=1) >= 4
    debt = np.full(len(sleep), np.nan)
    debt[6:][enough] = np.nanmean(windows[enough], axis=1)
    ok = np.isfinite(debt) & np.isfinite(rhr)
    if ok.sum() < MIN_VALUES or np.std(debt[ok]) < 0.1:
        return np.nan
    return float(np.polyfit(debt[ok], rhr[ok], 1)[0])


def _worn_steps(x: np.ndarray) -> np.ndarray:
    return np.where(x > 100, x, np.nan)  # near-zero days are the device not worn


def statistics(users: list[UserData]) -> dict[str, float]:
    """The summary statistics calibration matches. A statistic the data cannot
    supply (too few users with enough values) is absent."""
    s: dict[str, float] = {}

    def put(name: str, values: np.ndarray, reduce: Callable[[np.ndarray], float], min_users: int = 5) -> None:
        if len(values) >= min_users:
            s[name] = float(reduce(values))

    rhr_level = _per_user(users, "rhr", np.nanmean)
    put("rhr_level_median", rhr_level, np.median)
    put("rhr_level_sd", rhr_level, np.std)
    put("rhr_autocorr", _per_user(users, "rhr", _lag1_autocorr), np.median)
    put("rhr_change_sd", _per_user(users, "rhr", _change_sd), np.median)
    with np.errstate(all="ignore"):
        slopes = np.array([_sleep_debt_slope(u) for u in users])
    put("rhr_sleep_debt_slope", slopes[np.isfinite(slopes)], np.median)

    sleep_level = _per_user(users, "sleep_hours", np.nanmean)
    put("sleep_level_median", sleep_level, np.median)
    put("sleep_level_sd", sleep_level, np.std)
    put("sleep_night_sd", _per_user(users, "sleep_hours", np.nanstd), np.median)

    log_steps = [np.log(_worn_steps(u.signals["steps"])) for u in users]
    as_users = [UserData(u.user_id, {"steps": x}, u.start_weekday) for u, x in zip(users, log_steps)]
    steps_level = _per_user(as_users, "steps", np.nanmedian)
    put("steps_level", np.exp(steps_level), np.median)
    put("steps_person_sd", steps_level, np.std)
    put("steps_day_sd", _per_user(as_users, "steps", np.nanstd), np.median)

    with_rhr = [u for u in users if np.isfinite(u.signals["rhr"]).any()]
    put("missing_rate", np.array([np.isnan(u.signals["rhr"]).mean() for u in with_rhr]), np.mean)
    return s


def _shift_range(r: tuple[float, float], by: float, lo: float, hi: float) -> tuple[float, float]:
    half = (r[1] - r[0]) / 2
    centre = float(np.clip((r[0] + r[1]) / 2 + by, lo + half, hi - half))
    return (centre - half, centre + half)


def _add(by: float, lo: float = -np.inf, hi: float = np.inf) -> Callable[[float], float]:
    return lambda v: float(np.clip(v + by, lo, hi))


# setting -> (statistic it is matched to, how to update it given target and simulated value)
_UPDATES: dict[str, tuple[str, Callable[[object, float, float], object]]] = {
    "rhr_mean": ("rhr_level_median", lambda v, t, m: v + (t - m)),
    "rhr_sd": ("rhr_level_sd", lambda v, t, m: max(v * t / m, 0.1)),
    "ar_coef": ("rhr_autocorr", lambda v, t, m: _shift_range(v, t - m, 0.0, 0.99)),
    "ar_sd": ("rhr_change_sd", lambda v, t, m: (v[0] * t / m, v[1] * t / m)),
    "sleep_need_mean": ("sleep_level_median", lambda v, t, m: v + (t - m)),
    "sleep_need_sd": ("sleep_level_sd", lambda v, t, m: max(v * t / m, 0.01)),
    "sleep_night_sd": ("sleep_night_sd", lambda v, t, m: max(v * t / m, 0.05)),
    "steps_median": ("steps_level", lambda v, t, m: v * t / m),
    "steps_person_sd": ("steps_person_sd", lambda v, t, m: max(v * t / m, 0.01)),
    "steps_day_sd": ("steps_day_sd", lambda v, t, m: max(v * t / m, 0.01)),
    "missing_rate": ("missing_rate", lambda v, t, m: float(np.clip(v + (t - m), 0.0, 0.9))),
    # The slope is proportional to effect_scale; a flat or negative real slope means no effect.
    "effect_scale": ("rhr_sleep_debt_slope", lambda v, t, m: max(v * t / m, 0.0) if m > 0.05 else v),
}


@dataclass(frozen=True)
class Calibration:
    settings: GeneratorSettings
    targets: dict[str, float]  # statistics of the real users
    achieved: dict[str, float]  # the same statistics of a population generated with ``settings``
    fitted: tuple[str, ...]  # settings fitted to data; the rest keep their defaults

    @property
    def unmatched(self) -> tuple[str, ...]:
        """Statistics no setting could reach: where the generator's structure, not
        just its settings, differs from the data."""
        return tuple(
            k for k, t in self.targets.items()
            if abs(self.achieved[k] - t) > max(MATCH_TOLERANCE * abs(t), MATCH_FLOOR)
        )


def calibrate(users: list[UserData], start: GeneratorSettings = GeneratorSettings(), seed: int = 0) -> Calibration:
    targets = statistics(users)
    spans = [u.n_days for u in users if np.isfinite(u.signals["rhr"]).sum() >= MIN_VALUES]
    n_days = int(np.median(spans)) if spans else 150
    fitted = tuple(name for name, (stat, _) in _UPDATES.items() if stat in targets)

    absent = tuple(k for k in SIGNALS if not any(np.isfinite(u.signals[k]).any() for u in users))
    settings = dataclasses.replace(start, absent_signals=absent)
    for _ in range(_ITERATIONS):
        # The same seed every time (common random numbers), so the statistics
        # move only because the settings did.
        sim = statistics(generate_population(_SIM_USERS, n_days, seed=seed, settings=settings))
        changes = {}
        for name in fitted:
            stat, update = _UPDATES[name]
            changes[name] = update(getattr(settings, name), targets[stat], sim[stat])
        settings = dataclasses.replace(settings, **changes)

    achieved = statistics(generate_population(_SIM_USERS, n_days, seed=seed, settings=settings))
    return Calibration(settings, targets, achieved, fitted)


PRESETS_DIR = Path(__file__).parent / "presets"


def save_preset(result: Calibration, path: Path, *, source: str, n_users: int) -> None:
    """Write a calibration as a preset: the settings plus what they were fitted to."""
    doc = {
        "source": source,
        "users": n_users,
        "settings": dataclasses.asdict(result.settings),
        "fitted": list(result.fitted),
        "unmatched": list(result.unmatched),
        "statistics": {k: {"real": result.targets[k], "synthetic": result.achieved[k]} for k in result.targets},
    }
    Path(path).write_text(json.dumps(doc, indent=2) + "\n")


def load_preset(path: Path) -> GeneratorSettings:
    raw = json.loads(Path(path).read_text())["settings"]
    tuples = {f.name for f in dataclasses.fields(GeneratorSettings) if str(f.type).startswith("tuple")}
    return GeneratorSettings(**{k: tuple(v) if k in tuples else v for k, v in raw.items()})


def pooled_population(n_users: int, n_days: int = 240, seed: int = 0) -> list[UserData]:
    """Synthetic users drawn from every committed preset, in proportion to how many
    real users each was fitted to: the generator calibrated to all the real data.

    Every signal is kept, including those some datasets lack, so the population
    shows the full feature set; settings no dataset could fit (e.g. alcohol)
    keep their literature values.
    """
    presets = sorted(PRESETS_DIR.glob("*.json"))
    weights = np.array([json.loads(p.read_text())["users"] for p in presets], dtype=float)
    # Largest-remainder rounding: the counts add up to n_users exactly.
    exact = n_users * weights / weights.sum()
    counts = np.floor(exact).astype(int)
    counts[np.argsort(counts - exact)[: n_users - counts.sum()]] += 1

    users: list[UserData] = []
    for i, (path, n) in enumerate(zip(presets, counts)):
        settings = dataclasses.replace(load_preset(path), absent_signals=())
        for u in generate_population(int(n), n_days, seed=seed * 1000 + i, settings=settings):
            users.append(dataclasses.replace(u, user_id=len(users)))
    return users


def main(argv: list[str] | None = None) -> None:
    """``python -m ppml_hr.calibrate <dataset> [data_dir]``: fit and save that dataset's preset,
    from its committed daily table unless a fetched copy is given."""
    from .datasets import DATASETS, SOURCES, load_dataset

    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2) or args[0] not in DATASETS:
        sys.exit(f"usage: python -m ppml_hr.calibrate {{{','.join(DATASETS)}}} [data_dir]")
    name = args[0]
    users = load_dataset(name, Path(args[1]) if len(args) == 2 else None)
    users = [u for u in users if np.isfinite(u.signals["rhr"]).any()]
    result = calibrate(users)
    PRESETS_DIR.mkdir(exist_ok=True)
    path = PRESETS_DIR / f"{name}.json"
    save_preset(result, path, source=SOURCES[name], n_users=len(users))
    print(f"wrote {path} from {len(users)} users")
    for k in result.targets:
        flag = "  <- not matched" if k in result.unmatched else ""
        print(f"  {k:22s} real {result.targets[k]:10.3f}  synthetic {result.achieved[k]:10.3f}{flag}")


if __name__ == "__main__":
    main()
