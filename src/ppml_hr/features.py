"""On-device feature engineering.

This runs on the user's device. Its output never leaves the device: only model
updates (clipped, noised and masked) do.

Two privacy-relevant design choices:

1. **Personal baselines are computed on device.** RHR and HRV are expressed
   relative to the user's own trailing 28-day baseline, and the model predicts
   tomorrow's *deviation* from that baseline. One shared model then fits users
   whose absolute heart rates differ a lot, without any user's baseline being
   sent anywhere.

2. **Normalisation constants are fixed and public.** Centralised pipelines
   normally standardise features with dataset means and standard deviations.
   Computing those would itself be a query over everyone's data. Instead we use
   constants from general population knowledge (``FEATURE_SPECS`` below),
   which reveal nothing about the participants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import UserData

BASELINE_DAYS = 28
MIN_BASELINE_DAYS = 14


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    center: float
    scale: float
    description: str


# Public, data-independent normalisation constants (population priors).
FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("rhr_today_dev", 0.0, 3.0, "today's RHR minus 28-day baseline (bpm)"),
    FeatureSpec("rhr_7d_dev", 0.0, 2.0, "7-day mean RHR minus 28-day baseline (bpm)"),
    FeatureSpec("rhr_baseline", 60.0, 8.0, "28-day baseline RHR (bpm)"),
    FeatureSpec("hrv_today_logratio", 0.0, 0.2, "log(today's HRV / 28-day HRV)"),
    FeatureSpec("hrv_7d_logratio", 0.0, 0.1, "log(7-day HRV / 28-day HRV)"),
    FeatureSpec("sleep_hours", 7.0, 1.0, "last night's sleep (h)"),
    FeatureSpec("sleep_debt_7d", 0.7, 0.6, "mean nightly shortfall vs. 8h over 7 nights (h)"),
    FeatureSpec("sleep_efficiency", 0.87, 0.05, "fraction of time in bed asleep"),
    FeatureSpec("deep_sleep_frac", 0.17, 0.04, "deep sleep / total sleep"),
    FeatureSpec("resp_rate_dev", 0.0, 0.6, "resp. rate minus 28-day baseline (breaths/min)"),
    FeatureSpec("skin_temp_dev", 0.0, 0.25, "skin temperature deviation (C)"),
    FeatureSpec("spo2_dev", 0.0, 1.0, "SpO2 minus 28-day baseline (%)"),
    FeatureSpec("steps_k", 8.0, 4.0, "steps today (thousands)"),
    FeatureSpec("active_kcal_k", 0.4, 0.3, "active energy today (thousands of kcal)"),
    FeatureSpec("hi_intensity_h", 0.3, 0.4, "vigorous exercise today (h)"),
    FeatureSpec("alcohol", 0.15, 0.35, "alcohol tagged this evening (0/1)"),
    FeatureSpec("weekend_eve", 0.29, 0.45, "today is Friday or Saturday"),
)
FEATURE_NAMES = tuple(s.name for s in FEATURE_SPECS)
N_FEATURES = len(FEATURE_SPECS)
_CENTER = np.array([s.center for s in FEATURE_SPECS])
_SCALE = np.array([s.scale for s in FEATURE_SPECS])
TARGET_SCALE = 3.0  # bpm; the model predicts (rhr[t+1] - baseline) / TARGET_SCALE


@dataclass
class Examples:
    """Model-ready examples for one user. Stays on the device."""

    X: np.ndarray  # (n, N_FEATURES), normalised
    y: np.ndarray  # (n,), normalised next-day deviation
    baseline: np.ndarray  # (n,) 28-day baseline RHR, to turn predictions back into bpm
    rhr_today: np.ndarray  # (n,) for the "tomorrow = today" persistence baseline
    rhr_next: np.ndarray  # (n,) the true next-day RHR (bpm)
    day: np.ndarray  # (n,) index of day t

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Examples":
        return Examples(*(getattr(self, f)[mask] for f in ("X", "y", "baseline", "rhr_today", "rhr_next", "day")))


def _trailing_nanmean(x: np.ndarray, t: int, window: int) -> tuple[float, int]:
    w = x[max(0, t - window + 1) : t + 1]
    n = int(np.sum(~np.isnan(w)))
    return (float(np.nanmean(w)) if n else np.nan), n


def build_examples(user: UserData) -> Examples:
    s = user.signals
    rows, ys, bases, today, nxt, days = [], [], [], [], [], []
    for t in range(BASELINE_DAYS - 1, user.n_days - 1):
        if np.isnan(s["rhr"][t]) or np.isnan(s["rhr"][t + 1]):
            continue
        rhr_base, n_base = _trailing_nanmean(s["rhr"], t, BASELINE_DAYS)
        if n_base < MIN_BASELINE_DAYS:
            continue
        rhr_7, _ = _trailing_nanmean(s["rhr"], t, 7)
        hrv_base, _ = _trailing_nanmean(s["hrv"], t, BASELINE_DAYS)
        hrv_7, _ = _trailing_nanmean(s["hrv"], t, 7)
        resp_base, _ = _trailing_nanmean(s["resp_rate"], t, BASELINE_DAYS)
        spo2_base, _ = _trailing_nanmean(s["spo2"], t, BASELINE_DAYS)
        sleep_win = s["sleep_hours"][max(0, t - 6) : t + 1]
        sleep_debt = float(np.nanmean(np.clip(8.0 - sleep_win, 0, None)))
        weekday = (user.start_weekday + t) % 7

        rows.append([
            s["rhr"][t] - rhr_base,
            rhr_7 - rhr_base,
            rhr_base,
            np.log(s["hrv"][t] / hrv_base),
            np.log(hrv_7 / hrv_base),
            s["sleep_hours"][t],
            sleep_debt,
            s["sleep_efficiency"][t],
            s["deep_sleep_min"][t] / (60 * s["sleep_hours"][t]),
            s["resp_rate"][t] - resp_base,
            s["skin_temp_dev"][t],
            s["spo2"][t] - spo2_base,
            s["steps"][t] / 1000,
            s["active_kcal"][t] / 1000,
            s["hi_intensity_min"][t] / 60,
            s["alcohol"][t],
            float(weekday in (4, 5)),
        ])
        ys.append((s["rhr"][t + 1] - rhr_base) / TARGET_SCALE)
        bases.append(rhr_base)
        today.append(s["rhr"][t])
        nxt.append(s["rhr"][t + 1])
        days.append(t)

    X = (np.asarray(rows, dtype=float).reshape(-1, N_FEATURES) - _CENTER) / _SCALE
    X = np.nan_to_num(X, nan=0.0)  # rare: a 7-day window with no data -> "typical"
    return Examples(
        X=X,
        y=np.asarray(ys, dtype=float),
        baseline=np.asarray(bases, dtype=float),
        rhr_today=np.asarray(today, dtype=float),
        rhr_next=np.asarray(nxt, dtype=float),
        day=np.asarray(days, dtype=int),
    )


def to_bpm(pred_normalised: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return baseline + TARGET_SCALE * pred_normalised
