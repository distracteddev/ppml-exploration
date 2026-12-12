"""Synthetic wearable data, standing in for what an Apple Watch / Oura ring records.

Each user gets one record per day. A record for day ``t`` contains:

* overnight metrics for the night that *ended* on the morning of day ``t``
  (resting heart rate, HRV, sleep, respiratory rate, skin temperature, SpO2), and
* daytime behaviour during day ``t`` (steps, active energy, high-intensity
  minutes, and a self-tagged "had alcohol this evening" flag).

The task is to predict ``rhr[t + 1]`` (tonight's resting heart rate) from the
records up to and including day ``t``.

The generator builds in effects that are known from the physiology literature,
with sizes that vary from person to person, so that there is real signal to
learn and real heterogeneity across users (as in federated settings):

* alcohol in the evening raises that night's RHR by several bpm;
* a hard workout raises the next night's RHR slightly;
* accumulated sleep debt raises RHR;
* illness shows up first as a rise in skin temperature and respiratory rate,
  then a rise in RHR a day later that lasts several days;
* fitness slowly drifts RHR down (or up) over months;
* about 5% of days are missing (watch not worn / ring charging).

Nothing here is real data. In a deployment, each device would hold only its
own user's rows; this module exists so the simulation has something to train on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIGNALS = (
    "rhr",  # bpm, lowest/average overnight resting heart rate
    "hrv",  # ms, overnight RMSSD
    "sleep_hours",
    "sleep_efficiency",  # fraction of time in bed asleep
    "deep_sleep_min",
    "rem_sleep_min",
    "resp_rate",  # breaths/min overnight
    "skin_temp_dev",  # degrees C vs. the user's own baseline
    "spo2",  # %, overnight average
    "steps",
    "active_kcal",
    "hi_intensity_min",  # minutes of vigorous exercise
    "alcohol",  # 0/1 self-tagged in the evening
)


@dataclass(frozen=True)
class GroundTruth:
    """What the generator knows about one user: traits, and hidden state per day.

    Simulation-only. It exists so the model can be verified against what was
    actually put into the data; no device feature or protocol message reads it.
    Per-day arrays have shape (n_days,) and, unlike ``UserData.signals``, have
    no missing days.
    """

    base_rhr: float
    fitness_drift: float  # bpm change over the whole period
    sens_alcohol: float  # bpm on the night after drinking
    sens_load: float  # bpm per vigorous minute the day before
    sens_sleep: float  # bpm per hour of mean 7-night sleep debt
    sleep_need: float  # hours
    ar_coef: float
    ar_sd: float
    ar: np.ndarray  # AR(1) RHR state for each night
    innovation: np.ndarray  # the fresh noise in ar each night: unpredictable the day before
    sleep_debt: np.ndarray  # mean 7-night shortfall vs. sleep_need, as it enters RHR
    ill_rhr: np.ndarray  # illness severity as it enters RHR (x 4 bpm), effect_scale included
    alcohol: np.ndarray  # evening alcohol, 0/1
    hi_intensity_min: np.ndarray  # vigorous minutes that day
    effect_scale: float = 1.0  # GeneratorSettings.effect_scale, already applied to sens_* and ill_rhr


@dataclass
class UserData:
    """All recorded days for one user. Each array has shape (n_days,)."""

    user_id: int
    signals: dict[str, np.ndarray]
    start_weekday: int  # 0 = Monday, for day-of-week effects
    truth: GroundTruth | None = None  # simulation-only; see GroundTruth

    @property
    def n_days(self) -> int:
        return len(self.signals["rhr"])


@dataclass(frozen=True)
class GeneratorSettings:
    """The generator's tunable constants: the ones real data can calibrate.

    Defaults are the original hand-set values. A range ``(low, high)`` is drawn
    uniformly per person, so people differ as they do in federated settings.
    """

    rhr_mean: float = 60.0  # bpm, population mean of personal RHR baselines
    rhr_sd: float = 7.0  # bpm, spread of personal baselines
    ar_coef: tuple[float, float] = (0.4, 0.75)  # how much of today's RHR wobble carries into tomorrow
    ar_sd: tuple[float, float] = (0.7, 1.6)  # bpm, size of each day's new RHR wobble
    sleep_need_mean: float = 7.6  # h
    sleep_need_sd: float = 0.45  # h, across people
    sleep_shortfall_mean: float = 0.4  # h, how far habitual sleep falls short of need
    sleep_shortfall_sd: float = 0.4  # h
    sleep_night_sd: float = 0.75  # h, night-to-night variation
    steps_median: float = 8000.0  # typical person's daily steps
    steps_person_sd: float = 0.35  # log-scale spread of typical steps across people
    steps_day_sd: float = 0.35  # log-scale day-to-day variation
    missing_rate: float = 0.05  # fraction of days with no record at all
    # Scales every behavioural effect on RHR together (alcohol, training load,
    # sleep debt, illness); 1 keeps the literature-based sizes below.
    effect_scale: float = 1.0
    # Signals the device being imitated does not record: left all-NaN, as a real
    # dataset's loader leaves them, so synthetic and real users look alike.
    absent_signals: tuple[str, ...] = ()


def generate_population(
    n_users: int, n_days: int = 240, seed: int = 0, settings: GeneratorSettings = GeneratorSettings()
) -> list[UserData]:
    """Generate ``n_users`` users with ``n_days`` days each (vectorised over users)."""
    st = settings
    rng = np.random.default_rng(seed)
    U, D = n_users, n_days

    # --- Per-user traits -------------------------------------------------
    base_rhr = np.clip(rng.normal(st.rhr_mean, st.rhr_sd, U), 42, 85)
    base_hrv = np.clip(rng.normal(100 - 0.85 * base_rhr, 9), 15, 130)
    base_resp = rng.normal(14.5, 1.0, U)
    fitness_drift = rng.normal(0, 2.5, U)  # bpm change over the whole period
    sens_alcohol = rng.uniform(2.0, 7.0, U)  # bpm on the night after drinking
    sens_load = rng.uniform(0.01, 0.05, U)  # bpm per vigorous minute
    sens_sleep = rng.uniform(0.6, 2.0, U)  # bpm per hour of mean sleep debt
    alcohol_rate = rng.beta(1.2, 6.0, U)
    activity = rng.lognormal(np.log(st.steps_median), st.steps_person_sd, U)
    workout_rate = rng.uniform(0.05, 0.6, U)
    sleep_need = rng.normal(st.sleep_need_mean, st.sleep_need_sd, U)
    sleep_habit = sleep_need - np.abs(rng.normal(st.sleep_shortfall_mean, st.sleep_shortfall_sd, U))  # most under-sleep
    ar_coef = rng.uniform(*st.ar_coef, U)
    ar_sd = rng.uniform(*st.ar_sd, U)
    start_weekday = rng.integers(0, 7, U)

    # --- Per-day arrays ---------------------------------------------------
    out = {k: np.zeros((U, D)) for k in SIGNALS}
    hidden = {k: np.zeros((U, D)) for k in ("ar", "innovation", "sleep_debt", "ill_rhr")}
    ar = rng.normal(0, 1, U) * ar_sd
    illness_left = np.zeros(U, dtype=int)  # days of illness remaining
    illness_sev = np.zeros(U)
    illness_day = np.zeros(U, dtype=int)  # day index within the current illness
    sleep_hist = np.tile(sleep_habit[:, None], (1, 7))

    prev_alcohol = np.zeros(U)
    prev_hi = np.zeros(U)

    for t in range(D):
        weekday = (start_weekday + t) % 7
        is_weekend_night = (weekday == 4) | (weekday == 5)  # Fri/Sat evenings
        weekend_day = weekday >= 5

        # Illness onset (about one illness per ~4 months per person).
        onset = (illness_left == 0) & (rng.random(U) < 1 / 120)
        illness_left = np.where(onset, rng.integers(4, 10, U), illness_left)
        illness_sev = np.where(onset, rng.uniform(0.5, 1.5, U), illness_sev)
        illness_day = np.where(onset, 0, illness_day + 1)
        ill = illness_left > 0
        # Temperature/respiration lead; RHR lags by one day.
        ill_temp = ill * illness_sev
        ill_rhr = (ill & (illness_day >= 1)) * illness_sev

        # ---- Overnight metrics for the night ending on the morning of day t.
        sleep = (
            sleep_habit
            + rng.normal(0, st.sleep_night_sd, U)
            + 0.5 * weekend_day
            - 0.45 * prev_alcohol
            + 0.3 * ill
        )
        sleep = np.clip(sleep, 3.0, 11.0)
        sleep_hist = np.concatenate([sleep_hist[:, 1:], sleep[:, None]], axis=1)
        sleep_debt = np.clip(sleep_need[:, None] - sleep_hist, 0, None).mean(axis=1)

        innovation = rng.normal(0, 1, U) * ar_sd
        ar = ar_coef * ar + innovation
        rhr = (
            base_rhr
            + fitness_drift * (t / D)
            + ar
            + st.effect_scale * sens_alcohol * prev_alcohol
            + st.effect_scale * sens_load * prev_hi
            + st.effect_scale * sens_sleep * sleep_debt
            + st.effect_scale * 4.0 * ill_rhr
        )
        rhr_dev = rhr - base_rhr - fitness_drift * (t / D)
        hrv = base_hrv * np.exp(-0.035 * rhr_dev + rng.normal(0, 0.12, U))
        resp = base_resp + 1.4 * ill_temp + rng.normal(0, 0.35, U) + 0.3 * prev_alcohol
        temp = 0.45 * ill_temp + 0.15 * prev_alcohol + rng.normal(0, 0.12, U)
        spo2 = np.clip(rng.normal(96.6, 0.7, U) - 1.0 * ill_temp, 88, 100)
        eff = np.clip(rng.normal(0.88, 0.035, U) - 0.05 * prev_alcohol - 0.03 * ill, 0.6, 0.99)
        deep = sleep * 60 * np.clip(rng.normal(0.17, 0.03, U), 0.05, 0.3) * (1 - 0.2 * prev_alcohol)
        rem = sleep * 60 * np.clip(rng.normal(0.22, 0.03, U), 0.08, 0.35) * (1 - 0.25 * prev_alcohol)

        # ---- Daytime behaviour on day t (affects the coming night).
        steps = activity * rng.lognormal(0, st.steps_day_sd, U) * np.where(ill, 0.6, 1.0) * np.where(weekend_day, 1.1, 1.0)
        works_out = rng.random(U) < workout_rate * np.where(ill, 0.2, 1.0)
        hi = works_out * rng.gamma(2.0, 15.0, U)
        kcal = np.clip(0.035 * steps + 9.0 * hi + rng.normal(0, 60, U), 0, None)
        alcohol = (rng.random(U) < np.clip(alcohol_rate * np.where(is_weekend_night, 2.2, 0.6), 0, 1)).astype(float)
        alcohol *= ~ill  # mostly abstain when sick

        for name, val in (
            ("rhr", rhr), ("hrv", hrv), ("sleep_hours", sleep), ("sleep_efficiency", eff),
            ("deep_sleep_min", deep), ("rem_sleep_min", rem), ("resp_rate", resp),
            ("skin_temp_dev", temp), ("spo2", spo2), ("steps", steps),
            ("active_kcal", kcal), ("hi_intensity_min", hi), ("alcohol", alcohol),
        ):
            out[name][:, t] = val
        for name, val in (("ar", ar), ("innovation", innovation), ("sleep_debt", sleep_debt), ("ill_rhr", ill_rhr)):
            hidden[name][:, t] = val

        prev_alcohol, prev_hi = alcohol, hi
        illness_left = np.maximum(illness_left - 1, 0)

    # Ground truth records each effect as it enters RHR, so scaled by effect_scale.
    k = st.effect_scale
    hidden["ill_rhr"] *= k
    truths = [
        GroundTruth(
            base_rhr=float(base_rhr[u]), fitness_drift=float(fitness_drift[u]),
            sens_alcohol=float(k * sens_alcohol[u]), sens_load=float(k * sens_load[u]),
            sens_sleep=float(k * sens_sleep[u]), sleep_need=float(sleep_need[u]),
            ar_coef=float(ar_coef[u]), ar_sd=float(ar_sd[u]),
            **{name: v[u].copy() for name, v in hidden.items()},
            alcohol=out["alcohol"][u].copy(), hi_intensity_min=out["hi_intensity_min"][u].copy(),
            effect_scale=k,
        )
        for u in range(U)
    ]

    # Missing days: the whole record is absent.
    missing = rng.random((U, D)) < st.missing_rate
    for name in SIGNALS:
        out[name][missing] = np.nan
    for name in st.absent_signals:
        out[name][:] = np.nan

    return [
        UserData(user_id=u, signals={k: out[k][u].copy() for k in SIGNALS}, start_weekday=int(start_weekday[u]), truth=truths[u])
        for u in range(U)
    ]
