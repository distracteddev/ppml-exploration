# ppml-hr: private training of a next-day resting heart rate model

An exploration of privacy-preserving machine learning. A population of
simulated wearables (think Apple Watch / Oura ring) trains a shared model to
predict **tomorrow's resting heart rate** from today's signals. The people who
run the service, and any third party, never see anyone's data or anyone's
individual model update.

Two techniques are on by default, and a third is one flag away:

| Layer | What it hides | From whom |
|---|---|---|
| **Federated learning** (`client.py`) | Raw data and features: they never leave the device | Everyone |
| **Secure aggregation** (`secagg.py`) | Each device's model update: the server can decrypt only the *sum* of many | Server operators, admins, anyone with DB access |
| **Differential privacy** (`dp.py`), optional: `--noise 1` | What any one user's data was, as far as it can be *inferred* from the sums and the final model | Operators (weaker ε) and anyone who later gets the model (stronger ε) |

## Threat models: pick one

| | **Default: data is never visible** | **Strict: resist inference** (`--noise 1` or more) |
|---|---|---|
| Goal | No operator, admin or third party can read anyone's health data | As default, *and* nobody can work out an individual's data by analysing the aggregate updates or the final model |
| Layers | Federated learning + secure aggregation | + distributed differential privacy |
| Operator sees | Public keys, ciphertexts, masked vectors that look random, the summed update, the model | The same, with noise in the sum |
| Not covered | Inference attacks on the summed updates or the final model ("reverse engineering") | Membership in the service; see "Threat model and limitations" |
| Accuracy (MAE) | 2.41 bpm | 2.43–2.64 bpm depending on σ |

Under the default, raw data and features never leave the device, so the
server has nothing at rest to protect. Each user's predictions are also made
on their device. The server sees each person's model update only after it has
been mixed with at least one other honest device's update (see secure
aggregation below). That leaves no direct route from operator access to an
individual's data. Server traffic is assumed to run over TLS, as usual, which
keeps outside third parties out.

An alternative that fits the default goal is **confidential computing**:
devices encrypt their data to an attested hardware enclave (AWS Nitro
Enclaves, Azure confidential VMs, GCP Confidential Space) and the model is
trained centrally inside it. That reaches centralised accuracy (2.34 bpm) but
means trusting the hardware vendor and the cloud provider. It is not built
here.

## Quick start

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                         # 93 fast tests, ~45s
.venv/bin/pytest -m slow                 # default-size verification, ~45s
.venv/bin/ppml-hr --compare --show-transcript   # default threat model, ~1 min
.venv/bin/ppml-hr --compare --verify     # check against the data's ground truth
.venv/bin/ppml-hr --tradeoff             # compare DP settings over 5 seeds, ~5 min on 12 cores
```

Useful flags: `--noise 1` (add differential privacy),
`--noise 2 --rounds 80 --max-rounds-per-device 8` (stronger DP),
`--max-colluders`, `--dropout 0.2` (flakier devices), `--users`,
`--sampling-rate`, `--clip`, `--generator literature` (the original
hand-set synthetic users), `--dataset pmdata` (real users; see "Real data");
with `--tradeoff`, `--sigmas 0,1,2` and `--seeds 5`.

## The prediction task

`data.py` generates synthetic users (500 by default, 240 days each) with the
signals these devices record: overnight RHR, HRV, sleep duration, efficiency and
stages, respiratory rate, skin temperature, SpO2, steps, active energy,
vigorous-exercise minutes, and a self-tagged alcohol flag. Built-in effects,
whose size varies per person: alcohol and hard workouts raise that night's RHR,
sleep debt raises it, illness shows up in temperature/respiration a day
before RHR, fitness drifts the baseline, and some days are missing.

By default the generator is **calibrated to three public datasets** (see "Real
data"): RHR baselines and night-to-night dynamics, sleep, steps, missing days
and the size of the behavioural effects are fitted to real users. Settings no
dataset records, such as the alcohol effect, keep their values from the
physiology literature. `--generator literature` restores the original
hand-set values.

`features.py` (on device) turns each day into 17 features. RHR and HRV are
expressed relative to the user's own 28-day baseline, and the model predicts
tomorrow's *deviation* from it, so one shared model fits people with very
different absolute heart rates. Feature scaling uses **fixed public
constants**, not dataset statistics, because computing a mean over everyone's
data would itself be a query over private data.

The model is a 17→32→1 MLP (609 parameters) in plain numpy.

## Results (default run, `ppml-hr --compare`)

Mean absolute error on each user's most recent 20% of days, in bpm, for
synthetic users calibrated to the real datasets (the default) and for the
original hand-set generator (`--generator literature`):

| Predictor | Calibrated | Hand-set |
|---|---|---|
| Noise floor: an oracle that knows everything but tomorrow's random noise (see below) | 1.94 | 0.92 |
| "Tomorrow = today" | 3.39 | 2.01 |
| "Tomorrow = my 28-day average" | 3.01 | 1.91 |
| **Federated + secure aggregation (default, 60 rounds)** | **2.41** | **1.29** |
| + DP, σ = 1, 60 rounds, ≤ 12 rounds per device | 2.43 | 1.33 |
| + DP, σ = 2, 80 rounds, ≤ 8 rounds per device | 2.48 | 1.39 |
| + DP, σ = 3, 80 rounds, ≤ 8 rounds per device | 2.64 | 1.49 |
| Centralised, non-private (pools everyone's raw data; reference only) | 2.34 | 1.22 |

Calibrated users are much noisier, as real users are: their RHR varies more
from night to night and about 27% of their days are missing.

The privacy those DP settings buy (δ = 1e-5, at most 3 colluding devices):

| Setting | ε vs. model holders | ε vs. operator |
|---|---|---|
| σ = 1, 60 rounds, ≤ 12 rounds/device | 6.6 | 22.1 |
| σ = 2, 80 rounds, ≤ 8 rounds/device | 2.3 | 7.1 |
| σ = 3, 80 rounds, ≤ 8 rounds/device | 1.4 | 4.4 |

The operator's ε is larger because the operator sees which devices took part
in each round, so sampling does not hide anyone from it (see "Two epsilons"
below). With 500 users, strong DP costs accuracy. Real deployments with 10^5+
users get much smaller ε for the same accuracy, because the noise is shared
across more people.

### Verifying what the model learned

Because the data is synthetic, the generator's ground truth (`UserData.truth`,
simulation-only) gives answers that do not come from the model.
`ppml-hr --verify` and `tests/test_verification.py` check two things:

- **How close to achievable.** The noise floor is the MAE of an oracle that knows
  every user's traits and hidden state and misses only tomorrow's fresh AR noise.
  No predictor can beat it. It is slightly optimistic (the oracle also knows
  tomorrow night's sleep and illness), so ratios to it overstate the gap a little.
- **Learned for the right reasons.** Setting one input high, then low, on every
  held-out day measures the effect the model has learned. Hand-set generator:
  alcohol 4.45 bpm (built in: 4.5), an hour of vigorous exercise 1.33 bpm
  (1.8). Calibrated default, whose effects each preset's `effect_scale`
  multiplies: alcohol 5.31 bpm (built in: 5.81), exercise 1.26 bpm (2.32).
  In both, sleep debt and the illness signature (temperature, respiration and
  SpO2 together) raise the prediction, as they should.

The evaluation is itself federated: each device scores the model on its own
held-out days and only the error *sums* go through secure aggregation.

### Choosing a DP setting: `ppml-hr --tradeoff`

The MAE cost of light DP is about the size of the seed-to-seed spread, so one
run cannot choose between settings. `--tradeoff` trains each setting on the
same 1000-user population for each of 5 seeds and reports mean [min to max],
which shows whether two settings actually differ. Measured on the hand-set
generator (`--tradeoff --generator literature`; 288 s on 12 cores;
DP noise comes from OS entropy, so a rerun reproduces the no-DP row exactly and
the DP rows only approximately):

| Setting | ε holders | ε operator | MAE | × floor | Alcohol (4.50) | Exercise (1.80) | Sleep debt, illness > 0 |
|---|---|---|---|---|---|---|---|
| No DP, 60 rounds | – | – | 1.293 [1.264–1.323] | 1.40 [1.37–1.42] | 4.46 [4.21–4.60] | 1.55 [1.25–2.00] | 5/5, 5/5 |
| σ = 1, 60 rounds, ≤ 12 | 6.61 | 22.13 | 1.315 [1.281–1.363] | 1.43 [1.39–1.47] | 4.42 [4.25–4.55] | 1.51 [1.09–2.08] | 5/5, 5/5 |
| σ = 2, 80 rounds, ≤ 8 | 2.31 | 7.09 | 1.329 [1.314–1.345] | 1.44 [1.42–1.46] | 4.23 [4.08–4.45] | 1.33 [0.76–2.27] | 5/5, 5/5 |
| σ = 3, 80 rounds, ≤ 8 | 1.36 | 4.43 | 1.377 [1.331–1.421] | 1.49 [1.46–1.53] | 4.45 [4.32–4.63] | 1.63 [0.96–2.55] | 5/5, 5/5 |

At this size DP up to σ = 2 costs under 0.04 bpm, inside the no-DP row's own
0.06 bpm spread, so these runs cannot tell no DP, σ = 1 and σ = 2 apart; σ = 3
is the first setting whose cost stands clear of the spread. Every setting
recovers the alcohol effect and gets sleep debt and illness right on every
seed. The exercise effect is too noisy to compare settings: under DP it fell
below half its built-in size on some seeds. `--sigmas` and `--seeds` change the
grid (σ 0–3 use the schedules above; other values use 80 rounds, ≤ 8 per
device); `--users` changes the population, and run time grows faster than
linearly with it.

On the calibrated default (`ppml-hr --tradeoff`, 258 s), errors are larger
but the picture is the same. The noisier data blurs the effects: the
calibrated population's built-in effects are 5.82 and 2.33 bpm, and at σ = 3
sleep debt came out positive on only 4 of 5 seeds:

| Setting | MAE | × floor | Alcohol (5.82) | Exercise (2.33) |
|---|---|---|---|---|
| No DP, 60 rounds | 2.428 [2.404–2.451] | 1.24 [1.23–1.25] | 5.49 [5.13–5.68] | 1.63 [1.33–1.94] |
| σ = 1, 60 rounds, ≤ 12 | 2.447 [2.420–2.472] | 1.25 [1.24–1.26] | 5.41 [5.13–5.65] | 1.40 [1.15–1.95] |
| σ = 2, 80 rounds, ≤ 8 | 2.485 [2.469–2.504] | 1.27 [1.26–1.28] | 5.23 [5.07–5.34] | 1.63 [1.21–2.21] |
| σ = 3, 80 rounds, ≤ 8 | 2.512 [2.490–2.522] | 1.28 [1.26–1.29] | 5.42 [4.64–6.11] | 1.49 [0.43–2.18] |

## Real data

Three public datasets, each downloadable without an access request, calibrate
the generator and serve as evaluation targets. Each one's daily table (per
participant and day, the values the loader reads) is committed in
`src/ppml_hr/real_data/` as JSON, 1.1 MB in all, so they work without a
download. `src/ppml_hr/presets/` holds the generator settings fitted to each.

| Dataset | Device | Users with RHR | Nights | Nightly RHR used | Signals it lacks |
|---|---|---|---|---|---|
| PMData | Fitbit Versa 2 | 16 | 1,828 | per-night value in `sleep_score.csv` | HRV, breathing, skin temp., SpO2, active energy, alcohol |
| LifeSnaps | Fitbit Sense | 43 of 71 | 2,444 | `nremhr`: mean heart rate in non-REM sleep | sleep stages, active energy, alcohol |
| Stanford COVID-19 wearables | mostly Fitbit | 117 of 118 | 8,890 | derived: median heart rate 00:00–05:59 after 12 minutes without steps (Mishra et al.) | HRV, breathing, skin temp., SpO2, active energy, vigorous minutes, alcohol; sleep for 30 users only |

Fitbit's own daily "resting heart rate" is a smoothed estimate that barely
moves from one day to the next, so each loader uses a nightly reading.
The Stanford loader drops values that cannot be real: nights longer than a
day (two participants' sleep files stamp every interval with one date) and
the 7 nights whose RHR "at rest" is more than 50 bpm above that person's
median. Raised nights below that stay, since some are real illness.

```sh
ppml-hr --dataset pmdata --compare           # train and score on the real users; also lifesnaps, stanford
ppml-hr --dataset pmdata --sim-to-real       # train on synthetic users, score on real ones
python -m ppml_hr.calibrate pmdata           # refit that dataset's preset

# Rebuilding a daily table from the source (lifesnaps 615 MB, stanford 378 MB):
python -m ppml_hr.datasets fetch pmdata      # download into data/pmdata (gitignored)
python -m ppml_hr.datasets export pmdata     # rewrite real_data/pmdata.json from it
ppml-hr --dataset pmdata --data-dir data/pmdata   # or use the fetched copy directly
```

On a real dataset, every device joins every round, the minimum round size is
half the users, and without DP there is no participation cap. With DP the cap
stays at 12, and since every device has used it up by then, training stops
after 12 rounds. Fetches check each download against its published checksum
or pinned revision.

**Training and testing on real users** (MAE in bpm on each user's most recent
20% of nights, no DP, mean of seeds 0–2):

| | PMData | LifeSnaps | Stanford |
|---|---|---|---|
| "Tomorrow = today" | **0.87** | 3.85 | 3.87 |
| "Tomorrow = my 28-day average" | 1.77 | **3.30** | 3.27 |
| Federated + secure aggregation | 0.99 | 3.32 | **3.17** |
| Centralised, non-private | 0.94–1.81 | 3.47–3.57 | 3.17–3.21 |

Only on Stanford, the one dataset with over 100 users, does the model beat
both naive predictors. PMData's nightly RHR drifts like a random walk, so
"tomorrow = today" is hard to beat; LifeSnaps' `nremhr` is noisy and
mean-reverting, so the 28-day average is.

**Training on synthetic users, testing on real ones** (`--sim-to-real`; MAE on
the same held-out real nights, mean of seeds 0–2):

| Trained on | PMData | LifeSnaps | Stanford |
|---|---|---|---|
| the real users | 0.99 | 3.32 | 3.17 |
| synthetic users calibrated to the dataset | **1.55** | 3.52 | 3.26 |
| hand-set synthetic users | 2.03 | **3.36** | **3.22** |

Calibration halves PMData's gap to real-data training, but on LifeSnaps and
Stanford the calibrated model does slightly worse than the hand-set one
(within seed-to-seed variation for LifeSnaps: 3.35 to 3.68). Matching summary
statistics does not guarantee matching predictive relationships: one
untested explanation is that the calibrated populations carry stronger
behavioural effects (`effect_scale` 1.1 and 1.5), including an alcohol effect
whose cause these datasets cannot show.

**How calibration works.** `calibrate.py` uses indirect inference: it
computes summary statistics of the real users (spread of personal RHR
levels, night-to-night persistence and variation of RHR, how much RHR rises
with sleep debt, sleep and step distributions, missing days), generates a
synthetic population, computes the same statistics, and nudges each setting
until they match. Every statistic matches except PMData's RHR persistence
(0.85 real, 0.53 at best): its nights are steadier than the generator's
structure allows. Each preset records every statistic's real and synthetic
value. The sleep-debt slope that sets `effect_scale` is noisy (about ±0.15
between samples of 200 users), so that setting is only roughly identified,
more loosely for small datasets. The default synthetic population draws
users from all three presets in proportion to their real user counts.

Caveats: Stanford's dates are shifted for de-identification, so its weekdays
are not real. PMData is licensed for non-commercial use only, and the Stanford
data has no stated licence.

## How a training round works

```
Server                                Device (each of ~50 sampled at random)
------                                --------------------------------------
broadcast model + public settings ->  train a few epochs on local data
                                      delta = clip(new - old, C)
                                      delta += N(0, (σC)² / (m_min-c-1))  # its DP noise share,
                                                                           # from OS entropy
                                      encode as fixed-point ints mod 2^64
<- public keys                        0. advertise two X25519 public keys
<- ciphertexts (routes them)          1. Shamir-share own mask key + self-mask seed,
                                         encrypted to each peer
<- masked vector                      2. send delta + self-mask + pairwise masks
<- secret shares                      3. for survivors: share of their self-mask seed;
                                         for dropouts: share of their mask key
unmask the sum Σ delta (+ noise ≥ σC);
model += sum / (q·N), with momentum
```

Pairwise masks cancel in the sum. Shamir shares let the survivors remove the
masks of devices that vanished mid-round, which is routine for phones and
wearables; the simulation drops 5% of devices at each step. A device never
reveals both kinds of share for the same peer and answers an unmask request
only once. That stops a server from claiming "device u dropped out" just to
strip u's masks.

The `Coordinator` logs every message it receives in a `Transcript`: that is
the operator's full view. `--show-transcript` prints a sample, and
`tests/test_learning.py` checks that it contains no plaintext update.

## Threat model and limitations

This section is written for the strict setting. Under the default, the DP
items do not apply. The secure-aggregation items (an honest-but-curious server,
at most `c` colluding devices, no PKI or Sybil resistance) do.

**Protected against:** an honest-but-curious server, meaning operators who run
the protocol correctly but read everything they receive, store it, and try to
learn from it, colluding with up to `c` devices (`--max-colluders`, default 3).
Colluding devices can tell the operator their own inputs and noise. So:

- the secure-aggregation threshold `t` is at least `c + 2`, a majority of the
  round's devices, and `m_min`, so every sum the operator unmasks mixes in at
  least two honest inputs;
- each device's noise share is sized so that the honest devices *other than*
  the protected user, at least `m_min - c - 1` of them, supply the full σC by
  themselves.

Also protected against: anyone who later gets the trained model, up to the
(ε, δ) guarantee.

**What DP protects: zero-out adjacency.** Neighbouring datasets differ in one
user's *data* (their update replaced by zero), not in whether the user exists.
This is the standard notion for distributed DP with secure aggregation. It
hides what your heart rate, sleep or drinking looked like, but not the fact
that you use the service. The operator knows that anyway, from the protocol's
own messages.

**Two epsilons.** Anyone holding only the published model cannot see who
was sampled in each round, so the Poisson-subsampled accountant applies. The
operator does see who took part, so against it there is no amplification by
sampling: each round a user joins costs a full Gaussian mechanism. Devices
enforce a participation cap (`--max-rounds-per-device`) that bounds this cost.
Both numbers are printed at the end of every run.

**Not protected against, or simplified here:**

- **An actively malicious server.** The full Bonawitz et al. protocol adds
  signatures and a consistency-check round, so a server cannot show different
  devices different participant lists. Neither is implemented. There is also
  no PKI: devices trust that the public keys the server relays are genuine, so
  a server could man-in-the-middle. A real deployment would use device
  attestation and signed keys.
- **Sybil attacks.** A server that invents fake devices could exceed the
  collusion threshold. That calls for real-device attestation.
- **Sampling and participation are trusted to the server.** The ε for model
  holders assumes participants really are Poisson-sampled. A malicious server
  could also send a task with a weaker noise level or a higher participation
  cap. In a real system both would be fixed device-side policy.
- **Continuous Gaussian noise added before fixed-point rounding.** This is
  standard in research code, but a rigorous distributed-DP deployment would use
  the discrete Gaussian or Skellam mechanism on integers.
- **DP noise depends on honest devices.** If fewer than `m_min` devices survive,
  the round is abandoned. Up to `c` colluders are accounted for, but more
  colluders than `c`, or honest-looking devices that skip their noise, weaken
  the guarantee for everyone.
- **Evaluation sums carry no DP noise.** They are aggregated securely, but the
  released MAE is a small, un-noised statistic.
- **Metadata.** Timing, participation and device counts are visible to the server.
- **Python's private attributes are not a security boundary.** In this
  single-process simulation the "device" and the "server" share memory. The
  boundary is modelled by what messages flow, and the transcript makes that
  checkable. `Device._simulation_only_examples` exists only for the
  centralised comparison.

## Code map

```
src/ppml_hr/
  data.py      synthetic wearable data generator
  datasets.py  fetch and load the public datasets as users; export daily tables
  calibrate.py fit the generator to a dataset; presets; pooled population
  presets/     fitted settings per dataset (summary values)
  real_data/   each public dataset's daily table, as JSON
  features.py  on-device features, public normalisation constants
  model.py     numpy MLP over a flat parameter vector
  crypto.py    X25519, HKDF, AES-CTR PRG, AES-GCM, Shamir sharing
  secagg.py    secure aggregation (device + server sides)
  dp.py        clipping, distributed noise, RDP accountant (subsampled Gaussian)
  client.py    Device: local training/eval, protocol participant
  server.py    Coordinator: rounds, dropouts, transcript, federated evaluation
  simulate.py  CLI
  verify.py    simulation-only checks against the generator's ground truth
  tradeoff.py  sweep of DP settings over seeds, scored with verify.py
tests/         crypto/secagg/DP properties; learning, transcript and trade-off sweep checks
verification.md  what each test layer verifies and how to run it
```

## Directions to explore next

- **Personalisation:** fine-tune a per-user head or bias on device, never uploaded.
- **Sequence models:** a small GRU over the last 14 days instead of hand-made rolling features.
- **Malicious-server hardening:** signatures, consistency checks, verifiable sampling.
- **Discrete distributed DP** (Kairouz et al., 2021) instead of continuous Gaussian.
- **Alternatives to compare:** a trusted execution environment (the server
  trains inside an attested enclave), or homomorphic encryption for inference
  as well as training.
- **Attacks:** membership inference against the DP and non-DP models, to see
  what ε buys in practice.

### References

Datasets:

- Thambawita et al., *PMData: a sports logging dataset*, MMSys 2020 (CC BY-NC 4.0)
- Yfantidou et al., *LifeSnaps, a 4-month multi-modal dataset capturing unobtrusive snapshots of our lives in the wild*, Scientific Data 9:663, 2022 (CC BY 4.0)
- Mishra et al., *Pre-symptomatic detection of COVID-19 from smartwatch data*, Nature Biomedical Engineering 4:1208, 2020 (no licence stated)

Methods:

- Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, CCS 2017
- McMahan et al., *Learning Differentially Private Recurrent Language Models*, ICLR 2018
- Mironov, Talwar, Zhang, *Rényi Differential Privacy of the Sampled Gaussian Mechanism*, 2019
- Canonne, Kamath, Steinke, *The Discrete Gaussian for Differential Privacy*, NeurIPS 2020
- Kairouz, Liu, Steinke, *The Distributed Discrete Gaussian Mechanism for Federated Learning with Secure Aggregation*, ICML 2021
