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
| Accuracy (MAE) | 1.29 bpm | 1.33–1.49 bpm depending on σ |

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
trained centrally inside it. That reaches centralised accuracy (1.22 bpm) but
means trusting the hardware vendor and the cloud provider. It is not built
here.

## Quick start

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                         # fast tests, ~13s
.venv/bin/pytest -m slow                 # default-size verification, ~45s
.venv/bin/ppml-hr --compare --show-transcript   # default threat model, ~1 min
.venv/bin/ppml-hr --compare --verify     # check against the data's ground truth
.venv/bin/ppml-hr --tradeoff             # compare DP settings over 5 seeds, ~5 min on 12 cores
```

Useful flags: `--noise 1` (add differential privacy),
`--noise 2 --rounds 80 --max-rounds-per-device 8` (stronger DP),
`--max-colluders`, `--dropout 0.2` (flakier devices), `--users`,
`--sampling-rate`, `--clip`; with `--tradeoff`, `--sigmas 0,1,2` and `--seeds 5`.

## The prediction task

`data.py` generates synthetic users (500 by default, 240 days each) with the
signals these devices record: overnight RHR, HRV, sleep duration, efficiency and
stages, respiratory rate, skin temperature, SpO2, steps, active energy,
vigorous-exercise minutes, and a self-tagged alcohol flag. Built-in effects,
whose size varies per person: alcohol and hard workouts raise that night's RHR,
sleep debt raises it, illness shows up in temperature/respiration a day
before RHR, fitness drifts the baseline, and about 5% of days are missing.

`features.py` (on device) turns each day into 17 features. RHR and HRV are
expressed relative to the user's own 28-day baseline, and the model predicts
tomorrow's *deviation* from it, so one shared model fits people with very
different absolute heart rates. Feature scaling uses **fixed public
constants**, not dataset statistics, because computing a mean over everyone's
data would itself be a query over private data.

The model is a 17→32→1 MLP (609 parameters) in plain numpy.

## Results (default run, `ppml-hr --compare`)

Mean absolute error on each user's most recent 20% of days, in bpm:

| Predictor | MAE |
|---|---|
| Noise floor: an oracle that knows everything but tomorrow's random noise (see below) | 0.92 |
| "Tomorrow = today" | 2.01 |
| "Tomorrow = my 28-day average" | 1.91 |
| **Federated + secure aggregation (default, 60 rounds)** | **1.29** |
| + DP, σ = 1, 60 rounds, ≤ 12 rounds per device | 1.33 |
| + DP, σ = 2, 80 rounds, ≤ 8 rounds per device | 1.39 |
| + DP, σ = 3, 80 rounds, ≤ 8 rounds per device | 1.49 |
| Centralised, non-private (pools everyone's raw data; reference only) | 1.22 |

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
  held-out day measures the effect the model has learned. Default run: alcohol
  4.45 bpm (built in: 4.5), an hour of vigorous exercise 1.33 bpm (1.8); sleep
  debt and the illness signature (temperature, respiration and SpO2 together)
  both raise the prediction, as they should.

The evaluation is itself federated: each device scores the model on its own
held-out days and only the error *sums* go through secure aggregation.

### Choosing a DP setting: `ppml-hr --tradeoff`

The MAE cost of light DP is about the size of the seed-to-seed spread, so one
run cannot choose between settings. `--tradeoff` trains each setting on the
same 1000-user population for each of 5 seeds and reports mean [min to max],
which shows whether two settings actually differ. Measured (288 s on 12 cores;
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

- Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning*, CCS 2017
- McMahan et al., *Learning Differentially Private Recurrent Language Models*, ICLR 2018
- Mironov, Talwar, Zhang, *Rényi Differential Privacy of the Sampled Gaussian Mechanism*, 2019
- Canonne, Kamath, Steinke, *The Discrete Gaussian for Differential Privacy*, NeurIPS 2020
- Kairouz, Liu, Steinke, *The Distributed Discrete Gaussian Mechanism for Federated Learning with Secure Aggregation*, ICML 2021
