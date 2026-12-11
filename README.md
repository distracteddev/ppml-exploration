# ppml-hr: private training of a next-day resting heart rate model

An exploration of privacy-preserving machine learning. A population of
simulated wearables (think Apple Watch / Oura ring) trains a shared model to
predict **tomorrow's resting heart rate** from today's signals. The people who
run the service never see anyone's data, anyone's individual model update, or
even a noise-free aggregate.

Three techniques are combined, each covering a different leak:

| Layer | What it hides | From whom |
|---|---|---|
| **Federated learning** (`client.py`) | Raw data and features: they never leave the device | Everyone |
| **Secure aggregation** (`secagg.py`) | Each device's model update: the server can decrypt only the *sum* of many | Server operators, admins, anyone with DB access |
| **Differential privacy** (`dp.py`) | Whether any one user took part at all, and what their data was, as far as it can be inferred from the sums and the final model | Operators, and anyone who later gets the model |

## Quick start

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                         # 15 tests, ~6s
.venv/bin/ppml-hr --compare --show-transcript   # ~1 min
```

Useful flags: `--noise 0` (turn DP off), `--noise 2 --rounds 120` (stronger
privacy), `--dropout 0.2` (flakier devices), `--users`, `--sampling-rate`, `--clip`.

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
| "Tomorrow = today" | 2.01 |
| "Tomorrow = my 28-day average" | 1.91 |
| **Federated + secure aggregation + DP (ε = 6.6, δ = 1e-5, 60 rounds)** | **1.32** |
| Federated + DP, stronger privacy (σ = 2, 120 rounds, ε = 2.8) | 1.32 |
| Federated + secure aggregation, no DP | 1.29 |
| Centralised, non-private (pools everyone's raw data; reference only) | 1.22 |

Most of the remaining gap comes from federation (few rounds, each user's small
local dataset), not from DP. With 500 users DP is costly; real deployments with
10^5+ users get much smaller ε for the same accuracy, because the noise is
shared across more people.

The evaluation is itself federated: each device scores the model on its own
held-out days and only the error *sums* go through secure aggregation.

## How a training round works

```
Server                                Device (each of ~50 sampled at random)
------                                --------------------------------------
broadcast model + public settings ->  train a few epochs on local data
                                      delta = clip(new - old, C)
                                      delta += N(0, (σC)² / m_min)    # its share of DP noise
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

**Protected against:** an honest-but-curious server, meaning operators who run
the protocol correctly but read everything they receive, store it, and try to
learn from it, colluding with fewer than `t` devices (`t` is at least a
majority of each round's participants). Also: anyone who later gets the
trained model, up to the (ε, δ) guarantee.

**Not protected against, or simplified here:**

- **An actively malicious server.** The full Bonawitz et al. protocol adds
  signatures and a consistency-check round, so a server cannot show different
  devices different participant lists. Neither is implemented. There is also
  no PKI: devices trust that the public keys the server relays are genuine, so
  a server could man-in-the-middle. A real deployment would use device
  attestation and signed keys.
- **Sybil attacks.** A server that invents fake devices could exceed the
  collusion threshold. That calls for real-device attestation.
- **Server-side sampling.** The server chooses participants and knows who took
  part. DP amplification by sampling assumes the choice is random. Having
  devices self-select, or proving that the sampling was random, removes this
  trust.
- **Continuous Gaussian noise added before fixed-point rounding.** This is
  standard in research code, but a rigorous distributed-DP deployment would use
  the discrete Gaussian or Skellam mechanism on integers.
- **DP noise depends on honest devices.** If fewer than `m_min` devices survive,
  the round is abandoned. But a device that skips adding its noise share
  weakens the guarantee for everyone.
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
tests/         crypto/secagg/DP properties; learning and transcript checks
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
