# Verification

This project makes three claims, and each needs its own evidence:

1. **The model learns** next-day resting heart rate, close to what is achievable and for the right reasons.
2. **The privacy guarantee holds**: the operator sees only noised sums, and the (ε, δ) figure is right.
3. **The protocol does what the README promises**, including under dropouts and a curious server.

This document lists the checks that exist today, what each one shows, and how to run them.

## How to run

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

.venv/bin/pytest                        # fast suite, ~45s; skips slow tests
.venv/bin/pytest -m slow                # default-size learning verification, ~45s
.venv/bin/pytest tests/test_verification.py   # just the ground-truth checks (fast ones)
.venv/bin/ppml-hr --compare --verify    # full run with the verification report, ~1 min
.venv/bin/ppml-hr --tradeoff            # every DP setting on 5 seeds, ~5 min on 12 cores
```

`pyproject.toml` sets `addopts = "-m 'not slow'"`, so a plain `pytest` never trains at full size.
Passing `-m slow` on the command line overrides it.

Every measured figure below uses the original hand-set generator, as the tests do. `ppml-hr`
now defaults to synthetic users calibrated to real datasets (README, "Real data"), so add
`--generator literature` to reproduce these figures from the CLI.

## Layer 1: cryptographic building blocks

`tests/test_privacy.py`

| Check | What it shows |
|---|---|
| `test_shamir_roundtrip_with_any_threshold_subset` | Any `t` shares rebuild the secret |
| `test_shamir_below_threshold_does_not_reveal_secret` | Fewer than `t` shares do not |
| `test_fixed_point_roundtrip_and_wraparound_sum` | Encoding floats as integers mod 2^64 survives summing, including negatives |

## Layer 2: secure aggregation

`tests/test_privacy.py` (protocol on its own) and `tests/test_learning.py` (protocol inside training)

| Check | What it shows |
|---|---|
| `test_secagg_sum_is_exact` | The server recovers exactly the sum of inputs |
| `test_secagg_recovers_from_dropouts` | Devices vanishing at either step still leave a correct sum of survivors |
| `test_masked_inputs_reveal_nothing_obvious` | Masked vectors look uniformly random even when every true input is zero |
| `test_device_refuses_to_reveal_both_share_kinds_or_answer_twice` | A server falsely claiming a device dropped cannot then strip its self-mask too |
| `test_server_cannot_shrink_below_threshold` | A server cannot unmask a "sum" of too few devices |
| `test_operator_transcript_contains_no_plaintext_updates` | Everything the operator logged during a real training round is a key, a ciphertext, a share or a masked vector: never a plaintext update |

## Layer 3: differential privacy

`tests/test_privacy.py`

| Check | What it shows |
|---|---|
| `test_clip` | Updates are clipped to L2 norm `C`, and smaller ones are left alone |
| `test_rdp_full_batch_matches_gaussian_closed_form` | The subsampled-Gaussian RDP formula reduces to the known closed form α/(2σ²) at q = 1 |
| `test_epsilon_grows_with_rounds_and_shrinks_with_noise` | ε moves in the right direction as rounds and noise change |

## Layer 4: model mechanics

`tests/test_learning.py`

| Check | What it shows |
|---|---|
| `test_features_are_finite_and_shaped` | On-device features have the documented shape and no NaNs |
| `test_gradient_matches_finite_differences` | The hand-written backpropagation is correct |
| `test_private_federated_training_beats_naive_predictors` | After 15 private rounds the model beats "tomorrow = today" and "tomorrow = my 28-day mean" |

## Layer 5: learning, checked against the data's ground truth

`tests/test_verification.py`, `src/ppml_hr/verify.py`, `ppml-hr --verify`

Beating naive predictors is a low bar. Because the data is synthetic, the generator knows the truth,
and the checks below compare the model with it. Expected values come from the generator's
specification in `data.py` or from closed-form maths, never from the output of the code under test.

### Ground truth

`generate_population` records each user's traits (sensitivities to alcohol, exercise and sleep
debt; AR noise level; baseline) and hidden per-day state in `UserData.truth`. It is
simulation-only: no device feature or protocol message reads it.

| Check | What it shows |
|---|---|
| `test_generated_data_is_unchanged_for_a_fixed_seed` | Recording truth did not change the data (signals hash pinned from before the change) |
| `test_truth_reconstructs_resting_heart_rate` | The recorded truth rebuilds every observed RHR value exactly, so it is the real generating process |
| `test_devices_never_depend_on_truth` | Device features are identical with and without `truth` |

### Noise floor: how close to achievable

`noise_floor_mae` scores an oracle on the exact held-out days the devices evaluate on. The oracle
knows everything except tomorrow's fresh AR noise, so its MAE is a lower bound that no predictor
can beat. It is slightly optimistic, because the oracle also knows tomorrow night's sleep and
illness, so ratios to it slightly overstate the gap.

| Check | What it shows |
|---|---|
| `test_noise_floor_matches_gaussian_closed_form` | The floor equals E\|N(0, s²)\| = s·√(2/π) with s ~ U(0.7, 1.6) from the generator spec (~0.918 bpm), within 5% |
| `test_noise_floor_needs_truth` | It refuses to run without ground truth instead of returning nonsense |

Measured at default settings (no DP, seeds 0–2): federated model 1.36–1.40× the floor, centralised
non-private model 1.30–1.32×, naive predictors about 2×.

| Check (slow) | Fails if |
|---|---|
| `test_federated_model_is_within_threshold_of_noise_floor` | federated model MAE > 1.45× the floor |
| `test_centralised_model_is_within_threshold_of_noise_floor` | centralised model MAE > 1.40× the floor |

These thresholds are provisional: the measured ratios plus a margin, set to catch regressions.
They are not derived from theory, and should be revisited if the model, the data or the
default settings change.

### Effect recovery: learned for the right reasons

`effect_bpm` intervenes on the model: every held-out day is scored twice, identical except for
the features being changed, and the mean change in predicted RHR is compared with the effect the
generator built in. Illness raises temperature and respiration and lowers SpO2 at once, so it is
tested as that whole signature: even the centralised model splits credit between those correlated
features arbitrarily, so no single one of them is a fair test.

| Effect | Built into the data | Fast check (150 users, 15 rounds) | Slow check (default run) |
|---|---|---|---|
| Alcohol tonight | 4.5 bpm (mean of U(2, 7)) | positive | within ±40% |
| 1 h vigorous exercise | 1.8 bpm (mean of U(0.01, 0.05) × 60 min) | positive | within ±50% |
| +1 h sleep debt | direction only | positive | positive |
| Illness signature | direction only | positive | positive |

Supporting checks: `test_effect_of_a_feature_the_model_ignores_is_zero` (all-zero parameters give
exactly zero effect) and `test_effect_rejects_unknown_feature`.

Default run (no DP, seed 0): alcohol 4.45 bpm, exercise 1.33 bpm, sleep debt +0.28 bpm, illness
signature +1.46 bpm.
An untrained model gives about 0.06 and 0.0007 bpm for alcohol and exercise, so the slow checks can
fail.

### The report

`ppml-hr --verify` prints each predictor's MAE as a multiple of the noise floor, then each learned
effect next to the built-in one. Add `--compare` to include the centralised model.
`test_cli_verify_prints_floor_and_effects` checks that the report runs.

### The trade-off sweep

`ppml-hr --tradeoff` scores every DP setting the same way, on 5 seeds of a 1000-user population, so
the choice between settings rests on more than one run and shows whether settings differ by more than
the seed-to-seed spread (results in the README). It reports and never fails. `tests/test_tradeoff.py` checks its structure on a tiny population:

| Check | What it shows |
|---|---|
| `test_only_dp_settings_report_a_finite_epsilon` | No-DP rows claim no ε; DP rows report both |
| `test_more_noise_buys_a_smaller_epsilon` | Both epsilons are smaller for the σ = 2 grid setting than for σ = 1 (σ and schedule change together) |
| `test_every_setting_is_trained_on_every_seed` | Each row covers seeds 0..N-1 |
| `test_a_no_dp_run_is_exactly_the_plain_training_run_for_that_seed` | A sweep run is the run `ppml-hr --seed k` would do |
| `test_a_run_is_scored_against_the_noise_floor_and_the_built_in_effects` | Floor ratio and effects match `verify.py` on that run |
| `test_cli_tradeoff_*` | One row per setting; `--verify`, `--compare` and `--show-transcript` are refused; bad `--sigmas` fail before training |

The tiny population damps the server step (18 devices per round cannot absorb σ = 2 noise at the
default step), so these tests say nothing about accuracy; the measured table does. `--noise`, `--seed`,
`--rounds`, `--max-rounds-per-device` and `--eval-every` are ignored with `--tradeoff`, as its help says.

## Known gaps

- **The error-ratio thresholds are provisional.** They come from measurement, not theory (see above).
- **The privacy accountant is checked only against itself and one closed form.** It has not been
  compared with published reference values (for example Opacus or TF-Privacy) at fixed (q, σ, steps, δ).
- **The DP noise actually added is not measured.** Nothing checks that the unmasked sum carries noise
  variance of at least (σC)², including after dropouts.
- **There is no empirical privacy audit.** A canary or membership-inference test would give a measured
  lower bound on ε that must never exceed the accountant's figure.
- **Threat-model coverage is partial.** Not every "protected against" line in the README has a test that
  tries the attack, and the "not protected" lines have no tests documenting that the attack succeeds.
- **Federated evaluation is not cross-checked.** Nothing confirms that the error sums revealed through
  secure aggregation equal the errors computed directly on the same days.
- **The tolerances hold for fixed seeds.** Other seeds may fall outside the effect bands.
