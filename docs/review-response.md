# Author response to code review of 069642c

Reviewers: Codex (OpenAI) and agy (Antigravity), each reviewing independently
and read-only. Both found the ML pipeline sound: no label leakage, no
train/test leakage, gradients matched finite differences, and federated
evaluation matched direct scoring. Both also confirmed that secure-aggregation
masks cancel and that dropout recovery works under honest execution. Their
findings are about whether the **claimed privacy guarantees** hold end to end.
On the main points they were right.

Summary: 9 of 10 findings accepted and fixed, 1 accepted with a different fix.
Tests went from 15 to 24, and each fix has a regression test. Writing those
tests turned up one more bug, listed at the end.

| # | Finding | Reviewer | Verdict |
|---|---|---|---|
| 1 | DP noise reproducible from public seeds | Codex (critical) | Fixed |
| 2 | Subsampling amplification does not hold against the operator | Codex + agy (important) | Fixed: two epsilons + participation cap |
| 3 | Noise calibration ignores colluders | Codex (important) | Fixed |
| 4 | `\|u3\| = t` with `t − 1` colluders exposes one honest input | agy (important) | Fixed |
| 5 | Add/remove variance mismatch and abort boundary | agy (important) | Accepted, different fix: zero-out adjacency |
| 6 | Negative σ disables noise but reports finite ε | Codex (important) | Fixed |
| 7 | Transcript stores ciphertext lengths, not ciphertexts | Codex (minor) | Fixed |
| 8 | Protocol steps not single-use; no dedup of ids/responses | agy (minor) | Fixed |
| 9 | Boundary cases (empty dicts, n = 0, q = 0, α = 1) | agy (minor) | Fixed |

## 1. DP noise reproducible from public seeds (Codex, critical)

**Agree.** This was the most serious bug. The CLI seeded each device with
`seed * 100003 + user_id`, and the same generator drove both SGD shuffling and
the DP noise. An operator who knew the seed scheme could replay every device's
noise and subtract it, as Codex showed, recovering the noise-free sum to
fixed-point precision.

**Fix:** `client.py` now draws noise from a separate generator seeded with
`secrets.randbits(128)`. The public seed still drives SGD, so experiments stay
reproducible.
Test: `test_dp_noise_is_not_reproducible_from_the_public_seed`.

## 2. Accountant does not match the operator's view (Codex #2, agy #1)

**Agree.** The operator sees every participant's id at every protocol step, so
amplification by subsampling does not apply against it. The README was also
wrong to suggest that self-selection or verifiable sampling would fix this:
the roster is visible either way.

**Fix:** we now report two numbers.
- **ε against model holders** (they see only the published model; who was
  sampled is hidden): the Poisson-subsampled accountant, as before.
- **ε against the operator:** an un-subsampled Gaussian per round a user
  joins. Devices now enforce `max_rounds_per_device` (default 12), which bounds
  the composition. With the defaults this is **ε = 22.1**, matching agy's own
  k = 12 figure. The README now shows the tradeoff: σ = 2 with ≤ 8
  rounds per device gives ε = 7.1 against the operator and 2.3 against model
  holders, at MAE 1.39 instead of 1.33.

We kept the defaults and published the large operator ε rather than hide it.
With 500 users, strong privacy against the operator is expensive. That is a
real finding of this exploration.

## 3. Noise calibration ignores colluders (Codex #3)

**Agree.** Colluders that add their noise honestly can still tell the operator
what it was.

**Fix:** a new `max_colluders = c` setting (default 3). Each device's noise
share is `σC / sqrt(m_min − c − 1)`, so the honest devices *other than* the
protected user supply σC on their own. The `−1` comes from finding 5.
`FedConfig` rejects settings where `m_min ≤ c + 1`.
Test: `test_noise_share_accounts_for_colluders_and_the_user_itself`.

## 4. A sum with `t − 1` colluders exposes one honest input (agy #3)

**Agree.** "Secure against fewer than `t` colluders" is true of the secret
sharing, but not of what the revealed sum discloses. Evaluation was the worst
case: it adds no DP noise, so the one honest device's error sums were exposed
exactly.

**Fix:** with an explicit bound `c`, every aggregation now uses
`t ≥ max(m_min, majority, c + 2)`. Devices refuse to unmask with fewer than
`t` survivors. So every unmasked sum contains at least two honest inputs.
Test: `test_every_aggregate_has_at_least_two_honest_inputs`.

## 5. Variance mismatch and abort boundary (agy #2)

**Agree with the diagnosis; we chose a different fix.** Under add/remove
adjacency, removing a user also removes their noise share. That makes the
noise variance depend on the dataset, and with a threshold of exactly `m_min`
it makes round success itself depend on membership. The subsampled Gaussian
accountant does not cover either.

We did not top up the noise on the server (the operator would know that noise)
or switch to replace-one adjacency (sensitivity doubles to 2C). Instead we now
state the guarantee under **zero-out adjacency**, the standard notion for
distributed DP with secure aggregation (Kairouz et al. 2021). Neighbouring
datasets differ in one user's *data*, set to zero, and the user still takes
part and adds noise. Then:
- whether a round completes is the same in both neighbouring datasets, so
  agy's `m_min + 1` threshold change is not needed;
- the user's own noise share is present on both sides, but it must not count
  towards their protection, hence the `m_min − c − 1` above.

The cost: DP now hides what a user's data was, but not *whether they use the
service*. The README and `dp.py` say so. The operator learns participation from
the protocol metadata anyway.

## 6. Negative σ (Codex #4)

**Agree.** **Fix:** `FedConfig.__post_init__` validates every privacy
parameter (σ finite and ≥ 0, q in (0, 1], C > 0, δ in (0, 1), `m_min`
versus `c`, the participation cap). The CLI turns a failure into an argument
error, and `RDPAccountant` rejects σ < 0. The final report now uses
`cfg.dp_enabled` everywhere.
Test: `test_config_rejects_invalid_privacy_parameters`.

## 7. Transcript keeps only ciphertext lengths (Codex #5)

**Agree.** The transcript claimed to be the operator's full view. It now keeps
the whole ciphertexts, and the test checks that they are present.

## 8. Single-use guards and dedup (agy #4)

**Agree.** In particular, re-running `masked_input` with a different `u2`
would reuse the same masks and leak their differences. **Fix:**
`SecAggClient` now has a strict phase order (advertise → share → mask →
unmask → done), and every step runs once. The server rejects duplicate ids in
the advertisements and drops duplicate unmask responses *before* keeping the
first `t`.
Tests: `test_device_rejects_repeated_or_out_of_order_steps`,
`test_server_rejects_duplicate_ids_and_dedups_unmask_responses`.

## 9. Boundary cases (agy #5)

**Agree.** **Fix:** `q = 0` gives ε = 0. Rényi orders below 2 are rejected.
`evaluate()` raises a clear error when there are no held-out examples. The
transcript printer no longer calls `next(iter(...))` on a possibly empty dict.
Test: `test_accountant_edge_cases`.

## Found while fixing

The new `c + 2` threshold showed that `evaluate()` split devices into
`ceil(N / cohort)` groups. Those groups could be smaller than the cohort
size, and so below the threshold: 12 devices with a cohort size of 7 became
two groups of 6. Evaluation now rounds the number of groups down, so every
group has at least the cohort size.

## Still open, by design (in the README)

These stay out of scope: a malicious server (it could send a lower noise level
or a higher participation cap; both should be fixed device policy), Sybil
devices, continuous rather than discrete Gaussian noise, and un-noised
evaluation sums. The ε against the operator is honest but high at this
population size.
