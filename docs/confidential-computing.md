# Confidential-computing architecture (`ppml-hr-cc`)

This document describes the local trusted execution environment (TEE) simulation in
`src/ppml_hr/confidential/`, how it compares with the federated + secure-aggregation
architecture, and how its components map to a production deployment on AWS Nitro Enclaves.

## Architecture

```
+-----------------------+          +-----------------------------------------------+
|  MockHardwareVendor   |          |       Transparency Log (allowlist)            |
|  (Ed25519 root key)   |          |       GENUINE_ENCLAVE_MEASUREMENT_HEX         |
+-----------+-----------+          +-----------------------+-----------------------+
            | signs attestation for                        | pinned by devices & KMS
            | measured code + enclave pk                   v
            v                                  +-----------+-----------+
+-----------+-----------+                      |       MockKMS         |
|   HardwareLauncher    |                      |  (32B data key;       |
|  measures script file |                      |   gated on PCR/meas.) |
+-----------+-----------+                      +-----------+-----------+
            | spawns OS process + pipe                     ^
            v                                              | challenge / att /
+-----------+-----------------------------------+          | HPKE-wrapped data key
|     Untrusted Host / Operator (host.py)       |----------+
|  - relays attestation docs & KMS ciphertexts  |
|  - stores device ciphertexts + sealed pool    |
|  - logs all handled bytes in Transcript       |
+---+---------------------------------------+---+
    |                                       ^
    | 1. attestation (pk, meas, nonce, sig) | 2. HPKE(enclave_pk, bundle,
    |    <--------------------------------  |       AAD=(device_id, meas, purpose))
    | 4. published model params & metrics   |
    v                                       |
+---+---------------------------------------+---+
|          Device (device.py)                   |
|  - pins vendor_pk & trusted measurements      |
|  - builds local features (80/20 split)        |
|  - verifies sig, meas, nonce, fresh, !debug   |
|  - predicts next-day RHR locally from params  |
+-----------------------------------------------+

Inside separate OS process (enclave.py):
  [sk, pk] generated in-process (sk never leaves)
     -> decrypts device bundles (verifying AAD)
     -> unwraps KMS data key -> seals/unseals pooled dataset at rest
     -> trains 17->32->1 MLP centrally, evaluates on pooled held-out rows
     -> outputs ONLY model params (609 floats) and aggregate MAE/RMSE
```

## Quick start

```sh
.venv/bin/ppml-hr-cc --show-transcript   # 500 users, 240 days, seed 0 (~9s)
.venv/bin/ppml-hr-cc --tamper            # launches tampered enclave; devices & KMS refuse
```

## Trust model

### What must be trusted

1. **The hardware vendor (`MockHardwareVendor`).** Devices and KMS pin the vendor's
   Ed25519 public key and trust that the vendor's hardware/hypervisor accurately
   measures the enclave code at boot, isolates enclave memory from the host, and
   only signs attestations with `debug=False` for genuinely isolated enclaves.
2. **The cloud provider's physical & hypervisor boundary.** The service operator
   running the host OS is *not* trusted (they have root on the host, read every
   stored file, and inspect every message in `Transcript`), but the underlying
   hardware/hypervisor is trusted to enforce memory encryption and isolation.
3. **The audited enclave code (`enclave.py`).** Users and KMS trust that the
   measurement in `transparency_log.py` corresponds to audited source code (via a
   reproducible build) that neither leaks raw rows nor includes hidden exfiltration
   APIs. Note that in the `--tamper` simulation, a modified enclave (`enclave_tampered.py`)
   produces a different SHA-256 measurement, so devices and KMS immediately reject it.

### What this local simulation does NOT model

- **True hardware memory isolation:** The enclave runs as a separate OS subprocess
  on macOS; a real root user on this Mac could inspect `/proc`/memory or attach a
  debugger, whereas hardware TEEs (Nitro, SEV-SNP, TDX) encrypt and isolate enclave
  RAM at the CPU/hypervisor level.
- **Side channels:** Timing, cache-line, page-fault, power, and speculative-execution
  side channels are out of scope.
- **Vendor PKI & key revocation:** `MockHardwareVendor` uses a single pinned Ed25519
  keypair with no certificate chain, CRL/OCSP revocation, or firmware TCB version
  checks.
- **Rollback protection for sealed state:** A malicious host could replay an older
  `sealed_pool` blob to a restarted enclave unless a monotonic counter or version
  binding is added.
- **Output privacy (DP vs. TEE):** Confidential computing hides *training inputs and
  intermediate state* from the operator, but the **published 609-parameter model
  itself is un-noised**. Unlike `ppml-hr` with DP (`ε = 6.61`), a TEE alone does
  not bound membership inference from the final weights unless DP-SGD is also run
  inside the enclave.

## Mapping to AWS Nitro Enclaves

| Simulation component | AWS Nitro Enclaves equivalent |
|---|---|
| `measure_code(enclave.py)` (SHA-256) | Nitro Enclave Image File (EIF) measurements: `PCR0` (enclave image), `PCR1` (Linux kernel/bootstrap), `PCR2` (application) |
| `transparency_log.py` (`TRUSTED_MEASUREMENTS`) | Reproducible EIF build (`nitro-cli build-enclave`) with expected `PCR0` published to a transparency log (e.g. Sigstore/Rekor) and pinned by clients |
| `MockHardwareVendor` + `AttestationDocument` | AWS Nitro Hypervisor + `/dev/nsm` CBOR/COSE attestation signed by the AWS Nitro Root CA, carrying PCRs, enclave public key, user nonce, timestamp, and debug state |
| `HardwareLauncher` + stdin/stdout JSON pipe | `nitro-cli run-enclave` + `AF_VSOCK` local stream socket (Nitro enclaves have no external NIC, disk, or interactive shell; all I/O traverses `vsock` via the untrusted parent EC2 host) |
| `hpke.py` (ephemeral-static X25519 + HKDF-SHA256 + AES-256-GCM) | Device-to-enclave TLS / HPKE terminating inside the enclave process over the host's TCP-to-vsock proxy |
| `MockKMS` (`release_key` wrapped to `enclave_public_key`) | AWS KMS IAM policy condition `kms:RecipientAttestation:PCR0` + KMS `Decrypt`/`GenerateDataKey` with `Recipient` attestation, returning `CiphertextForRecipient` encrypted to the enclave's ephemeral keypair |

## Comparison: Confidential Computing vs. Federated Learning + Secure Aggregation

Measured on this machine with the repository defaults (**500 users, 240 days,
seed 0, 19,351 held-out examples**):

| Approach | Command | MAE (bpm) | RMSE (bpm) | Runtime | Privacy guarantee |
|---|---|---|---|---|---|
| Persistence (`tomorrow = today`) | — | 2.011 | — | — | None (trivial baseline) |
| Personal 28-day mean | — | 1.906 | — | — | Local only |
| Federated + SecAgg + DP (`ε = 6.61, δ = 1e-5`, 60 rounds) | `ppml-hr --compare` | 1.315 | 1.691 | 50s | Cryptographic hiding of per-device updates + formal `(ε, δ)`-DP on released model |
| Federated + SecAgg, no DP (60 rounds) | `ppml-hr --noise 0` | 1.293 | 1.666 | 49s | Server sees only round-level aggregate updates; no DP bound on final model |
| **Confidential computing (attested enclave)** | `ppml-hr-cc` | **1.215** | **1.582** | **8.85s** | Raw data & training state hidden from host by attested TEE; no DP on final model |
| Centralised, non-private reference | `ppml-hr --compare` | 1.215 | — | — | None (host sees all raw features) |

### Key takeaways

- **Accuracy:** The attested enclave matches the centralised non-private reference
  exactly (**1.215 bpm** vs. 1.215 bpm), recovering the **0.078 bpm** gap over
  non-DP federated learning (1.293 bpm) and **0.100 bpm** gap over DP federated
  learning (1.315 bpm) because it pools everyone's training rows centrally for
  30 epochs of full-shuffle SGD rather than averaging short local updates across
  60 subsampled rounds with dropouts.
- **Latency and simplicity:** Single-shot encrypted upload + central enclave
  training finishes in **8.85s** (vs. ~50s for 60 multi-round SecAgg protocols)
  and tolerates offline devices trivially (devices upload once when online, with no
  per-round dropout thresholds or Shamir unmasking).
- **Complementary trust assumptions:** Federated + SecAgg + DP avoids trusting any
  hardware vendor or cloud TEE and provides formal `(ε, δ)`-DP protection on the
  released weights. Confidential computing avoids federated accuracy loss and
  multi-round coordination overhead, at the cost of trusting the hardware vendor's
  root key / isolation and audited enclave code (and adding DP-SGD inside the
  enclave if output privacy is also required).
