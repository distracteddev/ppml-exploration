"""Command-line simulation: confidential-computing (TEE) training of next-day RHR.

    ppml-hr-cc                      # attested enclave, 500 users x 240 days
    ppml-hr-cc --show-transcript    # also print what the untrusted host saw
    ppml-hr-cc --tamper             # launch a tampered enclave; devices refuse
"""

from __future__ import annotations

import argparse
import time

from ppml_hr.data import generate_population

from .attestation import (
    GENUINE_ENCLAVE_PATH,
    TAMPERED_ENCLAVE_PATH,
    AttestationError,
    HardwareLauncher,
    MockHardwareVendor,
    measure_code,
)
from .device import ConfidentialDevice
from .host import ConfidentialHost
from .kms import MockKMS
from .transparency_log import GENUINE_ENCLAVE_MEASUREMENT_HEX, TRUSTED_MEASUREMENTS


def print_transcript_sample(host: ConfidentialHost) -> None:
    print("\n=== What the untrusted host/operator saw (transcript sample) ===")
    entries = host.transcript.entries
    upload_shown = 0
    seen_stages: set[str] = set()
    for stage, actor, payload in entries:
        if stage == "device_upload":
            if upload_shown >= 2:
                continue
            upload_shown += 1
            desc = f"HPKE ciphertext ({len(payload)} bytes): {payload[:16].hex()}..."
            print(f"  [{stage:15s}] {actor:12s}: {desc}")
            continue
        if stage in seen_stages:
            continue
        seen_stages.add(stage)
        if stage == "attestation":
            desc = f"signed attestation doc ({len(payload)} bytes)"
        elif stage == "kms_challenge":
            desc = f"random challenge nonce ({len(payload)} bytes): {payload[:12].hex()}..."
        elif stage == "kms_key_release":
            desc = f"HPKE-wrapped KMS data key ({len(payload)} bytes): {payload[:16].hex()}..."
        elif stage == "sealed_pool":
            desc = f"AES-GCM sealed dataset ({len(payload)} bytes): {payload[:16].hex()}..."
        elif stage == "published_model":
            desc = f"609 model params + aggregate metrics ({len(payload)} bytes)"
        else:
            desc = f"{len(payload)} bytes: {payload[:16].hex()}..."
        print(f"  [{stage:15s}] {actor:12s}: {desc}")

    n_uploads = sum(1 for s, _, _ in entries if s == "device_upload")
    total_ct_bytes = sum(len(p) for s, _, p in entries if s == "device_upload")
    print(f"  Total device uploads seen by host: {n_uploads} ({total_ct_bytes:,} bytes of ciphertext, 0 bytes plaintext).")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=500)
    ap.add_argument("--days", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--show-transcript", action="store_true")
    ap.add_argument("--tamper", action="store_true", help="launch a tampered enclave variant")
    a = ap.parse_args(argv)

    t0 = time.time()
    print(f"Generating {a.users} synthetic users x {a.days} days; each device builds its own features...")
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    kms = MockKMS(vendor.public_key_bytes, TRUSTED_MEASUREMENTS)
    devices = [
        ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes)
        for u in generate_population(a.users, a.days, seed=a.seed)
    ]

    host = ConfidentialHost(launcher, kms=kms)
    enclave_path = TAMPERED_ENCLAVE_PATH if a.tamper else GENUINE_ENCLAVE_PATH
    actual_measurement = measure_code(enclave_path).hex()
    print(f"Expected enclave measurement: {GENUINE_ENCLAVE_MEASUREMENT_HEX[:16]}...")
    print(f"Launched enclave measurement: {actual_measurement[:16]}... (separate OS process)")

    try:
        handle = host.launch_enclave(enclave_path=enclave_path)
        print(f"Enclave process started (pid={handle.pid}).")

        if a.tamper:
            refused = 0
            last_reason = ""
            for d in devices:
                try:
                    ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, requester=f"device:{d.id}"))
                    host.receive_upload(d.id, ct)
                except AttestationError as exc:
                    refused += 1
                    last_reason = str(exc)
            kms_status = "accepted"
            try:
                host.provision_kms_key()
            except AttestationError as exc:
                kms_status = f"refused ({exc})"
            print(f"\nTamper check: {refused}/{len(devices)} devices refused attestation ({last_reason}).")
            print(f"KMS key release: {kms_status}.")
            print(f"Uploaded ciphertexts stored on host: {len(host.stored_ciphertexts)} (nothing uploaded).")
            if a.show_transcript:
                print_transcript_sample(host)
            print(f"\nDone in {time.time() - t0:.2f}s.")
            return

        host.provision_kms_key()
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, requester=f"device:{d.id}"))
            host.receive_upload(d.id, ct)
        print(f"Attestation verified and encrypted bundles uploaded: {len(host.stored_ciphertexts)}/{len(devices)} devices.")

        host.seal_pool_at_rest()
        _, ev = host.train_and_publish(epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, seed=a.seed)

        print(f"\nHeld-out examples: {ev.n}. Reference predictors (MAE, bpm):")
        print(f"  tomorrow = today            {ev.mae_persistence:.3f}")
        print(f"  tomorrow = my 28-day mean   {ev.mae_baseline:.3f}")
        print(f"\nFinal confidential-computing model: MAE {ev.mae_model:.3f} bpm, RMSE {ev.rmse_model:.3f} bpm")

        if a.show_transcript:
            print_transcript_sample(host)
        print(f"\nDone in {time.time() - t0:.2f}s.")
    finally:
        host.shutdown_enclave()


if __name__ == "__main__":
    main()
