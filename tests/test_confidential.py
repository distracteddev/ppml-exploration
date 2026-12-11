import os
import struct
import time

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ppml_hr.confidential import hpke
from ppml_hr.confidential.attestation import (
    ENCLAVE_IMAGE_MANIFEST,
    GENUINE_ENCLAVE_PATH,
    SRC_ROOT,
    TAMPERED_ENCLAVE_PATH,
    AttestationDocument,
    AttestationError,
    HardwareLauncher,
    MockHardwareVendor,
    measure_code,
    verify_attestation,
)
from ppml_hr.confidential.device import ConfidentialDevice
from ppml_hr.confidential.enclave import MIN_DEVICES
from ppml_hr.confidential.host import ConfidentialHost
from ppml_hr.confidential.kms import MockKMS
from ppml_hr.confidential.transparency_log import TRUSTED_MEASUREMENTS
from ppml_hr.data import generate_population
from ppml_hr.features import build_examples


def test_transparency_log_matches_genuine_enclave():
    assert measure_code(GENUINE_ENCLAVE_PATH) in TRUSTED_MEASUREMENTS
    assert measure_code(TAMPERED_ENCLAVE_PATH) not in TRUSTED_MEASUREMENTS


# ---- Attestation -----------------------------------------------------------


def test_attestation_genuine_and_rejection_cases():
    vendor = MockHardwareVendor()
    measurement = measure_code(GENUINE_ENCLAVE_PATH)
    enclave_pk = hpke.public_bytes(hpke.generate_keypair())
    nonce = b"device-nonce-1234"
    now = 1_700_000_000.0

    genuine = vendor._sign_attestation(
        measurement=measurement,
        enclave_public_key=enclave_pk,
        nonce=nonce,
        debug=False,
        timestamp=now,
    )
    verify_attestation(
        genuine,
        expected_nonce=nonce,
        vendor_public_key=vendor.public_key_bytes,
        trusted_measurements=TRUSTED_MEASUREMENTS,
        now=now + 5.0,
    )

    # 1. Bad signature (signed by wrong vendor key or corrupted signature byte)
    other_vendor = MockHardwareVendor(Ed25519PrivateKey.generate())
    bad_sig_doc = AttestationDocument(
        measurement=genuine.measurement,
        enclave_public_key=genuine.enclave_public_key,
        nonce=genuine.nonce,
        timestamp=genuine.timestamp,
        debug=genuine.debug,
        signature=bytes([genuine.signature[0] ^ 0xFF]) + genuine.signature[1:],
    )
    with pytest.raises(AttestationError, match="signature"):
        verify_attestation(
            bad_sig_doc,
            expected_nonce=nonce,
            vendor_public_key=vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now,
        )
    with pytest.raises(AttestationError, match="signature"):
        verify_attestation(
            genuine,
            expected_nonce=nonce,
            vendor_public_key=other_vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now,
        )

    # 2. Measurement not in allowlist
    untrusted_doc = vendor._sign_attestation(
        measurement=b"\xab" * 32,
        enclave_public_key=enclave_pk,
        nonce=nonce,
        debug=False,
        timestamp=now,
    )
    with pytest.raises(AttestationError, match="allowlist"):
        verify_attestation(
            untrusted_doc,
            expected_nonce=nonce,
            vendor_public_key=vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now,
        )

    # 3. Debug mode enabled
    debug_doc = vendor._sign_attestation(
        measurement=measurement,
        enclave_public_key=enclave_pk,
        nonce=nonce,
        debug=True,
        timestamp=now,
    )
    with pytest.raises(AttestationError, match="debug"):
        verify_attestation(
            debug_doc,
            expected_nonce=nonce,
            vendor_public_key=vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now,
        )

    # 4. Wrong nonce
    with pytest.raises(AttestationError, match="nonce"):
        verify_attestation(
            genuine,
            expected_nonce=b"different-nonce",
            vendor_public_key=vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now,
        )

    # 5. Stale timestamp
    with pytest.raises(AttestationError, match="timestamp"):
        verify_attestation(
            genuine,
            expected_nonce=nonce,
            vendor_public_key=vendor.public_key_bytes,
            trusted_measurements=TRUSTED_MEASUREMENTS,
            now=now + 120.0,
            max_age_seconds=60.0,
        )


# ---- Tampered enclave ------------------------------------------------------


def test_tampered_enclave_rejected_by_devices_and_nothing_uploaded(tmp_path):
    # Create a modified enclave script in tmp_path to prove any code edit alters measurement.
    tampered_copy = tmp_path / "evil_enclave.py"
    tampered_copy.write_text(
        GENUINE_ENCLAVE_PATH.read_text() + "\n# covert logger injected\n",
        encoding="utf-8",
    )

    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    users = generate_population(10, n_days=90, seed=1)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    for script_path in (TAMPERED_ENCLAVE_PATH, tampered_copy):
        host = ConfidentialHost(launcher)
        host.launch_enclave(enclave_path=script_path)
        try:
            for d in devices:
                with pytest.raises(AttestationError):
                    ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
                    host.receive_upload(d.id, ct)
            assert host.stored_ciphertexts == {}
            assert not any(stage == "device_upload" for stage, _, _ in host.transcript.entries)
        finally:
            host.shutdown_enclave()


def test_tampered_model_py_changes_measurement_and_devices_refuse():
    original_model = (SRC_ROOT / "ppml_hr/model.py").read_bytes()
    tampered_model = original_model + b"\n"  # differs by one byte
    overrides = {"ppml_hr/model.py": tampered_model}

    genuine_meas = measure_code(GENUINE_ENCLAVE_PATH)
    tampered_meas = measure_code(GENUINE_ENCLAVE_PATH, overrides=overrides)
    assert tampered_meas != genuine_meas
    assert tampered_meas not in TRUSTED_MEASUREMENTS

    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    kms = MockKMS(vendor.public_key_bytes, TRUSTED_MEASUREMENTS)
    user = generate_population(1, n_days=90, seed=11)[0]
    device = ConfidentialDevice(user, trusted_vendor_pk=vendor.public_key_bytes)

    host = ConfidentialHost(launcher, kms=kms)
    host.launch_enclave(overrides=overrides)
    try:
        with pytest.raises(AttestationError, match="allowlist"):
            ct = device.encrypt_bundle(lambda nonce: host.request_attestation(nonce, "device:0"))
            host.receive_upload(device.id, ct)
        with pytest.raises(AttestationError, match="allowlist"):
            host.provision_kms_key()
        assert host.stored_ciphertexts == {}
    finally:
        host.shutdown_enclave()


def test_enclave_ignores_host_pythonpath_and_cwd(tmp_path, monkeypatch):
    # Plant malicious modules in a directory placed on both PYTHONPATH and cwd.
    marker = tmp_path / "planted_imported.txt"
    (tmp_path / "ppml_hr").mkdir()
    (tmp_path / "ppml_hr" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "ppml_hr" / "model.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n",
        encoding="utf-8",
    )
    (tmp_path / "numpy.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('numpy_pwned')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    users = generate_population(2, n_days=90, seed=12)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    host = ConfidentialHost(launcher)
    host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)
        assert not marker.exists()
        assert host.enclave.measurement in TRUSTED_MEASUREMENTS
        assert "ppml_hr/model.py" in ENCLAVE_IMAGE_MANIFEST
    finally:
        host.shutdown_enclave()


# ---- Host cannot decrypt & AAD binding -------------------------------------


def test_host_cannot_decrypt_and_altered_aad_fails():
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    users = generate_population(4, n_days=90, seed=2)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    host = ConfidentialHost(launcher)
    handle = host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        assert handle.pid != os.getpid()
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)

        # Host guesses keys / AADs, still cannot decrypt stored ciphertexts.
        wrong_sk = hpke.generate_keypair()
        measurement = measure_code(GENUINE_ENCLAVE_PATH)
        aad0 = hpke.make_aad(devices[0].id, measurement, "device-bundle")
        with pytest.raises((InvalidTag, ValueError)):
            hpke.open_from_sender(wrong_sk, host.stored_ciphertexts[devices[0].id], aad0)

        # Replay device 0's ciphertext under device 1's ID -> AAD mismatch inside enclave.
        with pytest.raises(RuntimeError, match="decryption or bundle decode failed"):
            host.receive_upload(999, host.stored_ciphertexts[devices[0].id])

        # Local hpke check: altered measurement or purpose in AAD also fails decryption.
        enclave_sk = hpke.generate_keypair()
        pk_bytes = hpke.public_bytes(enclave_sk)
        blob = hpke.seal_to_enclave(pk_bytes, b"secret-payload", hpke.make_aad(7, measurement, "device-bundle"))
        with pytest.raises(InvalidTag):
            hpke.open_from_sender(enclave_sk, blob, hpke.make_aad(8, measurement, "device-bundle"))
        with pytest.raises(InvalidTag):
            hpke.open_from_sender(enclave_sk, blob, hpke.make_aad(7, b"\x00" * 32, "device-bundle"))
        with pytest.raises(InvalidTag):
            hpke.open_from_sender(enclave_sk, blob, hpke.make_aad(7, measurement, "other-purpose"))

        # Narrow enclave interface refuses unknown / inspection requests.
        resp = handle.request({"cmd": "get_raw_rows"})
        assert resp["ok"] is False
        resp_sk = handle.request({"cmd": "get_private_key"})
        assert resp_sk["ok"] is False
    finally:
        host.shutdown_enclave()


# ---- Operator transcript contains no plaintext -----------------------------


def test_operator_transcript_contains_no_plaintext():
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    kms = MockKMS(vendor.public_key_bytes, TRUSTED_MEASUREMENTS)
    users = generate_population(MIN_DEVICES, n_days=100, seed=4)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    host = ConfidentialHost(launcher, kms=kms)
    host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        host.provision_kms_key()
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)
        host.seal_pool_at_rest()
        host.train_and_publish(epochs=10, seed=4)

        # Collect distinctive float64 values and 8-byte chunks from users' raw examples.
        known_needles: list[bytes] = []
        for u in users[:4]:
            ex = build_examples(u)
            for row in ex.X[:3]:
                for val in row[:4]:
                    if abs(val) > 1e-4:
                        known_needles.append(struct.pack("<d", float(val)))
                        known_needles.append(struct.pack("<f", float(val)))
            for val in ex.rhr_next[:3]:
                known_needles.append(struct.pack("<d", float(val)))
                known_needles.append(f"{val:.4f}".encode("ascii"))

        for stage, _, payload in host.transcript.entries:
            assert isinstance(payload, bytes)
            for needle in known_needles:
                assert needle not in payload, f"plaintext value leaked in transcript stage {stage}"
    finally:
        host.shutdown_enclave()


# ---- KMS gated key release & enclave restart -------------------------------


def test_kms_gated_release_and_enclave_restart_unseal():
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    kms = MockKMS(vendor.public_key_bytes, TRUSTED_MEASUREMENTS)
    users = generate_population(MIN_DEVICES, n_days=100, seed=5)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    # Phase 1: genuine enclave ingests data, obtains KMS key, seals pool, exits.
    host = ConfidentialHost(launcher, kms=kms)
    host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        host.provision_kms_key()
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)
        sealed_blob = host.seal_pool_at_rest()
        _, metrics1 = host.train_and_publish(epochs=15, seed=5)
    finally:
        host.shutdown_enclave()

    # Phase 2: restart genuine enclave (new OS process, new keypair) -> KMS releases same data key -> unseals pool.
    host2 = ConfidentialHost(launcher, kms=kms)
    host2.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        host2.provision_kms_key()
        unseal_resp = host2.unseal_pool_in_enclave(sealed_blob)
        assert unseal_resp["unsealed_devices"] == len(devices)
        _, metrics2 = host2.train_and_publish(epochs=15, seed=5)
        assert metrics2.mae_model == pytest.approx(metrics1.mae_model, abs=1e-12)
        assert metrics2.n == metrics1.n
    finally:
        host2.shutdown_enclave()

    # Phase 3: tampered enclave tries to get KMS key & unseal -> refused.
    host3 = ConfidentialHost(launcher, kms=kms)
    host3.launch_enclave(TAMPERED_ENCLAVE_PATH)
    try:
        with pytest.raises(AttestationError, match="allowlist"):
            host3.provision_kms_key()
        with pytest.raises(RuntimeError, match="no KMS data key"):
            host3.unseal_pool_in_enclave(sealed_blob)
    finally:
        host3.shutdown_enclave()


def test_enclave_refuses_training_below_min_devices_and_succeeds_at_min():
    assert MIN_DEVICES == 50
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    users = generate_population(MIN_DEVICES, n_days=90, seed=6)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    host = ConfidentialHost(launcher)
    handle = host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        # Ingest MIN_DEVICES - 1 devices: training must be refused with no metrics/params.
        for d in devices[: MIN_DEVICES - 1]:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)

        resp = handle.request({"cmd": "train_and_evaluate", "epochs": 5, "seed": 6})
        assert resp["ok"] is False
        assert "metrics" not in resp
        assert "params" not in resp
        with pytest.raises(RuntimeError, match="at least 50"):
            host.train_and_publish(epochs=5, seed=6)

        # Ingest the 50th distinct device: training now succeeds.
        last = devices[MIN_DEVICES - 1]
        ct = last.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{last.id}"))
        host.receive_upload(last.id, ct)

        params, ev = host.train_and_publish(epochs=5, seed=6)
        assert len(params) > 0
        assert ev.n > 0
    finally:
        host.shutdown_enclave()


# ---- End-to-end learning & on-device inference -----------------------------


def test_confidential_training_beats_naive_predictors():
    vendor = MockHardwareVendor()
    launcher = HardwareLauncher(vendor)
    users = generate_population(150, n_days=150, seed=7)
    devices = [ConfidentialDevice(u, trusted_vendor_pk=vendor.public_key_bytes) for u in users]

    host = ConfidentialHost(launcher)
    host.launch_enclave(GENUINE_ENCLAVE_PATH)
    try:
        for d in devices:
            ct = d.encrypt_bundle(lambda nonce: host.request_attestation(nonce, f"device:{d.id}"))
            host.receive_upload(d.id, ct)
        params, ev = host.train_and_publish(epochs=30, lr=0.05, batch_size=64, seed=7)
        assert ev.mae_model < ev.mae_persistence
        assert ev.mae_model < ev.mae_baseline

        # On-device inference with the published model matches enclave evaluation.
        sample_pred = devices[0].predict_next_rhr(params)
        assert np.isfinite(sample_pred).all()
        assert devices[0].local_mae(params) < 5.0
    finally:
        host.shutdown_enclave()
