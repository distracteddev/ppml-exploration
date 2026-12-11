"""Mock hardware vendor, reproducible code measurement, attestation, and launcher.

Models a hardware root of trust (like AWS Nitro Hypervisor + Nitro Root CA):
- ``MockHardwareVendor`` holds an Ed25519 root keypair. Devices and KMS pin its
  public key.
- ``HardwareLauncher`` is the only component that obtains signed
  attestations from the vendor, and it measures the exact enclave source file
  actually launched in a separate OS process.
- ``verify_attestation`` checks the vendor signature, allowlisted measurement,
  freshness of timestamp, device nonce match, and ``debug is False``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

GENUINE_ENCLAVE_PATH = Path(__file__).with_name("enclave.py")
TAMPERED_ENCLAVE_PATH = Path(__file__).with_name("enclave_tampered.py")


class AttestationError(RuntimeError):
    """Raised when attestation verification fails."""


def measure_code(path: Path) -> bytes:
    """Compute a deterministic SHA-256 measurement over an enclave source file."""
    data = Path(path).read_bytes()
    return hashlib.sha256(data).digest()


@dataclass(frozen=True)
class AttestationDocument:
    """Hardware-signed statement binding enclave code measurement and public key."""

    measurement: bytes  # 32-byte SHA-256
    enclave_public_key: bytes  # 32-byte raw X25519 public key
    nonce: bytes
    timestamp: float
    debug: bool
    signature: bytes  # 64-byte Ed25519 signature

    def canonical_payload(self) -> bytes:
        return _canonical_doc_payload(
            self.measurement,
            self.enclave_public_key,
            self.nonce,
            self.timestamp,
            self.debug,
        )

    def to_bytes(self) -> bytes:
        return json.dumps(
            {
                "measurement": self.measurement.hex(),
                "enclave_public_key": self.enclave_public_key.hex(),
                "nonce": self.nonce.hex(),
                "timestamp": self.timestamp,
                "debug": self.debug,
                "signature": self.signature.hex(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")


def _canonical_doc_payload(
    measurement: bytes,
    enclave_public_key: bytes,
    nonce: bytes,
    timestamp: float,
    debug: bool,
) -> bytes:
    return (
        b"ppml-hr-cc-attestation-v1"
        + struct.pack(">III", len(measurement), len(enclave_public_key), len(nonce))
        + measurement
        + enclave_public_key
        + nonce
        + struct.pack(">d?", timestamp, debug)
    )


class MockHardwareVendor:
    """Simulates the hardware vendor's attestation root of trust."""

    def __init__(self, signing_key: Ed25519PrivateKey | None = None):
        self._signing_key = signing_key or Ed25519PrivateKey.generate()

    @property
    def public_key_bytes(self) -> bytes:
        return self._signing_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

    def _sign_attestation(
        self,
        measurement: bytes,
        enclave_public_key: bytes,
        nonce: bytes,
        debug: bool = False,
        timestamp: float | None = None,
    ) -> AttestationDocument:
        """Internal hardware-only signing primitive."""
        ts = time.time() if timestamp is None else float(timestamp)
        payload = _canonical_doc_payload(measurement, enclave_public_key, nonce, ts, debug)
        sig = self._signing_key.sign(payload)
        return AttestationDocument(
            measurement=measurement,
            enclave_public_key=enclave_public_key,
            nonce=nonce,
            timestamp=ts,
            debug=debug,
            signature=sig,
        )


class EnclaveHandle:
    """Host-facing handle to a running enclave OS process and its hardware attestation hook."""

    def __init__(
        self,
        proc: subprocess.Popen[str],
        measurement: bytes,
        enclave_public_key: bytes,
        vendor: MockHardwareVendor,
        debug: bool,
    ):
        self._proc = proc
        self._measurement = measurement
        self._enclave_public_key = enclave_public_key
        self._vendor = vendor
        self._debug = debug
        self._closed = False

    @property
    def pid(self) -> int:
        return self._proc.pid

    def get_attestation(self, nonce: bytes) -> AttestationDocument:
        """Ask the hardware platform to attest the launched enclave with ``nonce``."""
        if self._closed or self._proc.poll() is not None:
            raise RuntimeError("cannot attest a stopped enclave")
        return self._vendor._sign_attestation(
            measurement=self._measurement,
            enclave_public_key=self._enclave_public_key,
            nonce=nonce,
            debug=self._debug,
        )

    def request(self, message: dict) -> dict:
        """Send one JSON command over the narrow pipe and read one JSON response."""
        if self._closed:
            raise RuntimeError("enclave handle is closed")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"enclave process exited unexpectedly (stderr={stderr!r})")
        return json.loads(line)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout=5)
        finally:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    stream.close()

    def __enter__(self) -> "EnclaveHandle":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class HardwareLauncher:
    """Launches an enclave script in a separate OS process and measures its code."""

    def __init__(self, vendor: MockHardwareVendor):
        self._vendor = vendor

    def launch(self, enclave_path: Path = GENUINE_ENCLAVE_PATH, debug: bool = False) -> EnclaveHandle:
        script = Path(enclave_path).resolve()
        measurement = measure_code(script)
        env = os.environ.copy()
        src_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(
            [sys.executable, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            stderr = proc.stderr.read() if proc.stderr else ""
            proc.kill()
            raise RuntimeError(f"enclave failed to start: {stderr!r}")
        ready = json.loads(ready_line)
        if ready.get("type") != "ready":
            proc.kill()
            raise RuntimeError(f"unexpected enclave handshake: {ready!r}")
        enclave_pk = bytes.fromhex(ready["public_key"])
        return EnclaveHandle(
            proc=proc,
            measurement=measurement,
            enclave_public_key=enclave_pk,
            vendor=self._vendor,
            debug=debug,
        )


def verify_attestation(
    doc: AttestationDocument,
    *,
    expected_nonce: bytes,
    vendor_public_key: bytes,
    trusted_measurements: Iterable[bytes],
    now: float | None = None,
    max_age_seconds: float = 60.0,
    max_clock_skew_seconds: float = 5.0,
) -> None:
    """Verify an attestation document; raise ``AttestationError`` on any check failure."""
    try:
        pk = Ed25519PublicKey.from_public_bytes(vendor_public_key)
        pk.verify(doc.signature, doc.canonical_payload())
    except (InvalidSignature, ValueError) as exc:
        raise AttestationError("invalid vendor signature on attestation") from exc

    if doc.debug:
        raise AttestationError("refusing enclave running in debug mode")

    if doc.nonce != expected_nonce:
        raise AttestationError("attestation nonce mismatch")

    current_time = time.time() if now is None else float(now)
    age = current_time - doc.timestamp
    if age > max_age_seconds or age < -max_clock_skew_seconds:
        raise AttestationError(f"attestation timestamp not fresh (age={age:.2f}s)")

    allowed = set(trusted_measurements)
    if doc.measurement not in allowed:
        raise AttestationError(
            f"enclave measurement {doc.measurement.hex()[:16]}... is not in trusted allowlist"
        )
