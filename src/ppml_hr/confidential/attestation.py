"""Mock hardware vendor, image manifest measurement, attestation, and isolated launcher.

Models a hardware root of trust (like AWS Nitro Hypervisor + Nitro Root CA):
- ``ENCLAVE_IMAGE_MANIFEST`` enumerates every repository source file loaded by
  the enclave process.
- ``measure_image_bytes`` computes a deterministic SHA-256 over the sorted
  ``(relative_path, file_sha256)`` pairs.
- ``HardwareLauncher`` stages exactly those measured bytes into a fresh private
  temporary directory and launches the enclave with ``python -I`` so host
  ``PYTHONPATH``, user site-packages, and ``cwd`` are ignored.
- ``MockHardwareVendor`` holds an Ed25519 root keypair and signs attestations
  only for the exact image measurement and public key of a launched enclave.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

SRC_ROOT = Path(__file__).resolve().parents[2]
ENCLAVE_ENTRYPOINT = "ppml_hr/confidential/enclave.py"
GENUINE_ENCLAVE_PATH = Path(__file__).with_name("enclave.py")
TAMPERED_ENCLAVE_PATH = Path(__file__).with_name("enclave_tampered.py")

ENCLAVE_IMAGE_MANIFEST: tuple[str, ...] = tuple(
    sorted((
        "ppml_hr/__init__.py",
        "ppml_hr/data.py",
        "ppml_hr/features.py",
        "ppml_hr/model.py",
        "ppml_hr/confidential/__init__.py",
        "ppml_hr/confidential/attestation.py",
        "ppml_hr/confidential/hpke.py",
        "ppml_hr/confidential/kms.py",
        "ppml_hr/confidential/enclave_runtime.py",
        "ppml_hr/confidential/enclave.py",
    ))
)


class AttestationError(RuntimeError):
    """Raised when attestation verification fails."""


def load_image_files(
    root: Path = SRC_ROOT,
    overrides: Mapping[str, bytes] | None = None,
) -> dict[str, bytes]:
    """Read every manifest file from ``root``, applying any byte overrides."""
    extra = set(overrides or ()) - set(ENCLAVE_IMAGE_MANIFEST)
    if extra:
        raise ValueError(f"overrides contain paths outside ENCLAVE_IMAGE_MANIFEST: {sorted(extra)}")
    files: dict[str, bytes] = {}
    for rel_path in ENCLAVE_IMAGE_MANIFEST:
        if overrides is not None and rel_path in overrides:
            files[rel_path] = bytes(overrides[rel_path])
        else:
            files[rel_path] = (Path(root) / rel_path).read_bytes()
    return files


def measure_image_bytes(files: Mapping[str, bytes]) -> bytes:
    """Compute SHA-256 over sorted ``(relative_path, file_sha256)`` pairs."""
    if tuple(sorted(files)) != ENCLAVE_IMAGE_MANIFEST:
        missing = set(ENCLAVE_IMAGE_MANIFEST) - set(files)
        extra = set(files) - set(ENCLAVE_IMAGE_MANIFEST)
        raise ValueError(f"image manifest mismatch (missing={sorted(missing)}, extra={sorted(extra)})")
    h = hashlib.sha256()
    for rel_path in ENCLAVE_IMAGE_MANIFEST:
        file_digest = hashlib.sha256(files[rel_path]).digest()
        rel_bytes = rel_path.encode("utf-8")
        h.update(struct.pack(">I", len(rel_bytes)))
        h.update(rel_bytes)
        h.update(file_digest)
    return h.digest()


def measure_code(
    enclave_path: Path = GENUINE_ENCLAVE_PATH,
    overrides: Mapping[str, bytes] | None = None,
) -> bytes:
    """Compute the manifest measurement for an enclave image."""
    merged = dict(overrides or {})
    resolved = Path(enclave_path).resolve()
    if resolved != GENUINE_ENCLAVE_PATH.resolve() and ENCLAVE_ENTRYPOINT not in merged:
        merged[ENCLAVE_ENTRYPOINT] = resolved.read_bytes()
    return measure_image_bytes(load_image_files(overrides=merged))


@dataclass(frozen=True)
class AttestationDocument:
    """Hardware-signed statement binding enclave code measurement and public key."""

    measurement: bytes  # 32-byte SHA-256 over manifest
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
        stage_dir: tempfile.TemporaryDirectory[str],
        measurement: bytes,
        enclave_public_key: bytes,
        vendor: MockHardwareVendor,
        debug: bool,
    ):
        self._proc = proc
        self._stage_dir = stage_dir
        self._measurement = measurement
        self._enclave_public_key = enclave_public_key
        self._vendor = vendor
        self._debug = debug
        self._closed = False

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def measurement(self) -> bytes:
        return self._measurement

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
            self._stage_dir.cleanup()

    def __enter__(self) -> "EnclaveHandle":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class HardwareLauncher:
    """Stages measured enclave image bytes into a private temp dir and launches with ``python -I``."""

    def __init__(self, vendor: MockHardwareVendor):
        self._vendor = vendor

    def launch(
        self,
        enclave_path: Path = GENUINE_ENCLAVE_PATH,
        debug: bool = False,
        overrides: Mapping[str, bytes] | None = None,
    ) -> EnclaveHandle:
        merged_overrides = dict(overrides or {})
        resolved = Path(enclave_path).resolve()
        if resolved != GENUINE_ENCLAVE_PATH.resolve() and ENCLAVE_ENTRYPOINT not in merged_overrides:
            merged_overrides[ENCLAVE_ENTRYPOINT] = resolved.read_bytes()

        files = load_image_files(overrides=merged_overrides)
        measurement = measure_image_bytes(files)

        stage_dir = tempfile.TemporaryDirectory(prefix="ppml_hr_enclave_")
        stage_root = Path(stage_dir.name)
        try:
            for rel_path, content in files.items():
                dest = stage_root / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)

            entry = stage_root / ENCLAVE_ENTRYPOINT
            proc = subprocess.Popen(
                [sys.executable, "-I", str(entry)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(stage_root),
            )
            assert proc.stdout is not None
            ready_line = proc.stdout.readline()
            if not ready_line:
                stderr = proc.stderr.read() if proc.stderr else ""
                proc.kill()
                proc.wait(timeout=5)
                raise RuntimeError(f"enclave failed to start: {stderr!r}")
            ready = json.loads(ready_line)
            if ready.get("type") != "ready":
                proc.kill()
                proc.wait(timeout=5)
                raise RuntimeError(f"unexpected enclave handshake: {ready!r}")
            enclave_pk = bytes.fromhex(ready["public_key"])
            return EnclaveHandle(
                proc=proc,
                stage_dir=stage_dir,
                measurement=measurement,
                enclave_public_key=enclave_pk,
                vendor=self._vendor,
                debug=debug,
            )
        except Exception:
            stage_dir.cleanup()
            raise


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
