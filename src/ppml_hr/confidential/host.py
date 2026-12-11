"""Untrusted host / service operator mediating between devices, KMS, and enclave.

The host launches the enclave process, relays attestation documents, stores
device ciphertexts, forwards them into the enclave over the narrow pipe, relays
KMS challenges/wrapped keys, and publishes the resulting model and aggregate
metrics. Every byte it handles is recorded in ``Transcript``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from .attestation import AttestationDocument, EnclaveHandle, GENUINE_ENCLAVE_PATH, HardwareLauncher
from .kms import MockKMS


@dataclass
class Transcript:
    """Everything the host operator handles and sees, recorded as raw byte strings."""

    entries: list[tuple[str, str, bytes]] = field(default_factory=list)

    def record(self, stage: str, actor: str, payload: bytes) -> None:
        self.entries.append((stage, actor, bytes(payload)))


@dataclass(frozen=True)
class ConfidentialEvalResult:
    n: int
    mae_model: float
    mae_persistence: float
    mae_baseline: float
    rmse_model: float
    rmse_persistence: float
    rmse_baseline: float


class ConfidentialHost:
    """Untrusted operator coordinating the enclave without plaintext access."""

    def __init__(self, launcher: HardwareLauncher, kms: MockKMS | None = None):
        self._launcher = launcher
        self._kms = kms
        self._enclave: EnclaveHandle | None = None
        self.transcript = Transcript()
        self.stored_ciphertexts: dict[int, bytes] = {}
        self.sealed_pool: bytes | None = None
        self.params: np.ndarray | None = None
        self.metrics: ConfidentialEvalResult | None = None

    @property
    def enclave(self) -> EnclaveHandle:
        if self._enclave is None:
            raise RuntimeError("no enclave is currently running")
        return self._enclave

    def launch_enclave(
        self,
        enclave_path: Path = GENUINE_ENCLAVE_PATH,
        debug: bool = False,
        overrides: Mapping[str, bytes] | None = None,
    ) -> EnclaveHandle:
        """Start the enclave OS process and obtain its host-side handle."""
        if self._enclave is not None:
            self._enclave.close()
        self._enclave = self._launcher.launch(
            enclave_path=enclave_path,
            debug=debug,
            overrides=overrides,
        )
        return self._enclave

    def request_attestation(self, nonce: bytes, requester: str = "device") -> AttestationDocument:
        """Relay an attestation request to the hardware platform and log the response."""
        doc = self.enclave.get_attestation(nonce)
        self.transcript.record("attestation", requester, doc.to_bytes())
        return doc

    def receive_upload(self, device_id: int, ciphertext: bytes) -> dict:
        """Store a device's ciphertext and forward it into the enclave."""
        self.transcript.record("device_upload", f"device:{device_id}", ciphertext)
        self.stored_ciphertexts[device_id] = ciphertext
        resp = self.enclave.request({
            "cmd": "ingest",
            "device_id": device_id,
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        })
        if not resp.get("ok"):
            raise RuntimeError(f"enclave rejected upload from device {device_id}: {resp.get('error')}")
        return resp

    def provision_kms_key(self) -> None:
        """Relay a KMS challenge, attestation, and wrapped data key into the enclave."""
        if self._kms is None:
            raise RuntimeError("host has no KMS configured")
        challenge = self._kms.issue_challenge()
        self.transcript.record("kms_challenge", "kms", challenge)
        att = self.request_attestation(challenge, requester="kms")
        wrapped = self._kms.release_key(att, challenge)
        self.transcript.record("kms_key_release", "kms", wrapped)
        resp = self.enclave.request({
            "cmd": "set_data_key",
            "ciphertext": base64.b64encode(wrapped).decode("ascii"),
        })
        if not resp.get("ok"):
            raise RuntimeError(f"enclave rejected KMS data key: {resp.get('error')}")

    def seal_pool_at_rest(self) -> bytes:
        """Ask the enclave to seal its pooled dataset with the KMS key and store the blob."""
        resp = self.enclave.request({"cmd": "seal_pool"})
        if not resp.get("ok"):
            raise RuntimeError(f"enclave failed to seal pool: {resp.get('error')}")
        blob = base64.b64decode(resp["sealed_blob"])
        self.sealed_pool = blob
        self.transcript.record("sealed_pool", "enclave", blob)
        return blob

    def unseal_pool_in_enclave(self, sealed_blob: bytes | None = None) -> dict:
        """Send a previously sealed blob back to an enclave process to unseal."""
        blob = self.sealed_pool if sealed_blob is None else sealed_blob
        if blob is None:
            raise RuntimeError("no sealed pool available")
        resp = self.enclave.request({
            "cmd": "unseal_pool",
            "sealed_blob": base64.b64encode(blob).decode("ascii"),
        })
        if not resp.get("ok"):
            raise RuntimeError(f"enclave failed to unseal pool: {resp.get('error')}")
        return resp

    def train_and_publish(
        self,
        epochs: int = 30,
        lr: float = 0.05,
        batch_size: int = 64,
        seed: int = 0,
    ) -> tuple[np.ndarray, ConfidentialEvalResult]:
        """Run central training & evaluation inside the enclave and publish outputs."""
        resp = self.enclave.request({
            "cmd": "train_and_evaluate",
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "seed": seed,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"enclave training failed: {resp.get('error')}")
        self.params = np.asarray(resp["params"], dtype=np.float64)
        m = resp["metrics"]
        self.metrics = ConfidentialEvalResult(
            n=int(m["n"]),
            mae_model=float(m["mae_model"]),
            mae_persistence=float(m["mae_persistence"]),
            mae_baseline=float(m["mae_baseline"]),
            rmse_model=float(m["rmse_model"]),
            rmse_persistence=float(m["rmse_persistence"]),
            rmse_baseline=float(m["rmse_baseline"]),
        )
        published_bytes = json.dumps(
            {"params": resp["params"], "metrics": m},
            separators=(",", ":"),
        ).encode("utf-8")
        self.transcript.record("published_model", "enclave", published_bytes)
        return self.params, self.metrics

    def shutdown_enclave(self) -> None:
        if self._enclave is not None:
            self._enclave.close()
            self._enclave = None
