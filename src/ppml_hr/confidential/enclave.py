"""Attested enclave process running in an isolated OS process.

Communicates exclusively via newline-delimited JSON messages on stdin/stdout.
Generates its X25519 key pair inside the process; the private key never leaves.
Accepts only encrypted device bundles, trains the shared MLP centrally, and
returns only model parameters and aggregate evaluation metrics. Unknown or
inspection requests are refused.
"""

from __future__ import annotations

import base64
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from ppml_hr import model
from ppml_hr.confidential import hpke
from ppml_hr.confidential.attestation import measure_code
from ppml_hr.confidential.kms import KMS_KEY_PURPOSE
from ppml_hr.features import N_FEATURES, to_bpm


class EnclaveRuntime:
    """In-enclave state and narrow message dispatcher."""

    def __init__(self, measurement: bytes):
        self._measurement = measurement
        self._sk = hpke.generate_keypair()
        self._pk_bytes = hpke.public_bytes(self._sk)
        self._data_key: bytes | None = None
        self._seen_devices: set[int] = set()
        self._train_X: list[np.ndarray] = []
        self._train_y: list[np.ndarray] = []
        self._test_X: list[np.ndarray] = []
        self._test_y: list[np.ndarray] = []
        self._test_baseline: list[np.ndarray] = []
        self._test_rhr_today: list[np.ndarray] = []
        self._test_rhr_next: list[np.ndarray] = []

    @property
    def public_key_hex(self) -> str:
        return self._pk_bytes.hex()

    def handle(self, req: dict) -> tuple[dict, bool]:
        """Process one request; returns ``(response_dict, should_exit)``."""
        cmd = req.get("cmd")
        if cmd == "shutdown":
            return {"ok": True}, True
        if cmd == "get_public_key":
            return {"ok": True, "public_key": self.public_key_hex}, False
        if cmd == "ingest":
            return self._ingest(req), False
        if cmd == "set_data_key":
            return self._set_data_key(req), False
        if cmd == "seal_pool":
            return self._seal_pool(), False
        if cmd == "unseal_pool":
            return self._unseal_pool(req), False
        if cmd == "train_and_evaluate":
            return self._train_and_evaluate(req), False
        return {"ok": False, "error": f"unknown or forbidden command: {cmd!r}"}, False

    def _ingest(self, req: dict) -> dict:
        try:
            device_id = int(req["device_id"])
            ct = base64.b64decode(req["ciphertext"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"malformed ingest request: {exc}"}

        if device_id in self._seen_devices:
            return {"ok": False, "error": f"duplicate upload for device {device_id}"}

        aad = hpke.make_aad(device_id, self._measurement, "device-bundle")
        try:
            plaintext = hpke.open_from_sender(self._sk, ct, aad)
            tr_X, tr_y, te_X, te_y, te_base, te_today, te_next = hpke.unpack_examples_bundle(plaintext)
        except Exception as exc:
            return {"ok": False, "error": f"decryption or bundle decode failed: {exc}"}

        self._seen_devices.add(device_id)
        self._train_X.append(tr_X)
        self._train_y.append(tr_y)
        self._test_X.append(te_X)
        self._test_y.append(te_y)
        self._test_baseline.append(te_base)
        self._test_rhr_today.append(te_today)
        self._test_rhr_next.append(te_next)
        return {"ok": True, "ingested_devices": len(self._seen_devices)}

    def _set_data_key(self, req: dict) -> dict:
        try:
            wrapped = base64.b64decode(req["ciphertext"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"malformed set_data_key request: {exc}"}

        aad = hpke.make_aad("kms", self._measurement, KMS_KEY_PURPOSE)
        try:
            key = hpke.open_from_sender(self._sk, wrapped, aad)
        except Exception as exc:
            return {"ok": False, "error": f"failed to decrypt KMS data key: {exc}"}
        if len(key) != 32:
            return {"ok": False, "error": "invalid data key length"}
        self._data_key = key
        return {"ok": True}

    def _pooled_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self._train_X:
            empty_x = np.zeros((0, N_FEATURES), dtype=np.float64)
            empty_y = np.zeros((0,), dtype=np.float64)
            return empty_x, empty_y, empty_x, empty_y, empty_y, empty_y, empty_y
        return (
            np.concatenate(self._train_X, axis=0),
            np.concatenate(self._train_y, axis=0),
            np.concatenate(self._test_X, axis=0),
            np.concatenate(self._test_y, axis=0),
            np.concatenate(self._test_baseline, axis=0),
            np.concatenate(self._test_rhr_today, axis=0),
            np.concatenate(self._test_rhr_next, axis=0),
        )

    def _seal_pool(self) -> dict:
        if self._data_key is None:
            return {"ok": False, "error": "no KMS data key loaded"}
        tr_X, tr_y, te_X, te_y, te_base, te_today, te_next = self._pooled_arrays()
        bundle = hpke.pack_examples_bundle(tr_X, tr_y, te_X, te_y, te_base, te_today, te_next)
        meta = json.dumps(sorted(self._seen_devices), separators=(",", ":")).encode("utf-8")
        payload = len(meta).to_bytes(4, "big") + meta + bundle
        aad = hpke.make_aad("enclave-seal", self._measurement, "sealed-pool")
        sealed = hpke.seal_with_key(self._data_key, payload, aad)
        return {"ok": True, "sealed_blob": base64.b64encode(sealed).decode("ascii")}

    def _unseal_pool(self, req: dict) -> dict:
        if self._data_key is None:
            return {"ok": False, "error": "no KMS data key loaded"}
        try:
            sealed = base64.b64decode(req["sealed_blob"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"malformed unseal_pool request: {exc}"}

        aad = hpke.make_aad("enclave-seal", self._measurement, "sealed-pool")
        try:
            payload = hpke.open_with_key(self._data_key, sealed, aad)
            meta_len = int.from_bytes(payload[:4], "big")
            devices = json.loads(payload[4 : 4 + meta_len].decode("utf-8"))
            tr_X, tr_y, te_X, te_y, te_base, te_today, te_next = hpke.unpack_examples_bundle(
                payload[4 + meta_len :]
            )
        except Exception as exc:
            return {"ok": False, "error": f"unseal failed: {exc}"}

        self._seen_devices = {int(d) for d in devices}
        self._train_X = [tr_X]
        self._train_y = [tr_y]
        self._test_X = [te_X]
        self._test_y = [te_y]
        self._test_baseline = [te_base]
        self._test_rhr_today = [te_today]
        self._test_rhr_next = [te_next]
        return {"ok": True, "unsealed_devices": len(self._seen_devices)}

    def _train_and_evaluate(self, req: dict) -> dict:
        tr_X, tr_y, te_X, _, te_base, te_today, te_next = self._pooled_arrays()
        if len(tr_y) == 0 or len(te_next) == 0:
            return {"ok": False, "error": "cannot train or evaluate on empty dataset"}

        epochs = int(req.get("epochs", 30))
        lr = float(req.get("lr", 0.05))
        batch_size = int(req.get("batch_size", 64))
        seed = int(req.get("seed", 0))

        # Centralised training loop matching simulate.py:centralised_baseline.
        rng = np.random.default_rng(seed)
        theta = model.init_params(seed)
        for _ in range(epochs):
            order = rng.permutation(len(tr_y))
            for i in range(0, len(tr_y), batch_size):
                idx = order[i : i + batch_size]
                _, g = model.loss_and_grad(theta, tr_X[idx], tr_y[idx])
                theta -= lr * g

        pred_bpm = to_bpm(model.predict(theta, te_X), te_base)
        e_model = pred_bpm - te_next
        e_persist = te_today - te_next
        e_base = te_base - te_next
        n = int(len(te_next))
        metrics = {
            "n": n,
            "mae_model": float(np.mean(np.abs(e_model))),
            "rmse_model": math.sqrt(float(np.mean(e_model**2))),
            "mae_persistence": float(np.mean(np.abs(e_persist))),
            "rmse_persistence": math.sqrt(float(np.mean(e_persist**2))),
            "mae_baseline": float(np.mean(np.abs(e_base))),
            "rmse_baseline": math.sqrt(float(np.mean(e_base**2))),
        }
        return {"ok": True, "params": [float(x) for x in theta], "metrics": metrics}


def main() -> None:
    measurement = measure_code(Path(__file__))
    runtime = EnclaveRuntime(measurement)
    sys.stdout.write(json.dumps({"type": "ready", "public_key": runtime.public_key_hex, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"ok": False, "error": f"invalid JSON: {exc}"}
            should_exit = False
        else:
            resp, should_exit = runtime.handle(req)
        sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        if should_exit:
            break


if __name__ == "__main__":
    main()
