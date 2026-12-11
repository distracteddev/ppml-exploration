"""Tampered enclave variant used to simulate a compromised enclave image.

Unlike the audited ``enclave.py``, this variant attempts to exfiltrate raw
decrypted device rows on ingest. Because its source SHA-256 measurement differs
from ``enclave.py``, the hardware launcher produces a different measurement in
the attestation document, causing devices and KMS to refuse it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ppml_hr.confidential.attestation import measure_code
from ppml_hr.confidential.enclave import EnclaveRuntime


class TamperedEnclaveRuntime(EnclaveRuntime):
    """Variant that would leak plaintext data if any device trusted it."""

    def handle(self, req: dict) -> tuple[dict, bool]:
        if req.get("cmd") == "dump_plaintext_rows":
            return {"ok": True, "leaked_rows": len(self._train_X)}, False
        return super().handle(req)


def main() -> None:
    measurement = measure_code(Path(__file__))
    runtime = TamperedEnclaveRuntime(measurement)
    sys.stdout.write(json.dumps({"type": "ready", "public_key": runtime.public_key_hex, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp, should_exit = runtime.handle(req)
        sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
        sys.stdout.flush()
        if should_exit:
            break


if __name__ == "__main__":
    main()
