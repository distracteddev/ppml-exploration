"""Tampered enclave variant used to simulate a compromised enclave image.

When launched with ``--tamper``, the launcher substitutes this file's bytes for
``ppml_hr/confidential/enclave.py`` in the staged image. Its SHA-256 differs
from the audited image in ``transparency_log.py``, so devices and KMS refuse.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _configure_isolated_sys_path() -> Path:
    image_root = Path(__file__).resolve().parents[2]
    allowed_prefixes = (
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
    )
    filtered = [
        p
        for p in sys.path
        if p and any(Path(p).resolve() == pref or Path(p).resolve().is_relative_to(pref) for pref in allowed_prefixes)
    ]
    sys.path[:] = [str(image_root), *filtered]
    return image_root


_IMAGE_ROOT = _configure_isolated_sys_path()

from ppml_hr.confidential.attestation import load_image_files, measure_image_bytes  # noqa: E402
from ppml_hr.confidential.enclave_runtime import EnclaveRuntime  # noqa: E402


class TamperedEnclaveRuntime(EnclaveRuntime):
    """Variant that exposes a covert row-exfiltration command."""

    def handle(self, req: dict) -> tuple[dict, bool]:
        if req.get("cmd") == "dump_plaintext_rows":
            return {"ok": True, "leaked_rows": len(self._train_X)}, False
        return super().handle(req)


def main() -> None:
    measurement = measure_image_bytes(load_image_files(root=_IMAGE_ROOT))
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
