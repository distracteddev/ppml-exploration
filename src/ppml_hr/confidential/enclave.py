"""Isolated enclave process entrypoint.

Executed under ``python -I`` inside a private temporary directory containing
only the measured manifest files. Reconstructs ``sys.path`` strictly from the
staged image root plus the Python interpreter's stdlib/site-packages, measures
its own staged manifest, and runs the narrow JSON-lines stdio loop.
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
    filtered = []
    for p in sys.path:
        if not p:
            continue
        rp = Path(p).resolve()
        if any(rp == pref or rp.is_relative_to(pref) for pref in allowed_prefixes):
            filtered.append(p)
    sys.path[:] = [str(image_root), *filtered]
    return image_root


_IMAGE_ROOT = _configure_isolated_sys_path()

from ppml_hr.confidential.attestation import load_image_files, measure_image_bytes  # noqa: E402
from ppml_hr.confidential.enclave_runtime import MIN_DEVICES, EnclaveRuntime  # noqa: E402


def run_stdio_loop(runtime_cls: type[EnclaveRuntime] = EnclaveRuntime) -> None:
    measurement = measure_image_bytes(load_image_files(root=_IMAGE_ROOT))
    runtime = runtime_cls(measurement)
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
    run_stdio_loop()
