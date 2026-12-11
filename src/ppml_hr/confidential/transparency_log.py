"""Build-time transparency log of audited enclave image measurements.

Devices and KMS pin this allowlist (representing a reproducible-build
transparency log such as Sigstore / Rekor or published Nitro PCR0-2 values).
"""

from __future__ import annotations

# SHA-256 over sorted (relative_path, file_sha256) pairs of ENCLAVE_IMAGE_MANIFEST.
GENUINE_ENCLAVE_MEASUREMENT_HEX = (
    "4d9801be5e890b83eb1682c60f9d389d8b27dd254f448de6683ae12b6002eb4f"
)

TRUSTED_MEASUREMENTS: frozenset[bytes] = frozenset(
    {bytes.fromhex(GENUINE_ENCLAVE_MEASUREMENT_HEX)}
)
