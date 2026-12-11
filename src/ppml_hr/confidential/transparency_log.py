"""Build-time transparency log of audited enclave measurements.

Devices and KMS pin this allowlist (representing a reproducible-build
transparency log such as Sigstore / Rekor or a published Nitro PCR0 value).
"""

from __future__ import annotations

# SHA-256 of the audited src/ppml_hr/confidential/enclave.py image.
GENUINE_ENCLAVE_MEASUREMENT_HEX = (
    "9204a503d254e59ced077b7dd9167d444014e2eb45542a00ad22be5bb9e2049f"
)

TRUSTED_MEASUREMENTS: frozenset[bytes] = frozenset(
    {bytes.fromhex(GENUINE_ENCLAVE_MEASUREMENT_HEX)}
)
