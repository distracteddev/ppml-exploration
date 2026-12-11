"""Mock Key Management Service (KMS) with attestation-gated key release.

Simulates AWS KMS + Nitro Enclave IAM condition keys (e.g.
``kms:RecipientAttestation:PCR0``):

- Holds a 256-bit data encryption key used by the enclave to seal pooled
  datasets at rest.
- Only releases the data key when presented with a valid hardware-signed
  attestation whose measurement is in ``approved_measurements``, ``debug`` is
  ``False``, timestamp is fresh, and nonce matches a single-use challenge
  issued by KMS.
- Wraps (encrypts) the data key directly to ``attestation.enclave_public_key``
  so the untrusted host relaying the response cannot read it.
"""

from __future__ import annotations

import os
from typing import Iterable

from . import hpke
from .attestation import AttestationDocument, AttestationError, verify_attestation

KMS_KEY_PURPOSE = "kms-data-key-release"


class MockKMS:
    """Attestation-gated key release service."""

    def __init__(
        self,
        vendor_public_key: bytes,
        approved_measurements: Iterable[bytes],
        data_key: bytes | None = None,
    ):
        self._vendor_pk = vendor_public_key
        self._approved = frozenset(approved_measurements)
        self._data_key = os.urandom(32) if data_key is None else bytes(data_key)
        if len(self._data_key) != 32:
            raise ValueError("data_key must be 32 bytes")
        self._challenges: set[bytes] = set()

    def issue_challenge(self) -> bytes:
        """Issue a fresh single-use nonce for an enclave key-release request."""
        nonce = os.urandom(32)
        self._challenges.add(nonce)
        return nonce

    def release_key(
        self,
        attestation: AttestationDocument,
        challenge_nonce: bytes,
        now: float | None = None,
    ) -> bytes:
        """Verify attestation and return the data key encrypted to the enclave's public key."""
        if challenge_nonce not in self._challenges:
            raise AttestationError("unknown or already-consumed KMS challenge nonce")
        self._challenges.remove(challenge_nonce)

        verify_attestation(
            attestation,
            expected_nonce=challenge_nonce,
            vendor_public_key=self._vendor_pk,
            trusted_measurements=self._approved,
            now=now,
        )
        aad = hpke.make_aad("kms", attestation.measurement, KMS_KEY_PURPOSE)
        return hpke.seal_to_enclave(attestation.enclave_public_key, self._data_key, aad)
