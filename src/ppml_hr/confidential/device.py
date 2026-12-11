"""Wearable / phone client for confidential-computing training.

Builds local features with a temporal 80/20 split (matching ``ppml_hr.client``),
verifies a fresh hardware attestation from the enclave before encrypting and
uploading its bundle, and runs inference locally with the published model.
"""

from __future__ import annotations

import os
from typing import Callable, Iterable

import numpy as np

from ppml_hr import model
from ppml_hr.data import UserData
from ppml_hr.features import Examples, build_examples, to_bpm

from . import hpke
from .attestation import AttestationDocument, verify_attestation
from .transparency_log import TRUSTED_MEASUREMENTS


class ConfidentialDevice:
    """Client device that only sends data to an attested, allowlisted enclave."""

    def __init__(
        self,
        user: UserData,
        trusted_vendor_pk: bytes,
        trusted_measurements: Iterable[bytes] | None = None,
        test_fraction: float = 0.2,
    ):
        self.id = user.user_id
        ex = build_examples(user)
        cut = int(len(ex) * (1 - test_fraction))
        # Temporal split: train on the past, evaluate on the most recent days.
        self.__train: Examples = ex.subset(np.arange(len(ex)) < cut)
        self.__test: Examples = ex.subset(np.arange(len(ex)) >= cut)
        self.trusted_vendor_pk = trusted_vendor_pk
        self.trusted_measurements = frozenset(
            TRUSTED_MEASUREMENTS if trusted_measurements is None else trusted_measurements
        )

    def encrypt_bundle(self, get_attestation: Callable[[bytes], AttestationDocument]) -> bytes:
        """Fetch and verify attestation with a fresh nonce, then encrypt local examples."""
        nonce = os.urandom(32)
        att = get_attestation(nonce)
        verify_attestation(
            att,
            expected_nonce=nonce,
            vendor_public_key=self.trusted_vendor_pk,
            trusted_measurements=self.trusted_measurements,
        )
        payload = hpke.pack_examples_bundle(
            self.__train.X,
            self.__train.y,
            self.__test.X,
            self.__test.y,
            self.__test.baseline,
            self.__test.rhr_today,
            self.__test.rhr_next,
        )
        aad = hpke.make_aad(self.id, att.measurement, "device-bundle")
        return hpke.seal_to_enclave(att.enclave_public_key, payload, aad)

    def predict_next_rhr(self, params: np.ndarray) -> np.ndarray:
        """Run inference locally on device using the published model parameters."""
        return to_bpm(model.predict(params, self.__test.X), self.__test.baseline)

    def local_mae(self, params: np.ndarray) -> float:
        """Evaluate published model locally on the device's held-out days."""
        if len(self.__test) == 0:
            return float("nan")
        pred = self.predict_next_rhr(params)
        return float(np.mean(np.abs(pred - self.__test.rhr_next)))
