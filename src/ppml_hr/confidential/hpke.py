"""HPKE-style encryption to an attested enclave and at-rest sealing.

Uses ephemeral-static X25519 key agreement + HKDF-SHA256 + AES-256-GCM from
``cryptography``. Every ciphertext binds explicit Associated Authenticated Data
(AAD) encoding ``(device_id, measurement, purpose)`` so ciphertexts cannot be
replayed across devices, enclave code versions, or protocol purposes.
"""

from __future__ import annotations

import os
import struct
import zlib

import numpy as np

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

_KEY_LEN = 32
_NONCE_LEN = 12
_TAG_LEN = 16
_SUITE_INFO = b"ppml-hr-cc/hpke-x25519-hkdf-sha256-aes256gcm/v1"


def generate_keypair() -> X25519PrivateKey:
    """Generate a fresh X25519 private key."""
    return X25519PrivateKey.generate()


def public_bytes(sk: X25519PrivateKey) -> bytes:
    """Return the 32-byte raw X25519 public key for ``sk``."""
    return sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def private_bytes(sk: X25519PrivateKey) -> bytes:
    """Return the 32-byte raw X25519 private key for ``sk``."""
    return sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


def make_aad(device_id: int | str, measurement: bytes, purpose: str) -> bytes:
    """Build length-prefixed AAD binding device identity, enclave measurement, and purpose."""
    dev_b = str(device_id).encode("utf-8")
    purp_b = purpose.encode("utf-8")
    return (
        b"ppml-hr-cc-aad-v1"
        + struct.pack(">III", len(dev_b), len(measurement), len(purp_b))
        + dev_b
        + measurement
        + purp_b
    )


def _derive_aead_key(shared_secret: bytes, epk_bytes: bytes, recipient_pk_bytes: bytes) -> bytes:
    info = _SUITE_INFO + epk_bytes + recipient_pk_bytes
    return HKDF(algorithm=hashes.SHA256(), length=_KEY_LEN, salt=None, info=info).derive(shared_secret)


def seal_to_enclave(recipient_pk: bytes, plaintext: bytes, aad: bytes) -> bytes:
    """Encrypt ``plaintext`` to ``recipient_pk`` (32-byte raw X25519) with AAD."""
    if len(recipient_pk) != _KEY_LEN:
        raise ValueError(f"expected {_KEY_LEN}-byte X25519 public key, got {len(recipient_pk)}")
    eph_sk = X25519PrivateKey.generate()
    epk_bytes = public_bytes(eph_sk)
    shared = eph_sk.exchange(X25519PublicKey.from_public_bytes(recipient_pk))
    key = _derive_aead_key(shared, epk_bytes, recipient_pk)
    nonce = os.urandom(_NONCE_LEN)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return epk_bytes + nonce + ct


def open_from_sender(recipient_sk: X25519PrivateKey, blob: bytes, aad: bytes) -> bytes:
    """Decrypt a blob produced by ``seal_to_enclave`` using ``recipient_sk`` and ``aad``."""
    min_len = _KEY_LEN + _NONCE_LEN + _TAG_LEN
    if len(blob) < min_len:
        raise ValueError("ciphertext too short")
    epk_bytes = blob[:_KEY_LEN]
    nonce = blob[_KEY_LEN : _KEY_LEN + _NONCE_LEN]
    ct = blob[_KEY_LEN + _NONCE_LEN :]
    recipient_pk = public_bytes(recipient_sk)
    shared = recipient_sk.exchange(X25519PublicKey.from_public_bytes(epk_bytes))
    key = _derive_aead_key(shared, epk_bytes, recipient_pk)
    return AESGCM(key).decrypt(nonce, ct, aad)


def seal_with_key(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    """Symmetric AES-256-GCM seal for enclave data-at-rest using a KMS data key."""
    if len(key) != _KEY_LEN:
        raise ValueError(f"expected {_KEY_LEN}-byte AES-256 key, got {len(key)}")
    nonce = os.urandom(_NONCE_LEN)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def open_with_key(key: bytes, blob: bytes, aad: bytes) -> bytes:
    """Symmetric AES-256-GCM unseal matching ``seal_with_key``."""
    if len(blob) < _NONCE_LEN + _TAG_LEN:
        raise ValueError("sealed blob too short")
    return AESGCM(key).decrypt(blob[:_NONCE_LEN], blob[_NONCE_LEN:], aad)


def pack_examples_bundle(
    train_X: np.ndarray,
    train_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    test_baseline: np.ndarray,
    test_rhr_today: np.ndarray,
    test_rhr_next: np.ndarray,
) -> bytes:
    """Serialize train/test arrays into a compact, pickle-free binary payload."""
    train_X = np.ascontiguousarray(train_X, dtype="<f8")
    train_y = np.ascontiguousarray(train_y, dtype="<f8")
    test_X = np.ascontiguousarray(test_X, dtype="<f8")
    test_y = np.ascontiguousarray(test_y, dtype="<f8")
    test_baseline = np.ascontiguousarray(test_baseline, dtype="<f8")
    test_rhr_today = np.ascontiguousarray(test_rhr_today, dtype="<f8")
    test_rhr_next = np.ascontiguousarray(test_rhr_next, dtype="<f8")
    n_train = len(train_y)
    n_test = len(test_y)
    n_features = train_X.shape[1] if n_train > 0 else test_X.shape[1]
    header = struct.pack(">III", n_train, n_test, n_features)
    raw = b"".join([
        header,
        train_X.tobytes(),
        train_y.tobytes(),
        test_X.tobytes(),
        test_y.tobytes(),
        test_baseline.tobytes(),
        test_rhr_today.tobytes(),
        test_rhr_next.tobytes(),
    ])
    return zlib.compress(raw)


def unpack_examples_bundle(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deserialize a payload created by ``pack_examples_bundle``."""
    raw = zlib.decompress(blob)
    if len(raw) < 12:
        raise ValueError("bundle header truncated")
    n_train, n_test, n_features = struct.unpack(">III", raw[:12])
    expected_bytes = 12 + 8 * (n_train * (n_features + 1) + n_test * (n_features + 4))
    if len(raw) != expected_bytes:
        raise ValueError(f"bundle length mismatch: expected {expected_bytes}, got {len(raw)}")

    off = 12

    def take(count: int, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        nbytes = 8 * count
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).reshape(shape).astype(np.float64, copy=True)
        off += nbytes
        return arr

    train_X = take(n_train * n_features, (n_train, n_features))
    train_y = take(n_train, (n_train,))
    test_X = take(n_test * n_features, (n_test, n_features))
    test_y = take(n_test, (n_test,))
    test_baseline = take(n_test, (n_test,))
    test_rhr_today = take(n_test, (n_test,))
    test_rhr_next = take(n_test, (n_test,))
    return train_X, train_y, test_X, test_y, test_baseline, test_rhr_today, test_rhr_next
