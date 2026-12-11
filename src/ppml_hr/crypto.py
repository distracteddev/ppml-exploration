"""Cryptographic building blocks for secure aggregation.

* X25519 key agreement + HKDF  -> shared 32-byte keys between pairs of devices
* AES-256-CTR keystream        -> pseudorandom masks (a PRG) expanded from a seed
* AES-256-GCM                  -> device-to-device encryption of secret shares,
                                  relayed through the server, which cannot read them
* Shamir secret sharing        -> lets surviving devices help remove the masks of
                                  devices that dropped out mid-round

Everything here uses the ``cryptography`` package; nothing is home-rolled
except Shamir sharing, which is a few lines of modular arithmetic.
"""

from __future__ import annotations

import os
import secrets

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

# --- Key agreement ---------------------------------------------------------


def new_keypair() -> X25519PrivateKey:
    return X25519PrivateKey.generate()


def private_bytes(sk: X25519PrivateKey) -> bytes:
    return sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


def public_bytes(sk: X25519PrivateKey) -> bytes:
    return sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def agree(sk: X25519PrivateKey | bytes, peer_public: bytes, purpose: bytes) -> bytes:
    """Derive a 32-byte key shared with the holder of ``peer_public``."""
    if isinstance(sk, bytes):
        sk = X25519PrivateKey.from_private_bytes(sk)
    shared = sk.exchange(X25519PublicKey.from_public_bytes(peer_public))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"ppml-hr/" + purpose).derive(shared)


# --- PRG -------------------------------------------------------------------


def prg_uint64(seed: bytes, n: int) -> np.ndarray:
    """Expand a 32-byte seed into ``n`` pseudorandom uint64 values (AES-CTR)."""
    enc = Cipher(algorithms.AES(seed), modes.CTR(b"\x00" * 16)).encryptor()
    stream = enc.update(b"\x00" * (8 * n)) + enc.finalize()
    return np.frombuffer(stream, dtype="<u8").astype(np.uint64)


# --- Authenticated encryption ---------------------------------------------


def seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def open_sealed(key: bytes, blob: bytes, aad: bytes) -> bytes:
    return AESGCM(key).decrypt(blob[:12], blob[12:], aad)


# --- Shamir secret sharing over GF(p), p = 2^521 - 1 (a Mersenne prime) -----

SHAMIR_PRIME = 2**521 - 1


def shamir_split(secret: bytes, xs: list[int], threshold: int) -> dict[int, int]:
    """Split ``secret`` into shares at the points ``xs``; any ``threshold`` recover it."""
    if not 1 <= threshold <= len(xs):
        raise ValueError("threshold must be between 1 and the number of shares")
    if any(x <= 0 for x in xs):
        raise ValueError("share points must be positive")
    s = int.from_bytes(secret, "big")
    coeffs = [s] + [secrets.randbelow(SHAMIR_PRIME) for _ in range(threshold - 1)]
    shares = {}
    for x in xs:
        acc = 0
        for c in reversed(coeffs):  # Horner's rule
            acc = (acc * x + c) % SHAMIR_PRIME
        shares[x] = acc
    return shares


def shamir_combine(shares: dict[int, int], length: int = 32) -> bytes:
    """Lagrange-interpolate the polynomial at 0. Needs at least ``threshold`` shares."""
    p = SHAMIR_PRIME
    secret = 0
    for xi, yi in shares.items():
        num, den = 1, 1
        for xj in shares:
            if xj != xi:
                num = num * (-xj) % p
                den = den * (xi - xj) % p
        secret = (secret + yi * num * pow(den, -1, p)) % p
    if secret >= 1 << (8 * length):
        raise ValueError("not enough valid shares to reconstruct the secret")
    return secret.to_bytes(length, "big")
