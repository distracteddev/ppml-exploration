"""Secure aggregation: the server learns the *sum* of the devices' vectors and nothing else.

This follows the semi-honest protocol of Bonawitz et al., "Practical Secure
Aggregation for Privacy-Preserving Machine Learning" (CCS 2017), including
recovery from devices that drop out partway through a round.

Vectors are encoded as fixed-point integers mod 2^64 (numpy ``uint64``
arithmetic wraps, which is exactly the modular arithmetic we want).

Round structure (each step is one message from each device to the server):

0. **Advertise keys.** Each device makes two X25519 key pairs: ``c`` (to encrypt
   messages to other devices) and ``s`` (to agree on pairwise masks). It sends
   both public keys. The server forwards the list to everyone.
1. **Share keys.** Each device picks a random self-mask seed ``b`` and
   Shamir-shares both ``b`` and its ``s`` private key among all devices
   (threshold ``t``). Each share is encrypted to its recipient with a key only
   the two devices share; the server only routes ciphertexts.
2. **Masked input.** Device ``u`` sends
   ``y_u = x_u + PRG(b_u) + sum_{v>u} PRG(s_uv) - sum_{v<u} PRG(s_uv)``.
   The pairwise masks cancel in the sum; on its own, ``y_u`` is uniformly
   random to anyone who lacks both ``b_u`` and ``u``'s pairwise seeds.
3. **Unmask.** The server announces who sent a masked input. For each device
   that *did*, survivors reveal their share of its ``b``; for each device that
   *dropped*, they reveal their share of its ``s`` key so its pairwise masks
   can be removed. A device never reveals both kinds of share for the same
   peer: that is what stops a server from falsely claiming "``u`` dropped" to
   unmask ``u``'s individual input.

Security holds against an honest-but-curious server colluding with fewer than
``t`` devices. See the README's threat model for what this does *not* cover.
"""

from __future__ import annotations

import secrets
import struct
from dataclasses import dataclass, field

import numpy as np

from . import crypto

FIXED_POINT_SCALE = 2**24  # ~6e-8 resolution; |sum| must stay below 2^63 / 2^24 ~ 5e11


def encode(x: np.ndarray, scale: int = FIXED_POINT_SCALE) -> np.ndarray:
    q = np.round(np.asarray(x, dtype=np.float64) * scale)
    if np.any(np.abs(q) >= 2**62):
        raise OverflowError("value too large for fixed-point encoding")
    return q.astype(np.int64).view(np.uint64)


def decode(v: np.ndarray, scale: int = FIXED_POINT_SCALE) -> np.ndarray:
    return v.view(np.int64).astype(np.float64) / scale


def _share_point(client_id: int) -> int:
    return client_id + 1  # Shamir x-coordinates must be non-zero


_SHARE_BYTES = 66  # 521-bit field elements


def _pack_shares(sender: int, recipient: int, s_share: int, b_share: int) -> bytes:
    return struct.pack(">QQ", sender, recipient) + s_share.to_bytes(_SHARE_BYTES, "big") + b_share.to_bytes(_SHARE_BYTES, "big")


def _unpack_shares(blob: bytes) -> tuple[int, int, int, int]:
    sender, recipient = struct.unpack(">QQ", blob[:16])
    s = int.from_bytes(blob[16 : 16 + _SHARE_BYTES], "big")
    b = int.from_bytes(blob[16 + _SHARE_BYTES :], "big")
    return sender, recipient, s, b


class ProtocolError(RuntimeError):
    pass


@dataclass(frozen=True)
class KeyAdvert:
    client_id: int
    c_pk: bytes
    s_pk: bytes


@dataclass(frozen=True)
class UnmaskResponse:
    client_id: int
    b_shares: dict[int, int]  # peer id -> my share of that peer's self-mask seed
    s_shares: dict[int, int]  # peer id -> my share of that (dropped) peer's mask key


# --------------------------------------------------------------------------
# Device side
# --------------------------------------------------------------------------


class SecAggClient:
    """One device's state for one aggregation. Single use."""

    def __init__(self, client_id: int, vector: np.ndarray, threshold: int):
        self.id = client_id
        self._x = vector.astype(np.uint64)
        self._t = threshold
        self._c_sk = crypto.new_keypair()
        self._s_sk = crypto.new_keypair()
        self._b = secrets.token_bytes(32)
        self._roster: dict[int, KeyAdvert] = {}
        self._held: dict[int, tuple[int, int]] = {}  # peer -> (s_share, b_share) I hold for them
        self._u2: frozenset[int] = frozenset()
        self._phase = "advertise"  # advertise -> share -> mask -> unmask -> done

    def _advance(self, expected: str, nxt: str) -> None:
        # Each step runs at most once: re-running masked_input with a different
        # participant set would reuse the same masks and leak their differences.
        if self._phase != expected:
            raise ProtocolError(f"out-of-order or repeated protocol step (at {self._phase!r}, asked for {expected!r})")
        self._phase = nxt

    def advertise(self) -> KeyAdvert:
        if self._phase == "advertise":
            self._phase = "share"
        return KeyAdvert(self.id, crypto.public_bytes(self._c_sk), crypto.public_bytes(self._s_sk))

    def share_keys(self, roster: dict[int, KeyAdvert]) -> dict[int, bytes]:
        if self.id not in roster or len(roster) < self._t:
            raise ProtocolError("roster too small or missing me")
        if roster[self.id] != self.advertise():
            raise ProtocolError("server altered my key advertisement")
        if any(k != a.client_id for k, a in roster.items()):
            raise ProtocolError("roster ids do not match advertisements")
        self._advance("share", "mask")
        self._roster = dict(roster)
        xs = [_share_point(v) for v in roster]
        s_shares = crypto.shamir_split(crypto.private_bytes(self._s_sk), xs, self._t)
        b_shares = crypto.shamir_split(self._b, xs, self._t)
        out = {}
        for v, adv in roster.items():
            pt = (s_shares[_share_point(v)], b_shares[_share_point(v)])
            if v == self.id:
                self._held[self.id] = pt
                continue
            key = crypto.agree(self._c_sk, adv.c_pk, b"share-encryption")
            out[v] = crypto.seal(key, _pack_shares(self.id, v, *pt), aad=b"shares")
        return out

    def masked_input(self, u2: list[int], inbox: dict[int, bytes]) -> np.ndarray:
        u2s = frozenset(u2)
        if self.id not in u2s or not u2s <= self._roster.keys() or len(u2s) < self._t:
            raise ProtocolError("invalid participant set for masking")
        self._advance("mask", "unmask")
        for u, blob in inbox.items():
            if u not in u2s or u == self.id:
                continue
            key = crypto.agree(self._c_sk, self._roster[u].c_pk, b"share-encryption")
            sender, recipient, s, b = _unpack_shares(crypto.open_sealed(key, blob, aad=b"shares"))
            if (sender, recipient) != (u, self.id):
                raise ProtocolError("misrouted share")
            self._held[u] = (s, b)
        if not u2s <= self._held.keys():
            raise ProtocolError("missing shares from some participants")
        self._u2 = u2s

        n = len(self._x)
        y = self._x + crypto.prg_uint64(self._b, n)
        for v in u2s:
            if v == self.id:
                continue
            m = crypto.prg_uint64(crypto.agree(self._s_sk, self._roster[v].s_pk, b"pairwise-mask"), n)
            y = y + m if self.id < v else y - m
        return y

    def unmask(self, u3: list[int]) -> UnmaskResponse:
        u3s = frozenset(u3)
        if self.id not in u3s or not u3s <= self._u2 or len(u3s) < self._t:
            raise ProtocolError("invalid survivor set")
        self._advance("unmask", "done")  # never answer twice
        dropped = self._u2 - u3s
        return UnmaskResponse(
            client_id=self.id,
            b_shares={u: self._held[u][1] for u in u3s},
            s_shares={u: self._held[u][0] for u in dropped},
        )


# --------------------------------------------------------------------------
# Server side
# --------------------------------------------------------------------------


@dataclass
class Transcript:
    """Everything the server received, as an operator with full access would see it."""

    entries: list[tuple[str, int, object]] = field(default_factory=list)

    def record(self, stage: str, sender: int, payload: object) -> None:
        self.entries.append((stage, sender, payload))


class SecAggServer:
    def __init__(self, vector_len: int, threshold: int, transcript: Transcript | None = None):
        self.n = vector_len
        self.t = threshold
        self.log = transcript if transcript is not None else Transcript()
        self.roster: dict[int, KeyAdvert] = {}
        self.u2: list[int] = []
        self.u3: list[int] = []
        self._masked: dict[int, np.ndarray] = {}

    def receive_adverts(self, adverts: list[KeyAdvert]) -> dict[int, KeyAdvert]:
        for a in adverts:
            self.log.record("advertise", a.client_id, a)
        ids = [a.client_id for a in adverts]
        if len(set(ids)) != len(ids):
            raise ProtocolError("duplicate device ids in key advertisements")
        self.roster = {a.client_id: a for a in adverts}
        if len(self.roster) < self.t:
            raise ProtocolError(f"only {len(self.roster)} devices advertised keys; need {self.t}")
        return self.roster

    def route_shares(self, outboxes: dict[int, dict[int, bytes]]) -> tuple[list[int], dict[int, dict[int, bytes]]]:
        for u, box in outboxes.items():
            self.log.record("share_keys", u, dict(box))  # recipient -> ciphertext, kept whole
        self.u2 = sorted(u for u in outboxes if u in self.roster)
        if len(self.u2) < self.t:
            raise ProtocolError(f"only {len(self.u2)} devices shared keys; need {self.t}")
        inboxes: dict[int, dict[int, bytes]] = {v: {} for v in self.u2}
        for u in self.u2:
            for v, ct in outboxes[u].items():
                if v in inboxes:
                    inboxes[v][u] = ct
        return self.u2, inboxes

    def receive_masked(self, masked: dict[int, np.ndarray]) -> list[int]:
        for u, y in masked.items():
            self.log.record("masked_input", u, y.copy())
        self._masked = {u: y for u, y in masked.items() if u in self.u2}
        self.u3 = sorted(self._masked)
        if len(self.u3) < self.t:
            raise ProtocolError(f"only {len(self.u3)} masked inputs; need {self.t}")
        return self.u3

    def finalize(self, responses: list[UnmaskResponse]) -> np.ndarray:
        for r in responses:
            self.log.record("unmask", r.client_id, r)
        unique: dict[int, UnmaskResponse] = {}
        for r in responses:
            if r.client_id in self.u3:
                unique.setdefault(r.client_id, r)
        responses = list(unique.values())
        if len(responses) < self.t:
            raise ProtocolError(f"only {len(responses)} unmask responses; need {self.t}")
        responses = responses[: self.t]  # any t responses suffice to reconstruct
        u3 = set(self.u3)
        dropped = [u for u in self.u2 if u not in u3]

        total = np.zeros(self.n, dtype=np.uint64)
        for y in self._masked.values():
            total = total + y

        for u in self.u3:  # remove self-masks of everyone who contributed
            b = crypto.shamir_combine({_share_point(r.client_id): r.b_shares[u] for r in responses})
            total = total - crypto.prg_uint64(b, self.n)

        for u in dropped:  # remove pairwise masks that survivors shared with dropped devices
            s_sk = crypto.shamir_combine({_share_point(r.client_id): r.s_shares[u] for r in responses})
            for v in self.u3:
                m = crypto.prg_uint64(crypto.agree(s_sk, self.roster[v].s_pk, b"pairwise-mask"), self.n)
                total = total - m if v < u else total + m
        return total
