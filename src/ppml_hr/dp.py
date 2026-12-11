"""User-level differential privacy for federated averaging (DP-FedAvg).

Secure aggregation hides individual updates from the server, but the *sum* is
still revealed, and the final model is published. Without more protection, a
model can memorise and leak facts about individual users. DP bounds that leak.

The mechanism (McMahan et al., "Learning Differentially Private Recurrent
Language Models", ICLR 2018), with the noise added on devices so the server
never holds a noise-free aggregate ("distributed DP"):

* Each round, every user is included independently with probability ``q``.
* Each participating device clips its model update to L2 norm ``C``. That
  bounds how much any one user can move the sum.
* Each device adds Gaussian noise with std ``sigma * C / sqrt(m_min - c - 1)``,
  drawn from OS entropy (never from a reproducible seed).
  A round only completes if at least ``m_min`` devices' inputs are in the
  sum. Up to ``c`` of them may be colluding with the server and disclose their
  noise, and the user being protected does not count towards its own
  protection, so at least ``m_min - c - 1`` honest *other* devices remain. Their
  noise alone has std at least ``sigma * C``, the amount the analysis assumes.
* The server divides by the *expected* number of participants ``q * N``
  (a fixed number, so a single user's presence does not change the scaling).

**Neighbouring datasets: zero-out adjacency.** Two populations are neighbours if
they differ in one user's *data*, with that user's update replaced by zero, and
not in whether the user exists. The user still takes part and still adds noise.
This is the notion used for distributed DP with secure aggregation (Kairouz et
al. 2021). The guarantee therefore hides what a user's data was, not whether
they use the service. The operator knows who participates anyway, from the
protocol's own messages.

Two observers, two numbers:

* **Model release** (anyone who sees only the published model): participation
  is hidden from them, so the Poisson-subsampled Gaussian accountant applies
  (Mironov, Talwar, Zhang 2019), at integer Rényi orders, converted to
  (epsilon, delta).
* **Operator** (sees which devices took part in each round): no amplification
  by sampling. Each round a user joins costs one un-subsampled Gaussian
  mechanism, and devices refuse to join more than ``max_rounds_per_device``
  rounds, which bounds the composition.
"""

from __future__ import annotations

import math

import numpy as np


def clip_l2(v: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v * min(1.0, max_norm / norm) if norm > 0 else v


def guaranteed_honest_others(min_participants: int, max_colluders: int) -> int:
    """Honest devices other than the protected user that every completed round contains."""
    return min_participants - max_colluders - 1


def noise_share_std(noise_multiplier: float, clip: float, min_participants: int, max_colluders: int) -> float:
    """Per-device noise std so that the honest devices other than the user give std >= sigma*C."""
    honest = guaranteed_honest_others(min_participants, max_colluders)
    if honest < 1:
        raise ValueError("min_participants must exceed max_colluders + 1")
    return noise_multiplier * clip / math.sqrt(honest)


DEFAULT_ORDERS = tuple(range(2, 257))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def rdp_subsampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of one step of the Poisson-subsampled Gaussian mechanism at integer order alpha."""
    if alpha < 2 or int(alpha) != alpha:
        raise ValueError("alpha must be an integer >= 2")
    if not 0 <= q <= 1 or not sigma >= 0:
        raise ValueError("need 0 <= q <= 1 and sigma >= 0")
    if q == 0:
        return 0.0
    if sigma == 0:
        return math.inf
    if q == 1.0:
        return alpha / (2 * sigma**2)
    terms = [
        _log_comb(alpha, k) + (alpha - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma**2)
        for k in range(alpha + 1)
    ]
    m = max(terms)
    log_a = m + math.log(sum(math.exp(t - m) for t in terms))
    return log_a / (alpha - 1)


class RDPAccountant:
    """Tracks the privacy cost of repeated (optionally Poisson-subsampled) Gaussian mechanisms."""

    def __init__(self, sampling_rate: float, noise_multiplier: float, orders=DEFAULT_ORDERS):
        self.q = sampling_rate
        self.sigma = noise_multiplier
        self.orders = orders
        self._per_step = np.array([rdp_subsampled_gaussian(self.q, self.sigma, a) for a in orders])
        self.steps = 0

    def step(self, n: int = 1) -> None:
        self.steps += n

    def epsilon(self, delta: float) -> float:
        """Smallest epsilon over orders, using the conversion of Canonne, Kamath & Steinke (2020)."""
        if self.steps == 0 or self.q == 0:
            return 0.0
        if self.sigma == 0:
            return math.inf
        best = math.inf
        for a, r in zip(self.orders, self._per_step):
            rdp = self.steps * r
            eps = rdp + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1)
            best = min(best, eps)
        return max(best, 0.0)


def operator_epsilon(noise_multiplier: float, max_rounds_per_device: int, delta: float) -> float:
    """Epsilon against the operator, who sees participation: no subsampling amplification."""
    acc = RDPAccountant(1.0, noise_multiplier)
    acc.step(max_rounds_per_device)
    return acc.epsilon(delta)
