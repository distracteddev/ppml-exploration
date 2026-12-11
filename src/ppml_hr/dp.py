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
* Each device adds Gaussian noise with std ``sigma * C / sqrt(m_min)``.
  As long as at least ``m_min`` devices' inputs make it into the sum, the
  sum carries noise with std at least ``sigma * C``, the amount the analysis
  below assumes.
* The server divides by the *expected* number of participants ``q * N``
  (a fixed number, so a single user's presence does not change the scaling).

The privacy cost of T such rounds is tracked with Rényi DP for the
Poisson-subsampled Gaussian mechanism (Mironov, Talwar, Zhang 2019), at
integer orders, then converted to an (epsilon, delta) guarantee.
"""

from __future__ import annotations

import math

import numpy as np


def clip_l2(v: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v * min(1.0, max_norm / norm) if norm > 0 else v


def noise_share_std(noise_multiplier: float, clip: float, min_participants: int) -> float:
    """Per-device noise std so that the sum over >= min_participants devices has std >= sigma*C."""
    return noise_multiplier * clip / math.sqrt(min_participants)


DEFAULT_ORDERS = tuple(range(2, 257))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def rdp_subsampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of one step of the Poisson-subsampled Gaussian mechanism at integer order alpha."""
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
        if self.steps == 0:
            return 0.0
        if self.sigma == 0:
            return math.inf
        best = math.inf
        for a, r in zip(self.orders, self._per_step):
            rdp = self.steps * r
            eps = rdp + math.log1p(-1 / a) - (math.log(delta) + math.log(a)) / (a - 1)
            best = min(best, eps)
        return max(best, 0.0)
