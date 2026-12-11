"""A small MLP in plain numpy, with all parameters in one flat vector.

A flat vector is what federated averaging, clipping, noise and secure
aggregation all operate on, so the model exposes only:
``init_params``, ``predict`` and ``loss_and_grad``.
"""

from __future__ import annotations

import numpy as np

from .features import N_FEATURES

HIDDEN = 32


def _shapes(n_in: int = N_FEATURES, hidden: int = HIDDEN):
    return [("W1", (n_in, hidden)), ("b1", (hidden,)), ("W2", (hidden, 1)), ("b2", (1,))]


def n_params(n_in: int = N_FEATURES, hidden: int = HIDDEN) -> int:
    return sum(int(np.prod(s)) for _, s in _shapes(n_in, hidden))


def _unpack(theta: np.ndarray, n_in: int = N_FEATURES, hidden: int = HIDDEN):
    out, i = {}, 0
    for name, shape in _shapes(n_in, hidden):
        size = int(np.prod(shape))
        out[name] = theta[i : i + size].reshape(shape)
        i += size
    return out


def init_params(seed: int = 0, n_in: int = N_FEATURES, hidden: int = HIDDEN) -> np.ndarray:
    """Initial weights. The seed is public: every party can derive the same start."""
    rng = np.random.default_rng(seed)
    p = {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)) * 0.1,
        "b2": np.zeros(1),
    }
    return np.concatenate([p[name].ravel() for name, _ in _shapes(n_in, hidden)])


def predict(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = _unpack(theta, X.shape[1])
    h = np.maximum(X @ p["W1"] + p["b1"], 0)
    return (h @ p["W2"] + p["b2"]).ravel()


def loss_and_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean squared error and its gradient with respect to ``theta``."""
    p = _unpack(theta, X.shape[1])
    z = X @ p["W1"] + p["b1"]
    h = np.maximum(z, 0)
    pred = (h @ p["W2"] + p["b2"]).ravel()
    err = pred - y
    n = len(y)
    loss = float(np.mean(err**2))
    d_pred = (2 / n) * err[:, None]
    g = {
        "W2": h.T @ d_pred,
        "b2": d_pred.sum(axis=0),
    }
    d_z = (d_pred @ p["W2"].T) * (z > 0)
    g["W1"] = X.T @ d_z
    g["b1"] = d_z.sum(axis=0)
    return loss, np.concatenate([g[name].ravel() for name, _ in _shapes(X.shape[1])])
