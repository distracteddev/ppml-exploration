import numpy as np

from ppml_hr import model
from ppml_hr.client import Device
from ppml_hr.data import generate_population
from ppml_hr.features import N_FEATURES, build_examples
from ppml_hr.secagg import KeyAdvert, UnmaskResponse
from ppml_hr.server import Coordinator, FedConfig


def test_features_are_finite_and_shaped():
    user = generate_population(1, n_days=120, seed=3)[0]
    ex = build_examples(user)
    assert ex.X.shape == (len(ex), N_FEATURES)
    assert np.isfinite(ex.X).all() and np.isfinite(ex.y).all()
    assert len(ex) > 60


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(8, N_FEATURES)), rng.normal(size=8)
    theta = model.init_params(1) + rng.normal(0, 0.1, model.n_params())
    _, g = model.loss_and_grad(theta, X, y)
    for i in rng.choice(len(theta), 20, replace=False):
        e = np.zeros_like(theta)
        e[i] = 1e-6
        num = (model.loss_and_grad(theta + e, X, y)[0] - model.loss_and_grad(theta - e, X, y)[0]) / 2e-6
        assert abs(num - g[i]) < 1e-5


def test_private_federated_training_beats_naive_predictors():
    devices = [Device(u, seed=u.user_id) for u in generate_population(150, n_days=150, seed=7)]
    coord = Coordinator(devices, FedConfig(sampling_rate=0.3, min_participants=20, noise_multiplier=0.8))
    for r in range(15):
        coord.train_round(r)
    ev = coord.evaluate()
    assert ev.mae_model < ev.mae_persistence
    assert ev.mae_model < ev.mae_baseline
    assert all(h.status == "ok" for h in coord.history)


def test_operator_transcript_contains_no_plaintext_updates():
    devices = [Device(u, seed=u.user_id) for u in generate_population(40, n_days=90, seed=8)]
    coord = Coordinator(devices, FedConfig(sampling_rate=1.0, min_participants=10, dropout=0.0))
    coord.train_round(0)
    allowed = (KeyAdvert, UnmaskResponse, dict, np.ndarray)
    for stage, _, payload in coord.transcript.entries:
        assert isinstance(payload, allowed)
        if stage == "masked_input":
            # A real update has small entries (|x| << 1); after fixed-point encoding its
            # high bits would be all 0s or all 1s. Masked vectors look uniformly random.
            top = payload >> np.uint64(40)
            assert np.mean((top == 0) | (top == (1 << 24) - 1)) < 0.01
