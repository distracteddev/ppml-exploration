import numpy as np
import pytest

from ppml_hr import model
from ppml_hr.client import Device, TrainTask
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
        if stage == "share_keys":  # the full ciphertexts are kept, not just their lengths
            assert payload and all(isinstance(ct, bytes) and len(ct) > 100 for ct in payload.values())
        if stage == "masked_input":
            # A real update has small entries (|x| << 1); after fixed-point encoding its
            # high bits would be all 0s or all 1s. Masked vectors look uniformly random.
            top = payload >> np.uint64(40)
            assert np.mean((top == 0) | (top == (1 << 24) - 1)) < 0.01


def _task(noise_std, cap=12):
    return TrainTask(params=model.init_params(0), local_epochs=1, batch_size=16, lr=0.05, clip=0.25,
                     noise_std=noise_std, threshold=2, max_rounds_per_device=cap)


def test_dp_noise_is_not_reproducible_from_the_public_seed():
    user = generate_population(1, n_days=90, seed=4)[0]
    a, b = Device(user, seed=123), Device(user, seed=123)
    # Same seed -> same SGD (reproducible experiments) ...
    np.testing.assert_array_equal(a._local_update(_task(0.0)), b._local_update(_task(0.0)))
    # ... but the DP noise comes from OS entropy, so an operator cannot replay it.
    assert not np.allclose(a._local_update(_task(0.05)), b._local_update(_task(0.05)))


def test_device_enforces_participation_cap():
    d = Device(generate_population(1, n_days=90, seed=5)[0], seed=0)
    assert d.join_training(_task(0.0, cap=2)) and d.join_training(_task(0.0, cap=2))
    assert not d.join_training(_task(0.0, cap=2))


def test_config_rejects_invalid_privacy_parameters():
    for bad in ({"noise_multiplier": -1.0}, {"noise_multiplier": float("nan")}, {"min_participants": 4, "max_colluders": 3},
                {"sampling_rate": 0.0}, {"clip": 0.0}, {"delta": 1.0}):
        with pytest.raises(ValueError):
            FedConfig(**bad)


def test_every_aggregate_has_at_least_two_honest_inputs():
    devices = [Device(u, seed=u.user_id) for u in generate_population(12, n_days=60, seed=9)]
    coord = Coordinator(devices, FedConfig(max_colluders=5, min_participants=8, eval_cohort=7))
    assert coord._threshold(7, 1) >= 5 + 2
    coord.evaluate()  # 12 devices must form one cohort of 12, not two of 6 (< 7 required)


def test_a_device_whose_local_training_diverges_does_not_break_the_round():
    # Real data (one Stanford participant) made local SGD blow up to inf/NaN, and the
    # non-finite update crashed fixed-point encoding. An absurd learning rate is a
    # deterministic way to make every device's local training diverge.
    devices = [Device(u, seed=u.user_id) for u in generate_population(10, n_days=90, seed=5)]
    coord = Coordinator(devices, FedConfig(sampling_rate=1.0, min_participants=5, dropout=0.0, lr=1e6))

    log = coord.train_round(1)

    assert log.status == "ok"
    assert np.isfinite(coord.params).all()
