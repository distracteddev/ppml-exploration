import math

import numpy as np
import pytest

from ppml_hr import crypto
from ppml_hr.dp import RDPAccountant, clip_l2, rdp_subsampled_gaussian
from ppml_hr.secagg import ProtocolError, SecAggClient, SecAggServer, decode, encode


# ---- Shamir ----------------------------------------------------------------

def test_shamir_roundtrip_with_any_threshold_subset():
    secret = bytes(range(32))
    shares = crypto.shamir_split(secret, xs=list(range(1, 11)), threshold=6)
    assert crypto.shamir_combine({x: shares[x] for x in [2, 3, 5, 7, 9, 10]}) == secret


def test_shamir_below_threshold_does_not_reveal_secret():
    secret = bytes(range(32))
    shares = crypto.shamir_split(secret, xs=list(range(1, 11)), threshold=6)
    with pytest.raises(ValueError):
        crypto.shamir_combine({x: shares[x] for x in [1, 2, 3, 4, 5]})


# ---- Fixed point -----------------------------------------------------------

def test_fixed_point_roundtrip_and_wraparound_sum():
    xs = [np.array([1.5, -2.25, 0.0, -1e-3]), np.array([-3.0, 2.0, 7.5, 1e-3])]
    total = encode(xs[0]) + encode(xs[1])
    np.testing.assert_allclose(decode(total), xs[0] + xs[1], atol=1e-6)


# ---- Secure aggregation ----------------------------------------------------

def run_secagg(vectors, threshold, drop_after_share=(), drop_after_mask=()):
    clients = {i: SecAggClient(i, encode(v), threshold) for i, v in vectors.items()}
    server = SecAggServer(len(next(iter(vectors.values()))), threshold)
    roster = server.receive_adverts([c.advertise() for c in clients.values()])
    u2, inboxes = server.route_shares({i: c.share_keys(roster) for i, c in clients.items()})
    alive = [i for i in u2 if i not in drop_after_share]
    u3 = server.receive_masked({i: clients[i].masked_input(u2, inboxes[i]) for i in alive})
    alive = [i for i in u3 if i not in drop_after_mask]
    total = server.finalize([clients[i].unmask(u3) for i in alive])
    return decode(total), server, u3


def test_secagg_sum_is_exact():
    rng = np.random.default_rng(0)
    vecs = {i: rng.normal(size=20) for i in range(8)}
    total, _, _ = run_secagg(vecs, threshold=5)
    np.testing.assert_allclose(total, sum(vecs.values()), atol=1e-5)


def test_secagg_recovers_from_dropouts():
    rng = np.random.default_rng(1)
    vecs = {i: rng.normal(size=20) for i in range(10)}
    # Devices 3 and 7 vanish before sending a masked input; device 0 vanishes before unmasking.
    total, _, u3 = run_secagg(vecs, threshold=6, drop_after_share={3, 7}, drop_after_mask={0})
    assert 3 not in u3 and 7 not in u3 and 0 in u3
    np.testing.assert_allclose(total, sum(vecs[i] for i in u3), atol=1e-5)


def test_masked_inputs_reveal_nothing_obvious():
    vecs = {i: np.zeros(4000) for i in range(6)}  # worst case: everyone's true update is all zeros
    _, server, _ = run_secagg(vecs, threshold=4)
    for stage, _, payload in server.log.entries:
        if stage == "masked_input":
            # Uniform over uint64: each bit is set about half the time.
            bits = np.unpackbits(payload.view(np.uint8))
            assert abs(bits.mean() - 0.5) < 0.01
            assert not np.any(payload == 0)


def test_device_refuses_to_reveal_both_share_kinds_or_answer_twice():
    rng = np.random.default_rng(2)
    clients = {i: SecAggClient(i, encode(rng.normal(size=5)), 3) for i in range(5)}
    server = SecAggServer(5, 3)
    roster = server.receive_adverts([c.advertise() for c in clients.values()])
    u2, inboxes = server.route_shares({i: c.share_keys(roster) for i, c in clients.items()})
    for i in u2:
        clients[i].masked_input(u2, inboxes[i])
    # A curious server claims device 4 dropped (to get its mask key) ...
    resp = clients[0].unmask([0, 1, 2, 3])
    assert 4 in resp.s_shares and 4 not in resp.b_shares
    # ... and then asks again with 4 included (to get its self-mask too). Refused.
    with pytest.raises(ProtocolError):
        clients[0].unmask([0, 1, 2, 3, 4])


def test_server_cannot_shrink_below_threshold():
    clients = {i: SecAggClient(i, encode(np.ones(3)), 4) for i in range(5)}
    server = SecAggServer(3, 4)
    roster = server.receive_adverts([c.advertise() for c in clients.values()])
    u2, inboxes = server.route_shares({i: c.share_keys(roster) for i, c in clients.items()})
    for i in u2:
        clients[i].masked_input(u2, inboxes[i])
    with pytest.raises(ProtocolError):
        clients[0].unmask([0, 1])  # a 2-device "sum" would expose too much


# ---- Differential privacy ----------------------------------------------------

def test_clip():
    v = np.array([3.0, 4.0])
    assert np.linalg.norm(clip_l2(v, 1.0)) == pytest.approx(1.0)
    np.testing.assert_array_equal(clip_l2(v, 10.0), v)


def test_rdp_full_batch_matches_gaussian_closed_form():
    for a in (2, 8, 32):
        assert rdp_subsampled_gaussian(1.0, 1.3, a) == pytest.approx(a / (2 * 1.3**2))
        # General formula agrees with the closed form as q -> 1.
        assert rdp_subsampled_gaussian(0.999999, 1.3, a) == pytest.approx(a / (2 * 1.3**2), rel=1e-3)


def test_epsilon_grows_with_rounds_and_shrinks_with_noise():
    def eps(sigma, steps):
        acc = RDPAccountant(0.1, sigma)
        acc.step(steps)
        return acc.epsilon(1e-5)

    assert eps(1.0, 10) < eps(1.0, 100)
    assert eps(2.0, 100) < eps(1.0, 100)
    assert eps(1.0, 100) < math.inf


# ---- Regression tests from the Codex / agy reviews ---------------------------

def test_device_rejects_repeated_or_out_of_order_steps():
    clients = {i: SecAggClient(i, encode(np.ones(3)), 3) for i in range(4)}
    server = SecAggServer(3, 3)
    roster = server.receive_adverts([c.advertise() for c in clients.values()])
    u2, inboxes = server.route_shares({i: c.share_keys(roster) for i, c in clients.items()})
    clients[0].masked_input(u2, inboxes[0])
    with pytest.raises(ProtocolError):  # a second masking with another set would leak mask differences
        clients[0].masked_input(u2[:3], inboxes[0])
    with pytest.raises(ProtocolError):
        clients[1].share_keys(roster)


def test_server_rejects_duplicate_ids_and_dedups_unmask_responses():
    a = SecAggClient(1, encode(np.ones(2)), 2)
    with pytest.raises(ProtocolError):
        SecAggServer(2, 2).receive_adverts([a.advertise(), a.advertise()])

    vecs = {i: np.full(3, float(i)) for i in range(5)}
    clients = {i: SecAggClient(i, encode(v), 3) for i, v in vecs.items()}
    server = SecAggServer(3, 3)
    roster = server.receive_adverts([c.advertise() for c in clients.values()])
    u2, inboxes = server.route_shares({i: c.share_keys(roster) for i, c in clients.items()})
    u3 = server.receive_masked({i: clients[i].masked_input(u2, inboxes[i]) for i in u2})
    resps = [clients[i].unmask(u3) for i in u3]
    total = server.finalize([resps[0], resps[0], resps[0]] + resps[1:])
    np.testing.assert_allclose(decode(total), sum(vecs.values()), atol=1e-6)


def test_accountant_edge_cases():
    acc = RDPAccountant(0.0, 1.0)
    acc.step(100)
    assert acc.epsilon(1e-5) == 0.0
    with pytest.raises(ValueError):
        RDPAccountant(0.1, -1.0)
    with pytest.raises(ValueError):
        rdp_subsampled_gaussian(0.1, 1.0, 1)


def test_operator_epsilon_has_no_sampling_amplification():
    from ppml_hr.dp import operator_epsilon
    release = RDPAccountant(0.1, 1.0)
    release.step(60)
    # The operator sees who took part, so a user's ~6 (capped at 12) rounds cost full price.
    assert operator_epsilon(1.0, 12, 1e-5) > release.epsilon(1e-5)


def test_noise_share_accounts_for_colluders_and_the_user_itself():
    from ppml_hr.dp import noise_share_std
    # 20 survivors, 3 colluders, minus the protected user: 16 honest others carry sigma*C.
    assert noise_share_std(1.0, 0.25, 20, 3) == pytest.approx(0.25 / math.sqrt(16))
    with pytest.raises(ValueError):
        noise_share_std(1.0, 0.25, 4, 3)
