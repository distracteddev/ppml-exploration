"""The privacy/utility trade-off sweep: the same population trained at several DP settings and seeds."""

from __future__ import annotations

import dataclasses
import math
from functools import partial

import pytest

from ppml_hr.client import Device
from ppml_hr.data import generate_population
from ppml_hr.server import Coordinator, FedConfig
from ppml_hr.simulate import main
from ppml_hr.tradeoff import Row, Run, format_table, setting_for, tradeoff
from ppml_hr.verify import REPORTED_EFFECTS, effect_bpm, noise_floor_mae

# Small enough to run in seconds; sampling and the participation floor are
# relaxed so rounds still go ahead with 60 devices. About 18 devices per round
# cannot absorb sigma = 2 noise at the default server step (the model diverges),
# so the step is damped: these tests check the sweep's structure, not accuracy.
SMALL = partial(generate_population, 60, 90)
SMALL_CFG = FedConfig(sampling_rate=0.3, min_participants=5, eval_cohort=10, server_lr=0.2, server_momentum=0.0)


@pytest.fixture(scope="module")
def small_sweep():
    return tradeoff(sigmas=[0, 1, 2], seeds=2, population=SMALL, base=SMALL_CFG, processes=2)


def test_only_dp_settings_report_a_finite_epsilon(small_sweep):
    no_dp, *dp = small_sweep
    assert math.isinf(no_dp.release_epsilon) and math.isinf(no_dp.operator_epsilon)
    assert all(math.isfinite(r.release_epsilon) and math.isfinite(r.operator_epsilon) for r in dp)


def test_more_noise_buys_a_smaller_epsilon(small_sweep):
    _, sigma1, sigma2 = small_sweep
    assert sigma2.release_epsilon < sigma1.release_epsilon
    assert sigma2.operator_epsilon < sigma1.operator_epsilon


def test_every_setting_is_trained_on_every_seed(small_sweep):
    assert [[run.seed for run in row.runs] for row in small_sweep] == [[0, 1]] * 3


@pytest.fixture(scope="module")
def plain_run_seed_1():
    # Rebuilt by hand, as `ppml-hr --seed 1 --rounds 60` would: without DP
    # nothing in training is random beyond the seed, so the sweep must match exactly.
    users = SMALL(seed=1)
    devices = [Device(u, seed=1 * 100_003 + u.user_id) for u in users]
    coord = Coordinator(devices, dataclasses.replace(SMALL_CFG, seed=1))
    for r in range(1, 61):
        coord.train_round(r)
    return coord, devices, users


def test_a_no_dp_run_is_exactly_the_plain_training_run_for_that_seed(small_sweep, plain_run_seed_1):
    coord, _, _ = plain_run_seed_1
    assert small_sweep[0].runs[1].mae == coord.evaluate().mae_model


def test_a_run_is_scored_against_the_noise_floor_and_the_built_in_effects(small_sweep, plain_run_seed_1):
    coord, devices, users = plain_run_seed_1
    run = small_sweep[0].runs[1]
    assert run.floor_ratio == pytest.approx(coord.evaluate().mae_model / noise_floor_mae(users))
    assert run.effects == {name: pytest.approx(effect_bpm(coord.params, devices, change))
                           for name, change, _ in REPORTED_EFFECTS}


# ---- CLI -------------------------------------------------------------------------------

SMALL_CLI = ["--users", "60", "--days", "90", "--sampling-rate", "0.3", "--min-participants", "5",
             "--server-lr", "0.2", "--momentum", "0"]


def test_cli_tradeoff_prints_one_row_per_setting(capsys):
    main(["--tradeoff", "--sigmas", "0,2", "--seeds", "2", *SMALL_CLI])
    out = capsys.readouterr().out
    assert "Privacy/utility trade-off" in out
    assert "seeds 0-1" in out
    rows = [line for line in out.splitlines() if line.lstrip().startswith(("no DP", "sigma"))]
    assert [r.split()[0:2] for r in rows] == [["no", "DP,"], ["sigma", "2,"]]


@pytest.mark.parametrize("other", ["--verify", "--compare", "--show-transcript"])
def test_cli_tradeoff_refuses_flags_that_belong_to_a_single_run(other, capsys):
    with pytest.raises(SystemExit):
        main(["--tradeoff", other])
    assert f"--tradeoff cannot be combined with {other}" in capsys.readouterr().err


@pytest.mark.parametrize("sigmas", ["0,1,-1", "nan", "inf"])
def test_cli_tradeoff_rejects_unusable_sigmas_before_training(sigmas, capsys):
    with pytest.raises(SystemExit):
        main(["--tradeoff", "--sigmas", sigmas, "--seeds", "1", *SMALL_CLI])
    captured = capsys.readouterr()
    assert "--sigmas must be finite and >= 0" in captured.err
    assert "Training" not in captured.out


@pytest.mark.parametrize("sigmas, seeds", [([], 2), ([0], 0)])
def test_tradeoff_rejects_an_empty_sweep(sigmas, seeds):
    with pytest.raises(ValueError):
        tradeoff(sigmas=sigmas, seeds=seeds, population=SMALL, base=SMALL_CFG)


def test_table_columns_stay_aligned_for_long_labels_and_negative_effects():
    def run(seed, effect):
        return Run(seed, 1.3, 1.4, {name: effect for name, _, _ in REPORTED_EFFECTS}, math.inf, math.inf)

    rows = [Row(setting_for(1), (run(0, 1.0), run(1, 2.0))),
            Row(setting_for(0.25), (run(0, -1.25), run(1, -0.5)))]
    table = format_table(rows, "t").splitlines()
    one, quarter = table[-3], table[-2]
    # Every column starts at the same offset in both rows: the MAE column and each effect column.
    starts = lambda line: [i for i in range(1, len(line)) if line[i - 1] == " " and line[i - 2:i] == "  " and line[i] != " "]
    assert starts(one) == starts(quarter)
    assert "-0.88 [-1.25 to -0.50]" in quarter


def test_the_built_in_row_shows_the_effects_of_the_populations_trained_on():
    built_in = {name: (None if want is None else 2 * want) for name, _, want in REPORTED_EFFECTS}
    runs = tuple(Run(seed, 1.3, 1.4, {name: 1.0 for name, _, _ in REPORTED_EFFECTS}, math.inf, math.inf, built_in)
                 for seed in (0, 1))

    header_rows = format_table([Row(setting_for(0), runs)], "t").splitlines()
    built_in_line = next(line for line in header_rows if line.strip().startswith("built into the data"))

    assert "9.00" in built_in_line and "3.60" in built_in_line  # twice 4.5 and 1.8
