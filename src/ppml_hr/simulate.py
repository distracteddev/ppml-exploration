"""Command-line simulation: a population of devices training a shared model privately.

    ppml-hr                       # federated learning + secure aggregation (default)
    ppml-hr --noise 1             # add user-level differential privacy on top
    ppml-hr --compare             # also train a centralised, non-private model for reference
    ppml-hr --show-transcript     # print what the server operator actually saw
    ppml-hr --verify              # compare with the noise floor and the effects built into the data
    ppml-hr --tradeoff            # train with and without DP on several seeds and compare (several minutes)
    ppml-hr --dataset pmdata      # train and evaluate on real users, also lifesnaps
                                  #   (fetch first: python -m ppml_hr.datasets fetch pmdata)
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from . import model
from .client import Device
from .calibrate import PRESETS_DIR, load_preset, pooled_population
from .data import GeneratorSettings, UserData, generate_population
from .datasets import DATASETS
from .features import to_bpm
from .secagg import KeyAdvert, UnmaskResponse
from .server import Coordinator, FedConfig
from .tradeoff import format_table, tradeoff
from .verify import report


def centralised_baseline(devices: list[Device], epochs: int = 30, lr: float = 0.05, batch: int = 64, seed: int = 0) -> float:
    """What you would get by pooling everyone's raw data on a server. Breaks privacy; for comparison only."""
    trains, tests = zip(*(d._simulation_only_examples() for d in devices))
    X = np.concatenate([t.X for t in trains])
    y = np.concatenate([t.y for t in trains])
    rng = np.random.default_rng(seed)
    theta = model.init_params(seed)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            idx = order[i : i + batch]
            _, g = model.loss_and_grad(theta, X[idx], y[idx])
            theta -= lr * g
    errs = np.concatenate([to_bpm(model.predict(theta, t.X), t.baseline) - t.rhr_next for t in tests])
    return float(np.mean(np.abs(errs)))


def print_transcript_sample(coord: Coordinator, n_vals: int = 4) -> None:
    print("\n=== What the operator saw (last aggregation, abridged) ===")
    entries = coord.transcript.entries
    # Find the start of the last training aggregation (vectors longer than the eval vector).
    last = max(i for i, (stage, _, p) in enumerate(entries) if stage == "masked_input" and len(p) > 10)
    start = max(i for i in range(last + 1) if entries[i][0] == "advertise" and (i == 0 or entries[i - 1][0] != "advertise"))
    shown = set()
    for stage, sender, payload in entries[start:]:
        if stage in shown and stage != "masked_input":
            continue
        if stage == "masked_input" and sum(1 for s in shown if s.startswith("m")) >= 2:
            continue
        shown.add(stage if stage != "masked_input" else f"m{sender}")
        if isinstance(payload, KeyAdvert):
            desc = f"public keys c={payload.c_pk.hex()[:16]}... s={payload.s_pk.hex()[:16]}..."
        elif stage == "share_keys":
            sizes = sorted({len(ct) for ct in payload.values()})
            desc = f"{len(payload)} encrypted share bundles for other devices (AES-GCM ciphertexts, {sizes} bytes)"
        elif stage == "masked_input":
            desc = "masked update (uint64): " + ", ".join(f"{v:#018x}" for v in payload[:n_vals]) + ", ..."
        elif isinstance(payload, UnmaskResponse):
            desc = f"{len(payload.b_shares)} self-mask shares, {len(payload.s_shares)} dropped-device key shares"
        else:
            desc = repr(payload)[:80]
        print(f"  [{stage:13s}] from device {sender:4d}: {desc}")
        if stage == "unmask":
            break
    print("  Only after unmasking does the operator obtain the noised *sum* of updates.")


def _synthetic(a: argparse.Namespace) -> tuple[Callable[..., list[UserData]], str]:
    """The --generator's population as ``f(seed=k)``, and how it was set."""
    if a.generator == "pooled":
        return partial(pooled_population, a.users, a.days), f"calibrated to {', '.join(DATASETS)}"
    if a.generator == "literature":
        return partial(generate_population, a.users, a.days), "hand-set from the literature"
    settings = load_preset(PRESETS_DIR / f"{a.generator}.json")
    return partial(generate_population, a.users, a.days, settings=settings), f"calibrated to {a.generator}"


def _load_users(a: argparse.Namespace) -> list[UserData]:
    if a.dataset == "synthetic":
        population, how = _synthetic(a)
        print(f"Generating {a.users} synthetic users x {a.days} days ({how}); each device builds its own features...")
        return population(seed=a.seed)
    root = a.data_dir or Path("data") / a.dataset
    if not root.is_dir():
        raise SystemExit(f"{root} not found; fetch it first: python -m ppml_hr.datasets fetch {a.dataset}")
    # A user with no RHR at all can neither train nor be scored on next-day RHR.
    _, load = DATASETS[a.dataset]
    users = [u for u in load(root) if np.isfinite(u.signals["rhr"]).any()]
    n_days = sum(int(np.isfinite(u.signals["rhr"]).sum()) for u in users)
    print(f"Loaded {a.dataset}: {len(users)} users with RHR, {n_days} days in all; each device builds its own features...")
    return users


def _fill_population_defaults(a: argparse.Namespace, n_users: int) -> None:
    """Defaults sized for the population. A real dataset has tens of users, not hundreds,
    so every device joins every round, and without DP there is no privacy budget for a
    participation cap to protect."""
    small = a.dataset != "synthetic"
    if a.sampling_rate is None:
        a.sampling_rate = 1.0 if small else 0.1
    if a.min_participants is None:
        a.min_participants = max(n_users // 2, a.max_colluders + 2) if small else 20
    if a.max_rounds_per_device is None:
        a.max_rounds_per_device = a.rounds if small and a.noise == 0 else 12


def _rounds(a: argparse.Namespace, cfg: FedConfig) -> int:
    """--rounds, unless every device joins every round: then after the cap no round
    can go ahead, yet each would still be charged to the privacy budget."""
    return min(a.rounds, cfg.max_rounds_per_device) if cfg.sampling_rate >= 1.0 else a.rounds


def _sim_to_real(a: argparse.Namespace, real_cfg: FedConfig, real: list[Device]) -> None:
    """How well does a model trained on synthetic users do on real ones?

    Three models, each scored on the same held-out real nights: one trained on the
    real users (the reference), one on synthetic users calibrated to this dataset,
    and one on the original hand-set generator. Both synthetic populations leave
    out the signals this dataset lacks, so they differ only in their settings.
    """
    preset = load_preset(PRESETS_DIR / f"{a.dataset}.json")
    hand_set = GeneratorSettings(absent_signals=preset.absent_signals)
    # About 50 devices per round, as in the default synthetic run.
    synthetic_cfg = dataclasses.replace(
        real_cfg, sampling_rate=min(1.0, 50 / a.users),
        min_participants=min(20, max(a.max_colluders + 2, a.users // 2)),
    )

    def synthetic(settings: GeneratorSettings) -> list[Device]:
        return [Device(u, seed=a.seed * 100_003 + u.user_id)
                for u in generate_population(a.users, a.days, seed=a.seed, settings=settings)]

    runs = [
        ("the real users", real, real_cfg),
        (f"synthetic users calibrated to {a.dataset}", synthetic(preset), synthetic_cfg),
        ("hand-set synthetic users", synthetic(hand_set), synthetic_cfg),
    ]
    results = []
    for label, devices, cfg in runs:
        coord = Coordinator(devices, cfg)
        rounds = _rounds(a, cfg)
        for r in range(1, rounds + 1):
            coord.train_round(r)
        scorer = Coordinator(real, real_cfg)
        scorer.params = coord.params
        results.append((label, rounds, scorer.evaluate()))

    ev = results[0][2]
    print(f"Models scored on {ev.n} held-out real nights (MAE, bpm):")
    print(f"  tomorrow = today:                              {ev.mae_persistence:.3f}")
    print(f"  tomorrow = my 28-day mean:                     {ev.mae_baseline:.3f}")
    for label, rounds, ev in results:
        print(f"  trained on {label + ':':37s} MAE {ev.mae_model:.3f}  ({rounds} rounds)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("synthetic", *DATASETS), default="synthetic")
    ap.add_argument("--generator", choices=("pooled", "literature", *DATASETS), default="pooled",
                    help="synthetic users' settings: calibrated to all real datasets (default), "
                    "the original hand-set values, or one dataset's preset")
    ap.add_argument("--data-dir", type=Path, help="where the dataset was fetched (default: data/<dataset>)")
    ap.add_argument("--users", type=int, default=None, help="synthetic only; default 500, 1000 with --tradeoff")
    ap.add_argument("--days", type=int, default=240, help="synthetic only")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--sampling-rate", type=float, help="default 0.1 (synthetic), 1 (real datasets)")
    ap.add_argument("--clip", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.0, help="DP noise multiplier sigma; 0 (default) = no DP, e.g. 1 or 2 to enable")
    ap.add_argument("--min-participants", type=int, help="default 20 (synthetic), half the users (real datasets)")
    ap.add_argument("--max-colluders", type=int, default=3, help="devices assumed to collude with the operator")
    ap.add_argument("--max-rounds-per-device", type=int, help="participation cap enforced by devices; default 12, or no cap on a real dataset without DP")
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--server-lr", type=float, default=1.0)
    ap.add_argument("--momentum", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", action="store_true", help="also train a centralised non-private model")
    ap.add_argument("--show-transcript", action="store_true")
    ap.add_argument("--sim-to-real", action="store_true",
                    help="with a real --dataset: also train on synthetic users (calibrated, and hand-set) and "
                    "score every model on the same held-out real nights")
    ap.add_argument("--verify", action="store_true", help="check the model against the generator's ground truth")
    ap.add_argument("--tradeoff", action="store_true",
                    help="sweep DP settings over several seeds and compare privacy with accuracy "
                         "(uses each sigma's own rounds and per-device cap, seeds 0..N-1 and --sigmas; "
                         "--rounds, --max-rounds-per-device, --noise, --seed and --eval-every are ignored)")
    ap.add_argument("--sigmas", default="0,1,2,3", help="with --tradeoff: noise multipliers to compare (0 = no DP); 0-3 use the README's "
                         "schedules, any other value 80 rounds with at most 8 per device")
    ap.add_argument("--seeds", type=int, default=5, help="with --tradeoff: seeds per setting, 0..N-1")
    a = ap.parse_args(argv)
    if a.users is None:
        # The sweep defaults to a larger population, where DP noise is shared across
        # more devices; even so, its seed-to-seed spread decides what it can resolve.
        a.users = 1000 if a.tradeoff else 500
    if a.tradeoff:
        for flag in ("verify", "compare", "show_transcript"):
            if getattr(a, flag):
                ap.error(f"--tradeoff cannot be combined with --{flag.replace('_', '-')}")
    if a.sim_to_real and a.dataset == "synthetic":
        ap.error("--sim-to-real needs a real --dataset")
    if a.dataset != "synthetic":
        # Both need the generator: --verify reads its ground truth, --tradeoff regenerates per seed.
        for flag in ("verify", "tradeoff"):
            if getattr(a, flag):
                ap.error(f"--{flag} needs synthetic data, not --dataset {a.dataset}")

    t0 = time.time()
    users = [] if a.tradeoff else _load_users(a)
    _fill_population_defaults(a, len(users))
    cfg_kwargs = dict(
        sampling_rate=a.sampling_rate, clip=a.clip, noise_multiplier=a.noise, min_participants=a.min_participants,
        max_colluders=a.max_colluders, max_rounds_per_device=a.max_rounds_per_device,
        local_epochs=a.local_epochs, lr=a.lr, server_lr=a.server_lr, server_momentum=a.momentum,
        dropout=a.dropout, delta=a.delta, seed=a.seed,
    )
    try:
        cfg = FedConfig(**cfg_kwargs)
    except ValueError as e:
        ap.error(str(e))

    if a.tradeoff:
        try:
            sigmas = [float(s) for s in a.sigmas.split(",")]
        except ValueError:
            ap.error(f"--sigmas must be comma-separated numbers, not {a.sigmas!r}")
        if not all(math.isfinite(s) and s >= 0 for s in sigmas):
            # Checked here, not in the workers, so a bad value fails before minutes of training.
            ap.error(f"--sigmas must be finite and >= 0, not {a.sigmas!r}")
        if a.seeds < 1:
            ap.error("--seeds must be at least 1")
        if cfg.sampling_rate >= 1.0:
            # Its schedules cap each device below their round counts, so with every
            # device in every round the later rounds would abort yet still be charged.
            ap.error("--tradeoff needs --sampling-rate below 1")
        population, how = _synthetic(a)
        print(f"Training {len(sigmas)} settings x {a.seeds} seeds on {a.users} users x {a.days} days ({how}), in parallel...")
        rows = tradeoff(sigmas, a.seeds, population, base=cfg)
        title = f"Privacy/utility trade-off: {a.users} users x {a.days} days, seeds 0-{a.seeds - 1} (simulation-only)"
        print(format_table(rows, title))
        print(f"\nDone in {time.time() - t0:.0f}s.")
        return

    devices = [Device(u, seed=a.seed * 100_003 + u.user_id) for u in users]
    if a.sim_to_real:
        _sim_to_real(a, cfg, devices)
        print(f"\nDone in {time.time() - t0:.0f}s.")
        return
    coord = Coordinator(devices, cfg)

    ev = coord.evaluate()
    print(f"Held-out examples: {ev.n}. Reference predictors (MAE, bpm):")
    print(f"  tomorrow = today            {ev.mae_persistence:.3f}")
    print(f"  tomorrow = my 28-day mean   {ev.mae_baseline:.3f}")
    print(f"  untrained model             {ev.mae_model:.3f}\n")
    print(f"{'round':>5} {'sampled':>7} {'survived':>8} {'|update|':>8} {'epsilon':>8} {'MAE':>6}")

    def eps_col(e: float) -> str:
        return f"{e:8.2f}" if cfg.dp_enabled else f"{'-':>8}"

    rounds = _rounds(a, cfg)
    if rounds < a.rounds:
        print(f"Every device joins every round, so training stops at the participation cap: "
              f"{rounds} rounds, not {a.rounds}.")
    for r in range(1, rounds + 1):
        log = coord.train_round(r)
        mae = ""
        if r % a.eval_every == 0 or r == rounds:
            mae = f"{coord.evaluate().mae_model:6.3f}"
        if log.status != "ok":
            print(f"{r:5d} {log.sampled:7d} {'-':>8} {'-':>8} {eps_col(log.epsilon)} {mae}  ({log.status})")
        elif mae or r <= 3:
            print(f"{r:5d} {log.sampled:7d} {log.survivors:8d} {log.update_norm:8.3f} {eps_col(log.epsilon)} {mae}")

    ev = coord.evaluate()
    print(f"\nFinal federated model: MAE {ev.mae_model:.3f} bpm, RMSE {ev.rmse_model:.3f} bpm")
    if cfg.dp_enabled:
        print(f"Privacy (user-level, zero-out adjacency, delta={cfg.delta}, up to {cfg.max_colluders} colluding devices):")
        print(f"  vs. anyone holding the published model:  epsilon = {coord.release_epsilon():.2f}  ({coord.accountant.steps} rounds, q={cfg.sampling_rate})")
        print(f"  vs. the operator (sees who took part):   epsilon = {coord.operator_epsilon():.2f}  (<= {cfg.max_rounds_per_device} rounds per device)")
    else:
        print("Privacy: raw data stayed on devices; the operator saw only masked updates and their sum.")
        print("         No differential privacy (enable with --noise 1 or higher).")
    maes = {"federated model": ev.mae_model}
    if a.compare:
        maes["centralised, non-private"] = centralised_baseline(devices, seed=a.seed)
        print(f"Centralised, non-private reference: MAE {maes['centralised, non-private']:.3f} bpm")
    if a.verify:
        maes |= {"tomorrow = today": ev.mae_persistence, "tomorrow = my 28-day mean": ev.mae_baseline}
        print("\n" + report(coord.params, devices, users, maes))
    if a.show_transcript:
        print_transcript_sample(coord)
    print(f"\nDone in {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
