"""The CLI runs the private federated pipeline on a real dataset's files."""

import json
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ppml_hr.data import generate_population
from ppml_hr.simulate import main


def _write_as_pmdata(root: Path, n_users: int, n_days: int) -> None:
    """Write synthetic users out in PMData's file format, so the CLI can read them as PMData."""
    start = date(2019, 11, 1)
    for u in generate_population(n_users, n_days, seed=1):
        d = root / f"p{u.user_id + 1:02d}" / "fitbit"
        d.mkdir(parents=True)
        s = u.signals
        days = [(start + timedelta(t)).isoformat() for t in range(n_days)]
        ok = [t for t in range(n_days) if not np.isnan(s["rhr"][t])]
        (d / "sleep_score.csv").write_text("sleep_log_entry_id,resting_heart_rate\n" + "".join(
            f"{t},{s['rhr'][t]}\n" for t in ok))
        (d / "sleep.json").write_text(json.dumps([{
            "logId": t, "dateOfSleep": days[t], "mainSleep": True, "type": "stages",
            "minutesAsleep": 60 * s["sleep_hours"][t], "timeInBed": 60 * s["sleep_hours"][t] / s["sleep_efficiency"][t],
            "levels": {"summary": {"deep": {"minutes": s["deep_sleep_min"][t]}, "rem": {"minutes": s["rem_sleep_min"][t]}}},
        } for t in ok]))
        (d / "steps.json").write_text(json.dumps([
            {"dateTime": f"{days[t]} 12:00:00", "value": str(int(s["steps"][t]))} for t in ok]))
        (d / "very_active_minutes.json").write_text(json.dumps([
            {"dateTime": f"{days[t]} 00:00:00", "value": str(int(s["hi_intensity_min"][t]))} for t in ok]))


def test_cli_trains_on_pmdata_files_and_beats_the_naive_predictor(tmp_path, capsys):
    _write_as_pmdata(tmp_path, n_users=10, n_days=60)
    (tmp_path / "p11" / "fitbit").mkdir(parents=True)  # a participant with no files: excluded

    main(["--dataset", "pmdata", "--data-dir", str(tmp_path), "--rounds", "15", "--eval-every", "15"])

    out = capsys.readouterr().out
    assert "10 users" in out
    # Small-population defaults let every round go ahead. (A round can still abort
    # when simulated dropouts leave too few devices to unmask the sum.)
    assert "skipped" not in out
    final = float(re.search(r"Final federated model: MAE ([\d.]+)", out).group(1))
    baseline = float(re.search(r"tomorrow = my 28-day mean\s+([\d.]+)", out).group(1))
    assert final < baseline


def _write_as_lifesnaps(root: Path, n_users: int, n_days: int) -> None:
    start = date(2021, 5, 24)
    cols = ["id", "date", "nremhr", "rmssd", "minutesAsleep", "sleep_duration", "full_sleep_breathing_rate",
            "nightly_temperature", "spo2", "steps", "very_active_minutes"]
    lines = [",".join(cols)]
    for u in generate_population(n_users, n_days, seed=2):
        s = u.signals
        for t in range(n_days):
            if np.isnan(s["rhr"][t]):
                continue
            minutes = 60 * s["sleep_hours"][t]
            lines.append(",".join(str(v) for v in [
                f"user{u.user_id}", (start + timedelta(t)).isoformat(), s["rhr"][t], s["hrv"][t], minutes,
                minutes / s["sleep_efficiency"][t] * 60_000, s["resp_rate"][t], 34 + s["skin_temp_dev"][t],
                s["spo2"][t], s["steps"][t], s["hi_intensity_min"][t]]))
    (root / "daily_fitbit_sema_df_unprocessed.csv").write_text("\n".join(lines) + "\n")


def test_cli_trains_on_lifesnaps_file(tmp_path, capsys):
    _write_as_lifesnaps(tmp_path, n_users=10, n_days=60)

    main(["--dataset", "lifesnaps", "--data-dir", str(tmp_path), "--rounds", "15", "--eval-every", "15"])

    out = capsys.readouterr().out
    assert "Loaded lifesnaps: 10 users" in out
    assert "Final federated model" in out


def test_synthetic_users_are_calibrated_to_the_real_datasets_by_default(capsys):
    main(["--users", "60", "--days", "90", "--rounds", "2", "--eval-every", "2"])
    assert "calibrated to pmdata, lifesnaps, stanford" in capsys.readouterr().out

    main(["--generator", "literature", "--users", "60", "--days", "90", "--rounds", "2", "--eval-every", "2"])
    assert "hand-set" in capsys.readouterr().out


def test_sim_to_real_scores_real_and_synthetic_training_on_the_same_real_days(tmp_path, capsys):
    _write_as_pmdata(tmp_path, n_users=10, n_days=60)

    main(["--dataset", "pmdata", "--data-dir", str(tmp_path), "--sim-to-real",
          "--users", "40", "--days", "60", "--rounds", "3"])

    out = capsys.readouterr().out
    maes = dict(re.findall(r"trained on (.+?):\s+MAE ([\d.]+)", out))
    assert set(maes) == {"the real users", "synthetic users calibrated to pmdata", "hand-set synthetic users"}
    assert re.search(r"scored on (\d+) held-out real nights", out)


def test_with_dp_on_a_real_dataset_no_round_is_run_after_every_device_hits_its_cap(tmp_path, capsys):
    # Every device joins every round, so once all have used their 12 rounds no
    # later round can go ahead, and charging the privacy budget for it is pure loss.
    _write_as_pmdata(tmp_path, n_users=10, n_days=60)

    main(["--dataset", "pmdata", "--data-dir", str(tmp_path), "--noise", "1", "--rounds", "20", "--eval-every", "20"])

    out = capsys.readouterr().out
    assert "only 0 devices" not in out
    assert re.search(r"\((\d+) rounds, q=1\.0\)", out).group(1) == "12"


def test_ground_truth_modes_refuse_a_real_dataset(tmp_path, capsys):
    import pytest

    for flag in ("--verify", "--tradeoff"):
        with pytest.raises(SystemExit):
            main(["--dataset", "pmdata", "--data-dir", str(tmp_path), flag])
        assert f"{flag} needs synthetic data" in capsys.readouterr().err


def test_with_dp_only_the_real_users_stop_at_the_cap_in_sim_to_real(tmp_path, capsys):
    # Synthetic training samples a fraction of devices per round, so the cap never
    # binds it; cutting its rounds to the real users' 12 would only weaken it.
    _write_as_pmdata(tmp_path, n_users=10, n_days=60)

    main(["--dataset", "pmdata", "--data-dir", str(tmp_path), "--sim-to-real", "--noise", "1",
          "--users", "200", "--days", "60", "--rounds", "14"])

    rounds = dict(re.findall(r"trained on (.+?):\s+MAE [\d.]+\s+\((\d+) rounds\)", capsys.readouterr().out))
    assert rounds == {"the real users": "12", "synthetic users calibrated to pmdata": "14",
                      "hand-set synthetic users": "14"}


def test_tradeoff_refuses_to_sample_every_device(capsys):
    # Its schedules cap each device at 8 or 12 rounds; with every device in every
    # round, the later rounds would abort yet still be charged to the budget.
    import pytest

    with pytest.raises(SystemExit):
        main(["--tradeoff", "--sampling-rate", "1"])
    assert "--sampling-rate" in capsys.readouterr().err


def _write_as_stanford(root: Path) -> None:
    # Includes a night the loader must drop (far above the median), so the test
    # also shows that cleaning runs on data loaded from JSON.
    lines = ["user,date,rhr,steps,sleep_hours,sleep_efficiency,deep_sleep_min,rem_sleep_min"]
    for d in range(40):
        rhr = 140.0 if d == 20 else 60.0 + d % 5
        sleep = "7.5,0.9,80,95" if d % 3 else ",,,"
        lines.append(f"AAA,{date(2024, 1, 1) + timedelta(d)},{rhr},{4000 + 10 * d},{sleep}")
    (root / "stanford_daily.csv").write_text("\n".join(lines) + "\n")


def test_each_dataset_loads_the_same_from_its_exported_json(tmp_path):
    from ppml_hr.datasets import DATASETS, export_daily, load_daily

    writers = {"pmdata": lambda r: _write_as_pmdata(r, 4, 50), "lifesnaps": lambda r: _write_as_lifesnaps(r, 4, 50),
               "stanford": _write_as_stanford}
    for name, write in writers.items():
        root = tmp_path / name
        root.mkdir()
        write(root)
        path = tmp_path / f"{name}.json"

        export_daily(name, root, path)

        from_source, from_json = DATASETS[name][1](root), load_daily(name, path)
        assert len(from_json) == len(from_source) > 0
        for a, b in zip(from_source, from_json):
            assert (a.user_id, a.start_weekday) == (b.user_id, b.start_weekday)
            for k in a.signals:
                np.testing.assert_array_equal(a.signals[k], b.signals[k], err_msg=f"{name} {k}")


def test_the_real_datasets_are_committed_and_used_without_a_download(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # no data/ folder here: nothing fetched

    main(["--dataset", "pmdata", "--rounds", "1", "--eval-every", "1"])

    assert "Loaded pmdata: 16 users with RHR" in capsys.readouterr().out


def test_each_committed_dataset_has_the_users_the_readme_reports():
    from ppml_hr.datasets import load_daily

    # README, "Real data": users with RHR, of all participants.
    for name, with_rhr, total in (("pmdata", 16, 16), ("lifesnaps", 43, 71), ("stanford", 117, 118)):
        users = load_daily(name)
        assert len(users) == total
        assert sum(np.isfinite(u.signals["rhr"]).any() for u in users) == with_rhr
