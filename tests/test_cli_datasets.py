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
        (d / "resting_heart_rate.json").write_text(json.dumps([
            {"dateTime": f"{days[t]} 00:00:00", "value": {"value": s["rhr"][t]}} for t in ok]))
        (d / "sleep.json").write_text(json.dumps([{
            "dateOfSleep": days[t], "mainSleep": True, "type": "stages",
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
