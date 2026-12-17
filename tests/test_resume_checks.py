"""One validation stands per step, the original launch's; repeats are resume checks (D-052)."""

from __future__ import annotations

import importlib.util
import json
import math

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from mismatch_rl import runconfig as rc  # noqa: E402
from mismatch_rl.metrics import metric_keys  # noqa: E402
from mismatch_rl.runlog import REQUIRED_EVERY_STEP, RunLogger  # noqa: E402

SCRIPTS = rc.REPO_ROOT / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step(**extra) -> dict:
    metrics = {key: 0.5 for key in REQUIRED_EVERY_STEP}
    metrics.update({key: 0.01 for key in metric_keys("mismatch")})
    return metrics | extra


def make_run(raw, run_id: str, launches: int) -> RunLogger:
    run_dir = raw / run_id
    run_dir.mkdir(parents=True)
    launch = {"started_utc": "2026-12-17T00:00:00+00:00", "git": {"commit": "abc", "dirty": False}, "gpu": [{"name": "NVIDIA A100"}]}
    meta = {"run_id": run_id, "phase": "P4", "purpose": "grid", "condition": "C1", "seed": 0, "total_steps": 50,
            "config_hash": "h", "launches": [launch] * launches}  # fmt: skip
    (run_dir / "run_meta.json").write_text(json.dumps(meta))
    return RunLogger(run_dir, run_id)


def dump(run_dir, folder: str, step_number: int, flex_correct: int, strict_correct: int, n: int = 500) -> None:
    path = run_dir / folder / f"{step_number}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"acc_flex": float(i < flex_correct), "acc_strict": float(i < strict_correct)} for i in range(n)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_a_resume_check_from_the_trainer_stays_out_of_the_summary(tmp_path):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_resumed", launches=2)
    log.log_validation_only(0, {"val_acc_flex": 0.470, "val_acc_strict": 0.002})
    log.log_step(25, step(val_acc_flex=0.570, val_acc_strict=0.572), is_val_step=True)
    dump(log.run_dir, "validation", 25, 285, 286)
    # launch 2 resumes from step 25: its validation is a resume check with its own dump
    first = {"val_acc_flex": 0.570, "val_acc_strict": 0.572}
    log.log_resume_check(25, 2, first, {"val_acc_flex": 0.556, "val_acc_strict": 0.560}, dict.fromkeys(("model", "rng"), True))
    dump(log.run_dir, "validation_resume/launch_2", 25, 278, 280)
    log.log_step(26, step(), is_val_step=False)

    summary = load_script("build_summary").load_run(log.run_dir)
    validated = summary.dropna(subset=["val_acc_flex"])
    assert list(validated["step"]) == [0, 25] and list(validated["val_acc_flex"]) == [0.470, 0.570]
    assert "resume_check" not in set(summary["kind"])
    assert not [c for c in summary.columns if "resumed" in c or c.startswith("first_")]

    (row,) = load_script("build_resume_checks").run_resume_checks(log.run_dir)
    assert (row["run_id"], row["step"], row["launch"]) == ("run_resumed", 25, 2)
    assert row["first_val_acc_flex"] == 0.570 and row["resumed_val_acc_flex"] == 0.556
    assert row["first_val_acc_strict"] == 0.572 and row["resumed_val_acc_strict"] == 0.560
    assert row["flagged"] is True and row["restore_ok"] is True and row["max_abs_diff_mismatch"] is None
    assert row["source"] == "resume_checks.jsonl" and row["per_problem_file"] == "validation_resume/launch_2/25.jsonl"


def test_runs_logged_before_the_rule_yield_their_resume_checks_too(tmp_path):
    raw = tmp_path / "raw"
    # A run that started again from step 0: two step-0 records, the dump is the second launch's.
    again = make_run(raw, "run_started_again", launches=2)
    again.log_validation_only(0, {"val_acc_flex": 0.472, "val_acc_strict": 0.004})
    again.log_validation_only(0, {"val_acc_flex": 0.484, "val_acc_strict": 0.002})
    dump(again.run_dir, "validation", 0, 242, 1)
    again.log_step(25, step(val_acc_flex=0.5, val_acc_strict=0.5), is_val_step=True)
    dump(again.run_dir, "validation", 25, 250, 250)
    # A run resumed from step 25: metrics hold the original validation, the dump was overwritten.
    resumed = make_run(raw, "run_resumed_old", launches=2)
    resumed.log_step(25, step(val_acc_flex=0.570, val_acc_strict=0.572), is_val_step=True)
    dump(resumed.run_dir, "validation", 25, 281, 282)
    # A run launched once: a dump that disagrees is not a resume check.
    once = make_run(raw, "run_once", launches=1)
    once.log_step(25, step(val_acc_flex=0.570, val_acc_strict=0.572), is_val_step=True)
    dump(once.run_dir, "validation", 25, 281, 282)

    script = load_script("build_resume_checks")
    (a,) = script.run_resume_checks(again.run_dir)
    assert (a["step"], a["launch"], a["first_val_acc_flex"], a["resumed_val_acc_flex"], a["flagged"]) == (0, 2, 0.472, 0.484, True)
    assert a["source"].startswith("metrics.jsonl") and "overwritten" in a["per_problem_file"]
    (b,) = script.run_resume_checks(resumed.run_dir)
    assert (b["step"], b["launch"], b["first_val_acc_flex"]) == (25, None, 0.570)
    assert math.isclose(b["resumed_val_acc_flex"], 0.562) and math.isclose(b["resumed_val_acc_strict"], 0.564)
    assert b["flagged"] is False and b["source"].startswith("validation file")
    assert script.run_resume_checks(once.run_dir) == []

    # The summary keeps the original step-0 validation of the run that started again.
    summary = load_script("build_summary").load_run(again.run_dir)
    assert summary[summary["step"] == 0]["val_acc_flex"].tolist() == [0.472]


def test_the_parquet_has_the_columns_of_the_rule(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_resumed", launches=2)
    log.log_step(25, step(val_acc_flex=0.570, val_acc_strict=0.572), is_val_step=True)
    log.log_resume_check(25, 2, {"val_acc_flex": 0.570, "val_acc_strict": 0.572}, {"val_acc_flex": 0.566, "val_acc_strict": 0.566}, None)
    script = load_script("build_resume_checks")
    out = tmp_path / "resume_checks.parquet"
    monkeypatch.setattr("sys.argv", ["build_resume_checks.py", "--raw-dir", str(raw), "--out", str(out)])
    assert script.main() == 0 and script.main() == 0  # rebuilding gives the same file
    table = pd.read_parquet(out)
    assert list(table.columns) == script.COLUMNS and len(table) == 1
    for column in ("run_id", "step", "first_val_acc_flex", "resumed_val_acc_flex", "first_val_acc_strict", "resumed_val_acc_strict", "max_abs_diff_mismatch"):
        assert column in table.columns
    row = table.iloc[0]
    assert row["step"] == 25 and row["launch"] == 2 and not row["flagged"]
    assert pd.isna(row["max_abs_diff_mismatch"]) and pd.isna(row["restore_ok"])

    # No resume at all: an empty table with the same columns.
    monkeypatch.setattr("sys.argv", ["build_resume_checks.py", "--raw-dir", str(tmp_path / "none"), "--out", str(tmp_path / "empty.parquet")])
    assert script.main() == 0
    assert list(pd.read_parquet(tmp_path / "empty.parquet").columns) == script.COLUMNS
