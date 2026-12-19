"""The re-grade of saved validation text and the summary columns it fills (D-055, D-056)."""

from __future__ import annotations

import importlib.util
import json
import math

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("math_verify")

from mismatch_rl import regrade, reward  # noqa: E402
from mismatch_rl import runconfig as rc  # noqa: E402
from mismatch_rl.metrics import metric_keys  # noqa: E402
from mismatch_rl.runlog import REQUIRED_EVERY_STEP, RunLogger  # noqa: E402

SCRIPTS = rc.REPO_ROOT / "scripts"

# (response, reference, strict, flex v1, fixed flex): one of each kind.
BOTH = ("He needs 18.\n#### 18", "18", 1.0, 1.0, 1.0)
V1_MISSES = ("#### 3\nSo, Jon needs 3 tune-ups in that 30-day month.", "3", 1.0, 0.0, 1.0)
NO_HASHES = ("So the answer is 18.", "18", 0.0, 1.0, 1.0)
WRONG = ("3 + 14 = 17\n#### 17", "18", 0.0, 0.0, 0.0)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step(**extra) -> dict:
    metrics = {key: 0.5 for key in REQUIRED_EVERY_STEP}
    metrics.update({key: 0.01 for key in metric_keys("mismatch")})
    return metrics | extra


def count_words(texts, hf_repo, hf_revision=None):
    """Stands in for the model's tokenizer: one token per word."""
    assert (hf_repo, hf_revision) == ("test/words", "r1")
    return [len(text.split()) for text in texts]


def make_run(raw, run_id: str, launches: int = 1, limit: int = 1024) -> RunLogger:
    run_dir = raw / run_id
    run_dir.mkdir(parents=True)
    launch = {"started_utc": "2026-12-17T00:00:00+00:00", "git": {"commit": "abc", "dirty": False}, "gpu": [{"name": "NVIDIA A100"}]}
    meta = {"run_id": run_id, "phase": "P4", "purpose": "grid", "condition": "C1", "seed": 0, "total_steps": 50,
            "config_hash": "h", "launches": [launch] * launches, "model": {"hf_repo": "test/words", "hf_revision": "r1"},
            "verl_overrides": {"data.max_response_length": limit}}  # fmt: skip
    (run_dir / "run_meta.json").write_text(json.dumps(meta))
    return RunLogger(run_dir, run_id)


def write_validation(run_dir, step_number: int, problems: list[tuple]) -> dict:
    """validation/<step>.jsonl as a run from before D-056 wrote it; returns the accuracies it logged."""
    path = run_dir / "validation" / f"{step_number}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"input": f"problem {i}", "output": response, "gts": truth, "acc_strict": strict, "acc_flex": flex_v1, "uid": f"u{i}"}
        for i, (response, truth, strict, flex_v1, _) in enumerate(problems)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {"val_acc_strict": sum(p[2] for p in problems) / len(problems), "val_acc_flex": sum(p[3] for p in problems) / len(problems)}


def build(raw, out_dir, monkeypatch, capsys) -> tuple[int, pd.DataFrame | None, str]:
    """Run the re-grade, then the summary; returns the re-grade's exit code, the summary and what was printed."""
    problems, summary = out_dir / "validation_problems.parquet", out_dir / "summary.parquet"
    monkeypatch.setattr(regrade, "count_tokens", count_words)
    monkeypatch.setattr("sys.argv", ["regrade_validation.py", "--raw-dir", str(raw), "--out", str(problems), "--workers", "2"])
    code = load_script("regrade_validation").main()
    if code:
        return code, None, capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["build_summary.py", "--raw-dir", str(raw), "--out", str(summary)])
    assert load_script("build_summary").main() == 0
    return 0, pd.read_parquet(summary), capsys.readouterr().out


def validation_rows(summary: pd.DataFrame, run_id: str) -> pd.DataFrame:
    return summary[(summary["run_id"] == run_id) & summary["val_acc_flex_v1"].notna()].set_index("step")


def test_every_step_is_regraded_and_the_old_values_are_kept(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_a")
    log.log_validation_only(0, write_validation(log.run_dir, 0, [NO_HASHES, WRONG, WRONG, WRONG]))
    log.log_step(25, step(**write_validation(log.run_dir, 25, [BOTH, V1_MISSES, NO_HASHES, WRONG])), is_val_step=True)
    log.log_step(26, step(), is_val_step=False)

    code, summary, _ = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 0
    rows = validation_rows(summary, "run_a")
    assert list(rows.index) == [0, 25]
    assert rows["val_acc_flex_v1"].tolist() == [0.25, 0.5]  # what the run logged
    assert rows["val_acc_flex"].tolist() == [0.25, 0.75]  # the fixed extractor on the same text
    assert rows["val_acc_strict"].tolist() == [0.0, 0.5]  # unchanged
    assert rows["val_text_source"].tolist() == ["original", "original"]
    training = summary[summary["step"] == 26].iloc[0]
    assert math.isnan(training["val_acc_flex"]) and pd.isna(training["val_text_source"])

    problems = pd.read_parquet(tmp_path / "validation_problems.parquet")
    assert list(problems.columns) == regrade.PROBLEM_COLUMNS and len(problems) == 8
    second = problems[(problems["step"] == 25) & (problems["row"] == 1)].iloc[0]
    assert (second["uid"], second["acc_strict"], second["acc_flex_v1"], second["acc_flex"]) == ("u1", 1.0, 0.0, 1.0)
    assert set(problems["flex_version"]) == {reward.FLEX_VERSION} and set(problems["text_source"]) == {"original"}


def resumed_run(raw, run_id: str, later_correct: int) -> RunLogger:
    """Two launches; the second validated step 25 again and overwrote its file (200 problems)."""
    log = make_run(raw, run_id, launches=2)
    log.log_validation_only(0, write_validation(log.run_dir, 0, [WRONG] * 200))
    log.log_step(25, step(**write_validation(log.run_dir, 25, [BOTH] * 100 + [WRONG] * 100)), is_val_step=True)  # 0.500, first launch
    write_validation(log.run_dir, 25, [BOTH] * (later_correct - 2) + [V1_MISSES] * 2 + [WRONG] * (200 - later_correct))
    log.log_step(26, step(), is_val_step=False)
    return log


def test_a_later_launchs_text_is_used_when_its_strict_accuracy_is_within_the_limit(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    resumed_run(raw, "run_close", later_correct=102)  # strict 0.510 against 0.500: exactly at the limit
    resumed_run(raw, "run_far", later_correct=104)  # strict 0.520: above it

    code, summary, printed = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 0
    close, far = validation_rows(summary, "run_close"), validation_rows(summary, "run_far")
    assert close["val_text_source"].tolist() == ["original", "resumed"] == far["val_text_source"].tolist()
    assert close.loc[25, "val_acc_flex"] == 0.51 and math.isnan(far.loc[25, "val_acc_flex"])
    # Strict and the first extractor's value stay the standing, first-launch ones.
    for rows in (close, far):
        assert (rows.loc[25, "val_acc_strict"], rows.loc[25, "val_acc_flex_v1"]) == (0.5, 0.5)
    assert "run_close step 25: text from a later launch" in printed and "difference 0.010: used" in printed
    assert "run_far step 25" in printed and "left EMPTY" in printed


def test_the_summary_refuses_a_table_that_is_not_the_regrade_of_the_files(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_a")
    log.log_validation_only(0, write_validation(log.run_dir, 0, [BOTH, WRONG]))
    assert build(raw, tmp_path, monkeypatch, capsys)[0] == 0

    summary_script = load_script("build_summary")
    monkeypatch.setattr("sys.argv", ["build_summary.py", "--raw-dir", str(raw), "--out", str(tmp_path / "summary.parquet")])
    write_validation(log.run_dir, 0, [BOTH, BOTH])  # the file changes after the re-grade
    with pytest.raises(SystemExit, match="regrade_validation.py"):
        summary_script.main()
    (tmp_path / "validation_problems.parquet").unlink()  # no table at all
    with pytest.raises(SystemExit, match="regrade_validation.py"):
        summary_script.main()


def test_text_that_does_not_give_the_standing_validation_is_not_called_original(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_a")  # one launch, so nothing marks the file as overwritten
    logged = write_validation(log.run_dir, 0, [BOTH, WRONG])
    log.log_validation_only(0, logged | {"val_acc_strict": 1.0})
    with pytest.raises(SystemExit, match="not the original launch's"):
        build(raw, tmp_path, monkeypatch, capsys)


def test_the_regrade_stops_if_it_does_not_reproduce_a_files_own_scores(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_a")
    response, truth, strict, _, fixed = V1_MISSES
    log.log_validation_only(0, write_validation(log.run_dir, 0, [(response, truth, strict, 1.0, fixed)]))  # the file claims v1 was right
    code, _, printed = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 1 and "run_a step 0: 1 of 1 rows" in printed
    assert not (tmp_path / "validation_problems.parquet").exists()


def test_a_run_logged_with_the_fixed_extractor_keeps_both_of_its_values(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_new")
    path = log.run_dir / "validation" / "0.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {"input": f"p{i}", "output": r, "gts": t, "acc_strict": s, "acc_flex": fixed, "acc_flex_v1": v1, "uid": f"u{i}"}
        for i, (r, t, s, v1, fixed) in enumerate([BOTH, V1_MISSES, NO_HASHES, WRONG])
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    log.log_validation_only(0, {"val_acc_strict": 0.5, "val_acc_flex": 0.75, "val_acc_flex_v1": 0.5})

    code, summary, _ = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 0
    row = validation_rows(summary, "run_new").loc[0]
    assert (row["val_acc_flex"], row["val_acc_flex_v1"], row["val_text_source"]) == (0.75, 0.5, "original")


def test_a_response_that_hit_the_token_limit_is_read_without_its_cut_off_line(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    # Ten words is the limit here. The first response reaches it and is cut mid-number; the
    # second ends the same way but is shorter, so that is simply its answer.
    cut = ("He sold 8000 copies.\n\n#### 8000\n\n#### 8000\n\n#### 8", "8000", 0.0, 0.0, 1.0)
    short = ("#### 8000\n\n#### 8", "8000", 0.0, 0.0, 0.0)
    # The third reaches the limit without marking an answer: 0 under flex (D-058), though the
    # first extractor read its last number, 18, and the last full line ends on 18 too.
    unmarked = ("She picks 12 and then 6 more, so 18\nthat is 18", "18", 0.0, 1.0, 0.0)
    log = make_run(raw, "run_cut", limit=10)
    log.log_validation_only(0, write_validation(log.run_dir, 0, [cut, short, unmarked, BOTH]))

    code, summary, printed = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 0 and "hit the token limit: 2 of 4; without a marked answer (flex 0): 1" in printed
    problems = pd.read_parquet(tmp_path / "validation_problems.parquet").set_index("row")
    assert problems["response_tokens"].tolist()[:3] == [10, 4, 12]
    assert problems["truncated"].tolist() == [True, False, True, False]
    assert problems["marks_answer"].tolist() == [True, True, False, True]
    assert problems["acc_flex"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert problems["acc_flex_v1"].tolist() == [0.0, 0.0, 1.0, 1.0]  # strict and v1 never use the rules
    row = validation_rows(summary, "run_cut").loc[0]
    assert (row["val_acc_flex"], row["val_acc_flex_v1"], row["val_acc_strict"], row["val_truncated_frac"]) == (0.5, 0.5, 0.25, 0.5)


def test_the_limit_and_the_tokenizer_come_from_the_runs_own_record(tmp_path):
    log = make_run(tmp_path, "run_a", limit=256)
    assert regrade.run_tokenizer_and_limit(log.run_dir) == ("test/words", "r1", 256)
    assert regrade.is_truncated(256, 256) and not regrade.is_truncated(255, 256)
    (log.run_dir / "run_meta.json").write_text(json.dumps({"run_id": "run_a"}))
    with pytest.raises(SystemExit, match="max_response_length"):
        regrade.run_tokenizer_and_limit(log.run_dir)


def test_rows_kept_from_a_summary_made_before_the_fix_are_renamed(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    log = make_run(raw, "run_a")
    log.log_validation_only(0, write_validation(log.run_dir, 0, [BOTH, WRONG]))
    old = pd.DataFrame([{"run_id": "run_elsewhere", "step": 0, "kind": "val_only", "val_acc_flex": 0.47, "val_acc_strict": 0.002}])
    old.to_parquet(tmp_path / "summary.parquet")

    code, summary, _ = build(raw, tmp_path, monkeypatch, capsys)
    assert code == 0
    kept = summary[summary["run_id"] == "run_elsewhere"].iloc[0]
    assert kept["val_acc_flex_v1"] == 0.47 and math.isnan(kept["val_acc_flex"]) and pd.isna(kept["val_text_source"])
