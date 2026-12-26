"""The P7 stop rule (D-076): a NaN, or reward under half its peak for 50 steps in a row."""

from __future__ import annotations

from mismatch_rl import stoprule


def step(n: int, reward: float, **more) -> dict:
    return {"step": n, "kind": "train", stoprule.REWARD: reward, **{name: 0.01 for name in stoprule.MISMATCH}, **more}


def test_a_healthy_run_is_not_stopped():
    records = [step(n, 0.4 + 0.001 * n) for n in range(1, 301)]
    r = stoprule.check(records)
    assert r["stop"] == [] and r["last_step"] == 300 and r["low_run"] == 0
    assert (r["peak_step"], round(r["peak"], 3)) == (300, 0.7)


def test_a_nan_or_a_missing_value_stops_the_run_and_names_the_metric():
    records = [step(1, 0.4), step(2, float("nan")), step(3, 0.4, **{"mismatch/k3_kl": float("inf")}), step(4, 0.4)]
    del records[3]["mismatch/is_ratio_max"]
    stops = stoprule.check(records)["stop"]
    assert len(stops) == 3
    assert stops[0].startswith("nan: step 2") and stoprule.REWARD in stops[0]
    assert "mismatch/k3_kl" in stops[1] and "mismatch/is_ratio_max" in stops[2]
    # Validation records carry no step metrics and are not training steps.
    assert stoprule.check([step(1, 0.4), {"step": 0, "kind": "val", "val_acc_flex": 0.5}])["stop"] == []


def test_collapse_needs_fifty_steps_in_a_row_under_half_the_peak():
    rise = [step(n, 0.6) for n in range(1, 101)]
    low = lambda first, count: [step(n, 0.29) for n in range(first, first + count)]  # noqa: E731
    # 49 low steps, one step back at half the peak exactly, then 49 more: never 50 in a row.
    records = rise + low(101, 49) + [step(150, 0.30)] + low(151, 49)
    r = stoprule.check(records)
    assert r["stop"] == [] and r["low_run"] == 49
    r = stoprule.check(rise + low(101, 50))
    assert len(r["stop"]) == 1 and "steps 101 to 150" in r["stop"][0] and "0.600 at step 1" in r["stop"][0]
    # It is reported once, at the fiftieth step, however long the run stays low.
    assert len(stoprule.check(rise + low(101, 80))["stop"]) == 1


def test_the_peak_is_the_best_step_so_far_and_a_resume_replaces_the_steps_it_repeats():
    # A slow start is not a collapse: early steps are compared with the peak up to them.
    records = [step(n, 0.1) for n in range(1, 61)] + [step(n, 0.8) for n in range(61, 70)]
    assert stoprule.check(records)["stop"] == []
    # A resume logs step 2 again: the later record counts.
    r = stoprule.check([step(1, 0.5), step(2, float("nan")), step(2, 0.5)])
    assert r["stop"] == [] and r["last_step"] == 2


# ---- The rule applied inside the run's container (D-084) -----------------------------------
# `wait` is what modal/app.py runs beside a training process. These tests run it beside a
# real process, with a metrics file written the way a run writes it.

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def sleeper(seconds: float) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])


def write(path: Path, records: list[dict], tail: str = "") -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail)


def test_wait_returns_the_exit_code_of_a_run_that_ends_by_itself(tmp_path):
    write(tmp_path / "metrics.jsonl", [step(n, 0.4) for n in range(1, 4)])
    process = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(0.3); sys.exit(7)"])
    out = stoprule.wait(process, tmp_path / "metrics.jsonl", seconds=30, interval=0.05)
    assert (out["outcome"], out["code"], out["reasons"]) == ("exited", 7, [])
    assert out["checks"] >= 1 and out["last_step"] == 3


def test_wait_stops_waiting_when_the_run_collapses_and_leaves_the_process_to_the_caller(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    rise = [step(n, 0.5) for n in range(1, 101)]
    write(metrics, rise + [step(n, 0.1) for n in range(101, 150)])  # 49 low steps: not yet
    process = sleeper(60)
    try:
        seen = []
        out = stoprule.wait(process, metrics, seconds=0.5, interval=0.05, on_check=seen.append)
        assert out["outcome"] == "timeout" and out["reasons"] == [] and seen[-1]["low_run"] == 49
        write(metrics, rise + [step(n, 0.1) for n in range(101, 151)])  # the 50th
        started = time.monotonic()
        out = stoprule.wait(process, metrics, seconds=30, interval=0.05)
        assert out["outcome"] == "stop" and out["reasons"][0].startswith("collapse:") and out["last_step"] == 150
        assert time.monotonic() - started < 5  # within a few intervals, not at the end of the wait
        assert process.poll() is None  # stopping it, with all it started, is the caller's
    finally:
        process.kill()
        process.wait()


def test_wait_stops_on_a_nan_written_as_null(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    write(metrics, [step(1, 0.4), step(2, 0.4, **{"mismatch/k3_kl": None})])
    process = sleeper(60)
    try:
        out = stoprule.wait(process, metrics, seconds=30, interval=0.05)
        assert out["outcome"] == "stop" and "mismatch/k3_kl" in out["reasons"][0]
    finally:
        process.kill()
        process.wait()


def test_wait_is_not_ended_by_a_missing_file_or_a_line_still_being_written(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    process = sleeper(60)
    try:
        out = stoprule.wait(process, metrics, seconds=0.3, interval=0.05)  # no file yet: the run has not logged a step
        assert out["outcome"] == "timeout" and out["last_step"] is None
        write(metrics, [step(1, 0.4), {"step": 0, "kind": "val", "val_acc_flex": 0.6}], tail='{"step": 2, "kind": "train", "critic/sc')
        out = stoprule.wait(process, metrics, seconds=0.3, interval=0.05)
        assert out["outcome"] == "timeout" and out["last_step"] == 1 and out["checks"] >= 1
        # No rule at all (an evaluation job): only the wait.
        out = stoprule.wait(process, None, seconds=0.2, interval=0.05)
        assert out["outcome"] == "timeout" and out["checks"] == 0
    finally:
        process.kill()
        process.wait()


@pytest.mark.repo_files  # modal/app.py and scripts/ are read from the checkout
def test_the_modal_container_applies_the_rule_and_a_stopped_run_is_final():
    source = (REPO_ROOT / "modal" / "app.py").read_text()
    # The container waits with the rule, on the run's own log, and ends the call without
    # raising (a raised call would be retried by Modal and the run would start again).
    assert "stoprule.wait(" in source and 'run_dir / "metrics.jsonl"' in source
    assert 'reason = "stop_rule"' in source and "code = process.wait(timeout=" not in source
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import modal_budget

    # A launch that ended by the rule is settled and billed like any ended launch.
    assert "stop_rule" in modal_budget.ATTEMPT_FINAL and "stop_rule" not in modal_budget.ATTEMPT_RESUMES
