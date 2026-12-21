"""A smoke test that stops itself once a step is checkpointed, to test the resume (D-072).

A run file with `stop_after_step: N` (smoke tests only) makes scripts/launch.py stop the
launch that reaches step N as soon as that step is logged and checkpointed, and start the
run again. The next launch resumes from that checkpoint; the trainer repeats the validation
of step N on the restored weights and writes the comparison to resume_checks.jsonl (D-052).

Standard library only.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from mismatch_rl.checkpoints import latest_step

METRICS_FILE = "metrics.jsonl"
RESUME_CHECKS_FILE = "resume_checks.jsonl"


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # a line still being written
            continue
    return records


def wanted(run: dict, run_dir: Path) -> int | None:
    """The step this launch must stop itself after, or None. A launch stops itself only
    while the run has no checkpoint at that step, so the run cannot stop twice; a launch
    that failed before the step (D-073) leaves the test to the next one."""
    step = run.get("stop_after_step")
    if step is None:
        return None
    latest = latest_step(Path(run_dir) / "checkpoints")
    return None if latest is not None and latest >= step else int(step)


def reached(run_dir: Path, step: int) -> bool:
    """Step `step` is logged and its checkpoint is the one a resume would load."""
    run_dir = Path(run_dir)
    latest = latest_step(run_dir / "checkpoints")
    if latest is None or latest < step:
        return False
    return any(r.get("kind", "train") == "train" and r.get("step", -1) >= step for r in _records(run_dir / METRICS_FILE))


def stop_group(process: subprocess.Popen) -> None:
    """Stop the training process and everything it started (Ray, vLLM), so that the next
    launch finds the GPU free. The process must have been started in its own session."""
    for sig, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 15)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=wait)
            break
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue
    # Ray starts its daemons in sessions of their own.
    ray = Path(sys.executable).parent / "ray"
    try:
        subprocess.run([str(ray) if ray.exists() else "ray", "stop", "--force"], capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pass


def resume_check(run: dict, run_dir: Path) -> dict | None:
    """The record of the resume check at the stop step (the last one written), or None."""
    checks = [r for r in _records(Path(run_dir) / RESUME_CHECKS_FILE) if r.get("step") == run.get("stop_after_step")]
    return checks[-1] if checks else None


def resume_problems(run: dict, run_dir: Path, launches: int) -> list[str]:
    """What is wrong with the resume test of a finished run; empty if it passed or the run
    has none. Passing: the run took a second launch, that launch repeated the validation of
    the stop step on the weights it loaded, and the checkpoint restored the model and the
    optimizer. Whether the repeat's accuracy is within the trainer's limit of the original
    (`flagged`) is reported, not failed on: the trainer's own rule (D-052) fails a flagged
    check only when the checkpoint also failed to restore something, and it has raised
    by then."""
    step = run.get("stop_after_step")
    if step is None:
        return []
    if launches < 2:
        return [f"the resume test did not run: the run finished in one launch without stopping after step {step}"]
    check = resume_check(run, run_dir)
    if check is None:
        return [f"the resume test left no record at step {step} in {RESUME_CHECKS_FILE}: the second launch did not resume from that checkpoint"]
    if missing := [part for part in ("model", "optimizer") if not (check.get("restore") or {}).get(part)]:
        return [f"the checkpoint of step {step} did not restore {missing}"]
    return []


def resume_line(check: dict) -> str:
    """One line for the launcher's output: the two validations of the stop step."""
    pairs = ", ".join(
        f"{name} {check.get(f'first_{name}')} then {check.get(f'resumed_{name}')}" for name in ("val_acc_strict", "val_acc_flex")
    )
    note = " FLAGGED: they differ by more than the trainer's limit" if check.get("flagged") else ""
    return f"validation at step {check.get('step')}, original launch then resumed: {pairs}.{note}"
