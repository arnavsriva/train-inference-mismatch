"""A smoke test that stops itself once a step is checkpointed and resumes (D-072)."""

from __future__ import annotations

import json
import subprocess
import sys

from mismatch_rl import selfstop
from mismatch_rl.checkpoints import LATEST_FILE

RUN = {"run_id": "r", "stop_after_step": 2}


def write(run_dir, steps=(), latest=None, checks=()):
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    if latest is not None:
        (run_dir / "checkpoints" / LATEST_FILE).write_text(str(latest))
    (run_dir / selfstop.METRICS_FILE).write_text("".join(json.dumps({"step": s, "kind": "train"}) + "\n" for s in steps))
    (run_dir / selfstop.RESUME_CHECKS_FILE).write_text("".join(json.dumps(c) + "\n" for c in checks))
    return run_dir


def test_a_launch_stops_itself_only_while_the_run_has_no_checkpoint_at_that_step(tmp_path):
    assert selfstop.wanted(RUN, tmp_path) == 2
    assert selfstop.wanted({"run_id": "r"}, tmp_path) is None
    # A launch that failed before the step leaves nothing behind that changes this (O-065).
    assert selfstop.wanted(RUN, write(tmp_path, steps=(1,))) == 2
    assert selfstop.wanted(RUN, write(tmp_path, steps=(1,), latest=1)) == 2
    assert selfstop.wanted(RUN, write(tmp_path, steps=(1, 2), latest=2)) is None  # checkpointed there: the next launch resumes


def test_the_stop_waits_for_the_step_to_be_logged_and_checkpointed(tmp_path):
    assert not selfstop.reached(write(tmp_path, steps=(1, 2)), 2)  # logged, not checkpointed yet
    assert not selfstop.reached(write(tmp_path, steps=(1,), latest=2), 2)  # checkpointed, the step not logged yet
    assert selfstop.reached(write(tmp_path, steps=(1, 2), latest=2), 2)
    # A validation-only record of that step is not the training step.
    (tmp_path / selfstop.METRICS_FILE).write_text(json.dumps({"step": 2, "kind": "val_only"}) + "\n" + '{"step": 2, "ki')
    assert not selfstop.reached(tmp_path, 2)


def test_a_process_is_stopped_with_what_it_started():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    selfstop.stop_group(process)
    assert process.poll() is not None
    selfstop.stop_group(process)  # already gone: no error


def check(**fields):
    restore = {"model": True, "optimizer": True, "lr_scheduler": True, "rng": True, "dataloader": False}
    values = {"first_val_acc_strict": 0.3, "resumed_val_acc_strict": 0.3, "first_val_acc_flex": 0.4, "resumed_val_acc_flex": 0.404, "flagged": False}
    return {"step": 2, "launch": 2, "restore": restore, **values, **fields}


def test_the_resume_test_passes_on_a_second_launch_that_restored_the_checkpoint(tmp_path):
    assert selfstop.resume_problems({"run_id": "r"}, tmp_path, launches=1) == []  # a run without the test
    assert "did not run" in selfstop.resume_problems(RUN, write(tmp_path), launches=1)[0]
    assert "left no record at step 2" in selfstop.resume_problems(RUN, write(tmp_path, checks=[check(step=1)]), launches=2)[0]
    assert selfstop.resume_problems(RUN, write(tmp_path, checks=[check()]), launches=2) == []
    broken = check(restore={"model": True, "optimizer": False})
    assert selfstop.resume_problems(RUN, write(tmp_path, checks=[check(), broken]), launches=2) == ["the checkpoint of step 2 did not restore ['optimizer']"]
    assert "did not restore ['model', 'optimizer']" in selfstop.resume_problems(RUN, write(tmp_path, checks=[check(restore=None)]), launches=2)[0]
    # A flagged difference is reported, not failed on (the trainer's own rule, D-052).
    flagged = check(resumed_val_acc_flex=0.43, flagged=True)
    assert selfstop.resume_problems(RUN, write(tmp_path, checks=[flagged]), launches=2) == []
    line = selfstop.resume_line(selfstop.resume_check(RUN, tmp_path))
    assert "val_acc_flex 0.4 then 0.43" in line and "FLAGGED" in line and "FLAGGED" not in selfstop.resume_line(check())
