"""Checkpoint retention: the last 2 plus every 100th step (DECISIONS.md D-024)."""

from __future__ import annotations

from mismatch_rl import checkpoints as ck


def make(folder, steps, latest):
    for s in steps:
        (folder / f"global_step_{s}" / "actor").mkdir(parents=True)
        (folder / f"global_step_{s}" / "data.pt").write_text("x")
    if latest is not None:
        (folder / ck.LATEST_FILE).write_text(str(latest))


def test_a_300_step_run_keeps_the_last_two_and_every_100th(tmp_path):
    for step in range(25, 301, 25):  # prune after every save, as the trainer does
        make(tmp_path, [step], step)
        ck.prune_checkpoints(tmp_path)
    assert ck.checkpoint_steps(tmp_path) == [100, 200, 275, 300]


def test_checkpoints_from_before_a_resume_are_pruned(tmp_path):
    # Killed after the step-60 save attempt never finished; resumed from 50; now at 75.
    make(tmp_path, [25, 50, 75], 75)
    assert ck.prune_checkpoints(tmp_path) == [25]
    assert ck.checkpoint_steps(tmp_path) == [50, 75]


def test_an_unfinished_save_and_a_missing_latest_file_are_left_alone(tmp_path):
    make(tmp_path, [25, 50, 75], 50)  # 75 was being written when the run died
    assert ck.prune_checkpoints(tmp_path) == []
    assert ck.checkpoint_steps(tmp_path) == [25, 50, 75]
    other = tmp_path / "other"
    make(other, [25, 50, 75], None)
    assert ck.prune_checkpoints(other) == []


def test_steps_to_keep():
    assert ck.steps_to_keep([25, 50, 75, 100, 125, 150], 150, 2, 100) == {100, 125, 150}
    assert ck.steps_to_keep([100, 200, 300, 325], 325, 1, 100) == {100, 200, 300, 325}
    assert ck.steps_to_keep([], 0, 2, 100) == set()
    assert ck.checkpoint_steps("/nonexistent/folder") == []
