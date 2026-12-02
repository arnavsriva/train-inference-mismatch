"""Checkpoint retention: the last 2 checkpoints plus every 100th step (DECISIONS.md D-024).

verl writes `<checkpoint dir>/global_step_<N>/` every `save_freq` steps and records the
newest complete one in `latest_checkpointed_iteration.txt`; resuming reads that file.
verl's own rotation (`trainer.max_actor_ckpt_to_keep`) is switched off in configs/base.yaml
because it keeps its list in memory: after a resume it no longer knows the checkpoints
written before, and it cannot keep every 100th. This reads the folder instead, so it is
right after any number of resumes.

Standard library only.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

LATEST_FILE = "latest_checkpointed_iteration.txt"
_STEP_DIR = re.compile(r"^global_step_(\d+)$")


def checkpoint_steps(folder: str | os.PathLike) -> list[int]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(int(m.group(1)) for p in folder.iterdir() if p.is_dir() and (m := _STEP_DIR.match(p.name)))


def latest_step(folder: str | os.PathLike) -> int | None:
    """The step verl will resume from, or None if there is no complete checkpoint."""
    path = Path(folder) / LATEST_FILE
    if not path.exists():
        return None
    text = path.read_text().strip()
    return int(text) if text.isdigit() else None


def steps_to_keep(steps: list[int], latest: int | None, keep_last: int, keep_every: int) -> set[int]:
    """Which checkpoints stay: the `keep_last` newest up to `latest`, every multiple of
    `keep_every`, and anything newer than `latest` (a save that has not finished, which a
    resume will overwrite)."""
    if latest is None:
        return set(steps)  # nothing is known to be complete yet: delete nothing
    done = [s for s in steps if s <= latest]
    keep = set(done[-keep_last:]) if keep_last > 0 else set()
    keep |= {s for s in steps if keep_every > 0 and s % keep_every == 0}
    keep |= {s for s in steps if s > latest}
    return keep


def prune_checkpoints(folder: str | os.PathLike, keep_last: int = 2, keep_every: int = 100) -> list[int]:
    """Delete the checkpoints `steps_to_keep` does not keep. Returns the steps deleted."""
    steps = checkpoint_steps(folder)
    keep = steps_to_keep(steps, latest_step(folder), keep_last, keep_every)
    removed = [s for s in steps if s not in keep]
    for step in removed:
        shutil.rmtree(Path(folder) / f"global_step_{step}", ignore_errors=True)
    return removed
