"""Local per-run logging: one JSONL line per step, plus log-ratio histograms as parquet.

Layout of a run directory ($RESULTS_DIR/raw/<run_id>/):

    run_meta.json                     written by scripts/launch.py before training starts
    metrics.jsonl                     one line per training step (and one for step 0 validation)
    histograms/step_000100.parquet    per-token log-ratio histogram, every `hist_freq` steps
    validation/<step>.jsonl           verl's dump of every validation problem: prompt, answer, score
    resume_checks.jsonl               one line per validation repeated by a later launch (D-052)
    val_resumed/step_<n>.jsonl        the repeating launch's per-problem dump of that validation
                                      (step_<n>.launch_<k>.jsonl for a second repeat of one step)
    checkpoints/                      verl's checkpoints

One validation stands per step: the original launch's (DECISIONS.md D-052). A launch that
resumes from a checkpoint, or starts again from step 0, validates the same weights a second
time; that result is a resume check, kept out of metrics.jsonl and out of validation/. No
launch ever writes over a validation/<step>.jsonl that an earlier launch's standing validation
produced (DECISIONS.md D-055).

A step that lacks a required metric raises MissingMetricsError: missing metrics mean a
failed run (CLAUDE.md), and failing at the step is better than finding out afterwards.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from mismatch_rl.metrics import POSITION_BUCKETS, STAT_NAMES

METRICS_FILE = "metrics.jsonl"
HIST_DIR = "histograms"
# Per-problem validation outcomes. The pre-registered bootstrap resamples validation
# problems (DECISIONS.md D-021), so the accuracy alone is not enough.
VALIDATION_DIR = "validation"
# Validations repeated by a later launch (D-052): not results, a check on the resume.
RESUME_CHECKS_FILE = "resume_checks.jsonl"
RESUMED_VALIDATION_DIR = "val_resumed"
# verl names a dump <step>.jsonl inside the folder it is given. A resumed launch gives it this
# folder inside val_resumed/, and the file is renamed to step_<n>.jsonl once it is written.
_INCOMING_PREFIX = ".launch_"
# A repeated validation further than this from the original, in val_acc_flex, is flagged.
RESUME_FLAG_ABOVE = 0.01

# Required at every training step. Names on the right are verl 0.9.1's.
REQUIRED_EVERY_STEP: tuple[str, ...] = (
    "critic/score/mean",  # reward
    "actor/entropy",
    "actor/grad_norm",
    "response_length/mean",
    *(f"mismatch/{name}" for name in STAT_NAMES),  # gap, k3 KL, max/p99 ratio, frac > 0.1
    *(f"mismatch/{bucket}/n_tokens" for bucket, _, _ in POSITION_BUCKETS),
)
# Required at validation steps: greedy validation accuracy under both extractors of the
# math-verify reward (DECISIONS.md D-022, D-023). scripts/launch.py's completeness check
# and the step log both enforce it.
VAL_ACC_STRICT = "val_acc_strict"  # math-verify on the line after the last "####" (= training reward)
VAL_ACC_FLEX = "val_acc_flex"  # math-verify on the last answer anywhere (primary metric of the fit)
REQUIRED_AT_VALIDATION: tuple[str, ...] = (VAL_ACC_STRICT, VAL_ACC_FLEX)


class MissingMetricsError(RuntimeError):
    pass


def _jsonable(value):
    """Plain Python for json: numpy/torch scalars become floats, nan/inf become null."""
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        try:
            value = value.item()
        except (ValueError, RuntimeError):
            return str(value)
    if isinstance(value, bool | int | str) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def missing_required(metrics: dict, is_val_step: bool) -> list[str]:
    missing = []
    for key in REQUIRED_EVERY_STEP:
        if key not in metrics:
            missing.append(key)
        elif _jsonable(metrics[key]) is None:
            # The headline statistics must be real numbers; only empty position buckets may be nan.
            missing.append(f"{key} (non-finite)")
    if is_val_step:
        for key in REQUIRED_AT_VALIDATION:
            if key not in metrics:
                missing.append(f"{key} (validation accuracy)")
            elif _jsonable(metrics[key]) is None:
                missing.append(f"{key} (non-finite)")
    return missing


def validation_steps(total_steps: int, test_freq: int, before_train: bool = True) -> list[int]:
    """The steps at which verl validates: every `test_freq` steps, the last step, and step 0."""
    if test_freq <= 0:
        return []
    steps = {s for s in range(test_freq, total_steps + 1, test_freq)} | {total_steps}
    return sorted(steps | ({0} if before_train else set()))


def missing_validation_dumps(run_dir: str | os.PathLike, steps: list[int]) -> list[int]:
    """Validation steps whose per-problem file is absent or empty."""
    folder = Path(run_dir) / VALIDATION_DIR
    return [s for s in steps if not ((path := folder / f"{s}.jsonl").exists() and path.stat().st_size > 0)]


class RunLogger:
    def __init__(self, run_dir: str | os.PathLike, run_id: str):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / HIST_DIR).mkdir(exist_ok=True)
        self.metrics_path = self.run_dir / METRICS_FILE

    def _append(self, record: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def log_step(self, step: int, metrics: dict, is_val_step: bool) -> None:
        """Append one training step. Raises MissingMetricsError if a required metric is absent."""
        missing = missing_required(metrics, is_val_step)
        record = {"run_id": self.run_id, "step": int(step), "kind": "train", "time": time.time()}
        record.update({str(k): _jsonable(v) for k, v in metrics.items()})
        self._append(record)  # written even when incomplete, so the failure can be inspected
        if missing:
            raise MissingMetricsError(f"step {step} is missing required metrics: {missing}")

    def log_validation_only(self, step: int, metrics: dict) -> None:
        """Append a validation-only record (the validation verl runs before step 1)."""
        record = {"run_id": self.run_id, "step": int(step), "kind": "val_only", "time": time.time()}
        record.update({str(k): _jsonable(v) for k, v in metrics.items()})
        self._append(record)

    def log_resume_check(self, step: int, launch: int | None, first: dict, resumed: dict, restore: dict | None) -> dict:
        """Append one resume check: the validation a later launch repeated at `step`.

        `first` is the standing record of that step, `resumed` this launch's validation
        metrics, `restore` what the checkpoint restored (None when there was no checkpoint).
        """
        record = {"run_id": self.run_id, "step": int(step), "kind": "resume_check", "time": time.time(), "launch": launch}
        record.update(resume_check_values(first, resumed))
        record["restore"] = restore
        with open(self.run_dir / RESUME_CHECKS_FILE, "a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return record

    def save_histogram(self, step: int, rows: list[dict]) -> Path:
        import pandas as pd

        frame = pd.DataFrame(rows)
        frame.insert(0, "step", int(step))
        frame.insert(0, "run_id", self.run_id)
        path = self.run_dir / HIST_DIR / f"step_{int(step):06d}.parquet"
        frame.to_parquet(path, index=False)
        return path


def resume_check_values(first: dict, resumed: dict) -> dict:
    """The two validations of one step side by side, their difference and the flag."""
    values = {}
    for name in (VAL_ACC_FLEX, VAL_ACC_STRICT):
        values[f"first_{name}"] = _jsonable(first.get(name))
        values[f"resumed_{name}"] = _jsonable(resumed.get(name))
    a, b = values[f"first_{VAL_ACC_FLEX}"], values[f"resumed_{VAL_ACC_FLEX}"]
    diff = abs(a - b) if a is not None and b is not None else None
    values["abs_diff_val_acc_flex"] = diff
    # 1e-9: 0.570 - 0.560 must not be flagged for being 0.010000000000000009.
    values["flagged"] = diff is not None and diff > RESUME_FLAG_ABOVE + 1e-9
    return values


def resumed_validation_incoming(run_dir: str | os.PathLike, launch: int | None) -> Path:
    """The folder a resumed launch hands to verl for the dump of its repeated validation."""
    return Path(run_dir) / RESUMED_VALIDATION_DIR / f"{_INCOMING_PREFIX}{launch or 'unknown'}"


def file_resumed_validation(folder: str | os.PathLike, step: int) -> Path | None:
    """Rename a repeated validation's dump to val_resumed/step_<n>.jsonl; None if `folder` is not one of ours.

    Called for every dump verl writes, right after it is written. A dump in any other folder
    (validation/ above all) is left alone. A second repeat of one step, by a later launch,
    keeps the first one's file and is named step_<n>.launch_<k>.jsonl.
    """
    folder = Path(folder)
    if folder.parent.name != RESUMED_VALIDATION_DIR or not folder.name.startswith(_INCOMING_PREFIX):
        return None
    written = folder / f"{step}.jsonl"
    if not written.exists():
        return None
    target = folder.parent / f"step_{step}.jsonl"
    if target.exists():
        target = folder.parent / f"step_{step}{folder.name}.jsonl"
    written.replace(target)
    try:
        folder.rmdir()
    except OSError:
        pass  # another dump is still on its way into it
    return target


def resumed_validation_files(run_dir: str | os.PathLike, step: int) -> list[Path]:
    """The dumps of the validations of `step` repeated by later launches, first repeat first."""
    folder = Path(run_dir) / RESUMED_VALIDATION_DIR
    later = sorted(folder.glob(f"step_{step}{_INCOMING_PREFIX}*.jsonl"), key=lambda p: (len(p.name), p.name))
    first = folder / f"step_{step}.jsonl"
    return ([first] if first.exists() else []) + later


def read_metrics(path: str | os.PathLike) -> list[dict]:
    """Read metrics.jsonl: one record per (kind, step).

    Training steps keep their last record: a resumed run re-executes the steps after its
    last checkpoint and appends them again, and the later ones are the run that went on.
    The step-0 validation keeps its first record: a launch that starts again from step 0
    validates the same untrained weights, and the original launch's validation stands
    (D-052). Since D-052 a later launch no longer writes that record at all; this rule
    covers the runs logged before it.
    """
    kept: dict[tuple[str, int], dict] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                key = (record.get("kind", "train"), record["step"])
                if key[0] == "val_only" and key in kept:
                    continue
                kept[key] = record
    return [kept[key] for key in sorted(kept, key=lambda k: (k[1], k[0] != "val_only"))]


def standing_validation(path: str | os.PathLike, step: int) -> dict | None:
    """The validation that stands at `step` in metrics.jsonl, or None if there is none."""
    if not Path(path).exists():
        return None
    for record in read_metrics(path):
        if record["step"] == step and record.get(VAL_ACC_FLEX) is not None:
            return record
    return None


def read_resume_checks(run_dir: str | os.PathLike) -> list[dict]:
    path = Path(run_dir) / RESUME_CHECKS_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
