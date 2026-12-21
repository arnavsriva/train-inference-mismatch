"""What a run's logs say up to a given step: is everything logged, how fast is it, what does it cost.

Used for the step-25 check of a long Modal run (DECISIONS.md D-070) and to read a smoke
test's speed. It reads a run directory as scripts/launch.py and scripts/modal_fetch.py leave
it (metrics.jsonl, validation/, run_meta.json, gpu_usage.jsonl) and changes nothing.

Standard library only, so it runs on the machine that holds the fetched logs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from pathlib import Path

from mismatch_rl import gpu_usage

# The step metrics CLAUDE.md requires, by the names the trainer hook logs them under. The
# full list (with the per-position counts) is runlog.REQUIRED_EVERY_STEP, which needs torch.
HEADLINE = (
    "critic/score/mean",  # reward
    "actor/entropy",
    "actor/grad_norm",
    "response_length/mean",
    "mismatch/abs_log_ratio_mean",  # rollout-vs-trainer log-prob gap
    "mismatch/k3_kl",
    "mismatch/is_ratio_max",
    "mismatch/is_ratio_p99",
    "mismatch/frac_abs_log_ratio_gt_0p1",
)
VALIDATION = ("val_acc_strict", "val_acc_flex")
TIMINGS = ("gen", "old_log_prob", "update_actor", "save_checkpoint", "testing", "step")
SHOWN = (
    "critic/score/mean", "response_length/mean", "response_length/clip_ratio", "actor/entropy", "actor/grad_norm",
    "mismatch/abs_log_ratio_mean", "mismatch/k3_kl", "mismatch/is_ratio_p99", "mismatch/is_ratio_max",
    "mismatch/frac_abs_log_ratio_gt_0p1",
)  # fmt: skip


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def read_records(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest_by_step(records: list[dict], kind_is_train: bool) -> dict[int, dict]:
    """{step: record}, the last one written for each step (a resume re-logs the steps it repeats)."""
    return {r["step"]: r for r in records if (r.get("kind", "train") == "train") == kind_is_train}


def launch_starts(run_dir: Path) -> list[float]:
    path = Path(run_dir) / "run_meta.json"
    if not path.exists():
        return []
    return [dt.datetime.fromisoformat(launch["started_utc"]).timestamp() for launch in json.loads(path.read_text()).get("launches", [])]


def seconds_per_step(train: dict[int, dict], starts: list[float]) -> tuple[float | None, int]:
    """Wall-clock seconds per training step, validation and checkpoints included, and how many
    step-to-step intervals it is the mean of. An interval in which a launch started (a
    resume) is left out: it holds the stop, not training."""
    steps = sorted(s for s in train if "time" in train[s])
    spans = []
    for a, b in zip(steps, steps[1:], strict=False):
        t0, t1 = train[a]["time"], train[b]["time"]
        if b == a + 1 and t1 > t0 and not any(t0 < start <= t1 for start in starts):
            spans.append(t1 - t0)
    return (sum(spans) / len(spans), len(spans)) if spans else (None, 0)


def report(run_dir: Path, through: int, val_steps: list[int], val_rows: int) -> dict:
    """The check of steps 1..through and of the validations at `val_steps` (each must have
    saved `val_rows` problems). `problems` is empty if everything required is there."""
    run_dir = Path(run_dir)
    records = read_records(run_dir)
    train = {s: r for s, r in latest_by_step(records, True).items() if s <= through}
    problems = [f"step {s} was not logged" for s in range(1, through + 1) if s not in train]
    for step, record in sorted(train.items()):
        if bad := [k for k in HEADLINE if not _finite(record.get(k))]:
            problems.append(f"step {step} has no finite value for {bad}")

    validations = {}
    val_only = latest_by_step(records, False)
    for step in val_steps:
        record = train.get(step) if step in train and VALIDATION[0] in train[step] else val_only.get(step, {})
        path = run_dir / "validation" / f"{step}.jsonl"
        rows = sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0
        if bad := [k for k in VALIDATION if not _finite(record.get(k))]:
            problems.append(f"the validation at step {step} has no finite value for {bad}")
        if rows != val_rows:
            problems.append(f"the validation at step {step} saved {rows} problems, not {val_rows}")
        validations[step] = {"rows": rows, **{k: record.get(k) for k in (*VALIDATION, "val_acc_flex_v1", "val_has_boxed", "val_has_hashes")}}

    wall, intervals = seconds_per_step(train, launch_starts(run_dir))
    logged = sorted(train)
    timings = {
        name: statistics.median(v) for name in TIMINGS if (v := [r[f"timing_s/{name}"] for r in train.values() if _finite(r.get(f"timing_s/{name}"))])
    }
    thirds = max(1, len(logged) // 3)
    first, last = logged[:thirds], logged[-thirds:]
    mean = lambda key, steps: statistics.fmean(v) if (v := [train[s][key] for s in steps if _finite(train[s].get(key))]) else None  # noqa: E731
    times = [train[s]["time"] for s in logged if "time" in train[s]]
    return {
        "problems": problems,
        "steps_logged": len(logged),
        "seconds_per_step": wall,
        "intervals": intervals,
        "timings_median_s": timings,
        "validations": validations,
        "metrics": {key: {"first": mean(key, first), "last": mean(key, last), "all": mean(key, logged)} for key in SHOWN},
        "steps_in_a_third": thirds,
        "memory_gb": max((r["actor/perf/max_memory_allocated_gb"] for r in train.values() if _finite(r.get("actor/perf/max_memory_allocated_gb"))), default=None),
        "gpu": gpu_usage.summarise(gpu_usage.read_samples(run_dir / gpu_usage.USAGE_FILE), min(times), max(times)) if times else {"samples": 0, "gpus": {}},
    }


def projected_hours(seconds_per_step: float, steps_left: int, overhead_hours: float) -> float:
    """Hours a launch needs for `steps_left` more steps at the measured speed, start-up included."""
    return steps_left * seconds_per_step / 3600 + overhead_hours
