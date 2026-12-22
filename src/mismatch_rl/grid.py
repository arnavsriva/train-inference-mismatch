"""The 0.5B grid (P4): which runs it has, in which order they start, and where each stands.

    4 conditions (C0, C1, C2, C4) x 3 seeds x 300 steps = 12 runs, ids q05b__<condition>__s<seed>

C3 and its matched C1 baseline on an H100 are not part of this grid (CLAUDE.md, D-019).
They and the 1.5B grid are the runs of P7, all on Modal's H100s: see `p7_runs` below.
Used by scripts/make_grid.py (writes the run files) and scripts/status.py (the table).

Standard library only, so the status table works on any machine that holds the raw logs.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

MODEL = "qwen2.5-0.5b"
MODEL_TAG = "q05b"
PHASE = "P4"
SEEDS = (0, 1, 2)
TOTAL_STEPS = 300
# Launch order (P4 spec): C1 and C2 for all seeds first, because C1 against C2 is the core
# comparison; then C4; then C0, the slowest. Within the first group the two conditions
# alternate, so every finished pair of runs is a complete comparison for one seed.
ORDER_GROUPS: tuple[tuple[str, ...], ...] = (("c1", "c2"), ("c4",), ("c0",))
CONDITIONS = tuple(c for group in ORDER_GROUPS for c in group)

DESCRIPTIONS = {
    "c0": "C0 (HF sampling, fp32 on both sides: the no-mismatch reference)",
    "c1": "C1 (vLLM bf16, trainer bf16: the default)",
    "c2": "C2 (vLLM fp16, trainer fp16)",
    "c4": "C4 (C1 plus truncated importance sampling, per token, cap 2)",
    "c3": "C3 (vLLM FP8 rollouts, trainer bf16)",  # P7 only: not in the 0.5B grid above
}

NOT_STARTED, PARTIAL, DONE = "not started", "partial", "done"
GRID_GPU = "A100"  # D-019; hours on any other GPU are reported apart


def run_id(condition: str, seed: int) -> str:
    return f"{MODEL_TAG}__{condition}__s{seed}"


def launch_order() -> list[tuple[str, int]]:
    """(condition, seed) for the 12 runs, in the order they are launched."""
    return [(c, seed) for group in ORDER_GROUPS for seed in SEEDS for c in group]


def run_file_text(condition: str, seed: int) -> str:
    """The run YAML for one grid run. Deterministic: writing it twice gives the same file."""
    position = launch_order().index((condition, seed)) + 1
    return (
        f"# Grid run (P4): {TOTAL_STEPS} steps of {DESCRIPTIONS[condition]},\n"
        f"# seed {seed}. Number {position} of {len(launch_order())} in the launch order. Written by scripts/make_grid.py;\n"
        "# change the grid there, not here. A grid run starts only on an A100 (D-019).\n"
        f"run_id: {run_id(condition, seed)}\n"
        f"phase: {PHASE}\n"
        "purpose: grid\n"
        f"condition: {condition}\n"
        f"model: {MODEL}\n"
        f"seed: {seed}\n"
        f"total_steps: {TOTAL_STEPS}\n"
    )


# ---- P7: the runs on Modal's H100s (DECISIONS.md D-076) ---------------------------------
# 0.5B on one H100, 300 steps as the grid above: C3, and C3's matched baseline, which is
# C1's configuration on C3's hardware and is compared only with C3 (D-019). 1.5B on two
# H100s, 400 steps: C1, C2, C4 and C3 x 3 seeds. They are launched in two batches, 7a and
# 7b, in the order below (the user's, 2026-12-21). q15b__c1__s0 is seed 0 of 1.5B C1; it
# was written by hand for P6 and has run, so it is not one of these.
P7_PHASE = "P7"
P7_GPU = "H100"
P7_MODEL_15B = "qwen15b_math"
P7_STEPS_15B = 400
P6_RUN = "q15b__c1__s0"
P7_SETS: tuple[tuple[str, str, str, str, tuple[int, ...]], ...] = (
    # batch, model tag, run-id name, condition file, seeds
    ("7a", "q05b", "c3", "c3", SEEDS),
    ("7a", "q05b", "c1h100", "c1", SEEDS),
    ("7a", "q15b", "c2", "c2", SEEDS),
    ("7a", "q15b", "c1", "c1", (1, 2)),
    ("7b", "q15b", "c4", "c4", SEEDS),
    ("7b", "q15b", "c3", "c3", SEEDS),
)


def p7_runs(batch: str | None = None) -> list[dict]:
    """The runs of P7 in launch order, or those of one batch ("7a", "7b")."""
    runs = []
    for in_batch, tag, name, condition, seeds in P7_SETS:
        small = tag == MODEL_TAG
        for seed in seeds:
            runs.append({
                "run_id": f"{tag}__{name}__s{seed}", "batch": in_batch, "condition": condition, "seed": seed,
                "model": MODEL if small else P7_MODEL_15B, "total_steps": TOTAL_STEPS if small else P7_STEPS_15B,
                "n_gpus": 1 if small else 2, "baseline_of_c3": name == "c1h100",
            })  # fmt: skip
    for position, run in enumerate(runs, 1):
        run["position"] = position
    return [r for r in runs if batch is None or r["batch"] == batch]


def p7_run_file_text(run: dict) -> str:
    """The run YAML for one P7 run. Deterministic: writing it twice gives the same file."""
    what = f"{run['total_steps']} steps of {DESCRIPTIONS[run['condition']]}"
    if run["model"] == MODEL:
        first = f"# 0.5B run on one H100 (P7): {what},\n# seed {run['seed']}."
        if run["baseline_of_c3"]:
            first += " C3's matched baseline: C1's configuration on C3's hardware, compared only\n# with C3 (D-019)."
    else:
        first = f"# 1.5B grid run (P7): {what} on MATH,\n# seed {run['seed']}. On Modal, two H100s."
    return (
        f"{first}\n"
        f"# Batch {run['batch']}, number {run['position']} of {len(p7_runs())} in the launch order (D-076). Written by\n"
        "# scripts/make_grid.py --grid p7; change the runs there, not here.\n"
        f"run_id: {run['run_id']}\n"
        f"phase: {P7_PHASE}\n"
        "purpose: grid\n"
        f"condition: {run['condition']}\n"
        f"model: {run['model']}\n"
        f"seed: {run['seed']}\n"
        f"total_steps: {run['total_steps']}\n"
        f"allow_gpu: {P7_GPU}\n"
    )


def _epoch(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).timestamp()


def run_status(run_dir: Path, total_steps: int = TOTAL_STEPS) -> dict:
    """Where one run stands, from its raw logs (metrics.jsonl and run_meta.json).

    state        "not started" (no metrics), "partial", or "done" (the last training step
                 and the validation at that step are both logged)
    last_step    last training step logged (0 if only the step-0 validation exists)
    val_step, val_acc_flex, val_acc_strict
                 the latest validation (flex is the primary metric, D-023)
    a100_hours   for each launch, the time from its start to the last metric it logged,
                 summed over launches on an A100. Covers start-up, model load and the steps
                 a resume re-executes; not the minute of shutdown after the last metric.
    other_gpu_hours, gpus, launches
                 the same for launches on any other GPU; every GPU name seen; launch count
    """
    status = {
        "state": NOT_STARTED, "last_step": None, "val_step": None, "val_acc_flex": None, "val_acc_strict": None,
        "a100_hours": 0.0, "other_gpu_hours": 0.0, "gpus": [], "launches": 0,
    }  # fmt: skip
    metrics_path, meta_path = Path(run_dir) / "metrics.jsonl", Path(run_dir) / "run_meta.json"
    launches = json.loads(meta_path.read_text()).get("launches", []) if meta_path.exists() else []
    status["launches"] = len(launches)
    status["gpus"] = list(dict.fromkeys(g["name"] for launch in launches for g in launch.get("gpu") or []))
    if not metrics_path.exists():
        return status
    records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    if not records:
        return status

    train_steps = [r["step"] for r in records if r.get("kind", "train") == "train"]
    status["last_step"] = max(train_steps, default=0)
    # The last validation written is the latest one, also after a resume.
    validations = [r for r in records if r.get("val_acc_flex") is not None]
    if validations:
        latest = max(validations, key=lambda r: r["step"])
        status.update(val_step=latest["step"], val_acc_flex=latest["val_acc_flex"], val_acc_strict=latest.get("val_acc_strict"))
    finished = status["last_step"] >= total_steps and status["val_step"] is not None and status["val_step"] >= total_steps
    status["state"] = DONE if finished else PARTIAL

    starts = [_epoch(launch["started_utc"]) for launch in launches]
    for i, (launch, start) in enumerate(zip(launches, starts, strict=True)):
        end = starts[i + 1] if i + 1 < len(starts) else float("inf")
        times = [r["time"] for r in records if "time" in r and start <= r["time"] < end]
        if not times:
            continue  # a launch that died before logging anything
        hours = (max(times) - start) / 3600
        on_grid_gpu = any(GRID_GPU.lower() in g["name"].lower() for g in launch.get("gpu") or [])
        status["a100_hours" if on_grid_gpu else "other_gpu_hours"] += hours
    return status
