#!/usr/bin/env python
"""Build results/resume_checks.parquet: every validation a later launch repeated.

    python scripts/build_resume_checks.py [--raw-dir DIR] [--out results/resume_checks.parquet]

A launch that resumes from a checkpoint, or starts again from step 0, validates weights the
original launch already validated. The original validation stands and is the only one in
results/summary.parquet; the repeat is a check on the resume (DECISIONS.md D-052). One row
per repeat:

    run_id, step, launch          launch is the repeating launch, counted from 1 (null if unknown)
    first_val_acc_flex, resumed_val_acc_flex, first_val_acc_strict, resumed_val_acc_strict
    abs_diff_val_acc_flex, flagged   flagged: the difference is above 0.01
    max_abs_diff_mismatch         null: a validation samples no rollouts, so no mismatch
                                  metric is computed at a resume check
    restore_ok                    every part of the checkpoint restored (null: no checkpoint,
                                  or a run logged before D-052)
    source                        where the repeat was read from (below)
    per_problem_file              the repeat's per-problem answers, relative to the run folder

Sources, in this order; a (run, step, launch) found by an earlier one is not added again:
  1. <run>/resume_checks.jsonl, written by the trainer since D-052.
  2. a second step-0 validation record in metrics.jsonl (runs logged before D-052).
  3. a validation/<step>.jsonl whose accuracies differ from the standing record of that
     step, in a run with more than one launch: before D-052 a resumed launch overwrote the
     file, so the file holds the repeat and the original launch's answers are lost.

Runs already in the output file whose raw logs are not under --raw-dir are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl.runlog import (  # noqa: E402
    METRICS_FILE,
    RESUME_VALIDATION_DIR,
    VAL_ACC_FLEX,
    VAL_ACC_STRICT,
    VALIDATION_DIR,
    read_metrics,
    read_resume_checks,
    resume_check_values,
)

COLUMNS = [
    "run_id", "step", "launch", "first_val_acc_flex", "resumed_val_acc_flex", "first_val_acc_strict",
    "resumed_val_acc_strict", "abs_diff_val_acc_flex", "flagged", "max_abs_diff_mismatch", "restore_ok",
    "source", "per_problem_file",
]  # fmt: skip


def _row(run_id: str, step: int, launch: int | None, values: dict, restore_ok: bool | None, source: str, per_problem: str | None) -> dict:
    return {
        "run_id": run_id, "step": int(step), "launch": launch, **values, "max_abs_diff_mismatch": None,
        "restore_ok": restore_ok, "source": source, "per_problem_file": per_problem,
    }  # fmt: skip


def dump_accuracies(path: Path) -> dict | None:
    """val_acc_flex and val_acc_strict of a per-problem validation file (the mean over its problems)."""
    scores = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not scores or any("acc_flex" not in s or "acc_strict" not in s for s in scores):
        return None
    return {
        VAL_ACC_FLEX: sum(s["acc_flex"] for s in scores) / len(scores),
        VAL_ACC_STRICT: sum(s["acc_strict"] for s in scores) / len(scores),
    }


def run_resume_checks(run_dir: Path) -> list[dict]:
    metrics_path, meta_path = run_dir / METRICS_FILE, run_dir / "run_meta.json"
    if not (metrics_path.exists() and meta_path.exists()):
        return []
    meta = json.loads(meta_path.read_text())
    run_id, n_launches = meta["run_id"], len(meta.get("launches", []))
    standing = {r["step"]: r for r in read_metrics(metrics_path) if r.get(VAL_ACC_FLEX) is not None}
    rows, seen_steps = [], set()

    # 1. written by the trainer
    for record in read_resume_checks(run_dir):
        restore = record.get("restore")
        launch = record.get("launch")
        dump = Path(RESUME_VALIDATION_DIR) / f"launch_{launch or 'unknown'}" / f"{record['step']}.jsonl"
        values = {k: record.get(k) for k in resume_check_values({}, {})}
        rows.append(_row(
            run_id, record["step"], launch, values, all(restore.values()) if restore else None,
            "resume_checks.jsonl", str(dump) if (run_dir / dump).exists() else None,
        ))  # fmt: skip
        seen_steps.add(record["step"])

    # 2. a later step-0 validation record in metrics.jsonl
    step0 = [r for line in metrics_path.read_text().splitlines() if line.strip() and (r := json.loads(line)).get("kind") == "val_only"]
    by_step: dict[int, list[dict]] = {}
    for record in step0:
        by_step.setdefault(record["step"], []).append(record)
    for step, records in by_step.items():
        if step in seen_steps:
            continue
        for position, later in enumerate(records[1:], start=2):
            # The dump of that step was overwritten by each later launch: it is the last one's.
            dump = f"{VALIDATION_DIR}/{step}.jsonl (overwritten: the original launch's answers are lost)" if later is records[-1] else None
            rows.append(_row(
                run_id, step, position if n_launches == len(records) else None, resume_check_values(records[0], later),
                None, "metrics.jsonl (a later step-0 validation record)", dump,
            ))  # fmt: skip
            seen_steps.add(step)

    # 3. a per-problem file that no longer matches the standing validation of its step
    if n_launches > 1:
        for step, first in sorted(standing.items()):
            path = run_dir / VALIDATION_DIR / f"{step}.jsonl"
            if step in seen_steps or not path.exists():
                continue
            dumped = dump_accuracies(path)
            if dumped is None or all(abs(dumped[k] - first[k]) < 1e-9 for k in (VAL_ACC_FLEX, VAL_ACC_STRICT)):
                continue
            rows.append(_row(
                run_id, step, None, resume_check_values(first, dumped), None,
                "validation file (overwritten by a later launch)",
                f"{VALIDATION_DIR}/{step}.jsonl (overwritten: the original launch's answers are lost)",
            ))  # fmt: skip
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "resume_checks.parquet")
    args = parser.parse_args()

    run_dirs = [d for d in sorted(args.raw_dir.glob("*/")) if (d / METRICS_FILE).exists() and (d / "run_meta.json").exists()]
    rebuilt = {json.loads((d / "run_meta.json").read_text())["run_id"] for d in run_dirs}
    fresh = pd.DataFrame([row for d in run_dirs for row in run_resume_checks(d)], columns=COLUMNS)
    if args.out.exists():
        old = pd.read_parquet(args.out)
        old = old[~old["run_id"].isin(rebuilt)]
        if len(old):
            fresh = pd.concat([old, fresh], ignore_index=True)
    fresh = fresh.astype({
        "step": "int64", "launch": "Int64", "flagged": "boolean", "restore_ok": "boolean", "max_abs_diff_mismatch": "float64",
        **{c: "float64" for c in COLUMNS if "val_acc" in c},
    })  # fmt: skip
    fresh = fresh.sort_values(["run_id", "step", "launch"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(fresh)} resume check(s) from {len(run_dirs)} run folder(s)")
    for row in fresh.itertuples():
        mark = "FLAGGED" if row.flagged else "ok"
        print(f"  {row.run_id} step {row.step}: flex {row.first_val_acc_flex:.3f} -> {row.resumed_val_acc_flex:.3f}, "
              f"strict {row.first_val_acc_strict:.3f} -> {row.resumed_val_acc_strict:.3f}  [{mark}]  ({row.source})")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
