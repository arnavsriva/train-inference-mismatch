#!/usr/bin/env python
"""Check a run's logs up to a step, and project what the rest of it costs on Modal.

    python scripts/step_check.py <run_id> --through 25 --gpu H100 [--cap-left 95.50]

The step-25 check of DECISIONS.md D-070: every required metric logged at each step, the
validations saved in full, the speed, the GPU utilisation, the mismatch metrics and the
reward, and the estimated bill for the steps still to run (the billed-cost formula of
D-062). With --cap-left, a projected bill above that many dollars is a failure. Without
--gpu it only reads the logs, which is what a Colab run needs.

Reads results/raw/<run_id>/ (fetch a Modal run first: scripts/modal_fetch.py <run_id>).
Changes nothing. Exit code 0 if the check passes, 1 if not.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mismatch_rl import runconfig, stepcheck  # noqa: E402


def fmt(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--through", type=int, help="check steps 1 to this one (default: the run's last step)")
    parser.add_argument("--gpu", help="Modal GPU type, to project the bill of the remaining steps")
    parser.add_argument("--cap-left", type=float, help="fail if the projected bill of the remaining steps is above this many dollars")
    args = parser.parse_args()

    resolved = runconfig.resolve(REPO_ROOT / "configs" / "runs" / f"{args.run_id}.yaml")
    run, verl = resolved["run"], resolved["verl"]
    total = run["total_steps"]
    through = args.through or total
    run_dir = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve() / "raw" / args.run_id
    freq = verl["trainer.test_freq"]
    val_steps = sorted({0} | {s for s in range(freq, through + 1, freq)} | ({total} if through >= total else set()))
    if not verl.get("trainer.val_before_train", True):
        val_steps.remove(0)
    val_rows = 500  # both tasks validate on 500 problems (D-025, D-069)
    r = stepcheck.report(run_dir, through, val_steps, val_rows)
    n_gpus = runconfig.gpu_count(verl)

    print(f"{args.run_id}: steps 1 to {through} of {total}, config {resolved['config_hash'][:12]}, {run_dir}")
    print(f"  logged              {r['steps_logged']} of {through} steps")
    for step, v in r["validations"].items():
        print(f"  validation step {step:<3} {v['rows']} problems | strict {fmt(v['val_acc_strict'], 3)} | flex {fmt(v['val_acc_flex'], 3)} | "
              f"flex v1 {fmt(v['val_acc_flex_v1'], 3)} | boxed {fmt(v['val_has_boxed'], 3)}")  # fmt: skip
    print(f"  seconds per step    {fmt(r['seconds_per_step'], 1)} wall clock, validation and checkpoints included ({r['intervals']} intervals)")
    print("  medians, seconds    " + " | ".join(f"{name} {value:.1f}" for name, value in r["timings_median_s"].items()))
    print(f"  trainer memory      {fmt(r['memory_gb'], 1)} GB peak allocated per GPU")
    for index, g in r["gpu"]["gpus"].items():
        print(f"  GPU {index} utilisation   mean {g['util_mean']:.0f}% | median {g['util_median']:.0f}% | at 50% or more in {100 * g['busy_share']:.0f}% of "
              f"{r['gpu']['samples']} samples | peak memory {g['mem_peak_mib'] / 1024:.1f} GiB")  # fmt: skip
    if not r["gpu"]["gpus"]:
        print("  GPU utilisation     no samples (gpu_usage.jsonl)")
    n = r["steps_in_a_third"]
    print(f"  metric                                  first {n} steps   last {n} steps   all steps")
    for key, v in r["metrics"].items():
        print(f"  {key:<38}  {fmt(v['first']):>12}  {fmt(v['last']):>12}  {fmt(v['all']):>10}")

    problems = list(r["problems"])
    if runconfig.is_reduced(run):
        print("  SMOKE ONLY          a reduced configuration, not its model's: these timings go into no projection (D-072)")
        if args.gpu or args.cap_left is not None:
            problems.append("no bill is projected from a reduced smoke test: its speed is not a real run's (D-072)")
    elif args.gpu and r["seconds_per_step"]:
        import modal_budget as mb

        budget = mb.load_budget()
        left = total - through
        hours = stepcheck.projected_hours(r["seconds_per_step"], left, float(budget.get("overhead_hours", 0.0)))
        bill = mb.billed_estimate(budget, args.gpu, n_gpus, hours) if left else 0.0
        whole = stepcheck.projected_hours(r["seconds_per_step"], total, float(budget.get("overhead_hours", 0.0)))
        print(f"  remaining           {left} steps = {hours:.2f} h on {n_gpus} x {args.gpu} = {n_gpus * hours:.1f} GPU-hours, estimated bill ${bill:.2f}")
        print(f"  a whole run         {total} steps = {whole:.2f} h = {n_gpus * whole:.1f} GPU-hours, estimated bill "
              f"${mb.billed_estimate(budget, args.gpu, n_gpus, whole):.2f} in one launch")  # fmt: skip
        if args.cap_left is not None and bill > args.cap_left:
            problems.append(f"the remaining steps are projected at ${bill:.2f}, above the ${args.cap_left:.2f} left under the cap")
    elif args.cap_left is not None:
        problems.append("--cap-left needs --gpu and a measured speed")

    for problem in problems[:25]:
        print(f"FAILED: {problem}")
    if problems:
        return 1
    print("OK: every step logged every required metric and every validation saved all its problems" + (
        f"; the remaining steps fit in ${args.cap_left:.2f}" if args.cap_left is not None else ""))  # fmt: skip
    print(json.dumps({"run_id": args.run_id, "through": through, "seconds_per_step": r["seconds_per_step"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
