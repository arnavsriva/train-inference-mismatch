#!/usr/bin/env python
"""Launch one run on Modal, after the budget check approves its cost.

    python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5 [--max-usd 12]
    python scripts/modal_launch.py ... --preflight-only     # the local checks alone: nothing recorded, nothing launched
    python scripts/modal_launch.py --eval-job <job> --gpu A100-80GB --max-hours 1 --max-usd 4   # a P8 evaluation job (D-082)

Steps: the local preflight (scripts/modal_preflight.py: the files the image needs, the
ledger, the config, the Modal CLI, the container's tests in a copy of the image's files,
the budget; it needs pytest) runs first, and if any check fails nothing
is recorded and Modal is never called; then scripts/modal_budget.py records the approval;
then `modal run --detach modal/app.py` starts the container with exactly the approved GPU
type, GPU count and hours. The container's function is spawned, so this
command returns as soon as the run has started and the run continues whatever happens to
this machine (DECISIONS.md D-049). It prints the app id (ap-...) and the function call id
(fc-...), which are also written to the ledger. Follow or re-read the console with
`modal app logs <ap-...>`; the run is over when that shows "[modal] attempt <n> ended:
finished" (or failed).

--max-hours is what the launch may use in all. A container runs for at most 8 hours of it
(--attempt-hours lowers that); then the run resumes in a new container by itself
(modal/app.py, DECISIONS.md D-059). --max-usd refuses the launch if its cost is above that
many dollars. Cost is always an estimate of Modal's bill: a fixed amount per launch plus
a multiplier on GPU-hours x the GPU's price (modal/budget.yaml `billed_cost`, D-062). With
--sec-per-step (a measured speed) it is taken at the run's steps x seconds per step plus
overhead; without it at --max-hours, the worst case.

Afterwards scripts/modal_sync.py <run_id> fetches the logs, settles the ledger with the
hours used and Modal's bill, and rebuilds results/summary.parquet. To stop a run:
scripts/modal_stop.py (one container or app) or scripts/modal_stop_all.py (everything).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_budget  # noqa: E402
import modal_preflight  # noqa: E402


def modal_command() -> list[str]:
    """The Modal CLI at the pinned version (requirements.txt), via uv if it is not the one installed."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from mismatch_rl.pins import installed_version, read_pins

    pinned = read_pins()["modal"]
    if installed_version("modal") == pinned and shutil.which("modal"):
        return ["modal"]
    if shutil.which("uvx"):
        return ["uvx", "--from", f"modal=={pinned}", "--with", "pyyaml", "modal"]
    raise SystemExit(f"modal=={pinned} is not installed and uvx is not available")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--config", type=Path, help="a run: a YAML in configs/runs/")
    what.add_argument("--eval-job", help="a P8 evaluation job of configs/eval_jobs.yaml (D-082)")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--max-hours", required=True, type=float, help="hours the launch may use in all")
    parser.add_argument("--max-usd", type=float, help="refuse if the cost (the estimate with --sec-per-step, else the worst case) is above this many dollars")
    parser.add_argument("--sec-per-step", type=float, help="measured seconds per training step, to estimate the launch from")
    parser.add_argument("--attempt-hours", type=float, help="hours per container before the run resumes in a new one (default 8)")
    parser.add_argument("--preflight-only", action="store_true", help="run the local checks and stop: nothing is recorded or launched")
    args = parser.parse_args()

    # Everything that can be checked on this machine is checked before anything is recorded
    # or sent to Modal (scripts/modal_preflight.py).
    passed, lines = modal_preflight.preflight(
        args.config, args.gpu, args.max_hours, max_usd=args.max_usd, attempt_hours=args.attempt_hours, sec_per_step=args.sec_per_step, job=args.eval_job
    )
    print("preflight (local; nothing recorded, nothing sent to Modal):")
    print("\n".join(lines), flush=True)
    if not passed:
        print("PREFLIGHT FAILED: nothing was recorded and Modal was not called")
        return 1
    if args.preflight_only:
        print("PREFLIGHT PASSED (--preflight-only: nothing recorded, nothing launched)")
        return 0

    try:
        record = modal_budget.approve(
            args.config, args.gpu, args.max_hours, max_usd=args.max_usd, attempt_hours=args.attempt_hours, sec_per_step=args.sec_per_step,
            job=args.eval_job,
        )  # fmt: skip
    except modal_budget.BudgetRefused as e:
        print(f"REFUSED: {e}")
        return 1
    print(
        f"APPROVED {record['approval_id']}: {record['run_id']} on {record['n_gpus']} x {record['gpu']}, "
        f"at most {record['max_hours']} h in containers of {record['attempt_hours']:g} h, "
        f"worst-case bill ${record['worst_case_usd']:.2f} "
        f"({record['budget_line']} line: cap ${record['cap_usd']:.2f}, committed before ${record['committed_before_usd']:.2f})"
    )
    env = dict(os.environ, MISMATCH_MODAL_APPROVAL=record["approval_id"])
    command = [*modal_command(), "run", "--detach", "modal/app.py"]
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
