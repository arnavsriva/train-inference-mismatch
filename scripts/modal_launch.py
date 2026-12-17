#!/usr/bin/env python
"""Launch one run on Modal, after the budget check approves its cost.

    python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5

Steps: scripts/modal_budget.py approves and records the launch (or refuses, and nothing
starts); then `modal run --detach modal/app.py` starts the container with exactly the
approved GPU type and timeout. The container's function is spawned, so this command
returns as soon as the run has started and the run continues whatever happens to this
machine (DECISIONS.md D-049). It prints the app id (ap-...) and the function call id
(fc-...). Follow or re-read the console with `modal app logs <ap-...>`; the run is over
when that shows "[modal] launch.py exited with code <n>".

Fetch results afterwards with scripts/modal_fetch.py <run_id>, and settle the ledger with
scripts/modal_budget.py --settle <approval_id> --actual-hours <h>.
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
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--max-hours", required=True, type=float)
    args = parser.parse_args()

    try:
        record = modal_budget.approve(args.config, args.gpu, args.max_hours)
    except modal_budget.BudgetRefused as e:
        print(f"REFUSED: {e}")
        return 1
    print(
        f"APPROVED {record['approval_id']}: {record['run_id']} on {record['n_gpus']} x {record['gpu']}, "
        f"${record['hourly_usd']:.2f}/h, timeout {record['max_hours']} h, worst case ${record['worst_case_usd']:.2f} "
        f"({record['budget_line']} line: cap ${record['cap_usd']:.2f}, committed before ${record['committed_before_usd']:.2f})"
    )
    env = dict(os.environ, MISMATCH_MODAL_APPROVAL=record["approval_id"])
    command = [*modal_command(), "run", "--detach", "modal/app.py"]
    print("$ " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
