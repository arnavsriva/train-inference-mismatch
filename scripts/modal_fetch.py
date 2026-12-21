#!/usr/bin/env python
"""Copy a Modal run's logs from the Volume into results/raw/<run_id>/ (checkpoints stay on the Volume).

    python scripts/modal_fetch.py <run_id> [--only metrics.jsonl]

Fetches run_meta.json, metrics.jsonl, train.log, histograms/, validation/, hydra/ and wandb/;
for a run launched more than once resume_checks.jsonl and val_resumed/ (D-052, D-055); and
modal_attempts.jsonl, the record of each container that ran it (D-059), and gpu_usage.jsonl
(D-071). Safe to run while the
run is still going: Modal commits the Volume every few seconds.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from modal_launch import modal_command  # noqa: E402

VOLUME = "mismatch-rl"
# The last two exist only for a run that was launched more than once (D-052).
PARTS = (
    "run_meta.json", "metrics.jsonl", "train.log", "histograms", "validation", "hydra", "wandb",
    "resume_checks.jsonl", "val_resumed", "modal_attempts.jsonl", "gpu_usage.jsonl",
)  # fmt: skip
# The first two exist only for a run launched more than once; the third only for a run
# launched since D-059; the last only for a run launched since D-071.
OPTIONAL_PARTS = ("resume_checks.jsonl", "val_resumed", "modal_attempts.jsonl", "gpu_usage.jsonl")


def run_dir(run_id: str) -> Path:
    return Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve() / "raw" / run_id


def fetch(run_id: str, parts: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Copy a run's parts from the Volume. Returns the required parts that are not there (yet)."""
    dest = run_dir(run_id)
    dest.mkdir(parents=True, exist_ok=True)
    modal, missing = modal_command(), []
    for part in parts or PARTS:
        remote = f"results/raw/{run_id}/{part}"
        # A directory is downloaded into the destination under its own name.
        target = dest / part if "." in part else dest
        r = subprocess.run([*modal, "volume", "get", "--force", VOLUME, remote, str(target)], capture_output=True, text=True)
        if r.returncode != 0 and part not in OPTIONAL_PARTS:
            missing.append(part)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--only", nargs="+", choices=PARTS, help="fetch just these parts")
    args = parser.parse_args()

    missing = fetch(args.run_id, args.only)
    print(f"fetched into {run_dir(args.run_id)}" + (f"; not on the Volume (yet): {missing}" if missing else ""))
    return 0 if "metrics.jsonl" not in missing else 1


if __name__ == "__main__":
    sys.exit(main())
