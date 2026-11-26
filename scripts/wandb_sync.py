#!/usr/bin/env python
"""Upload a run's offline wandb segments.

    python scripts/wandb_sync.py <run_id> [<run_id> ...] [--dry-run]

A run logs to wandb offline when the machine had no working WANDB_API_KEY (or wandb failed
at start-up). Its segments are in $RESULTS_DIR/raw/<run_id>/wandb/offline-run-*. This
uploads the ones not uploaded yet, into the project and run id recorded in each segment.

The key comes from the environment: WANDB_API_KEY, loaded from a local .env if there is one.
The local metrics.jsonl stays the source of truth; nothing here changes it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env", override=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="list what would be uploaded, then stop")
    args = parser.parse_args()

    results_dir = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve()
    if not args.dry_run and not os.environ.get("WANDB_API_KEY"):
        print("ERROR: WANDB_API_KEY is not set (put it in .env, see .env.example)")
        return 1

    failed = 0
    for run_id in args.run_ids:
        segments = sorted((results_dir / "raw" / run_id / "wandb").glob("offline-run-*"))
        pending = [d for d in segments if not any(d.glob("*.synced"))]
        print(f"{run_id}: {len(segments)} offline segment(s), {len(pending)} to upload")
        for segment in pending:
            print(f"  {segment}")
            if args.dry_run:
                continue
            # --append: a run that was relaunched has several segments with one wandb run id.
            code = subprocess.run([sys.executable, "-m", "wandb", "sync", "--append", str(segment)]).returncode
            failed += code != 0
    if failed:
        print(f"FAILED: {failed} segment(s) did not upload; they are still on disk")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
