#!/usr/bin/env python
"""Apply the P7 stop rule to runs' logs: a NaN, or reward under half its peak for 50 steps.

    python scripts/stop_rule.py <run_id> [<run_id> ...] [--fetch]

The rule is in src/mismatch_rl/stoprule.py (DECISIONS.md D-076). Reads
results/raw/<run_id>/metrics.jsonl; --fetch copies that file from the Modal Volume first
(scripts/modal_fetch.py --only metrics.jsonl), which is safe while a run is going. Stops
nothing itself: a run named here is stopped with scripts/modal_stop.py --app, and its logs
are fetched and kept (scripts/modal_sync.py).

Since D-084 a run on Modal applies the rule to itself, in its container, once a minute
(modal/app.py), and stops itself. This script is the second look from the launching
machine and the way to apply the rule to logs after the fact; a gap in running it no
longer leaves a run unwatched.

Exit code 0 if no run meets the rule, 1 if one does, 2 if a run's logs could not be fetched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import stoprule  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--fetch", action="store_true", help="copy each run's metrics.jsonl from the Modal Volume first")
    args = parser.parse_args()

    raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve() / "raw"
    tripped = failed = False
    for run_id in args.run_ids:
        if args.fetch:
            fetch = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "modal_fetch.py"), run_id, "--only", "metrics.jsonl"], capture_output=True, text=True)
            if fetch.returncode != 0 and not (raw / run_id / "metrics.jsonl").exists():
                print(f"{run_id:<28} no metrics.jsonl on the Volume yet (the run has not logged a step, or the fetch failed)")
                continue
            if fetch.returncode != 0:
                failed = True
                print(f"{run_id:<28} FETCH FAILED; the lines below are from the copy already here")
        path = raw / run_id / "metrics.jsonl"
        if not path.exists():
            print(f"{run_id:<28} no metrics.jsonl in {path.parent}")
            continue
        r = stoprule.check([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
        if r["last_step"] is None:
            print(f"{run_id:<28} no training step logged yet")
            continue
        reward = "n/a" if r["reward"] is None else f"{r['reward']:.3f}"
        peak = "n/a" if r["peak"] is None else f"{r['peak']:.3f} (step {r['peak_step']})"
        print(f"{run_id:<28} step {r['last_step']:>3} | reward {reward} | peak {peak} | steps in a row under half the peak: {r['low_run']}")
        for reason in r["stop"]:
            tripped = True
            print(f"  STOP  {reason}")
    return 1 if tripped else 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
