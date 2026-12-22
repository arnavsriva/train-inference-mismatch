#!/usr/bin/env python
"""Write the run files of a grid into configs/runs/ and print the launch order.

    python scripts/make_grid.py              # the 0.5B grid: write the 12 files (or confirm they are in place)
    python scripts/make_grid.py --grid p7    # the P7 runs on Modal's H100s: 17 files
    python scripts/make_grid.py --check      # write nothing; fail if a file is missing or differs

The 0.5B grid is C0, C1, C2, C4 x seeds 0, 1, 2 x 300 steps, run ids q05b__<condition>__s<seed>.
The P7 runs are 0.5B C3 and its C1 baseline on one H100 (q05b__c3__s<seed>,
q05b__c1h100__s<seed>) and the 1.5B grid on two (q15b__<condition>__s<seed>, C1 to C4;
q15b__c1__s0 exists from P6 and is left alone), in the two batches of DECISIONS.md D-076
(src/mismatch_rl/grid.py). A file that already exists with other contents is not
overwritten: the script stops and names it, since a run may already have used it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import grid, runconfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config-dir", type=Path, default=runconfig.CONFIG_DIR)
    parser.add_argument("--check", action="store_true", help="write nothing; fail if a file is missing or differs")
    parser.add_argument("--grid", choices=("q05b", "p7"), default="q05b", help="which runs: the 0.5B grid (default) or the P7 runs")
    args = parser.parse_args()

    runs_dir = args.config_dir / "runs"
    if args.grid == "p7":
        files = [(run["run_id"], grid.p7_run_file_text(run), f"batch {run['batch']}") for run in grid.p7_runs()]
    else:
        files = [(grid.run_id(c, seed), grid.run_file_text(c, seed), "") for c, seed in grid.launch_order()]
    written, problems = [], []
    for name, text, _ in files:
        path = runs_dir / f"{name}.yaml"
        if path.exists():
            if path.read_text() != text:
                problems.append(f"{path.name} exists with other contents")
        elif args.check:
            problems.append(f"{path.name} is missing")
        else:
            path.write_text(text)
            written.append(path.name)
    if problems:
        print("NOT OK:\n  " + "\n  ".join(problems))
        return 1

    print(f"{len(files)} {'P7' if args.grid == 'p7' else 'grid'} runs, in launch order (config hash from the current config files):")
    for n, (name, _, note) in enumerate(files, 1):
        resolved = runconfig.resolve(runs_dir / f"{name}.yaml", args.config_dir)
        run = resolved["run"]
        print(f"  {n:2d}. {name}  {resolved['condition']['id']}  seed {run['seed']}  {run['total_steps']} steps  {resolved['config_hash'][:12]}{'  ' + note if note else ''}")
    print(f"wrote {len(written)} file(s)" + (": " + ", ".join(written) if written else "; all were already in place"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
