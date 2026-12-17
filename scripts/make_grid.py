#!/usr/bin/env python
"""Write the run files of the 0.5B grid into configs/runs/ and print the launch order.

    python scripts/make_grid.py            # write the 12 files (or confirm they are in place)
    python scripts/make_grid.py --check    # write nothing; fail if a file is missing or differs

The grid is C0, C1, C2, C4 x seeds 0, 1, 2 x 300 steps, run ids q05b__<condition>__s<seed>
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
    args = parser.parse_args()

    runs_dir = args.config_dir / "runs"
    written, problems = [], []
    for condition, seed in grid.launch_order():
        path = runs_dir / f"{grid.run_id(condition, seed)}.yaml"
        text = grid.run_file_text(condition, seed)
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

    print(f"{len(grid.launch_order())} grid runs, in launch order (config hash from the current config files):")
    for n, (condition, seed) in enumerate(grid.launch_order(), 1):
        name = grid.run_id(condition, seed)
        resolved = runconfig.resolve(runs_dir / f"{name}.yaml", args.config_dir)
        print(f"  {n:2d}. {name}  {resolved['condition']['id']}  seed {seed}  {resolved['run']['total_steps']} steps  {resolved['config_hash'][:12]}")
    print(f"wrote {len(written)} file(s)" + (": " + ", ".join(written) if written else "; all were already in place"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
