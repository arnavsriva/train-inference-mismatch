#!/usr/bin/env python
"""Where every grid run stands: done, partial or not started.

    python scripts/status.py [--raw-dir DIR] [--json]

One row per grid run, in launch order: state, last step, latest validation accuracy
(flex, the primary metric, and the step it was measured at), A100-hours used and the
number of launches. Read from the raw logs under <raw-dir>/<run_id>/ (default:
$RESULTS_DIR/raw, else results/raw), so fetch a run's logs first if it ran elsewhere
(scripts/modal_fetch.py for Modal; Drive or a download for Colab).

A100-hours are, for each launch, the time from its start to the last metric it logged
(src/mismatch_rl/grid.py). Hours on another GPU type are shown in the notes, not added in.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import grid, runconfig  # noqa: E402


def collect(raw_dir: Path, config_dir: Path = runconfig.CONFIG_DIR) -> list[dict]:
    rows = []
    for condition, seed in grid.launch_order():
        name = grid.run_id(condition, seed)
        run_file = config_dir / "runs" / f"{name}.yaml"
        total_steps = runconfig.resolve(run_file, config_dir)["run"]["total_steps"] if run_file.exists() else grid.TOTAL_STEPS
        row = {"run_id": name, "condition": condition.upper(), "seed": seed, "total_steps": total_steps, "has_run_file": run_file.exists()}
        row.update(grid.run_status(raw_dir / name, total_steps))
        rows.append(row)
    return rows


def notes(row: dict) -> str:
    out = []
    if not row["has_run_file"]:
        out.append("no run file (scripts/make_grid.py)")
    if row["launches"] > 1:
        out.append(f"{row['launches']} launches")
    if row["other_gpu_hours"]:
        out.append(f"{row['other_gpu_hours']:.2f} h on another GPU")
    if other := [g for g in row["gpus"] if grid.GRID_GPU.lower() not in g.lower()]:
        out.append("GPU: " + ", ".join(other))
    return "; ".join(out)


def table(rows: list[dict]) -> str:
    # The run's own logged value: for a run from before D-056 that is the first flex extractor's.
    header = ("run", "state", "step", "val acc (flex, as logged)", "A100-hours", "notes")
    body = []
    for r in rows:
        step = "-" if r["last_step"] is None else f"{r['last_step']}/{r['total_steps']}"
        val = "-" if r["val_acc_flex"] is None else f"{r['val_acc_flex']:.3f} at step {r['val_step']}"
        body.append((r["run_id"], r["state"], step, val, f"{r['a100_hours']:.2f}" if r["launches"] else "-", notes(r)))
    widths = [max(len(str(line[i])) for line in [header, *body]) for i in range(len(header))]
    lines = ["  ".join(str(cell).ljust(w) for cell, w in zip(line, widths, strict=True)).rstrip() for line in [header, *body]]
    lines.insert(1, "  ".join("-" * w for w in widths))
    counts = {state: sum(r["state"] == state for r in rows) for state in (grid.DONE, grid.PARTIAL, grid.NOT_STARTED)}
    lines.append("")
    lines.append(
        f"{counts[grid.DONE]} done, {counts[grid.PARTIAL]} partial, {counts[grid.NOT_STARTED]} not started of {len(rows)}; "
        f"{sum(r['a100_hours'] for r in rows):.2f} A100-hours used"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    args = parser.parse_args()
    rows = collect(args.raw_dir)
    print(json.dumps(rows, indent=1) if args.json else table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
