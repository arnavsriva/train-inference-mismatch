#!/usr/bin/env python
"""Build results/summary.parquet from the raw per-run logs.

    python scripts/build_summary.py [--raw-dir DIR] [--out results/summary.parquet]

Reads every <raw-dir>/<run_id>/metrics.jsonl and run_meta.json and writes one row per
(run_id, step, kind), with the run's metadata repeated on each row. Figures are made from
this file only (CLAUDE.md), and this script is the only thing that writes it.

Runs already in the output file whose raw logs are not under --raw-dir are kept as they
are, so the summary can be extended from a machine that holds only the new runs.

One validation per (run_id, step): the original launch's (DECISIONS.md D-052). A validation
repeated by a later launch is a resume check; it lives in <run>/resume_checks.jsonl and
results/resume_checks.parquet (scripts/build_resume_checks.py) and never enters this file.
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

from mismatch_rl.runlog import METRICS_FILE, VAL_ACC_FLEX, read_metrics  # noqa: E402

META_COLUMNS = ["run_id", "phase", "purpose", "condition", "model", "seed", "total_steps", "config_hash", "git_commit", "git_dirty", "gpu"]
INDEX_COLUMNS = ["run_id", "step", "kind"]


def load_run(run_dir: Path) -> pd.DataFrame | None:
    metrics_path, meta_path = run_dir / METRICS_FILE, run_dir / "run_meta.json"
    if not (metrics_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    first = meta["launches"][0]
    info = {
        "run_id": meta["run_id"],
        "phase": meta.get("phase"),
        "purpose": meta.get("purpose"),
        "condition": meta.get("condition"),
        "model": meta.get("model", {}).get("id"),
        "seed": meta.get("seed"),
        "total_steps": meta.get("total_steps"),  # the run's planned length: a run is finished when it logged this step
        "config_hash": meta.get("config_hash"),
        "git_commit": first["git"]["commit"],
        "git_dirty": any(launch["git"]["dirty"] for launch in meta["launches"]),
        # Every GPU the run used, in launch order: one name unless a relaunch landed on
        # other hardware. GPU type is on every row (DECISIONS.md D-019).
        "gpu": " + ".join(dict.fromkeys(g["name"] for launch in meta["launches"] for g in launch.get("gpu") or [])) or None,
    }
    rows = []
    for record in read_metrics(metrics_path):
        if record.get("kind") == "resume_check":
            continue  # never written to metrics.jsonl; refused here all the same (D-052)
        row = dict(info)
        row["step"], row["kind"] = record["step"], record.get("kind", "train")
        # Metric columns are numeric; anything else (a stray string) is left out.
        row.update({k: float(v) for k, v in record.items() if isinstance(v, int | float) and k not in ("step",)})
        rows.append(row)
    validated = [row["step"] for row in rows if row.get(VAL_ACC_FLEX) is not None]
    if len(validated) != len(set(validated)):
        raise SystemExit(f"{run_dir}: more than one validation row for a step: {sorted(s for s in set(validated) if validated.count(s) > 1)}")
    return pd.DataFrame(rows) if rows else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "summary.parquet")
    args = parser.parse_args()

    frames = [f for d in sorted(args.raw_dir.glob("*/")) if (f := load_run(d)) is not None]
    if not frames:
        print(f"no runs with {METRICS_FILE} and run_meta.json under {args.raw_dir}")
        return 1
    fresh = pd.concat(frames, ignore_index=True)
    rebuilt = sorted(fresh["run_id"].unique())

    kept = []
    if args.out.exists():
        old = pd.read_parquet(args.out)
        old = old[~old["run_id"].isin(rebuilt)]
        if len(old):
            kept = sorted(old["run_id"].unique())
            fresh = pd.concat([old, fresh], ignore_index=True)

    metric_columns = sorted(c for c in fresh.columns if c not in META_COLUMNS + ["step", "kind"])
    fresh = fresh[META_COLUMNS[:1] + ["step", "kind"] + META_COLUMNS[1:] + metric_columns]
    fresh = fresh.sort_values(INDEX_COLUMNS).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(fresh)} rows, {len(metric_columns)} metric columns")
    print(f"  rebuilt from raw: {rebuilt}")
    if kept:
        print(f"  kept from the existing file: {kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
