#!/usr/bin/env python
"""Plot one run's rollout-vs-trainer mismatch over training steps.

    python scripts/plot_mismatch.py --run-id <run_id> [--out-dir results/smoke]

Reads results/summary.parquet (the only source for figures, CLAUDE.md) and writes
<out-dir>/<run_id>_mismatch_curve.png: four small panels sharing the step axis, because
the measures have different units and scales and must not share a y-axis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl.plotting import BLUE, ORANGE, Panel, Series, run_subtitle, small_multiples  # noqa: E402

# (title, y-axis note, [(column, legend label, colour)], log scale, reference line)
PANELS = [
    (
        "Per-token |log ratio|",
        "log scale",
        [("mismatch/abs_log_ratio_mean", "mean", BLUE), ("mismatch/abs_log_ratio_p99", "99th percentile", ORANGE)],
        True,
        None,
    ),
    ("k3 estimate of KL(rollout ‖ trainer)", "nats per token", [("mismatch/k3_kl", None, BLUE)], False, None),
    (
        "Importance ratio (trainer / rollout probability)",
        "1.0 = no mismatch",
        [("mismatch/is_ratio_p99", "99th percentile", BLUE), ("mismatch/is_ratio_max", "maximum", ORANGE)],
        False,
        1.0,
    ),
    (
        "Share of tokens with |log ratio| > 0.1",
        "fraction of response tokens",
        [("mismatch/frac_abs_log_ratio_gt_0p1", None, BLUE)],
        False,
        None,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--summary", type=Path, default=REPO_ROOT / "results" / "summary.parquet")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "smoke")
    args = parser.parse_args()

    summary = pd.read_parquet(args.summary)
    run = summary[(summary["run_id"] == args.run_id) & (summary["kind"] == "train")].sort_values("step")
    if run.empty:
        print(f"no training steps for run {args.run_id!r} in {args.summary}")
        return 1
    needed = [column for _, _, series, _, _ in PANELS for column, _, _ in series]
    if missing := [c for c in needed if c not in run.columns or run[c].isna().any()]:
        print(f"run {args.run_id!r} lacks values for: {missing}")
        return 1

    steps = run["step"].tolist()
    panels = [
        Panel(title, note, [Series(steps, run[c].tolist(), label, colour) for c, label, colour in series], log, reference)
        for title, note, series, log, reference in PANELS
    ]
    out = small_multiples(
        panels,
        f"Rollout-vs-trainer mismatch: {args.run_id}",
        run_subtitle(run.iloc[0], len(run)),
        args.out_dir / f"{args.run_id}_mismatch_curve.png",
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
