#!/usr/bin/env python
"""Plot one run's training curves: is reward rising, and is training stable?

    python scripts/plot_training.py --run-id <run_id> [--out-dir results/check]

Reads results/summary.parquet (the only source for figures, CLAUDE.md) and writes
<out-dir>/<run_id>_training_curve.png: six small panels sharing the step axis (training
reward, validation accuracy, entropy, gradient norm, response length, mismatch).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl import runconfig  # noqa: E402
from mismatch_rl.plotting import BLUE, ORANGE, Panel, Series, run_subtitle, small_multiples  # noqa: E402

REWARD, ENTROPY, GRAD, LENGTH, GAP = (
    "critic/score/mean", "actor/entropy", "actor/grad_norm", "response_length/mean", "mismatch/abs_log_ratio_mean",
)  # fmt: skip
SMOOTH = 10  # steps in the trailing mean of the training reward
MATH_STRICT = "val-aux/HuggingFaceH4/MATH-500/acc_strict/mean@1"  # logged only by runs validated on MATH-500


def strict_label(rows: pd.DataFrame) -> str:
    """How the strict extractor finds the answer: \\boxed{} on MATH, the #### line on GSM8K."""
    on_math = MATH_STRICT in rows.columns and rows[MATH_STRICT].notna().any()
    return "strict (\\boxed)" if on_math else "strict (####)"


def length_note(run_id: str) -> str:
    """The response-length panel's note, with the run's token limit where its config is in the repo."""
    note = "mean tokens per sampled response"
    run_file = REPO_ROOT / "configs" / "runs" / f"{run_id}.yaml"
    if not run_file.exists():
        return note
    limit = runconfig.resolve(run_file)["verl"].get("data.max_response_length")
    return f"{note} (limit {limit})" if limit else note


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--summary", type=Path, default=REPO_ROOT / "results" / "summary.parquet")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "check")
    args = parser.parse_args()

    summary = pd.read_parquet(args.summary)
    rows = summary[summary["run_id"] == args.run_id].sort_values("step")
    run = rows[rows["kind"] == "train"]
    if run.empty:
        print(f"no training steps for run {args.run_id!r} in {args.summary}")
        return 1
    if missing := [c for c in (REWARD, ENTROPY, GRAD, LENGTH, GAP) if c not in run.columns or run[c].isna().any()]:
        print(f"run {args.run_id!r} lacks values for: {missing}")
        return 1
    # Runs from P2 on log both math-verify accuracies (DECISIONS.md D-022, D-023); P1 runs
    # have verl's single val-core accuracy.
    if all(c in rows.columns and rows[c].notna().any() for c in ("val_acc_flex", "val_acc_strict")):
        val = rows[rows["val_acc_flex"].notna()]  # step 0 (before training) plus every validation step
        val_series = [
            Series(val["step"].tolist(), val["val_acc_flex"].tolist(), "flex (primary)", BLUE),
            Series(val["step"].tolist(), val["val_acc_strict"].tolist(), strict_label(rows), ORANGE),
        ]
        val_note = "greedy, 500 test problems"  # short enough to clear the legend
    else:
        val_columns = [c for c in rows.columns if c.startswith("val-core/") and rows[c].notna().any()]
        if len(val_columns) != 1:
            print(f"expected one val-core column with values, found {val_columns}")
            return 1
        val = rows[rows[val_columns[0]].notna()]
        val_series = [Series(val["step"].tolist(), val[val_columns[0]].tolist())]
        val_note = "greedy decoding, GSM8K test set"

    steps = run["step"].tolist()
    smooth = run[REWARD].rolling(SMOOTH, min_periods=SMOOTH).mean()
    reward = [Series(steps, run[REWARD].tolist(), "each step", BLUE, markers=False, width=1.2)]
    if smooth.notna().any():
        reward.append(Series(run["step"][smooth.notna()].tolist(), smooth.dropna().tolist(), f"{SMOOTH}-step mean", ORANGE, markers=False))
    panels = [
        Panel("Training reward", "fraction correct", reward),
        Panel("Validation accuracy", val_note, val_series),
        Panel("Policy entropy", "nats per token", [Series(steps, run[ENTROPY].tolist(), markers=False)]),
        Panel(
            "Gradient norm", "before clipping; the line at 1.0 is the clip threshold",
            [Series(steps, run[GRAD].tolist(), markers=False)], reference=1.0, from_zero=False,
        ),
        Panel("Response length", length_note(args.run_id), [Series(steps, run[LENGTH].tolist(), markers=False)]),
        Panel("Rollout-vs-trainer mismatch", "mean per-token |log ratio|", [Series(steps, run[GAP].tolist(), markers=False)]),
    ]  # fmt: skip
    out = small_multiples(
        panels,
        f"Training curves: {args.run_id}",
        run_subtitle(run.iloc[0], len(run)),
        args.out_dir / f"{args.run_id}_training_curve.png",
        ncols=3,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
