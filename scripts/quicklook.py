#!/usr/bin/env python
"""One figure for the grid so far: validation accuracy and mismatch KL against the step.

    python scripts/quicklook.py [--date YYYY-MM-DD] [--out-dir results/figures]
    python scripts/quicklook.py --val-column val_acc_flex_v1 --tag flex_v1   # the first extractor's values

Reads results/summary.parquet (the only source for figures, CLAUDE.md) and writes
<out-dir>/quicklook_<date>.png (quicklook_<date>_<tag>.png with --tag) with two panels on a
shared step axis:

    validation accuracy (flex, the primary metric of D-023; the fixed extractor of D-056
    to D-058 unless --val-column says otherwise), every 25 steps
    k3 estimate of KL(rollout || trainer) per token, every step, log scale

One line per condition: the mean over that condition's finished runs, with a band from the
lowest to the highest seed. Only finished grid runs are drawn (a run is finished when it
has logged its last planned step and the validation at that step). A look at the grid in
progress, not the analysis: the pre-registered fit (D-021) is run when the grid is complete.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl.plotting import CONDITION_COLOURS, Panel, Series, small_multiples  # noqa: E402

VAL, KL = "val_acc_flex", "mismatch/k3_kl"
# The validation columns that can be drawn, and how the panel names each.
VAL_COLUMNS = {
    "val_acc_flex": "flex extractor (fixed, D-056 to D-058)",
    "val_acc_flex_v1": "first flex extractor (v1, as the runs logged it)",
    "val_acc_strict": "strict extractor (the training reward's)",
}
CONDITION_NOTES = {"C0": "HF fp32", "C1": "vLLM bf16", "C2": "vLLM fp16", "C4": "C1 + importance sampling"}


def finished_runs(summary: pd.DataFrame, purpose: str = "grid") -> pd.DataFrame:
    """Rows of the runs with this purpose that logged their last planned step and its validation."""
    if "total_steps" not in summary.columns:
        raise SystemExit("results/summary.parquet has no total_steps column: rebuild it with scripts/build_summary.py")
    rows = summary[summary["purpose"] == purpose]
    keep = []
    for run_id, run in rows.groupby("run_id"):
        total = run["total_steps"].iloc[0]
        train = run[run["kind"] == "train"]
        # Validated at a step: any of the validation columns is there (the fixed flex is empty
        # where the saved text of a step could not be used, D-055).
        logged = [c for c in VAL_COLUMNS if c in run.columns]
        validated = run[run[logged].notna().any(axis=1)] if logged else run.iloc[:0]
        if pd.notna(total) and not train.empty and train["step"].max() >= total and not validated.empty and validated["step"].max() >= total:
            keep.append(run_id)
    return rows[rows["run_id"].isin(keep)]


def condition_series(rows: pd.DataFrame, column: str, condition: str, markers: bool) -> Series | None:
    """Mean over seeds at each step, with the lowest and highest seed as a band."""
    values = rows[(rows["condition"] == condition) & rows[column].notna()]
    if values.empty:
        return None
    by_step = values.pivot_table(index="step", columns="run_id", values=column, aggfunc="last").dropna(how="any").sort_index()
    if by_step.empty:
        return None
    several = by_step.shape[1] > 1
    return Series(
        by_step.index.tolist(), by_step.mean(axis=1).tolist(), None, CONDITION_COLOURS[condition], markers=markers,
        width=2.0 if markers else 1.4, end_label=condition,
        lo=by_step.min(axis=1).tolist() if several else None, hi=by_step.max(axis=1).tolist() if several else None,
    )  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary", type=Path, default=REPO_ROOT / "results" / "summary.parquet")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="the date in the file name (default: today)")
    parser.add_argument("--purpose", default="grid", help="which runs to draw (default: grid runs)")
    parser.add_argument("--val-column", default=VAL, choices=list(VAL_COLUMNS), help="the validation accuracy to draw")
    parser.add_argument("--tag", default=None, help="added to the file name: quicklook_<date>_<tag>.png")
    args = parser.parse_args()
    dt.date.fromisoformat(args.date)  # a malformed date stops here, before anything is written

    rows = finished_runs(pd.read_parquet(args.summary), args.purpose)
    if rows.empty:
        print(f"no finished {args.purpose} runs in {args.summary}")
        return 1
    conditions = [c for c in CONDITION_COLOURS if c in set(rows["condition"])]
    if unknown := sorted(set(rows["condition"]) - set(CONDITION_COLOURS)):
        print(f"no colour assigned to condition(s) {unknown}: add them to plotting.CONDITION_COLOURS")
        return 1
    counts = {c: rows[rows["condition"] == c]["run_id"].nunique() for c in conditions}

    if args.val_column not in rows.columns:
        print(f"{args.summary} has no {args.val_column} column: rebuild it with scripts/build_summary.py")
        return 1
    val = [s for c in conditions if (s := condition_series(rows, args.val_column, c, markers=True))]
    kl = [s for c in conditions if (s := condition_series(rows[rows["kind"] == "train"], KL, c, markers=False))]
    panels = [
        Panel("Validation accuracy", f"greedy, 500 test problems, {VAL_COLUMNS[args.val_column]}", val, from_zero=True, legend=False),
        Panel("k3 estimate of KL(rollout ‖ trainer)", "nats per token, log scale", kl, log_scale=True, legend=False),
    ]
    n_runs = sum(counts.values())
    out = small_multiples(
        panels,
        f"Grid quicklook, {args.date}: {n_runs} finished run{'s' if n_runs != 1 else ''}",
        "line: mean over finished seeds · band: lowest to highest seed · not the pre-registered analysis",
        args.out_dir / f"quicklook_{args.date}{'_' + args.tag if args.tag else ''}.png",
        ncols=2,
        row_height=4.4,
        key=[(f"{c}  {CONDITION_NOTES.get(c, '')}  (n={counts[c]})", CONDITION_COLOURS[c]) for c in conditions],
    )
    print(f"wrote {out}")
    for c in conditions:
        runs = sorted(rows[rows["condition"] == c]["run_id"].unique())
        print(f"  {c}: {', '.join(runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
