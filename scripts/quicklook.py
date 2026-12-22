#!/usr/bin/env python
"""One figure for a set of grid runs so far: validation accuracy and mismatch KL against the step.

    python scripts/quicklook.py [--date YYYY-MM-DD] [--out-dir results/figures]
    python scripts/quicklook.py --set q15b                                   # the 1.5B grid
    python scripts/quicklook.py --set q05b-h100                              # 0.5B C3 and its C1 baseline
    python scripts/quicklook.py --set q05b-h100 --per-seed                   # one line per run, stopped runs too
    python scripts/quicklook.py --val-column val_acc_flex_v1 --tag flex_v1   # the first extractor's values

The runs come in three sets that are never drawn together (src/mismatch_rl/grid.py): the
0.5B grid on an A100 (`q05b`, the default), 0.5B C3 with its matched C1 baseline on one H100
(`q05b-h100`; C3 is compared only with that baseline, CLAUDE.md), and the 1.5B grid on two
H100s (`q15b`).

Reads results/summary.parquet (the only source for figures, CLAUDE.md) and writes
<out-dir>/quicklook_<date>.png (quicklook_<date>_<set>.png for the other two sets; --tag is
added to the name) with two panels on a shared step axis:

    validation accuracy (flex, the primary metric of D-023; the fixed extractor of D-056
    to D-058 unless --val-column says otherwise), every 25 steps
    k3 estimate of KL(rollout || trainer) per token, every step, log scale

One line per condition: the mean over that condition's finished runs, with a band from the
lowest to the highest seed. Only finished grid runs are drawn (a run is finished when it
has logged its last planned step and the validation at that step). A look at the grid in
progress, not the analysis: the pre-registered fit (D-021) is run when the grid is complete.

With --per-seed there is one line per run instead (quicklook_<date>[_<set>]_per-seed.png),
and every run of the set that has logged a training step is drawn, up to the last step it
logged. That is the figure for a set with runs that ended before their last planned step (a
run the stop rule stopped, D-076): a mean over seeds would end at the shortest run and hide
when each seed fell.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl import grid  # noqa: E402
from mismatch_rl.plotting import CONDITION_COLOURS, Panel, Series, small_multiples  # noqa: E402

VAL, KL = "val_acc_flex", "mismatch/k3_kl"
# The validation columns that can be drawn, and how the panel names each.
VAL_COLUMNS = {
    "val_acc_flex": "flex extractor (fixed, D-056 to D-058)",
    "val_acc_flex_v1": "first flex extractor (v1, as the runs logged it)",
    "val_acc_strict": "strict extractor (the training reward's)",
}
CONDITION_NOTES = {"C0": "HF fp32", "C1": "vLLM bf16", "C2": "vLLM fp16", "C4": "C1 + importance sampling", "C3": "vLLM FP8 rollouts"}


def run_sets() -> dict[str, tuple[str, str, list[str]]]:
    """The sets of runs a figure may show: {name: (title, what its runs ran on, run ids)}."""
    p7 = grid.p7_runs()
    return {
        "q05b": ("0.5B grid", "GSM8K, one A100", [grid.run_id(c, seed) for c, seed in grid.launch_order()]),
        "q05b-h100": ("0.5B C3 and its C1 baseline", "GSM8K, one H100", [r["run_id"] for r in p7 if r["model"] == grid.MODEL]),
        "q15b": ("1.5B grid", "MATH, two H100s", [grid.P6_RUN] + [r["run_id"] for r in p7 if r["model"] != grid.MODEL]),
    }


def finished_runs(summary: pd.DataFrame, purpose: str = "grid", run_ids: list[str] | None = None) -> pd.DataFrame:
    """Rows of the runs with this purpose (and, if given, among these ids) that logged their
    last planned step and its validation."""
    if "total_steps" not in summary.columns:
        raise SystemExit("results/summary.parquet has no total_steps column: rebuild it with scripts/build_summary.py")
    rows = summary[summary["purpose"] == purpose]
    if run_ids is not None:
        rows = rows[rows["run_id"].isin(run_ids)]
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


def started_runs(summary: pd.DataFrame, purpose: str = "grid", run_ids: list[str] | None = None) -> pd.DataFrame:
    """Rows of the runs with this purpose (and, if given, among these ids) that logged at
    least one training step, whether or not they reached their last planned step."""
    rows = summary[summary["purpose"] == purpose]
    if run_ids is not None:
        rows = rows[rows["run_id"].isin(run_ids)]
    keep = set(rows[rows["kind"] == "train"]["run_id"])
    return rows[rows["run_id"].isin(keep)]


def last_steps(rows: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """{run id: (last training step logged, planned steps)}."""
    train = rows[rows["kind"] == "train"]
    return {run_id: (int(run["step"].max()), int(run["total_steps"].iloc[0])) for run_id, run in train.groupby("run_id")}


def seed_series(rows: pd.DataFrame, column: str, condition: str, markers: bool) -> list[Series]:
    """One line per run of the condition, in the condition's colour, named by its seed at its end."""
    out = []
    values = rows[(rows["condition"] == condition) & rows[column].notna()]
    for _, run in sorted(values.groupby("run_id"), key=lambda item: int(item[1]["seed"].iloc[0])):
        run = run.drop_duplicates("step", keep="last").sort_values("step")
        out.append(Series(
            run["step"].tolist(), run[column].tolist(), None, CONDITION_COLOURS[condition], markers=markers,
            width=1.6 if markers else 1.0, end_label=f"{condition} s{int(run['seed'].iloc[0])}",
        ))  # fmt: skip
    return out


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
    parser.add_argument("--per-seed", action="store_true", help="one line per run, and runs that ended before their last step are drawn too")
    parser.add_argument("--set", default="q05b", choices=list(run_sets()), help="which runs: the 0.5B grid (default), 0.5B C3 and its baseline, or the 1.5B grid")
    args = parser.parse_args()
    dt.date.fromisoformat(args.date)  # a malformed date stops here, before anything is written

    set_title, set_note, set_runs = run_sets()[args.set]
    select = started_runs if args.per_seed else finished_runs
    rows = select(pd.read_parquet(args.summary), args.purpose, set_runs)
    if rows.empty:
        print(f"no {'started' if args.per_seed else 'finished'} {args.purpose} runs of the set {args.set} in {args.summary}")
        return 1
    conditions = [c for c in CONDITION_COLOURS if c in set(rows["condition"])]
    if unknown := sorted(set(rows["condition"]) - set(CONDITION_COLOURS)):
        print(f"no colour assigned to condition(s) {unknown}: add them to plotting.CONDITION_COLOURS")
        return 1
    counts = {c: rows[rows["condition"] == c]["run_id"].nunique() for c in conditions}

    if args.val_column not in rows.columns:
        print(f"{args.summary} has no {args.val_column} column: rebuild it with scripts/build_summary.py")
        return 1
    if args.per_seed:
        val = [s for c in conditions for s in seed_series(rows, args.val_column, c, markers=True)]
        kl = [s for c in conditions for s in seed_series(rows[rows["kind"] == "train"], KL, c, markers=False)]
    else:
        val = [s for c in conditions if (s := condition_series(rows, args.val_column, c, markers=True))]
        kl = [s for c in conditions if (s := condition_series(rows[rows["kind"] == "train"], KL, c, markers=False))]
    panels = [
        Panel("Validation accuracy", f"greedy, 500 test problems, {VAL_COLUMNS[args.val_column]}", val, from_zero=True, legend=False),
        Panel("k3 estimate of KL(rollout ‖ trainer)", "nats per token, log scale", kl, log_scale=True, legend=False),
    ]
    n_runs = sum(counts.values())
    ends = last_steps(rows)
    early = {run_id: end for run_id, end in ends.items() if end[0] < end[1]}
    if args.per_seed:
        title = f"{set_title} quicklook, {args.date}: {n_runs} run{'s' if n_runs != 1 else ''}, one line each"
        ended = f"{len(early)} ended before the last planned step · " if early else ""
        note = f"{set_note} · {ended}each line ends at the last step its run logged · not the pre-registered analysis"
    else:
        title = f"{set_title} quicklook, {args.date}: {n_runs} finished run{'s' if n_runs != 1 else ''}"
        note = f"{set_note} · line: mean over finished seeds · band: lowest to highest seed · not the pre-registered analysis"
    tags = [args.set] * (args.set != "q05b") + ["per-seed"] * args.per_seed + [args.tag] * bool(args.tag)
    out = small_multiples(
        panels,
        title,
        note,
        args.out_dir / f"quicklook_{'_'.join([args.date] + tags)}.png",
        ncols=2,
        row_height=4.4,
        key=[(f"{c}  {CONDITION_NOTES.get(c, '')}  (n={counts[c]})", CONDITION_COLOURS[c]) for c in conditions],
    )
    print(f"wrote {out}")
    for c in conditions:
        runs = sorted(rows[rows["condition"] == c]["run_id"].unique())
        print(f"  {c}: " + ", ".join(f"{r} (ended at step {early[r][0]} of {early[r][1]})" if r in early else r for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
