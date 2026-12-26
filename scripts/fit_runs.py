#!/usr/bin/env python
"""The pre-registered learning-curve fit (D-021, D-023) on the runs named, one fit per run,
and whether each run's validation accuracy was still rising at its end.

    python scripts/fit_runs.py <run_id> [<run_id> ...] [--window 50] [--out results/tables/<name>.md]

Runs are named one by one: nothing here fits "every run". Reads
results/validation_problems.parquet (written by scripts/build_summary.py: one row per run,
validation step and problem, graded strict and flex), so the numbers are those of
results/summary.parquet. For each run and for `acc_flex` (the primary metric, D-023) and
`acc_strict` (secondary):

  the fit      R(t) = A - (A - R0) exp(-t / tau), R0 the step-0 accuracy; A, tau, t90 and
               the "unsaturated" flag (A more than 0.05 above the highest accuracy seen:
               A is then a lower bound), by src/mismatch_rl/fit.py, unchanged;
  the end      the accuracies of the validations in the last `--window` steps, the change
               from the first to the last of them, how many problems went from wrong to
               right and from right to wrong between those two, and the exact two-sided
               sign test on those counts.

No bootstrap, no interval and no comparison between conditions is made here: those are
the rest of the analysis of D-021.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

PROBLEMS_FILE = REPO_ROOT / "results" / "validation_problems.parquet"
METRICS = ("acc_flex", "acc_strict")


def curve(problems, run_id: str, metric: str) -> tuple[list[int], list[float]]:
    """A run's validation steps and its accuracy at each: the mean of `metric` over problems."""
    rows = problems[problems["run_id"] == run_id]
    if rows.empty:
        raise SystemExit(f"{run_id}: no validation rows in {PROBLEMS_FILE.relative_to(REPO_ROOT)}")
    means = rows.groupby("step")[metric].mean().sort_index()
    return [int(s) for s in means.index], [float(v) for v in means.values]


def sign_test(gained: int, lost: int) -> float:
    """Exact two-sided sign test: the chance of a split at least this uneven between problems
    that went from wrong to right and from right to wrong, if either is as likely."""
    n, k = gained + lost, min(gained, lost)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def end_of_run(problems, run_id: str, metric: str, window: int) -> dict:
    """The validations of the run's last `window` steps, and the problems that changed
    between the first and the last of them."""
    steps, values = curve(problems, run_id, metric)
    last = steps[-1]
    tail = [(s, v) for s, v in zip(steps, values) if s >= last - window]
    rows = problems[problems["run_id"] == run_id]
    first = rows[rows["step"] == tail[0][0]].set_index("row")[metric]
    final = rows[rows["step"] == last].set_index("row")[metric]
    both = first.index.intersection(final.index)
    gained = int(((first[both] == 0) & (final[both] == 1)).sum())
    lost = int(((first[both] == 1) & (final[both] == 0)).sum())
    best = max(values)
    return {
        "tail": tail, "change": tail[-1][1] - tail[0][1], "problems": len(both), "gained": gained, "lost": lost,
        "p": sign_test(gained, lost), "best": best, "best_step": steps[values.index(best)], "last": values[-1],
    }  # fmt: skip


def table(run_ids: list[str], window: int, problems=None) -> list[str]:
    import pandas as pd

    from mismatch_rl import fit

    problems = pd.read_parquet(PROBLEMS_FILE) if problems is None else problems
    lines = []
    for metric in METRICS:
        role = "primary (D-023)" if metric == "acc_flex" else "secondary"
        lines += [f"### {metric}, {role}", ""]
        lines += ["| run | validations | R0 | highest (step) | last | A | tau | t90 | A - highest | unsaturated |", "|---|---|---|---|---|---|---|---|---|---|"]
        ends = {}
        for run_id in run_ids:
            steps, values = curve(problems, run_id, metric)
            f, end = fit.fit_curve(steps, values), end_of_run(problems, run_id, metric, window)
            ends[run_id] = end
            lines.append(
                f"| {run_id} | {len(steps)} | {f.r0:.3f} | {end['best']:.3f} ({end['best_step']}) | {end['last']:.3f} | {f.a:.3f} | {f.tau:.1f} | "
                f"{f.t90:.0f} | {f.a - f.max_observed:+.3f} | {'yes' if f.unsaturated else 'no'} |"
            )
        lines += ["", f"The last {window} steps:", ""]
        lines += ["| run | accuracy at (step) | change | wrong to right | right to wrong | sign test p |", "|---|---|---|---|---|---|"]
        for run_id, end in ends.items():
            tail = ", ".join(f"{v:.3f} ({s})" for s, v in end["tail"])
            lines.append(f"| {run_id} | {tail} | {end['change']:+.3f} | {end['gained']} | {end['lost']} | {end['p']:.2f} |")
        lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--window", type=int, default=50, help="steps before the last validation that count as the end of the run")
    parser.add_argument("--out", type=Path, help="also write the table to this Markdown file")
    args = parser.parse_args()

    head = [
        "# The pre-registered fit, per run",
        "",
        "Written by `scripts/fit_runs.py " + " ".join(args.run_ids) + f" --window {args.window}`; never edited by hand.",
        "R(t) = A - (A - R0) exp(-t / tau), R0 the step-0 accuracy, one fit per run (D-021, D-023). A run is",
        "unsaturated when A is more than 0.05 above its highest accuracy; its A is then a lower bound.",
        "No interval and no comparison between conditions is made here.",
        "",
    ]
    lines = head + table(args.run_ids, args.window)
    print("\n".join(lines))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
