#!/usr/bin/env python
"""Plot one run's rollout-vs-trainer mismatch over training steps.

    python scripts/plot_mismatch.py --run-id <run_id> [--out-dir results/smoke]

Reads results/summary.parquet (the only source for figures, CLAUDE.md) and writes
<out-dir>/<run_id>_mismatch_curve.png: four small panels sharing the step axis, because
the measures have different units and scales and must not share a y-axis.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def short(value: float) -> str:
    """A number as a reader would write it: 0.0068, 1.4, 3e-05."""
    return f"{value:.2g}" if abs(value) >= 1e-4 or value == 0 else f"{value:.1e}".replace("e-0", "e-")

# Colours: slots 1 and 2 of a validated categorical palette (colour-blind separation checked).
SURFACE, TEXT, TEXT_SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"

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

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, facecolor=SURFACE)
    steps = run["step"]
    for ax, (title, note, series, log_scale, reference) in zip(axes.flat, PANELS, strict=True):
        ax.set_facecolor(SURFACE)
        if reference is not None:
            ax.axhline(reference, color=AXIS, linewidth=1, zorder=1)
        # Small values are shown in units of a power of ten, named in the note, so tick
        # labels stay short and no offset text floats above the axis.
        peak = max(float(run[column].max()) for column, _, _ in series)
        exponent = math.floor(math.log10(peak)) if (not log_scale and 0 < peak < 1e-2) else 0
        scale = 10.0**exponent
        if exponent:
            note = f"{note}, in units of 1e{exponent}"
        for column, label, colour in series:
            values = run[column] / scale
            ax.plot(
                steps, values, color=colour, linewidth=2, solid_capstyle="round", solid_joinstyle="round",
                marker="o", markersize=5, markerfacecolor=colour, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=label, zorder=3,
            )  # fmt: skip
            # Direct label: the last value, in text ink beside the line end.
            ax.annotate(
                short(float(run[column].iloc[-1])), (steps.iloc[-1], values.iloc[-1]), xytext=(7, 0),
                textcoords="offset points", va="center", fontsize=8, color=TEXT_SECONDARY, annotation_clip=False,
            )  # fmt: skip
        if log_scale:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        elif reference is None:
            ax.set_ylim(bottom=0, top=1.08 * peak / scale)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, fontweight="bold", pad=18)
        ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom")
        ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
        ax.grid(axis="x", visible=False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        if len(series) > 1:
            legend = ax.legend(loc="upper right", bbox_to_anchor=(1, 1.16), ncols=2, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.2)
            for text in legend.get_texts():
                text.set_color(TEXT_SECONDARY)
    for ax in axes[1]:
        ax.set_xlabel("training step", color=TEXT_SECONDARY, fontsize=9)

    row = run.iloc[0]
    commit = f"{row['git_commit'][:7]}{' + uncommitted changes' if row['git_dirty'] else ''}" if row["git_commit"] else "no commit"
    fig.suptitle(
        f"Rollout-vs-trainer mismatch: {args.run_id}", x=0.065, y=0.985, ha="left", fontsize=12, fontweight="bold", color=TEXT
    )
    fig.text(
        0.065, 0.935,
        f"condition {row['condition']} · {row['model']} · seed {int(row['seed'])} · {row['gpu']} · "
        f"{len(run)} steps · code {commit}",
        fontsize=8.5, color=TEXT_SECONDARY, ha="left",
    )  # fmt: skip
    fig.subplots_adjust(left=0.065, right=0.955, top=0.83, bottom=0.085, hspace=0.42, wspace=0.22)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.run_id}_mismatch_curve.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
