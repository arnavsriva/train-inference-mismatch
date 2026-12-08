"""Shared drawing code for the run plots: small panels on a common step axis.

One measure per panel, because the measures have different units and scales and must not
share a y-axis. Used by scripts/plot_mismatch.py and scripts/plot_training.py, which read
results/summary.parquet (the only source for figures, CLAUDE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator  # noqa: E402

# Colours: slots 1 and 2 of a validated categorical palette (colour-blind separation checked).
SURFACE, TEXT, TEXT_SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"


@dataclass
class Series:
    x: list
    y: list
    label: str | None = None
    colour: str = BLUE
    markers: bool = True
    width: float = 2.0


@dataclass
class Panel:
    title: str
    note: str
    series: list[Series] = field(default_factory=list)
    log_scale: bool = False
    reference: float | None = None  # a horizontal reference line, e.g. 1.0 = no mismatch
    from_zero: bool = True  # linear panels without a reference start at zero


def short(value: float) -> str:
    """A number as a reader would write it: 0.0068, 1.4, 280, 3e-05."""
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.2g}" if abs(value) >= 1e-4 or value == 0 else f"{value:.1e}".replace("e-0", "e-")


def run_subtitle(row, n_steps: int) -> str:
    """One line saying what the run was, from the metadata columns of summary.parquet."""
    commit = f"{row['git_commit'][:7]}{' + uncommitted changes' if row['git_dirty'] else ''}" if row["git_commit"] else "no commit"
    return (
        f"condition {row['condition']} · {row['model']} · seed {int(row['seed'])} · {row['gpu']} · "
        f"{n_steps} steps · code {commit}"
    )


def small_multiples(panels: list[Panel], title: str, subtitle: str, out: Path, ncols: int = 2) -> Path:
    nrows = math.ceil(len(panels) / ncols)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False})
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), sharex=True, facecolor=SURFACE, squeeze=False)
    for ax, panel in zip(axes.flat, panels, strict=False):
        ax.set_facecolor(SURFACE)
        note = panel.note
        peak = max(float(max(s.y)) for s in panel.series)
        # Small values are shown in units of a power of ten, named in the note, so tick
        # labels stay short and no offset text floats above the axis.
        exponent = math.floor(math.log10(peak)) if (not panel.log_scale and 0 < peak < 1e-2) else 0
        scale = 10.0**exponent
        if exponent:
            note = f"{note}, in units of 1e{exponent}"
        # Values that all sit within 0.01 of the reference (fp32 importance ratios are
        # 1.0001) are shown as their distance from it, or the axis would need an offset.
        shift = 0.0
        if panel.reference is not None and not panel.log_scale:
            spread = max(abs(float(v) - panel.reference) for s in panel.series for v in s.y)
            if 0 < spread < 1e-2:
                shift = panel.reference
                exponent = math.floor(math.log10(spread))
                scale = 10.0**exponent
                note = f"ratio - {panel.reference:g}, in units of 1e{exponent}"
        if panel.reference is not None:
            ax.axhline((panel.reference - shift) / scale, color=AXIS, linewidth=1, zorder=1)
        ends = []
        for s in panel.series:
            values = [(v - shift) / scale for v in s.y]
            ax.plot(
                s.x, values, color=s.colour, linewidth=s.width, solid_capstyle="round", solid_joinstyle="round",
                marker="o" if s.markers else None, markersize=5 if len(s.x) <= 40 else 3,
                markerfacecolor=s.colour, markeredgecolor=SURFACE, markeredgewidth=1.2 if len(s.x) <= 40 else 0.6,
                label=s.label, zorder=3,
            )  # fmt: skip
            last = float(s.y[-1])
            end_text = f"{shift:g} {'-' if last < shift else '+'} {short(abs(last - shift))}" if shift else short(last)
            ends.append((values[-1], s.x[-1], end_text))
        # Direct labels: each series' last value, in text ink beside the line end, nudged
        # apart when two ends would overlap.
        ends.sort()
        lo, hi = ax.get_ylim()
        if panel.log_scale:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        elif panel.reference is None and panel.from_zero:
            ax.set_ylim(bottom=0, top=1.08 * peak / scale if peak > 0 else 1.0)
        lo, hi = ax.get_ylim()
        offsets = [0.0] * len(ends)
        if len(ends) == 2 and not panel.log_scale and abs(ends[1][0] - ends[0][0]) < 0.07 * (hi - lo):
            offsets = [-5.0, 5.0]
        for (value, x, text), dy in zip(ends, offsets, strict=True):
            ax.annotate(
                text, (x, value), xytext=(7, dy), textcoords="offset points", va="center",
                fontsize=8, color=TEXT_SECONDARY, annotation_clip=False,
            )  # fmt: skip
        ax.set_title(panel.title, loc="left", fontsize=10, color=TEXT, fontweight="bold", pad=18)
        ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom")
        ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
        ax.grid(axis="x", visible=False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        if len(panel.series) > 1:
            legend = ax.legend(
                loc="upper right", bbox_to_anchor=(1, 1.16), ncols=2, frameon=False, fontsize=8,
                handlelength=1.6, columnspacing=1.2,
            )  # fmt: skip
            for text in legend.get_texts():
                text.set_color(TEXT_SECONDARY)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("training step", color=TEXT_SECONDARY, fontsize=9)

    left = 0.65 / (5 * ncols)
    head = 1.1 / (3.2 * nrows)  # inches reserved for the title block, as a figure fraction
    fig.suptitle(title, x=left, y=1 - 0.1 / (3.2 * nrows), ha="left", va="top", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(left, 1 - 0.42 / (3.2 * nrows), subtitle, fontsize=8.5, color=TEXT_SECONDARY, ha="left", va="top")
    fig.subplots_adjust(left=left, right=1 - 0.45 / (5 * ncols), top=1 - head, bottom=0.55 / (3.2 * nrows), hspace=0.42, wspace=0.22)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out
