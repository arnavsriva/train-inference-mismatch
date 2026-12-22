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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator  # noqa: E402

# Colours: slots 1 and 2 of a validated categorical palette (colour-blind separation checked).
SURFACE, TEXT, TEXT_SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
AQUA, YELLOW = "#00b894", "#f2a600"
MAGENTA = "#c2409e"
# One colour per condition, the same in every figure. In this order the first four pass the
# palette checks for lines on the chart surface (colour-blind separation 11.6, normal-vision
# 23.8); aqua and yellow are below 3:1 against the surface, so a line in them is always
# named at its end as well. C3's magenta (P7) was checked against each of the four by the
# same measures, OKLab distance x 100: 20.3 or more in normal vision, 10.2 or more under
# simulated protanopia, deuteranopia and tritanopia; 4.5:1 against the surface.
CONDITION_COLOURS = {"C1": BLUE, "C2": ORANGE, "C0": AQUA, "C4": YELLOW, "C3": MAGENTA}


@dataclass
class Series:
    x: list
    y: list
    label: str | None = None
    colour: str = BLUE
    markers: bool = True
    width: float = 2.0
    lo: list | None = None  # with `hi`: a band around the line (e.g. min to max over seeds)
    hi: list | None = None
    end_label: str | None = None  # text at the line's end instead of its last value


@dataclass
class Panel:
    title: str
    note: str
    series: list[Series] = field(default_factory=list)
    log_scale: bool = False
    reference: float | None = None  # a horizontal reference line, e.g. 1.0 = no mismatch
    from_zero: bool = True  # linear panels without a reference start at zero
    legend: bool = True  # a legend above the panel when it has more than one labelled series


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


def small_multiples(
    panels: list[Panel], title: str, subtitle: str, out: Path, ncols: int = 2,
    key: list[tuple[str, str]] | None = None, row_height: float = 3.2,
) -> Path:  # fmt: skip
    """Draw the panels and save the figure. `key` is an optional (label, colour) list drawn
    once under the subtitle, for figures whose panels all show the same series.
    `row_height` is the height of one row of panels in inches."""
    nrows = math.ceil(len(panels) / ncols)
    height = row_height * nrows
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.unicode_minus": False})
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, height), sharex=True, facecolor=SURFACE, squeeze=False)
    labelled = []  # (axis, [(end value, end x, text)]) for the direct labels, drawn last
    for ax, panel in zip(axes.flat, panels, strict=False):
        ax.set_facecolor(SURFACE)
        note = panel.note
        peak = max(float(max(s.hi if s.hi is not None else s.y)) for s in panel.series)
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
            if s.lo is not None and s.hi is not None:
                ax.fill_between(
                    s.x, [(v - shift) / scale for v in s.lo], [(v - shift) / scale for v in s.hi],
                    color=s.colour, alpha=0.16, linewidth=0, zorder=2,
                )  # fmt: skip
            ax.plot(
                s.x, values, color=s.colour, linewidth=s.width, solid_capstyle="round", solid_joinstyle="round",
                marker="o" if s.markers else None, markersize=5 if len(s.x) <= 40 else 3,
                markerfacecolor=s.colour, markeredgecolor=SURFACE, markeredgewidth=1.2 if len(s.x) <= 40 else 0.6,
                label=s.label, zorder=3,
            )  # fmt: skip
            last = float(s.y[-1])
            end_text = f"{shift:g} {'-' if last < shift else '+'} {short(abs(last - shift))}" if shift else short(last)
            ends.append((values[-1], s.x[-1], s.end_label or end_text))
        if panel.log_scale:
            ax.set_yscale("log")
            lowest = min(float(min(v for v in (s.lo if s.lo is not None else s.y) if v > 0)) for s in panel.series)
            # 1-2-5 ticks within a few decades; one tick per decade over a wider range.
            wide = peak / lowest > 1e3
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if wide else (1.0, 2.0, 5.0), numticks=14))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        elif panel.reference is None and panel.from_zero:
            ax.set_ylim(bottom=0, top=1.08 * peak / scale if peak > 0 else 1.0)
        labelled.append((ax, sorted(ends)))
        ax.set_title(panel.title, loc="left", fontsize=10, color=TEXT, fontweight="bold", pad=18)
        ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va="bottom")
        ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
        ax.grid(axis="x", visible=False)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        if panel.legend and sum(s.label is not None for s in panel.series) > 1:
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
    head = (1.1 + (0.3 if key else 0)) / height  # inches reserved for the title block, as a figure fraction
    fig.suptitle(title, x=left, y=1 - 0.1 / height, ha="left", va="top", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(left, 1 - 0.42 / height, subtitle, fontsize=8.5, color=TEXT_SECONDARY, ha="left", va="top")
    fig.subplots_adjust(left=left, right=1 - 0.45 / (5 * ncols), top=1 - head, bottom=0.55 / height, hspace=0.42, wspace=0.22)

    if key:
        handles = [Line2D([], [], color=colour, linewidth=2, solid_capstyle="round") for _, colour in key]
        legend = fig.legend(
            handles, [label for label, _ in key], loc="upper left", bbox_to_anchor=(left - 0.006, 1 - 0.62 / height),
            ncols=len(key), frameon=False, fontsize=8.5, handlelength=1.6, columnspacing=1.6, borderaxespad=0,
        )  # fmt: skip
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)

    # Direct labels: each series' last value (or its name), in text ink beside the line end.
    # Placed once the layout is final, and pushed apart where two ends are closer than a
    # line of text. Only lines that end at the same x can collide, so each x is spaced on
    # its own (a run that ended early has its label to itself).
    min_gap = 9.5  # points
    same_x = [(ax, [end for end in ends if end[1] == x]) for ax, ends in labelled for x in sorted({end[1] for end in ends})]
    for ax, ends in same_x:
        to_points = 72 / fig.dpi
        heights = [ax.transData.transform((x, value))[1] * to_points for value, x, _ in ends]
        placed = list(heights)
        for i in range(1, len(placed)):
            placed[i] = max(placed[i], placed[i - 1] + min_gap)
        # Centre the pushed group on where the ends really are, so labels move both ways.
        drift = sum(p - h for p, h in zip(placed, heights, strict=True)) / len(placed) if placed else 0.0
        for (value, x, text), p, h in zip(ends, placed, heights, strict=True):
            ax.annotate(
                text, (x, value), xytext=(7, p - h - drift), textcoords="offset points", va="center",
                fontsize=8, color=TEXT_SECONDARY, annotation_clip=False,
            )  # fmt: skip

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out
