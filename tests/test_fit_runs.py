"""scripts/fit_runs.py: the pre-registered fit on named runs, and the end of each run (D-085)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fit_runs  # noqa: E402


def problems(run_id: str, curve: dict[int, float], n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A run whose accuracy at each step is exactly `curve[step]`, on n problems."""
    rng, rows = np.random.default_rng(seed), []
    for step, accuracy in curve.items():
        right = set(rng.permutation(n)[: round(accuracy * n)].tolist())
        rows += [{"run_id": run_id, "step": step, "row": i, "acc_flex": float(i in right), "acc_strict": float(i in right)} for i in range(n)]
    return pd.DataFrame(rows)


def test_sign_test_is_exact_and_two_sided():
    assert fit_runs.sign_test(0, 0) == 1.0 and fit_runs.sign_test(5, 5) == 1.0
    assert fit_runs.sign_test(0, 5) == fit_runs.sign_test(5, 0) == 2 / 32
    assert abs(fit_runs.sign_test(1, 5) - 2 * 7 / 64) < 1e-12


def test_the_curve_is_the_mean_over_problems_and_the_end_counts_the_problems_that_changed():
    curve = {0: 0.50, 25: 0.60, 50: 0.65, 75: 0.70, 100: 0.70}
    frame = problems("r", curve)
    steps, values = fit_runs.curve(frame, "r", "acc_flex")
    assert steps == [0, 25, 50, 75, 100] and values == [0.5, 0.6, 0.65, 0.7, 0.7]
    end = fit_runs.end_of_run(frame, "r", "acc_flex", window=50)
    assert [s for s, _ in end["tail"]] == [50, 75, 100] and abs(end["change"] - 0.05) < 1e-12
    assert end["gained"] - end["lost"] == 10 and end["problems"] == 200  # 0.05 of 200 problems, net
    assert (end["best"], end["best_step"], end["last"]) == (0.7, 75, 0.7)


def test_the_table_flags_only_a_run_that_is_still_far_from_its_plateau():
    t = np.arange(0, 425, 25)
    flat = {int(s): round(float(0.7 - 0.2 * np.exp(-s / 40)), 3) for s in t}  # at its plateau by step 200
    rising = {int(s): round(float(0.9 - 0.4 * np.exp(-s / 600)), 3) for s in t}  # plateau 0.9, seen at most 0.69
    frame = pd.concat([problems("flat", flat, n=1000), problems("rising", rising, n=1000, seed=1)])
    lines = fit_runs.table(["flat", "rising"], 50, problems=frame)
    flex = lines[: lines.index("### acc_strict, secondary")]
    row = {name: next(line for line in flex if line.startswith(f"| {name} | 17 ")) for name in ("flat", "rising")}
    assert row["flat"].rstrip(" |").endswith("no") and row["rising"].rstrip(" |").endswith("yes")
