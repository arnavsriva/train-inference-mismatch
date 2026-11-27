"""Learning-curve fit and its uncertainty. Pre-registered: DECISIONS.md D-021.

Do not run this on real data until the grid is complete (D-021). This module does no file
reading for that reason: it takes arrays and returns numbers, and is tested on synthetic
curves only (tests/test_fit.py).

Primary metric: greedy validation accuracy, evaluated every 25 steps.

Model, one fit per seed:

    R(t) = A - (A - R0) * exp(-t / tau)        t in training steps

  R0   fixed to the measured step-0 accuracy (not fitted)
  A    plateau, fitted in [0, 1]
  tau  time constant, fitted, > 0

Reported: A, and t90 = tau * ln(10), the steps needed to cover 90% of the gain from R0 to A.
A run whose fitted A exceeds its highest observed accuracy by more than 0.05 is flagged
"unsaturated", and its A is reported as a lower bound.

Uncertainty: hierarchical bootstrap. Resample seeds with replacement, then validation
problems with replacement within each resampled seed, refit, 10,000 times; 95% intervals.
Comparisons between conditions are Holm corrected.

Secondary, reported without tests: the same fit on training reward, and a power-law fit
compared with the exponential by AIC.

Parts of D-021 the user has not fixed yet are implemented in the simplest form and listed
under Q13 in DECISIONS.md: the power-law form, the statistic and p-value of a comparison,
and the Holm family. They are marked "Q13" below.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

N_RESAMPLES = 10_000
CI_LEVEL = 0.95
SATURATION_MARGIN = 0.05
LN10 = math.log(10.0)
TAU_MIN = 1e-6  # tau > 0; curve_fit needs a closed bound
_RSS_FLOOR = 1e-300  # keeps log(RSS) finite for a curve that is fitted exactly


class FitError(RuntimeError):
    pass


def saturating_exp(t, a, tau, r0):
    """R(t) = A - (A - R0) * exp(-t / tau)."""
    return a - (a - r0) * np.exp(-np.asarray(t, dtype=float) / tau)


def power_law(t, a, b, r0):
    """Q13: R(t) = A - (A - R0) * (1 + t)^(-b). Starts at R0, approaches A, two free parameters."""
    return a - (a - r0) * np.power(1.0 + np.asarray(t, dtype=float), -b)


@dataclass(frozen=True)
class Fit:
    a: float  # plateau A
    tau: float  # time constant in steps (exponential); exponent b for the power law
    t90: float  # steps to 90% of the gain; nan for the power law
    r0: float  # step-0 value, fixed
    max_observed: float
    unsaturated: bool  # a > max_observed + 0.05: report A as a lower bound
    rss: float  # residual sum of squares over the points after step 0
    n_points: int  # points after step 0
    aic: float  # n * ln(RSS / n) + 2k, k = 2 fitted parameters


def _split(steps, values) -> tuple[np.ndarray, np.ndarray, float]:
    steps, values = np.asarray(steps, dtype=float), np.asarray(values, dtype=float)
    if steps.shape != values.shape or steps.ndim != 1:
        raise FitError(f"steps and values must be 1-D and the same length, got {steps.shape} and {values.shape}")
    if not np.all(np.isfinite(values)):
        raise FitError("values must be finite")
    at_zero = np.flatnonzero(steps == 0)
    if len(at_zero) != 1:
        raise FitError("exactly one value at step 0 is needed: R0 is fixed to the measured step-0 value")
    later = steps > 0
    if later.sum() < 3:
        raise FitError(f"at least 3 points after step 0 are needed to fit 2 parameters, got {int(later.sum())}")
    return steps[later], values[later], float(values[at_zero[0]])


def _aic(rss: float, n: int, k: int = 2) -> float:
    return n * math.log(max(rss, _RSS_FLOOR) / n) + 2 * k


def _fit(model: Callable, t: np.ndarray, y: np.ndarray, r0: float, p0: tuple, upper: tuple) -> tuple[float, float, float]:
    try:
        with warnings.catch_warnings():
            # A flat curve leaves the second parameter undetermined; the covariance is not used.
            warnings.simplefilter("ignore", OptimizeWarning)
            (a, second), _ = curve_fit(
                lambda t_, a_, s_: model(t_, a_, s_, r0), t, y, p0=p0, bounds=((0.0, TAU_MIN), upper), max_nfev=5000
            )
    except (RuntimeError, ValueError) as e:  # no convergence, or an infeasible start
        raise FitError(f"fit did not converge: {e}") from None
    rss = float(np.sum((model(t, a, second, r0) - y) ** 2))
    return float(a), float(second), rss


def fit_curve(steps, values) -> Fit:
    """The pre-registered fit of one curve (one seed). `steps` must include step 0."""
    t, y, r0 = _split(steps, values)
    top = float(max(y.max(), r0))
    # Start: plateau at the highest value seen; tau where the curve first covers 63% of that gain.
    gain = top - r0
    covered = np.flatnonzero((y - r0) >= 0.632 * gain) if gain > 0 else np.array([], dtype=int)
    tau0 = float(t[covered[0]]) if len(covered) else float(t.max()) / 3
    a, tau, rss = _fit(saturating_exp, t, y, r0, p0=(min(max(top, 0.0), 1.0), max(tau0, TAU_MIN)), upper=(1.0, np.inf))
    return Fit(a, tau, tau * LN10, r0, top, a > top + SATURATION_MARGIN, rss, len(t), _aic(rss, len(t)))


def fit_power_law(steps, values) -> Fit:
    """Secondary: the power-law fit (Q13 for its form), for comparison with `fit_curve` by AIC."""
    t, y, r0 = _split(steps, values)
    top = float(max(y.max(), r0))
    a, b, rss = _fit(power_law, t, y, r0, p0=(min(max(top, 0.0), 1.0), 0.5), upper=(1.0, np.inf))
    return Fit(a, b, math.nan, r0, top, a > top + SATURATION_MARGIN, rss, len(t), _aic(rss, len(t)))


def aic_difference(steps, values) -> float:
    """AIC(power law) - AIC(exponential). Positive: the exponential describes the curve better."""
    return fit_power_law(steps, values).aic - fit_curve(steps, values).aic


# --- Uncertainty ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bootstrap:
    """Bootstrap distribution of a condition's A and t90 (each the mean over its seeds)."""

    a: np.ndarray
    t90: np.ndarray
    n_failed: int  # resamples dropped because a fit did not converge


def _as_matrices(correct: Sequence, steps) -> list[np.ndarray]:
    matrices = [np.asarray(m, dtype=float) for m in correct]
    if not matrices:
        raise FitError("no seeds")
    for m in matrices:
        if m.ndim != 2 or m.shape[0] != len(steps):
            raise FitError(f"each seed needs an array (validation steps x problems); got {m.shape} for {len(steps)} steps")
    return matrices


def condition_estimate(correct: Sequence, steps) -> tuple[float, float, list[Fit]]:
    """A and t90 of a condition: the mean over seeds of the per-seed fits (Q13). Also the fits."""
    fits = [fit_curve(steps, m.mean(axis=1)) for m in _as_matrices(correct, steps)]
    return float(np.mean([f.a for f in fits])), float(np.mean([f.t90 for f in fits])), fits


def bootstrap_condition(
    correct: Sequence, steps, n_resamples: int = N_RESAMPLES, rng: np.random.Generator | None = None
) -> Bootstrap:
    """Hierarchical bootstrap of one condition.

    correct: one array per seed, shape (validation steps, validation problems), entries 0/1:
             whether the greedy answer to that problem was right at that validation step.
    steps:   the validation steps, including 0.

    Each resample draws seeds with replacement, then, within each drawn seed, validation
    problems with replacement; the accuracy curve of the drawn problems is refitted, and the
    resample's A and t90 are the means over its seeds.
    """
    rng = np.random.default_rng() if rng is None else rng
    matrices = _as_matrices(correct, steps)
    n_seeds = len(matrices)
    a_out, t90_out, failed = [], [], 0
    for _ in range(n_resamples):
        try:
            fits = []
            for seed in rng.integers(0, n_seeds, size=n_seeds):
                m = matrices[seed]
                n_problems = m.shape[1]
                # How many times each problem is drawn: the same as indexing n_problems draws.
                counts = rng.multinomial(n_problems, np.full(n_problems, 1.0 / n_problems))
                fits.append(fit_curve(steps, m @ counts / n_problems))
        except FitError:
            failed += 1
            continue
        a_out.append(np.mean([f.a for f in fits]))
        t90_out.append(np.mean([f.t90 for f in fits]))
    return Bootstrap(np.array(a_out), np.array(t90_out), failed)


def interval(samples, level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile interval of a bootstrap distribution."""
    tail = (1.0 - level) / 2
    low, high = np.quantile(np.asarray(samples, dtype=float), [tail, 1.0 - tail])
    return float(low), float(high)


@dataclass(frozen=True)
class Comparison:
    difference: float  # estimate of (first - second)
    low: float
    high: float
    p_value: float


def compare(estimate_1: float, samples_1, estimate_2: float, samples_2, level: float = CI_LEVEL) -> Comparison:
    """Difference between two conditions in one quantity (A or t90), first minus second.

    Q13: the two conditions are resampled independently; the interval is the percentile
    interval of the difference of their bootstrap distributions, and the two-sided p-value is
    twice the smaller share of that distribution on either side of zero (with the usual +1).
    """
    s1, s2 = np.asarray(samples_1, dtype=float), np.asarray(samples_2, dtype=float)
    n = min(len(s1), len(s2))
    if n == 0:
        raise FitError("no bootstrap samples to compare")
    diff = s1[:n] - s2[:n]
    low, high = interval(diff, level)
    p = 2 * min((np.sum(diff <= 0) + 1) / (n + 1), (np.sum(diff >= 0) + 1) / (n + 1))
    return Comparison(estimate_1 - estimate_2, low, high, float(min(1.0, p)))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()
