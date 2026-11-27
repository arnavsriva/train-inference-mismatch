"""The pre-registered learning-curve fit (DECISIONS.md D-021), on synthetic curves only."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from mismatch_rl import fit  # noqa: E402

STEPS = np.arange(0, 301, 25)  # validation every 25 steps over a 300-step run


def curve(a, tau, r0, steps=STEPS):
    return fit.saturating_exp(steps, a, tau, r0)


def problems(a, tau, r0, n_problems, rng, steps=STEPS):
    """Per-problem 0/1 outcomes whose expected accuracy follows the curve."""
    return (rng.random((len(steps), n_problems)) < curve(a, tau, r0, steps)[:, None]).astype(float)


def test_model_starts_at_r0_and_ends_at_the_plateau():
    assert fit.saturating_exp(0, 0.6, 40, 0.1) == pytest.approx(0.1)
    assert fit.saturating_exp(1e9, 0.6, 40, 0.1) == pytest.approx(0.6)
    # t90 = tau * ln(10) is where 90% of the gain is covered.
    assert fit.saturating_exp(40 * math.log(10), 0.6, 40, 0.1) == pytest.approx(0.1 + 0.9 * 0.5)


@pytest.mark.parametrize(("a", "tau", "r0"), [(0.6, 40, 0.0), (0.55, 80, 0.1), (0.9, 15, 0.3), (0.2, 60, 0.5)])
def test_exact_curve_is_recovered(a, tau, r0):
    f = fit.fit_curve(STEPS, curve(a, tau, r0))
    assert f.a == pytest.approx(a, abs=1e-6)
    assert f.tau == pytest.approx(tau, rel=1e-5)
    assert f.t90 == pytest.approx(tau * math.log(10), rel=1e-5)
    assert f.r0 == pytest.approx(r0) and f.n_points == len(STEPS) - 1
    assert not f.unsaturated


def test_r0_is_the_measured_step_0_value_not_a_fitted_one():
    values = curve(0.6, 40, 0.1)
    values[0] = 0.25  # the measured start; the later points still come from a curve starting at 0.1
    assert fit.fit_curve(STEPS, values).r0 == 0.25


def test_noisy_curve_is_recovered_within_noise():
    rng = np.random.default_rng(0)
    accuracy = problems(0.6, 40, 0.02, 1319, rng).mean(axis=1)  # GSM8K's test set has 1319 problems
    f = fit.fit_curve(STEPS, accuracy)
    assert f.a == pytest.approx(0.6, abs=0.02)
    assert f.tau == pytest.approx(40, rel=0.15)
    assert not f.unsaturated


def test_a_curve_still_rising_is_flagged_unsaturated():
    f = fit.fit_curve(STEPS, curve(0.6, 400, 0.0))  # at step 300 only 53% of the gain is covered
    assert f.a == pytest.approx(0.6, abs=1e-4)
    assert f.max_observed == pytest.approx(0.6 * (1 - math.exp(-0.75)))
    assert f.unsaturated
    # Just inside the margin is not flagged: tau = 100 leaves the plateau 0.03 above the last point.
    assert not fit.fit_curve(STEPS, curve(0.6, 100, 0.0)).unsaturated


def test_plateau_stays_within_bounds():
    # A straight line upward has no plateau; the fit may not put one above 1.
    f = fit.fit_curve(STEPS, np.linspace(0.0, 0.9, len(STEPS)))
    assert 0.0 <= f.a <= 1.0 and f.tau > 0 and f.unsaturated


def test_flat_and_falling_curves_do_not_break_the_fit():
    flat = fit.fit_curve(STEPS, np.full(len(STEPS), 0.4))
    assert flat.a == pytest.approx(0.4, abs=1e-6) and not flat.unsaturated
    falling = fit.fit_curve(STEPS, curve(0.1, 50, 0.5))  # a collapse: plateau below the start
    assert falling.a == pytest.approx(0.1, abs=1e-5) and falling.tau == pytest.approx(50, rel=1e-4)


def test_bad_input_is_refused():
    with pytest.raises(fit.FitError, match="step 0"):
        fit.fit_curve(STEPS[1:], curve(0.6, 40, 0.0)[1:])
    with pytest.raises(fit.FitError, match="at least 3 points"):
        fit.fit_curve([0, 25, 50], [0.0, 0.3, 0.4])
    with pytest.raises(fit.FitError, match="finite"):
        fit.fit_curve(STEPS, np.where(STEPS == 50, np.nan, curve(0.6, 40, 0.0)))
    with pytest.raises(fit.FitError, match="same length"):
        fit.fit_curve(STEPS, curve(0.6, 40, 0.0)[:-1])


def test_aic_prefers_the_model_that_made_the_curve():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.005, len(STEPS))
    noise[0] = 0
    assert fit.aic_difference(STEPS, curve(0.6, 40, 0.0) + noise) > 0  # exponential data: exponential wins
    power = fit.power_law(STEPS, 0.6, 0.5, 0.0)
    assert fit.aic_difference(STEPS, power + noise) < 0  # power-law data: power law wins
    p = fit.fit_power_law(STEPS, power)
    assert p.a == pytest.approx(0.6, abs=1e-5) and p.tau == pytest.approx(0.5, rel=1e-4) and math.isnan(p.t90)


def test_bootstrap_interval_covers_the_true_plateau_and_is_reproducible():
    rng = np.random.default_rng(2)
    seeds = [problems(a, 40, 0.02, 400, rng) for a in (0.58, 0.60, 0.62)]
    a_hat, t90_hat, fits = fit.condition_estimate(seeds, STEPS)
    assert len(fits) == 3 and a_hat == pytest.approx(0.60, abs=0.03)
    assert t90_hat == pytest.approx(40 * math.log(10), rel=0.25)

    b1 = fit.bootstrap_condition(seeds, STEPS, n_resamples=300, rng=np.random.default_rng(7))
    b2 = fit.bootstrap_condition(seeds, STEPS, n_resamples=300, rng=np.random.default_rng(7))
    assert b1.n_failed == 0 and len(b1.a) == len(b1.t90) == 300
    assert np.array_equal(b1.a, b2.a) and np.array_equal(b1.t90, b2.t90)
    low, high = fit.interval(b1.a)
    assert low < 0.60 < high and high - low < 0.15


def test_bootstrap_resamples_seeds_as_well_as_problems():
    # Three seeds with very different plateaus and no problem-level noise at all (every
    # problem carries the curve itself): the spread can only come from which seeds were drawn.
    seeds = [np.repeat(curve(a, 40, 0.0)[:, None], 50, axis=1) for a in (0.3, 0.6, 0.9)]
    b = fit.bootstrap_condition(seeds, STEPS, n_resamples=200, rng=np.random.default_rng(3))
    assert b.a.min() == pytest.approx(0.3, abs=1e-4) and b.a.max() == pytest.approx(0.9, abs=1e-4)
    assert len(np.unique(np.round(b.a, 4))) > 3


def test_comparison_finds_a_real_difference_and_not_a_missing_one():
    rng = np.random.default_rng(4)

    def condition(a):
        seeds = [problems(a, 40, 0.02, 400, rng) for _ in range(3)]
        estimate = fit.condition_estimate(seeds, STEPS)[0]
        return estimate, fit.bootstrap_condition(seeds, STEPS, n_resamples=300, rng=rng).a

    high, low, same = condition(0.65), condition(0.45), condition(0.65)
    different = fit.compare(*high, *low)
    assert different.difference == pytest.approx(0.20, abs=0.05)
    assert different.low > 0 and different.p_value < 0.02
    alike = fit.compare(*high, *same)
    assert alike.low < 0 < alike.high and alike.p_value > 0.05


def test_holm_correction():
    assert fit.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert fit.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert fit.holm([]) == []
