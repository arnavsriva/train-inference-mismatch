"""The P7 stop rule (D-076): a NaN, or reward under half its peak for 50 steps in a row."""

from __future__ import annotations

from mismatch_rl import stoprule


def step(n: int, reward: float, **more) -> dict:
    return {"step": n, "kind": "train", stoprule.REWARD: reward, **{name: 0.01 for name in stoprule.MISMATCH}, **more}


def test_a_healthy_run_is_not_stopped():
    records = [step(n, 0.4 + 0.001 * n) for n in range(1, 301)]
    r = stoprule.check(records)
    assert r["stop"] == [] and r["last_step"] == 300 and r["low_run"] == 0
    assert (r["peak_step"], round(r["peak"], 3)) == (300, 0.7)


def test_a_nan_or_a_missing_value_stops_the_run_and_names_the_metric():
    records = [step(1, 0.4), step(2, float("nan")), step(3, 0.4, **{"mismatch/k3_kl": float("inf")}), step(4, 0.4)]
    del records[3]["mismatch/is_ratio_max"]
    stops = stoprule.check(records)["stop"]
    assert len(stops) == 3
    assert stops[0].startswith("nan: step 2") and stoprule.REWARD in stops[0]
    assert "mismatch/k3_kl" in stops[1] and "mismatch/is_ratio_max" in stops[2]
    # Validation records carry no step metrics and are not training steps.
    assert stoprule.check([step(1, 0.4), {"step": 0, "kind": "val", "val_acc_flex": 0.5}])["stop"] == []


def test_collapse_needs_fifty_steps_in_a_row_under_half_the_peak():
    rise = [step(n, 0.6) for n in range(1, 101)]
    low = lambda first, count: [step(n, 0.29) for n in range(first, first + count)]  # noqa: E731
    # 49 low steps, one step back at half the peak exactly, then 49 more: never 50 in a row.
    records = rise + low(101, 49) + [step(150, 0.30)] + low(151, 49)
    r = stoprule.check(records)
    assert r["stop"] == [] and r["low_run"] == 49
    r = stoprule.check(rise + low(101, 50))
    assert len(r["stop"]) == 1 and "steps 101 to 150" in r["stop"][0] and "0.600 at step 1" in r["stop"][0]
    # It is reported once, at the fiftieth step, however long the run stays low.
    assert len(stoprule.check(rise + low(101, 80))["stop"]) == 1


def test_the_peak_is_the_best_step_so_far_and_a_resume_replaces_the_steps_it_repeats():
    # A slow start is not a collapse: early steps are compared with the peak up to them.
    records = [step(n, 0.1) for n in range(1, 61)] + [step(n, 0.8) for n in range(61, 70)]
    assert stoprule.check(records)["stop"] == []
    # A resume logs step 2 again: the later record counts.
    r = stoprule.check([step(1, 0.5), step(2, float("nan")), step(2, 0.5)])
    assert r["stop"] == [] and r["last_step"] == 2
