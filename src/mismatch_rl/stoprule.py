"""The stop rule of the P7 runs (DECISIONS.md D-076), read from a run's metrics.jsonl.

A run is stopped, with everything it has written kept, when either holds:

  nan       the reward or a mismatch metric of a training step is not a finite number;
  collapse  the reward has been below half of its peak for 50 training steps in a row.
            The peak is the highest reward of any step so far, so a step counts as low
            when its reward is under half of the best step up to and including it.

A collapse is a result, not a failure: the rule only says when to stop spending on a run.

Standard library only, so it runs on the machine that holds the fetched logs.
"""

from __future__ import annotations

import math

REWARD = "critic/score/mean"
# The mismatch metrics CLAUDE.md requires at every step, over all tokens.
MISMATCH = (
    "mismatch/abs_log_ratio_mean",
    "mismatch/k3_kl",
    "mismatch/is_ratio_max",
    "mismatch/is_ratio_p99",
    "mismatch/frac_abs_log_ratio_gt_0p1",
)
COLLAPSE_FRACTION = 0.5
COLLAPSE_STEPS = 50


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def check(records: list[dict], fraction: float = COLLAPSE_FRACTION, run_length: int = COLLAPSE_STEPS) -> dict:
    """Apply the rule to a run's metric records (the lines of metrics.jsonl).

    Returns {"stop": the reasons to stop (empty if none), "last_step", "reward", "peak",
    "peak_step", "low_run": how many of the latest steps in a row are under half the peak}.
    A resume logs again the steps it repeats: the last record of a step is the one used.
    """
    steps = {r["step"]: r for r in records if r.get("kind", "train") == "train"}
    out = {"stop": [], "last_step": None, "reward": None, "peak": None, "peak_step": None, "low_run": 0}
    peak = peak_step = None
    low_run = 0
    for step in sorted(steps):
        record = steps[step]
        bad = [name for name in (REWARD, *MISMATCH) if not _finite(record.get(name))]
        if bad:
            out["stop"].append(f"nan: step {step} has no finite value for {', '.join(bad)}")
        reward = record.get(REWARD)
        out["last_step"] = step
        if not _finite(reward):
            continue
        if peak is None or reward > peak:
            peak, peak_step = reward, step
        low_run = low_run + 1 if reward < fraction * peak else 0
        if low_run == run_length:
            out["stop"].append(
                f"collapse: reward below {fraction:.0%} of its peak ({peak:.3f} at step {peak_step}) for {run_length} steps in a row, "
                f"steps {step - run_length + 1} to {step}"
            )
        out.update(reward=reward, peak=peak, peak_step=peak_step, low_run=low_run)
    return out
