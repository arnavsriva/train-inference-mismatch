"""GSM8K reward: math-verify on the final answer, 1 if correct and 0 otherwise (DECISIONS.md D-022).

Two extractors read the same response:

  strict  the first non-empty line after the LAST "####". This is the training reward and
          val_acc_strict. The prompt asks for the final answer after "####", so the format
          is still required; math-verify only replaces verl's exact string comparison, so
          "#### 18.00", "#### $18" and "#### 1,000" are now correct for 18, 18 and 1000.
          No "####", or nothing after it: 0.
  flex    the last answer anywhere in the response, as math-verify finds it (a \\boxed{}
          answer, else the last number or expression). No format requirement. This is
          val_acc_flex, the primary metric of the pre-registered fit (D-023). It is never
          the training reward.

verl calls the reward through `compute_score` (configs/base.yaml:
reward.custom_reward_function), from a thread pool. math-verify's own time limits use
signal.alarm, which only works in a process's main thread, so the grading runs in a small
pool of worker processes, where those limits work, with an outer limit on top. A response
whose grading does not finish scores 0 on both and is counted in `reward_timeout`.

Standard library plus math-verify; no torch, so it is tested on any machine.
"""

from __future__ import annotations

import atexit
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

HASHES = "####"
GRADE_TIMEOUT_S = 30.0  # outer limit per response; math-verify's own limits are 5 s per parse/verify
POOL_WORKERS = 2

_pool: ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()


# --- Extraction --------------------------------------------------------------------------


def strict_answer_text(response: str) -> str | None:
    """The first non-empty line after the last "####", or None if there is none."""
    at = response.rfind(HASHES)
    if at < 0:
        return None
    for line in response[at + len(HASHES) :].splitlines():
        if line.strip():
            return line.strip()
    return None


def flex_answer_text(response: str) -> str:
    """The whole response: math-verify picks the last answer in it."""
    return response


# --- Grading (in-process; main thread only, because of math-verify's signal-based limits) --


def is_correct(answer_text: str | None, ground_truth: str) -> bool:
    """math-verify: does the answer in `answer_text` equal the ground truth?"""
    if not answer_text:
        return False
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    gold = parse(str(ground_truth), extraction_config=[ExprExtractionConfig()])
    pred = parse(answer_text, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
    return bool(gold and pred and verify(gold, pred))


def grade(response: str, ground_truth: str) -> tuple[float, float]:
    """(strict, flex) for one response, computed in this process."""
    strict = float(is_correct(strict_answer_text(response), ground_truth))
    flex = float(is_correct(flex_answer_text(response), ground_truth))
    return strict, flex


# --- Validation metrics -----------------------------------------------------------------------

# verl reports each field of compute_score's result, averaged over the validation problems,
# as `val-aux/<data source>/<field>/mean@1` (`val-core/...` for `acc`). The names the
# project uses (DECISIONS.md D-023):
VALIDATION_NAMES = {"acc_strict": "val_acc_strict", "acc_flex": "val_acc_flex", "has_hashes": "val_has_hashes"}


def named_validation_metrics(val_metrics: dict) -> dict:
    """val_acc_strict, val_acc_flex and val_has_hashes, read from verl's validation metrics.

    A run has one data source (GSM8K). A field found under several sources, or under none, is
    left out; the step log then fails the run for a missing metric instead of guessing.
    """
    named = {}
    for field, name in VALIDATION_NAMES.items():
        values = [v for k, v in val_metrics.items() if k.startswith("val-") and k.endswith(f"/{field}/mean@1")]
        if len(values) == 1:
            named[name] = values[0]
    return named


# --- The function verl calls ----------------------------------------------------------------


def _get_pool() -> ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=POOL_WORKERS, mp_context=multiprocessing.get_context("spawn"))
        return _pool


def _reset_pool() -> None:
    """Drop a pool that has a stuck or dead worker; the next call starts a fresh one."""
    global _pool
    with _pool_lock:
        pool, _pool = _pool, None
    if pool is None:
        return
    for process in list(getattr(pool, "_processes", {}).values()):
        process.kill()
    pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_reset_pool)


def compute_score(data_source=None, solution_str: str = "", ground_truth: str = "", extra_info=None, **_) -> dict:
    """verl's custom reward function. `score` is the training reward (strict)."""
    timed_out = 0.0
    try:
        strict, flex = _get_pool().submit(grade, solution_str, ground_truth).result(timeout=GRADE_TIMEOUT_S)
    except (FuturesTimeoutError, BrokenProcessPool):
        _reset_pool()
        strict, flex, timed_out = 0.0, 0.0, 1.0
    except Exception:  # a math-verify error on odd input (including its own time limit): not correct
        strict, flex = 0.0, 0.0
    return {
        "score": strict,
        "acc": strict,  # verl reports `acc` as its headline validation metric (val-core)
        "acc_strict": strict,
        "acc_flex": flex,
        "has_hashes": float(HASHES in solution_str),
        "reward_timeout": timed_out,
    }
