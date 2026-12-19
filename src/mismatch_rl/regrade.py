"""Re-grade saved validation text with the current extractors (DECISIONS.md D-055, D-056).

Every validation step of a run saves each problem's full response in
`validation/<step>.jsonl`. When an extractor changes, the scores a run logged are those of
the extractor it ran with; the saved text is graded again here, for every run, into one
row per (run_id, step, problem):

    acc_strict     the strict scorer on the saved text (unchanged by D-056)
    acc_flex_v1    the first flex extractor on the saved text
    acc_flex       the fixed flex extractor (reward.FLEX_VERSION) on the saved text
    text_source    "original": the text is the original launch's.
                   "resumed": a later launch overwrote the file with its own validation
                   of the same checkpoint, so the text is not the one the standing
                   validation of that step was computed from (D-052, D-055).

`scripts/regrade_validation.py` writes the table (results/validation_problems.parquet);
`scripts/build_summary.py` turns it into val_acc_flex, val_acc_flex_v1 and
val_text_source. Standard library, pandas and math-verify; no torch.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mismatch_rl import reward

VALIDATION_DIR = "validation"
TEXT_ORIGINAL, TEXT_RESUMED = "original", "resumed"
# A later launch's text is used for the fixed flex only if its strict accuracy is within
# this of the standing (first-launch) strict accuracy of the step (D-055).
RESUMED_TEXT_MAX_STRICT_DIFF = 0.01
PROBLEM_COLUMNS = ["run_id", "step", "row", "uid", "acc_strict", "acc_flex_v1", "acc_flex", "text_source", "text_sha256", "flex_version"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_files(run_dir: Path) -> dict[int, Path]:
    """{step: validation/<step>.jsonl} of a run, in step order."""
    found = {int(p.stem): p for p in (Path(run_dir) / VALIDATION_DIR).glob("*.jsonl") if p.stem.isdigit()}
    return dict(sorted(found.items()))


def read_problems(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _grade(pair: tuple[str, str]) -> tuple[float, float, float]:
    try:
        return reward.grade(*pair)
    except Exception:  # a math-verify error on odd input scores 0, as in reward.compute_score
        return 0.0, 0.0, 0.0


def grade_pairs(pairs: list[tuple[str, str]], workers: int = 8) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(strict, flex, flex v1) for each distinct (response, reference answer).

    math-verify's time limits need the main thread of a process, so the grading runs in
    worker processes, as it does under verl (reward.compute_score).
    """
    distinct = list(dict.fromkeys(pairs))
    if not distinct:
        return {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        graded = list(pool.map(_grade, distinct, chunksize=200))
    return dict(zip(distinct, graded, strict=True))


def problem_rows(run_id: str, step: int, path: Path, text_source: str, graded: dict) -> tuple[list[dict], int]:
    """The table's rows for one validation file, and how many of its rows the re-grade does not reproduce.

    A file's own acc_strict and first-version flex (acc_flex_v1, or acc_flex in a file
    written before D-056) were computed from the text in that same file, whichever launch
    wrote it. A row where today's scorers give anything else means the scorer or
    math-verify changed, and the fixed flex could not be trusted either.
    """
    digest, rows, differing = sha256(path), [], 0
    for number, problem in enumerate(read_problems(path)):
        strict, flex, flex_v1 = graded[(problem["output"], problem["gts"])]
        logged_v1 = problem.get("acc_flex_v1", problem.get("acc_flex"))
        differing += (problem.get("acc_strict"), logged_v1) != (strict, flex_v1)
        rows.append({
            "run_id": run_id, "step": int(step), "row": number, "uid": problem.get("uid"), "acc_strict": strict,
            "acc_flex_v1": flex_v1, "acc_flex": flex, "text_source": text_source, "text_sha256": digest,
            "flex_version": reward.FLEX_VERSION,
        })  # fmt: skip
    return rows, differing
