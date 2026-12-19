"""Re-grade saved validation text with the current extractors (DECISIONS.md D-055, D-056).

Every validation step of a run saves each problem's full response in
`validation/<step>.jsonl`. When an extractor changes, the scores a run logged are those of
the extractor it ran with; the saved text is graded again here, for every run, into one
row per (run_id, step, problem):

    acc_strict     the strict scorer on the saved text (unchanged by D-056)
    acc_flex_v1    the first flex extractor on the saved text
    acc_flex       the fixed flex extractor (reward.FLEX_VERSION) on the saved text
    response_tokens  the saved text's length in tokens of the run's model
    truncated      the response hit the run's token limit (D-057); the fixed flex then
                   reads it without its cut-off last line
    marks_answer   the text flex reads (without the cut-off line, if truncated) contains
                   an answer marker (reward.marks_an_answer); a truncated response
                   that marks none scores 0 under flex (D-058)
    text_source    "original": the text is the original launch's.
                   "resumed": a later launch overwrote the file with its own validation
                   of the same checkpoint, so the text is not the one the standing
                   validation of that step was computed from (D-052, D-055).

A run saves the decoded text of a response, not its tokens, so whether it hit the limit
is read back from the text: it is tokenized again with the run's own tokenizer
(run_meta.json: model.hf_repo at model.hf_revision) and counted against the run's
`data.max_response_length`. A response that stopped by itself has at most limit - 1 tokens
of text (the last generated token is the end marker, which is not text), so a count of
`limit` means the limit was hit. Tokenizing decoded text can come out a few tokens short
of what was generated; such a response is counted as not truncated (D-057 gives the
numbers).

`scripts/regrade_validation.py` writes the table (results/validation_problems.parquet);
`scripts/build_summary.py` turns it into val_acc_flex, val_acc_flex_v1, val_text_source
and val_truncated_frac. Standard library, pandas and math-verify; transformers (the
tokenizer only, no torch) to count tokens.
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
PROBLEM_COLUMNS = [
    "run_id", "step", "row", "uid", "acc_strict", "acc_flex_v1", "acc_flex", "response_tokens", "truncated",
    "marks_answer", "text_source", "text_sha256", "flex_version",
]  # fmt: skip
RESPONSE_LIMIT_KEY = "data.max_response_length"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_files(run_dir: Path) -> dict[int, Path]:
    """{step: validation/<step>.jsonl} of a run, in step order."""
    found = {int(p.stem): p for p in (Path(run_dir) / VALIDATION_DIR).glob("*.jsonl") if p.stem.isdigit()}
    return dict(sorted(found.items()))


def read_problems(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_tokenizer_and_limit(run_dir: Path) -> tuple[str, str | None, int]:
    """(model repository, its revision, response token limit) a run was made with, from run_meta.json."""
    meta = json.loads((Path(run_dir) / "run_meta.json").read_text())
    model, overrides = meta.get("model") or {}, meta.get("verl_overrides") or {}
    if "hf_repo" not in model or RESPONSE_LIMIT_KEY not in overrides:
        raise SystemExit(f"{run_dir}: run_meta.json does not name the model (model.hf_repo) and {RESPONSE_LIMIT_KEY}")
    return model["hf_repo"], model.get("hf_revision"), int(overrides[RESPONSE_LIMIT_KEY])


_tokenizers: dict = {}


def count_tokens(texts: list[str], hf_repo: str, hf_revision: str | None = None) -> list[int]:
    """How many tokens of the model each text is, without special tokens (as verl decodes a response)."""
    key = (hf_repo, hf_revision)
    if key not in _tokenizers:
        from transformers import AutoTokenizer

        _tokenizers[key] = AutoTokenizer.from_pretrained(hf_repo, revision=hf_revision)
    counts: list[int] = []
    for start in range(0, len(texts), 2000):
        counts.extend(len(ids) for ids in _tokenizers[key](texts[start : start + 2000], add_special_tokens=False)["input_ids"])
    return counts


def is_truncated(response_tokens: int, limit: int) -> bool:
    """The response hit the token limit: its text is `limit` tokens long (see the module's note)."""
    return response_tokens >= limit


def _grade(item: tuple[str, str, bool]) -> tuple[float, float, float]:
    try:
        return reward.grade(*item)
    except Exception:  # a math-verify error on odd input scores 0, as in reward.compute_score
        return 0.0, 0.0, 0.0


def grade_pairs(pairs: list[tuple[str, str, bool]], workers: int = 8) -> dict[tuple[str, str, bool], tuple[float, float, float]]:
    """(strict, flex, flex v1) for each distinct (response, reference answer, truncated).

    math-verify's time limits need the main thread of a process, so the grading runs in
    worker processes, as it does under verl (reward.compute_score).
    """
    distinct = list(dict.fromkeys(pairs))
    if not distinct:
        return {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        graded = list(pool.map(_grade, distinct, chunksize=200))
    return dict(zip(distinct, graded, strict=True))


def problem_rows(run_id: str, step: int, path: Path, text_source: str, graded: dict, tokens: dict[str, int], limit: int) -> tuple[list[dict], int]:
    """The table's rows for one validation file, and how many of its rows the re-grade does not reproduce.

    A file's own acc_strict and first-version flex (acc_flex_v1, or acc_flex in a file
    written before D-056) were computed from the text in that same file, whichever launch
    wrote it. A row where today's scorers give anything else means the scorer or
    math-verify changed, and the fixed flex could not be trusted either.
    """
    digest, rows, differing = sha256(path), [], 0
    for number, problem in enumerate(read_problems(path)):
        response_tokens = tokens[problem["output"]]
        truncated = is_truncated(response_tokens, limit)
        strict, flex, flex_v1 = graded[(problem["output"], problem["gts"], truncated)]
        read = reward.without_cut_off_line(problem["output"]) if truncated else problem["output"]
        logged_v1 = problem.get("acc_flex_v1", problem.get("acc_flex"))
        differing += (problem.get("acc_strict"), logged_v1) != (strict, flex_v1)
        rows.append({
            "run_id": run_id, "step": int(step), "row": number, "uid": problem.get("uid"), "acc_strict": strict,
            "acc_flex_v1": flex_v1, "acc_flex": flex, "response_tokens": response_tokens, "truncated": truncated,
            "marks_answer": reward.marks_an_answer(read), "text_source": text_source, "text_sha256": digest,
            "flex_version": reward.FLEX_VERSION,
        })  # fmt: skip
    return rows, differing
