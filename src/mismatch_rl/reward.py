"""The reward: math-verify on the final answer, 1 if correct and 0 otherwise (DECISIONS.md D-022).

Two tasks, told apart by the reference answer itself (D-069): a GSM8K reference is a plain
number; a MATH reference is LaTeX and is stored as "\\boxed{...}". What follows first
describes GSM8K; MATH is at the end.

Two extractors read the same response:

  strict  the first non-empty line after the LAST "####". This is the training reward and
          val_acc_strict. The prompt asks for the final answer after "####", so the format
          is still required; math-verify only replaces verl's exact string comparison, so
          "#### 18.00", "#### $18" and "#### 1,000" are now correct for 18, 18 and 1000.
          No "####", or nothing after it: 0.
  flex    the last answer anywhere in the response, no format requirement. This is
          val_acc_flex, the primary metric of the pre-registered fit (D-023). It is never
          the training reward. The last answer is found here and handed to math-verify
          (D-056): the last place the response marks an answer, a "####" or "the answer
          is" followed by a number, or a \\boxed{}, whichever comes later. A response that marks none is
          given to math-verify whole, as before. A response that hit the token limit loses
          its last line first, because that line was cut off (D-057): "Output: 8000"
          repeated until it is cut at "Output: 8" answers 8000, not 8. Whether a response
          hit the limit is not known here; the caller says so (`truncated`), and the
          re-grade of the saved validation text does (src/mismatch_rl/regrade.py).
          If what is left of such a response marks no answer at all, flex is 0 (D-058):
          it ran out of tokens before answering, and a number from the middle of its
          working is not an answer. A response marks an answer when it contains "####",
          a \\boxed{, "answer is" or "answer:", or "Output:" (`marks_an_answer`).
  flex v1 the extractor the grid ran with: the whole response, always. math-verify then
          takes a \\boxed{} answer, else the last LaTeX expression, else the last number,
          so "#### 3" followed by "So, Jon needs 3 tune-ups in that 30-day month." read as
          30, and "\\( 24 \\times 5 = 120 \\)" followed by "#### 36" read as 120. Kept
          as val_acc_flex_v1, for the comparison the paper's appendix reports.

MATH (D-069). The prompt asks for the final answer within \\boxed{}, as verl's own MATH
example does, and the three scores are:

  strict  math-verify on the LAST complete \\boxed{...} of the response. The training
          reward and val_acc_strict. No complete box: 0.
  flex    the last complete box if there is one, else the whole response, from which
          math-verify takes the last LaTeX expression or number. For a response that hit
          the token limit the rules above apply: its cut-off last line is dropped, and if
          what is left has no box and marks no answer, 0.
  flex v1 the whole response to math-verify, always.

  The reference is parsed as LaTeX and the answer as LaTeX or a plain expression, the
  pairing verl's own math-verify scorer uses.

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
import re
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

HASHES = "####"
# 1: the whole response to math-verify (D-022). 2: the last marked answer (D-056).
# 3: as 2, after dropping the cut-off last line of a response that hit the token limit (D-057).
# 4: as 3, and a response that hit the limit without marking any answer scores 0 (D-058).
FLEX_VERSION = 4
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


def flex_v1_answer_text(response: str) -> str:
    """The whole response (the extractor of the grid's own logs, val_acc_flex_v1)."""
    return response


_BOXED = re.compile(r"\\boxed\s*\{")
# The two ways a response marks an answer in words: "####" (the format the prompt asks for)
# and "the answer is" / "Answer:".
_MARKER = re.compile(r"#{4,}|\banswer\s*(?:is\s*:?|:)", re.IGNORECASE)
_DECORATION = r"(?:\\\$|\\\(|\\\[|[\s$*(])*"  # what may stand before a number: "$", "\$", "**", "(", "\("
_LEADING_NUMBER = re.compile(rf"^{_DECORATION}[-+]?{_DECORATION}(?:\d|\.\d|\\d?frac)")
_LIST_NUMBER = re.compile(r"^[\s*(]*\d{1,2}[.)]\s+\S")  # "1. Find the total", "2) Add them"
# Where a number-led answer ends: the first word, the end of its LaTeX bracket, or a unit sign ("°F").
_ANSWER_END = re.compile(r"\\text|\\\)|\\\]|(?<![\\A-Za-z])[A-Za-z]{2,}|[^\x00-\x7F×÷−·]")
_NUMBER = re.compile(r"(?<![\w.,])(-)?(?:\\?\$)?(\d[\d,]*(?:\.\d+)?)")
_CLOCK = re.compile(r"(\d{1,2}):(\d{2})")
_PLAIN = re.compile(r"[\d\s+\-*/=.,:%()]*")  # numbers and arithmetic; anything else is kept as LaTeX


def _clean(answer: str) -> str:
    """An answer as math-verify reads it best.

    No currency sign and no markup or brackets around it ("-$70.00", "**18**" and
    "(5760)" are not read otherwise). A clock time is written as hours ("2:00" is 2,
    "2:40" is 2.6667): math-verify reads both as 2, which makes "2:40 pm" a correct answer
    to a question whose answer is 2. An answer with a variable or a LaTeX command in it
    goes to math-verify as LaTeX, so that it is read whole: as plain text, "80 + x" is
    read as 80.
    """
    answer = answer.replace("\\$", "").replace("$", "").replace("\\(", "").replace("\\[", "").replace("\\%", "%")
    answer = answer.strip("*() \t").rstrip(".,;:").strip()
    clock = _CLOCK.fullmatch(answer)
    if clock:
        hours, minutes = int(clock.group(1)), int(clock.group(2))
        return str(hours) if minutes == 0 else f"{hours + minutes / 60:.4f}"
    return answer if _PLAIN.fullmatch(answer) else f"\\({answer}\\)"


def _leading_span(text: str) -> tuple[int, int] | None:
    """(start, end) of the answer `text` starts with; None if it starts with words.

    The answer is the number or expression at the start, up to the first word: "50" in
    "50 miles", "3000" in "3000 quarts in 48 hours", "2:00" in "2:00 pm". If the text is an
    equation, its result: "18" in "3 + 15 = 18", "22" in "110 chips ÷ 5 members = 22 chips".
    Text that starts with words ("Explanation: ...", "Jon needs 3 tune-ups") or with a
    list number ("1. Find the total") is not an answer written out.
    """
    if not _LEADING_NUMBER.match(text) or _LIST_NUMBER.match(text):
        return None
    start = text.rfind("=") + 1  # 0 when there is no "="
    lead = _LEADING_NUMBER.match(text[start:])
    if not lead:
        return None
    stop = _ANSWER_END.search(text, start + lead.end())
    return start, stop.start() if stop else len(text)


def _leading_answer(text: str) -> str | None:
    span = _leading_span(text)
    return (_clean(text[span[0] : span[1]]) or None) if span else None


def _marker_answers(response: str) -> list[tuple[int, str]]:
    """(where it ends, the answer) for each "####" or "answer is" that is followed by a number.

    What follows is the rest of the line, up to the next marker; if that is empty, the next
    non-empty line, as the strict extractor reads it, unless that line has its own "####".
    A marker followed by words ("#### Explanation: ...", "Answer: Ahito ran 16 miles.")
    marks no answer here.
    """
    found = []
    markers = list(_MARKER.finditer(response))
    for number, marker in enumerate(markers):
        following = markers[number + 1] if number + 1 < len(markers) else None
        start = marker.end()
        line_end = response.find("\n", start)
        line_end = len(response) if line_end < 0 else line_end
        end = min(line_end, following.start()) if following else line_end
        if not response[start:end].strip() and end == line_end:
            pos = line_end + 1
            while pos < len(response):
                nl = response.find("\n", pos)
                nl = len(response) if nl < 0 else nl
                if response[pos:nl].strip():
                    if HASHES not in response[pos:nl]:
                        start, end = pos, nl
                    break
                pos = nl + 1
        answer = _leading_answer(response[start:end])
        if answer:
            found.append((start + _leading_span(response[start:end])[1], answer))
    return found


def _boxed_answers(response: str) -> list[tuple[int, str]]:
    """(where it ends, the answer) for each \\boxed{...} with balanced braces.

    The answer is the number the box starts with ("188" in \\boxed{188 \\text{ mm}}); a box
    that starts with anything else is given to math-verify as it is.
    """
    found = []
    for match in _BOXED.finditer(response):
        depth, pos = 1, match.end()
        while pos < len(response) and depth:
            depth += {"{": 1, "}": -1}.get(response[pos], 0)
            pos += 1
        if depth == 0:
            found.append((pos, _leading_answer(response[match.end() : pos - 1]) or response[match.start() : pos]))
    return found


def last_boxed(response: str) -> str | None:
    """The last complete \\boxed{...} of a response, braces balanced, as written; None if there is none."""
    last = None
    for match in _BOXED.finditer(response):
        depth, pos = 1, match.end()
        while pos < len(response) and depth:
            depth += {"{": 1, "}": -1}.get(response[pos], 0)
            pos += 1
        if depth == 0:
            last = response[match.start() : pos]
    return last


def _number(text: str) -> float | None:
    """The value of `text` if it is one plain number ("-70.00", "1,000"), else None."""
    match = _NUMBER.fullmatch(text.strip())
    if not match:
        return None
    return float(match.group(2).replace(",", "")) * (-1 if match.group(1) else 1)


def _restated_with_other_sign(answer: str, after: str) -> str | None:
    """The closing text's version of a marked number, if it restates it with the other sign.

    "#### -350" followed by "So, the vendor saves $350 a week." ends on the answer 350: the
    last answer is the one in the sentence. Only the marked value itself is looked for, so
    the other numbers of a closing sentence (the "30-day month") are never taken.
    """
    value = _number(answer)
    if not value:
        return None
    same = [m for m in _NUMBER.finditer(after) if abs(float(m.group(2).replace(",", ""))) == abs(value)]
    if not same:
        return None
    last = float(same[-1].group(2).replace(",", "")) * (-1 if same[-1].group(1) else 1)
    return None if last == value else f"{last:g}" if last == int(last) else str(last)


def without_cut_off_line(response: str) -> str:
    """A response that hit the token limit, without its last line (D-057).

    Generation stopped in the middle of that line, so what it says is not something the
    model finished saying: "#### 8000" cut at "#### 8" is not the answer 8. A response
    that ends on a line break has no unfinished line and is returned as it is.
    """
    return response[: response.rfind("\n") + 1]


_OUTPUT = re.compile(r"\boutput\s*:", re.IGNORECASE)


def marks_an_answer(response: str) -> bool:
    """Does the response mark an answer anywhere (D-058)? It does if it contains one of:

        ####          four or more "#" in a row
        \\boxed{       a LaTeX box
        answer is     in any capitalisation ("The final answer is", "the answer is:")
        answer:       in any capitalisation ("Answer:", "Final Answer:")
        Output:       in any capitalisation

    This asks only whether a marker is there. The *marked answer*, the value flex reads, is
    what follows the last "####", "answer is" or "answer:" that has a number after it, or
    the content of the last \\boxed{}, whichever ends later (D-056). A marker with words
    after it ("#### Final Answer: Ahito ran 16 miles.") and "Output:" carry no value of their
    own: a response with only those is read whole by math-verify, as one with no marker is.
    """
    return bool(_MARKER.search(response) or _BOXED.search(response) or _OUTPUT.search(response))


def flex_answer_text(response: str, truncated: bool = False) -> str:
    """The last answer anywhere in the response, for math-verify (D-023, D-056 to D-058).

    `truncated`: the response hit the token limit. Its cut-off last line is dropped first
    (D-057), and if what is left marks no answer there is nothing to read: "" (D-058),
    which scores 0 whatever numbers the unfinished working contains.

    The last place the response marks an answer: a "####" or "the answer is" followed by a
    number, or a \\boxed{...}, whichever ends later. Text after it does not change the answer, with one
    exception: a closing sentence that restates the marked number with the other sign.
    A response that marks no answer is returned whole, and math-verify picks the answer,
    as the first version of this extractor did for every response.
    """
    if truncated:
        response = without_cut_off_line(response)
        if not marks_an_answer(response):
            return ""
    marked = _marker_answers(response) + _boxed_answers(response)
    if not marked:
        return response
    end, answer = max(marked)
    return _restated_with_other_sign(answer, response[end:]) or answer


# --- Grading (in-process; main thread only, because of math-verify's signal-based limits) --


def is_correct(answer_text: str | None, ground_truth: str) -> bool:
    """math-verify: does the answer in `answer_text` equal the ground truth?"""
    if not answer_text:
        return False
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    gold = parse(str(ground_truth), extraction_config=[ExprExtractionConfig()])
    pred = parse(answer_text, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
    return bool(gold and pred and verify(gold, pred))


BOXED_REFERENCE = "\\boxed{"


def is_latex_reference(ground_truth) -> bool:
    """A MATH reference: LaTeX, stored as "\\boxed{...}" (D-069). A GSM8K reference is a number."""
    return str(ground_truth).lstrip().startswith(BOXED_REFERENCE)


def is_correct_latex(answer_text: str | None, ground_truth: str) -> bool:
    """math-verify with a LaTeX reference: does the answer in `answer_text` equal it?"""
    if not answer_text:
        return False
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    gold = parse(str(ground_truth), extraction_config=[LatexExtractionConfig()])
    pred = parse(answer_text, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
    return bool(gold and pred and verify(gold, pred))


def grade_latex(response: str, ground_truth: str, truncated: bool = False) -> tuple[float, float, float]:
    """(strict, flex, flex v1) for a response to a MATH problem (see the module's note)."""
    strict = float(is_correct_latex(last_boxed(response), ground_truth))
    read = without_cut_off_line(response) if truncated else response
    answer = last_boxed(read) or ("" if truncated and not marks_an_answer(read) else read)
    flex = float(is_correct_latex(answer, ground_truth))
    flex_v1 = float(is_correct_latex(response, ground_truth))
    return strict, flex, flex_v1


def grade(response: str, ground_truth: str, truncated: bool = False) -> tuple[float, float, float]:
    """(strict, flex, flex v1) for one response, computed in this process.

    `truncated` (the response hit the token limit) changes flex only (D-057, D-058). Strict and
    flex v1 read the response as it is, as they did in every run.
    """
    if is_latex_reference(ground_truth):
        return grade_latex(response, ground_truth, truncated)
    strict = float(is_correct(strict_answer_text(response), ground_truth))
    flex = float(is_correct(flex_answer_text(response, truncated), ground_truth))
    flex_v1 = float(is_correct(flex_v1_answer_text(response), ground_truth))
    return strict, flex, flex_v1


# --- Validation metrics -----------------------------------------------------------------------

# verl reports each field of compute_score's result, averaged over the validation problems,
# as `val-aux/<data source>/<field>/mean@1` (`val-core/...` for `acc`). The names the
# project uses (DECISIONS.md D-023):
VALIDATION_NAMES = {
    "acc_strict": "val_acc_strict",
    "acc_flex": "val_acc_flex",
    "acc_flex_v1": "val_acc_flex_v1",
    "has_hashes": "val_has_hashes",
    "has_boxed": "val_has_boxed",
}


def named_validation_metrics(val_metrics: dict) -> dict:
    """val_acc_strict, val_acc_flex, val_acc_flex_v1 and val_has_hashes, read from verl's validation metrics.

    A run has one data source (GSM8K or MATH-500). A field found under several sources, or under none, is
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
    """verl's custom reward function. `score` is the training reward (strict).

    verl hands over the decoded text only, so whether the response hit the token limit is
    not known here and `acc_flex` is computed without the rules for responses that hit it
    (D-057, D-058). The summary's val_acc_flex comes from the re-grade of the saved text,
    which applies them.
    """
    timed_out = 0.0
    try:
        strict, flex, flex_v1 = _get_pool().submit(grade, solution_str, ground_truth).result(timeout=GRADE_TIMEOUT_S)
    except (FuturesTimeoutError, BrokenProcessPool):
        _reset_pool()
        strict, flex, flex_v1, timed_out = 0.0, 0.0, 0.0, 1.0
    except Exception:  # a math-verify error on odd input (including its own time limit): not correct
        strict, flex, flex_v1 = 0.0, 0.0, 0.0
    return {
        "score": strict,
        "acc": strict,  # verl reports `acc` as its headline validation metric (val-core)
        "acc_strict": strict,
        "acc_flex": flex,
        "acc_flex_v1": flex_v1,
        "has_hashes": float(HASHES in solution_str),
        "has_boxed": float(last_boxed(solution_str) is not None),
        "reward_timeout": timed_out,
    }
