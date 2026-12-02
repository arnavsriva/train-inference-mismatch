"""The math-verify GSM8K reward (DECISIONS.md D-022): 20 hand-written cases, both extractors."""

from __future__ import annotations

import pytest

pytest.importorskip("math_verify")

from mismatch_rl import reward  # noqa: E402

# (response, ground truth, strict, flex). Strict: math-verify on the first line after the
# last "####". Flex: math-verify on the last answer anywhere, no format needed.
CASES = [
    # 1-4: the plain case and the formats verl's string match got wrong
    ("She has 3 + 15 = 18 apples.\n#### 18", "18", 1, 1),
    ("Each costs 6 x 3 = 18.00 dollars.\n#### 18.00", "18", 1, 1),
    ("The total is 18 dollars.\n#### $18", "18", 1, 1),
    ("10 boxes of 100 make 1,000 pens.\n#### 1,000", "1000", 1, 1),
    # 5-6: no "####": strict 0, flex still reads the last answer
    ("So the answer is 18.", "18", 0, 1),
    ("She has 18 apples in total.", "18", 0, 1),
    # 7-8: several "####": strict takes the last
    ("#### 12\nWait, I forgot the pears.\n#### 18", "18", 1, 1),
    ("#### 18\nNo, recount: 3 + 12 = 15.\n#### 15", "18", 0, 0),
    # 9-10: wrong answers
    ("3 + 14 = 17\n#### 17", "18", 0, 0),
    ("#### 1,000", "100", 0, 0),
    # 11: strict reads only the line after "####"; flex reads the last number overall
    ("#### 18\nThat is 2 more than 16, so 20 if we add the 2 later.", "18", 1, 0),
    # 12-13: "####" with nothing after it, and an empty response
    ("I think it is 18 ####", "18", 0, 1),
    ("", "18", 0, 0),
    # 14: a boxed answer and no "####"
    ("The answer is \\boxed{18}.", "18", 0, 1),
    # 15: the final answer is on the line after "####"
    ("5 + 13 = 18\n####\n18", "18", 1, 1),
    # 16: units and trailing words after the number
    ("Total: 6 * 3 = 18\n#### 18 apples.", "18", 1, 1),
    # 17: negative numbers
    ("The temperature fell to 5 - 8 = -3 degrees.\n#### -3", "-3", 1, 1),
    # 18: a fraction against a decimal ground truth
    ("Half of it: 1/2\n#### 1/2", "0.5", 1, 1),
    # 19: an equation after "####": math-verify takes its right-hand side
    ("#### 3 + 15 = 18", "18", 1, 1),
    # 20: a large number with two thousands separators
    ("The prize is 1,000,000 dollars.\n#### 1,000,000", "1000000", 1, 1),
]


@pytest.mark.parametrize(("response", "truth", "strict", "flex"), CASES, ids=[f"case{i + 1}" for i in range(len(CASES))])
def test_hand_written_cases(response, truth, strict, flex):
    assert reward.grade(response, truth) == (float(strict), float(flex))


def test_there_are_twenty_cases_covering_both_extractors():
    assert len(CASES) == 20
    # Some cases tell the two extractors apart in each direction.
    assert any(s == 0 and f == 1 for _, _, s, f in CASES)
    assert any(s == 1 and f == 0 for _, _, s, f in CASES)


def test_strict_extractor_takes_the_line_after_the_last_hashes():
    assert reward.strict_answer_text("a\n#### 12\nb\n####  18 \nmore") == "18"
    assert reward.strict_answer_text("####\n\n  18\n") == "18"
    assert reward.strict_answer_text("no marker 18") is None
    assert reward.strict_answer_text("18 ####   \n  ") is None


def test_compute_score_returns_what_verl_needs():
    """Runs through the worker-process pool, the way verl calls it (from a thread)."""
    out = reward.compute_score("openai/gsm8k", "So 18.\n#### $18", "18", {})
    assert out == {"score": 1.0, "acc": 1.0, "acc_strict": 1.0, "acc_flex": 1.0, "has_hashes": 1.0, "reward_timeout": 0.0}
    out = reward.compute_score("openai/gsm8k", "So it is 18.", "18", {})
    assert (out["score"], out["acc_flex"], out["has_hashes"]) == (0.0, 1.0, 0.0)


def test_compute_score_works_from_a_thread():
    import threading

    result = {}
    thread = threading.Thread(target=lambda: result.update(reward.compute_score(solution_str="#### 18", ground_truth="18")))
    thread.start()
    thread.join(timeout=120)
    assert result["score"] == 1.0


def test_a_grading_that_does_not_finish_scores_zero(monkeypatch):
    monkeypatch.setattr(reward, "GRADE_TIMEOUT_S", 1e-9)
    out = reward.compute_score(solution_str="#### 18", ground_truth="18")
    assert (out["score"], out["acc_flex"], out["reward_timeout"]) == (0.0, 0.0, 1.0)
    monkeypatch.undo()
    assert reward.compute_score(solution_str="#### 18", ground_truth="18")["score"] == 1.0  # a fresh pool works


def test_validation_metrics_get_the_project_names():
    verl_metrics = {
        "val-core/openai/gsm8k/acc/mean@1": 0.31,
        "val-aux/openai/gsm8k/acc_strict/mean@1": 0.31,
        "val-aux/openai/gsm8k/acc_flex/mean@1": 0.44,
        "val-aux/openai/gsm8k/has_hashes/mean@1": 0.52,
        "val-aux/openai/gsm8k/reward_timeout/mean@1": 0.0,
    }
    assert reward.named_validation_metrics(verl_metrics) == {"val_acc_strict": 0.31, "val_acc_flex": 0.44, "val_has_hashes": 0.52}
    # Two data sources would make the name ambiguous: left out, so the run fails loudly.
    two = verl_metrics | {"val-aux/other/acc_flex/mean@1": 0.9}
    assert "val_acc_flex" not in reward.named_validation_metrics(two)
