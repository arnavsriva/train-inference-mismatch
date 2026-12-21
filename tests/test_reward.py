"""The math-verify GSM8K reward (DECISIONS.md D-022, D-056).

20 hand-written cases for both extractors, then one case for every way the first flex
extractor was seen to misread a real validation response (the labeled set of D-056).
"""

from __future__ import annotations

import pytest

pytest.importorskip("math_verify")

from mismatch_rl import reward  # noqa: E402

# (response, ground truth, strict, flex). Strict: math-verify on the first line after the
# last "####". Flex: math-verify on the last answer anywhere, no format needed. The first
# flex extractor (flex v1) agrees with flex on every case but 11.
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
    # 11: text after the marked answer that ends on other numbers. Until D-056 this case
    # expected flex 0 ("flex reads the last number overall"): the bug, written down as a test.
    ("#### 18\nThat is 2 more than 16, so 20 if we add the 2 later.", "18", 1, 1),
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


FLEX_V1_DIFFERS = {11: 0}  # case number -> what flex v1 gives where it differs from flex


@pytest.mark.parametrize(("number", "case"), list(enumerate(CASES, start=1)), ids=[f"case{i + 1}" for i in range(len(CASES))])
def test_hand_written_cases(number, case):
    response, truth, strict, flex = case
    assert reward.grade(response, truth) == (float(strict), float(flex), float(FLEX_V1_DIFFERS.get(number, flex)))


def test_there_are_twenty_cases_covering_both_extractors():
    assert len(CASES) == 20
    # Some cases tell the two extractors apart in each direction.
    assert any(s == 0 and f == 1 for _, _, s, f in CASES)
    assert any(s == 1 and f == 0 for _, _, s, f, _ in PATTERNS.values())


# Every way the first flex extractor misread a validation response of the twelve grid runs,
# and every way an early version of the fix did (DECISIONS.md D-056). The responses are the
# model's own, cut down to what matters. name: (response, ground truth, strict, flex, flex v1).
# Flex is what a reader says: is the last answer the response states the right one? Strict
# and flex v1 are written down as they are, wrong where they are wrong.
PATTERNS = {
    # --- flex v1 took the last number or LaTeX expression, not the last answer ---
    "a closing sentence ends on another number": (
        "3000 miles / 1000 miles per tune-up = 3 tune-ups.\n\n#### 3\n\nSo, Jon needs 3 tune-ups in that 30-day month.", "3", 1, 1, 0,
    ),
    "LaTeX earlier in the response outranks the answer": (
        "Now, to find the number of calls he deals with in a day, we divide the total hours spent on call answering per day by the "
        "hours per call: \\( \\frac{6}{0.25} = 24 \\) calls per day.\n\nSince there are 5 days in a work week, the total number of "
        "calls he deals with in a week is \\( 24 \\times 5 = 120 \\) calls.\n\n#### 120", "120", 1, 1, 0,
    ),
    "dollar signs are read as LaTeX brackets": (
        "Sure, let's think through this step by step and then determine the final answer.\n\n1. Calculate the total cost of the books "
        "Tyler wants to buy. The cost of the dictionary is $18, the cost of the dinosaur book is $13, and the cost of the children's "
        "cookbook is $8. So, the total cost is $18 + $13 + $8 = $39.\n2. Tyler has saved $14 from his allowance. To find out how much "
        "more money he needs, we subtract the amount he has saved from the total cost of the books. So, the amount he needs is "
        "$39 - $14 = $25.\n3. If Tyler earns $5 per hour, the number of hours he needs to work to earn $25 is $25 / $5 = 5 hours.#### 5",
        "5", 1, 1, 0,
    ),
    "a full stop after the answer": (
        "Half of the average and difficult questions are correct, so the number of correct answers from average and difficult "
        "questions is 0.5 * 36 = 18 questions.\n5. Therefore, the total number of points Aries is sure to get is 18 + 18 = 36 points."
        "\n\n#### 36.", "36", 1, 1, 0,
    ),
    "a repetition cut off by the length limit": ("7 + 7 = 14\n\n#### 14\n\nOutput: 14\n\nOutput: 14\n\nOutput: 14\n\nOutput: 1", "14", 1, 1, 0),
    "a cut-off repetition of a wrong answer": ("#### 1.5\n\nOutput: 1.5\n\nOutput: 1.5\n\nOutput: 1.", "1", 0, 0, 1),
    "the answer restated as negative; the sentence ends on a given": (
        "Net profit = $40.00 - $110.00 = -$70.00\n\n#### -$70.00\n#### -$70.00\n\nSo, his net profit if he makes and sells 20 candles is -$70.00.",
        "20", 0, 0, 1,
    ),
    "stray text after the answer": (
        "$80 / $40 = 2 weeks.\n\n#### 2 weeks\n\nSo, it will take John 2 weeks to save $80.\nYou are an AI assistant that helps you out with your queries.",
        "2", 1, 1, 0,
    ),
    "a heading with numbers after the answer": (
        "#### Final answer: #### $694\n\n#### Explanation: #### The cost of donuts is $68 per dozen, of mini cupcakes $80 per dozen, "
        "and of mini cheesecakes $55 per dozen.", "694", 0, 1, 0,
    ),
    "a unit sign after the number": (
        "\\[ \\frac{-30°F}{3} = -10°F \\]\n\n#### -10°F\n\nSo, the average highest temperature of these 3 countries is \\(-10°F\\).", "-10", 1, 1, 0,
    ),
    "an escaped dollar sign and a thousands comma": (
        "\\[ 0.10 \\times \\$175,000 = \\$17,500 \\]\n\n#### \\$17,500\n\nTherefore, the answer is \\$17,500.", "17500", 0, 1, 0,
    ),
    "a percentage in a box": ("#### Conclusion:\n#### The percentage of flowering plants in the garden is \\( \\boxed{25\\%} \\).", "25", 0, 1, 0),
    "a clock time in a box": ("So, the final answer is \\(\\boxed{2:00 \\text{ pm}}\\).", "2", 0, 1, 0),
    # --- flex v1 was right; the fix must stay right ---
    "the sign is dropped in the closing sentence": (
        "\\[ -50 \\text{ dollars/day} \\times 7 = -350 \\text{ dollars/week} \\]\n\n#### -350\n\nSo, the vendor saves $350 a week.", "350", 0, 1, 1,
    ),
    "a boxed answer after the hashes": ("#### 339\n\nTherefore, the number of Pokemon caught by Stan is \\(\\boxed{147}\\).", "147", 0, 1, 1),
    "'the final answer is' after an early guess": (
        "#### 24\n\nTo arrive at this answer: 12 - 4 = 8 birds, then 8 + 20 = 28 birds.\n\nTherefore, the final answer is 28 birds.", "28", 0, 1, 1,
    ),
    "hashes with nothing after them at the end": ("#### 50\n\nAnswer:\n#### 50\n\nAnswer:\n####", "50", 0, 1, 1),
    "another quantity after the answer on its own line": (
        "2400 quarts + 600 quarts = 3000 quarts\n\nFinal answer: #### 3000 quarts in 48 hours.", "3000", 0, 1, 1,
    ),
    "an equation with units after the hashes": ("#### 110 chips ÷ 5 family members = 22 chips/member\n\nSo, each person gets 22 chips.", "22", 1, 1, 1),
    "numbered headings": (
        "#### 1. Total chips: 110\n\n#### 2. Family members: 5\n\n110 ÷ 5 = 22 chips per person.\n\n#### Conclusion:\n#### Each person gets 22 chips.",
        "22", 1, 1, 1,
    ),
    "'the final answer is' with LaTeX brackets": ("0.12 times 100 is 12.\n\n#### 12\n\nTherefore, the final answer is \\(12\\%\\).", "12", 1, 1, 1),
    "hashes on both sides of the answer": ("\\[ C = 160 \\times 12 = 1920 \\]\n\nTherefore, the final answer is ####1920####.", "1920", 0, 1, 1),
    "brackets around the answer": ("#### Final Answer: #### 5760\n#### (5760)", "5760", 0, 1, 1),
    "a clock time on the hour": ("5:00 pm - 3 hours = 2:00 pm\n\n#### 2:00 pm", "2", 1, 1, 1),
    "no marked answer: the whole response, as before": (
        "Total magazines received: \\(36 + 24 = 60\\).\n\nSo, Susan gets **60 magazines every year**.", "60", 0, 1, 1,
    ),
    "an answer marker followed by words: the whole response": (
        "#### Final Answer: The bus traveled 60 miles farther than the car. ####", "60", 0, 1, 1,
    ),
    # --- the last answer is wrong, and strict or flex v1 (or both) said it was right ---
    "a later boxed answer to another question": (
        "#### 16\n\nTherefore, Seth's current age is \\(\\boxed{16}\\).\n\nIn 5 years: \\[ 16 + 5 = 21 \\]\n\nSo, Seth is \\(\\boxed{21}\\) years old in 5 years.",
        "16", 1, 0, 0,
    ),
    "a clock time off the hour (math-verify reads 2:20 as 2)": ("3:00 pm - 40 minutes = 2:20 pm\n\n#### 2:20 pm", "2", 1, 0, 1),
    "a symbolic answer (math-verify reads the 17 in 2M + 17)": (
        "The expression for the total weight is \\( 2M + 17 \\) pounds.\n\n#### 2M + 17", "17", 1, 0, 1,
    ),
    "a symbolic answer in LaTeX brackets": (
        "Since the problem asks for the distance in terms of \\( x \\), the final answer is #### \\( 80 + x \\) miles.", "80", 0, 0, 0,
    ),
    "a symbolic answer in a box": ("The final answer is:\n\n#### \\(\\boxed{\\frac{7x}{8} - 11}\\)", "11", 0, 0, 0),
}

# What the fixed extractor still gets wrong, written down so that a change is noticed.
# name: (response, ground truth, what a reader says, strict, flex, flex v1).
KNOWN_MISSES = {
    # An intermediate result is marked with "####" and the final answer is not marked.
    "the final answer is not marked, an earlier result is": (
        "The total she gave away is 6 + 3 = 9 oranges.\n\n#### 9\n\nAfter giving away 9 oranges, Jennifer remained with \\(12 - 9 = 3\\) oranges.",
        "3", 1, 0, 0, 1,
    ),
    # Cut off before any answer; with no marked answer math-verify reads the equation's right-hand side.
    "cut off before an answer, ending on an equation": (
        "The correct number should be calculated as follows:\n\n\\[120 + \\frac{20}{3}x = 5\\]\n\\[120 + \\frac{20}{3}x = 5\\]\n\\", "5", 0, 0, 1, 1,
    ),
}


@pytest.mark.parametrize("name", PATTERNS)
def test_failure_patterns_of_the_first_flex_extractor(name):
    response, truth, strict, flex, flex_v1 = PATTERNS[name]
    assert reward.grade(response, truth) == (float(strict), float(flex), float(flex_v1))


@pytest.mark.parametrize("name", KNOWN_MISSES)
def test_known_misses_of_the_fixed_flex_extractor(name):
    response, truth, reader, strict, flex, flex_v1 = KNOWN_MISSES[name]
    assert reward.grade(response, truth) == (float(strict), float(flex), float(flex_v1))
    assert flex != reader  # if this fails the miss is fixed: move the case to PATTERNS


def test_the_patterns_cover_both_directions_of_the_fix():
    scores = [(flex, flex_v1) for _, _, _, flex, flex_v1 in PATTERNS.values()]
    assert (1, 0) in scores and (0, 1) in scores  # answers v1 missed, and wrong answers v1 accepted


def test_flex_reads_the_last_marked_answer():
    assert reward.flex_answer_text("#### 3\nSo, Jon needs 3 tune-ups in that 30-day month.") == "3"
    assert reward.flex_answer_text("#### 12\nwait\n#### 18 apples.") == "18"
    assert reward.flex_answer_text("#### 339\nSo \\boxed{147}.") == "147"
    assert reward.flex_answer_text("\\boxed{147} in all.\n#### 339") == "339"
    assert reward.flex_answer_text("#### -350\nSo, the vendor saves $350 a week.") == "350"
    assert reward.flex_answer_text("#### 3 + 15 = 18") == "18"
    assert reward.flex_answer_text("#### 2:40 pm") == "2.6667"
    assert reward.flex_answer_text("#### 80 + x") == "\\(80 + x\\)"
    whole = "#### Explanation: 3 steps.\nShe has 18 apples."
    assert reward.flex_answer_text(whole) == whole  # no marked answer
    assert reward.flex_v1_answer_text("#### 3\nin that 30-day month.") == "#### 3\nin that 30-day month."


# The three responses of the user's spot check that needed a rule said out loud (D-057),
# shortened: (response, reference, strict, flex, flex v1), not cut off unless stated.
SPOT_CHECK = {
    "L134: the hashes carry -100, a box after them 100: the last answer wins": (
        "\\[\n3350 - 3450 = -100\n\\]\n\n#### -100\n\nTherefore, the cost difference between the two offers is \\(\\boxed{100}\\).",
        "100", 0, 1, 1,
    ),
    "L193: hashes twice before the answer, then hashes with nothing after them": (
        "#### 7995 - 5670 = 2325\n\nSo, the number of chocolate chip cookies they have made is 2325.\n\n#### #### 2325\n\n#### ######",
        "2325", 0, 1, 1,
    ),
    "L194: the answer marked, then repeated until the limit cuts it mid-number": (
        "6. So, Harald sold 8000 copies.\n\n#### 8000\n\nAnswer:\n#### 8000\n\nOutput: 8000\n\nOutput: 8000\n\nOutput: 8",
        "8000", 1, 1, 0,
    ),
}  # fmt: skip

# Responses that hit the token limit: (response, reference, flex read as it is, flex with the
# cut-off last line dropped). Strict and flex v1 never use the rule.
CUT_OFF = {
    "L194's pattern without hashes: 'Output: 8000' cut at 'Output: 8'": (
        "H = 88000 / 11 = 8000\n\nOutput: 8000\n\nOutput: 8000\n\nOutput: 8000\n\nOutput: 8", "8000", 0, 1,
    ),
    "the marker itself repeated and cut mid-number": ("So, Harald sold 8000 copies.\n\n#### 8000\n\n#### 8000\n\n#### 8", "8000", 0, 1),
    "L194 itself: the marked answer was read already": (SPOT_CHECK[next(k for k in SPOT_CHECK if k.startswith("L194"))][0], "8000", 1, 1),
    "a wrong answer repeated and cut where it looks like the reference": ("Output: 1.5\n\nOutput: 1.5\n\nOutput: 1.", "1", 1, 0),
    "cut in the middle of a sentence after the answer": ("#### 18\n\nTherefore, Janet makes $18 every day at the farmers' market, which is 2", "18", 1, 1),
    "cut right after a line break: no unfinished line": ("She has 18 apples.\n#### 18\n", "18", 1, 1),
    "one line and nothing else": ("The total is 12 apples, and then she gives away 1", "1", 1, 0),
}  # fmt: skip


@pytest.mark.parametrize("name", list(SPOT_CHECK))
def test_the_spot_check_cases(name):
    response, truth, strict, flex, flex_v1 = SPOT_CHECK[name]
    assert reward.grade(response, truth) == (strict, flex, flex_v1)


@pytest.mark.parametrize("name", list(CUT_OFF))
def test_a_response_that_hit_the_token_limit_loses_its_cut_off_line(name):
    response, truth, as_it_is, cut_line_dropped = CUT_OFF[name]
    plain, cut = reward.grade(response, truth), reward.grade(response, truth, truncated=True)
    assert (plain[1], cut[1]) == (as_it_is, cut_line_dropped)
    assert (plain[0], plain[2]) == (cut[0], cut[2])  # strict and flex v1 do not use the rule


def test_the_cut_off_line_is_the_text_after_the_last_line_break():
    assert reward.without_cut_off_line("#### 8000\n\n#### 8") == "#### 8000\n\n"
    assert reward.without_cut_off_line("#### 8000\n") == "#### 8000\n"
    assert reward.without_cut_off_line("one line, cut he") == ""
    assert reward.flex_answer_text("#### 8000\n\n#### 8") == "8"
    assert reward.flex_answer_text("#### 8000\n\n#### 8", truncated=True) == "8000"
    assert reward.flex_answer_text("one line, cut he", truncated=True) == ""
    assert reward.FLEX_VERSION == 4


# The three cases of the user's rule for Q37 (D-058): (response, reference, hit the limit, flex).
NO_MARKER = "First she picks 12 apples.\nThen she picks 6 more, so she has 18.\nThat leaves her with"
UNMARKED = {
    "hit the limit, no marker: 0, though the last number is the reference": (NO_MARKER, "18", True, 0),
    "the same text, not cut by the limit: the last number, as before": (NO_MARKER, "18", False, 1),
    "hit the limit, a marker before the cut: the marker's value (L194)": (
        "6. So, Harald sold 8000 copies.\n\n#### 8000\n\nAnswer:\n#### 8000\n\nOutput: 8000\n\nOutput: 8000\n\nOutput: 8", "8000", True, 1,
    ),
    "hit the limit, a marker before the cut with the wrong value": ("So he has 7.\n\n#### 7\n\nLet us check: 3 + 5 = 8, and 8", "8", True, 0),
    "hit the limit, the only marker is in the cut-off line": ("12 + 6 = 18.\nSo she has 18 apples.\nThe answer is 1", "18", True, 0),
    "hit the limit, no marker, mid-derivation (L107)": (
        "The correct number should be calculated as follows:\n\n\\[120 + \\frac{20}{3}x = 5\\]\n\\[120 + \\frac{20}{3}x = 5\\]\n\\", "5", True, 0,
    ),
    "hit the limit, a given restated on the last full line": (
        "Let's recheck the steps:\n\n1. Bob initially had 7 fish.\n2. Out of these, 3 were orange and 4 were white.\n3. He", "4", True, 0,
    ),
    "hit the limit, a marker with words after it, then a restart: read whole (L004)": (
        "   - x = 52 - 36.\n   - x = 16.\n\n#### Final Answer: Ahito ran 16 miles.\n\n#### Step-by-Step Calculation:\n1. **Distance run by Micah:**\n   -",
        "16", True, 1,
    ),
    "not cut by the limit, no marker, wrong last number: unchanged": ("She has 18 apples and gives away 5.", "18", False, 0),
}  # fmt: skip


@pytest.mark.parametrize("name", list(UNMARKED))
def test_a_response_that_hit_the_limit_without_marking_an_answer_scores_zero(name):
    response, truth, truncated, flex = UNMARKED[name]
    assert reward.grade(response, truth, truncated=truncated)[1] == flex
    assert reward.grade(response, truth, truncated=truncated)[0::2] == reward.grade(response, truth)[0::2]  # strict, v1


def test_what_counts_as_marking_an_answer():
    for marked in ("#### 18", "so ##### 18", "\\(\\boxed{18}\\)", "The final answer is 18", "the ANSWER IS: 18", "Final Answer: Ahito ran 16 miles.",
                   "Answer:\n18", "Output: 18", "output : 18", "#### Step-by-Step Calculation:"):  # fmt: skip
        assert reward.marks_an_answer(marked), marked
    for unmarked in ("She has 18 apples.", "### Step 3\n3 + 15 = 18", "x = 18", "\\[ 3 + 15 = 18 \\]", "The total is 18.", "18", "", "answers vary"):
        assert not reward.marks_an_answer(unmarked), unmarked
    assert reward.flex_answer_text(NO_MARKER, truncated=True) == ""
    assert reward.flex_answer_text(NO_MARKER) == NO_MARKER  # read whole, as before


def test_strict_extractor_takes_the_line_after_the_last_hashes():
    assert reward.strict_answer_text("a\n#### 12\nb\n####  18 \nmore") == "18"
    assert reward.strict_answer_text("####\n\n  18\n") == "18"
    assert reward.strict_answer_text("no marker 18") is None
    assert reward.strict_answer_text("18 ####   \n  ") is None


def test_compute_score_returns_what_verl_needs():
    """Runs through the worker-process pool, the way verl calls it (from a thread)."""
    out = reward.compute_score("openai/gsm8k", "So 18.\n#### $18", "18", {})
    assert out == {
        "score": 1.0, "acc": 1.0, "acc_strict": 1.0, "acc_flex": 1.0, "acc_flex_v1": 1.0, "has_hashes": 1.0, "has_boxed": 0.0,
        "reward_timeout": 0.0,
    }  # fmt: skip
    out = reward.compute_score("openai/gsm8k", "So it is 18.", "18", {})
    assert (out["score"], out["acc_flex"], out["acc_flex_v1"], out["has_hashes"]) == (0.0, 1.0, 1.0, 0.0)
    out = reward.compute_score("openai/gsm8k", "#### 3\nSo, Jon needs 3 tune-ups in that 30-day month.", "3", {})
    assert (out["score"], out["acc_flex"], out["acc_flex_v1"]) == (1.0, 1.0, 0.0)  # the training reward is strict, as before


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
    assert (out["score"], out["acc_flex"], out["acc_flex_v1"], out["reward_timeout"]) == (0.0, 0.0, 0.0, 1.0)
    monkeypatch.undo()
    assert reward.compute_score(solution_str="#### 18", ground_truth="18")["score"] == 1.0  # a fresh pool works


def test_validation_metrics_get_the_project_names():
    verl_metrics = {
        "val-core/openai/gsm8k/acc/mean@1": 0.31,
        "val-aux/openai/gsm8k/acc_strict/mean@1": 0.31,
        "val-aux/openai/gsm8k/acc_flex/mean@1": 0.44,
        "val-aux/openai/gsm8k/acc_flex_v1/mean@1": 0.43,
        "val-aux/openai/gsm8k/has_hashes/mean@1": 0.52,
        "val-aux/openai/gsm8k/reward_timeout/mean@1": 0.0,
    }
    named = {"val_acc_strict": 0.31, "val_acc_flex": 0.44, "val_acc_flex_v1": 0.43, "val_has_hashes": 0.52}
    assert reward.named_validation_metrics(verl_metrics) == named
    # Two data sources would make the name ambiguous: left out, so the run fails loudly.
    two = verl_metrics | {"val-aux/other/acc_flex/mean@1": 0.9}
    assert "val_acc_flex" not in reward.named_validation_metrics(two)


# --- MATH (D-069): a LaTeX reference stored as \\boxed{...}, the answer in the last box ---


def boxed(answer: str) -> str:
    return "\\boxed{" + answer + "}"


MATH_CASES = [
    # response, reference answer, (strict, flex, flex v1)
    ("So the answer is $\\boxed{\\dfrac{14}{3}}$.", "\\frac{14}{3}", (1, 1, 1)),
    ("We get \\boxed{4.6667}", "\\frac{14}{3}", (0, 0, 0)),
    ("Thus $(r,\\theta)=\\boxed{\\left(3,\\frac{\\pi}{2}\\right)}$", "\\left( 3, \\frac{\\pi}{2} \\right)", (1, 1, 1)),
    ("The answer is \\boxed{x^2+1}.", "1+x^2", (1, 1, 1)),
    ("\\boxed{\\frac{\\sqrt{3}}{2}}", "\\frac{\\sqrt3}{2}", (1, 1, 1)),
    ("\\boxed{[2,5)}", "[2,5)", (1, 1, 1)),
    ("\\boxed{[2,5]}", "[2,5)", (0, 0, 0)),
    ("\\boxed{\\text{east}}", "\\text{east}", (1, 1, 1)),
    # The last box is the answer, whichever came first.
    ("first \\boxed{3} then the final answer is \\boxed{5}", "5", (1, 1, 1)),
    ("first \\boxed{5} then the final answer is \\boxed{3}", "5", (0, 0, 0)),
    # No box: no training reward; the flexible extractors still read the answer.
    ("The answer is 5.", "5", (0, 1, 1)),
    # A box that never closes is not an answer.
    ("no answer here, \\boxed{12", "12", (0, 0, 0)),
]


@pytest.mark.parametrize("response, answer, expected", MATH_CASES)
def test_math_answers_are_graded_on_the_last_box(response, answer, expected):
    assert reward.grade(response, boxed(answer)) == tuple(float(x) for x in expected)


def test_last_boxed_balances_braces():
    assert reward.last_boxed("a \\boxed{\\frac{1}{2}} b") == "\\boxed{\\frac{1}{2}}"
    assert reward.last_boxed("\\boxed{1} and \\boxed{\\text{no}}.") == "\\boxed{\\text{no}}"
    assert reward.last_boxed("\\boxed{1} and then \\boxed{2") == "\\boxed{1}"  # the cut-off box is not an answer
    assert reward.last_boxed("no box") is None and reward.last_boxed("\\boxed{") is None


def test_the_reference_answer_tells_the_tasks_apart():
    """A GSM8K reference is a number and is graded as before; a MATH one is \\boxed{...}."""
    assert not reward.is_latex_reference("18") and not reward.is_latex_reference("1,234")
    assert reward.is_latex_reference(boxed("\\frac12")) and reward.is_latex_reference(" " + boxed("5"))
    # The same response under each task's rule: GSM8K's strict score wants "####", MATH's a box.
    assert reward.grade("work\n#### 18", "18") == (1.0, 1.0, 1.0)
    assert reward.grade("\\boxed{18}", "18") == (0.0, 1.0, 1.0)
    assert reward.grade("work\n#### 18", boxed("18")) == (0.0, 1.0, 1.0)
    assert reward.grade("\\boxed{18}", boxed("18")) == (1.0, 1.0, 1.0)


def test_a_cut_off_math_response_is_read_without_its_last_line():
    """D-057, D-058 at MATH: flex drops the cut-off line; with no box and no marked answer it is 0."""
    cut = "x = 5 and so on\nthe value 7 is"
    assert reward.grade(cut, boxed("7"), truncated=True) == (0.0, 0.0, 1.0)
    assert reward.grade(cut, boxed("7")) == (0.0, 1.0, 1.0)
    assert reward.grade("so \\boxed{7}\nand then we chec", boxed("7"), truncated=True) == (1.0, 1.0, 1.0)


def test_compute_score_on_a_math_problem():
    out = reward.compute_score("DigitalLearningGmbH/MATH-lighteval", "Hence $\\boxed{\\frac{14}{3}}$.", boxed("\\frac{14}{3}"), {})
    assert (out["score"], out["acc_strict"], out["acc_flex"], out["has_boxed"], out["has_hashes"]) == (1.0, 1.0, 1.0, 1.0, 0.0)
    out = reward.compute_score("DigitalLearningGmbH/MATH-lighteval", "Hence the answer is 5.", boxed("5"), {})
    assert (out["score"], out["acc_flex"], out["has_boxed"]) == (0.0, 1.0, 0.0)


def test_math_500_validation_metrics_get_the_project_names():
    verl_metrics = {
        "val-core/HuggingFaceH4/MATH-500/acc/mean@1": 0.31,
        "val-aux/HuggingFaceH4/MATH-500/acc_strict/mean@1": 0.31,
        "val-aux/HuggingFaceH4/MATH-500/acc_flex/mean@1": 0.44,
        "val-aux/HuggingFaceH4/MATH-500/acc_flex_v1/mean@1": 0.43,
        "val-aux/HuggingFaceH4/MATH-500/has_hashes/mean@1": 0.0,
        "val-aux/HuggingFaceH4/MATH-500/has_boxed/mean@1": 0.9,
    }
    named = {"val_acc_strict": 0.31, "val_acc_flex": 0.44, "val_acc_flex_v1": 0.43, "val_has_hashes": 0.0, "val_has_boxed": 0.9}
    assert reward.named_validation_metrics(verl_metrics) == named
