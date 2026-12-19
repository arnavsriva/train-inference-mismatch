"""Score the flex extractors against the hand-labeled sets (DECISIONS.md D-056).

    python scripts/score_flex_labelset.py            # every labeled set, a table per set
    python scripts/score_flex_labelset.py --show     # also list each item an extractor gets wrong

An extractor is right on an item when its 0/1 score equals the label's `correct`: whether
the last answer the response states equals the reference. Four are scored: strict (the
training reward's), flex v1 (the one the grid ran with), flex v2 (the fixed one of D-056)
and flex (v2 plus the rules for responses that hit the token limit, D-057 and D-058). Reads
results/flex_labelset/, written by scripts/make_flex_labelset.py and labeled by hand, and
results/validation_problems.parquet (scripts/regrade_validation.py) for which responses
hit the limit.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl import reward  # noqa: E402

SETS = (("main", ""), ("bothwrong", "bothwrong_"), ("holdout", "holdout_"))
EXTRACTORS = ("strict", "flex_v1", "flex_v2", "flex")


def truncated_responses(problems_path: Path) -> dict[tuple, bool]:
    """{(run_id, step, uid): the response hit the token limit}, from the re-grade table."""
    table = pd.read_parquet(problems_path, columns=["run_id", "step", "uid", "truncated"])
    return {(r.run_id, int(r.step), r.uid): bool(r.truncated) for r in table.itertuples()}


def read(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}


def score_set(folder: Path, prefix: str, truncated: dict[tuple, bool]) -> tuple[dict, list] | None:
    """({stratum: Counter of items and of right answers per extractor}, [wrong items])."""
    labels_path = folder / f"{prefix}labels.jsonl"
    if not labels_path.exists():
        return None
    items, key, labels = read(folder / f"{prefix}items.jsonl"), read(folder / f"{prefix}key.jsonl"), read(labels_path)
    if set(items) != set(labels):
        raise SystemExit(f"{labels_path}: labels and items do not cover the same ids")
    counts: dict[str, Counter] = {}
    wrong = []
    for item_id, item in items.items():
        # One response, wherever it was drawn from: every source says the same.
        (cut,) = {truncated[(src["run_id"], src["step"], src["uid"])] for src in key[item_id]["sources"]}
        strict, flex_v2, flex_v1 = reward.grade(item["response"], item["reference"])
        flex = reward.grade(item["response"], item["reference"], truncated=cut)[1]
        scores = {"strict": strict, "flex_v1": flex_v1, "flex_v2": flex_v2, "flex": flex}
        label = labels[item_id]
        for stratum in (key[item_id]["stratum"], "all"):
            tally = counts.setdefault(stratum, Counter())
            tally["n"] += 1
            tally["truncated"] += cut
            for name in EXTRACTORS:
                tally[name] += scores[name] == float(label["correct"])
        missed = [name for name in EXTRACTORS if scores[name] != float(label["correct"])]
        if missed:
            wrong.append((item_id, key[item_id]["stratum"] + (", hit the limit" if cut else ""), missed, label, item, reward.flex_answer_text(item["response"], cut)))
    return counts, wrong


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "results" / "flex_labelset")
    parser.add_argument("--show", action="store_true", help="list each item an extractor gets wrong")
    parser.add_argument("--problems", type=Path, default=REPO_ROOT / "results" / "validation_problems.parquet")
    args = parser.parse_args()
    truncated = truncated_responses(args.problems)
    for name, prefix in SETS:
        scored = score_set(args.dir, prefix, truncated)
        if scored is None:
            print(f"{name}: not labeled yet")
            continue
        counts, wrong = scored
        print(f"{name}: extractor agrees with the label on")
        print(f"  {'stratum':<20}{'n':>5}{'hit limit':>11}{'strict':>9}{'flex v1':>9}{'flex v2':>9}{'flex':>9}")
        for stratum, tally in counts.items():
            print(f"  {stratum:<20}{tally['n']:>5}{tally['truncated']:>11}{tally['strict']:>9}{tally['flex_v1']:>9}{tally['flex_v2']:>9}{tally['flex']:>9}")
        if args.show:
            for item_id, stratum, missed, label, item, read_as in wrong:
                if "flex" not in missed and "flex_v2" not in missed:
                    continue
                tail = item["response"][-200:].replace("\n", " / ")
                print(f"  - {item_id} [{stratum}] wrong: {', '.join(missed)}. label {label['final_answer']!r} correct={label['correct']}, reference {item['reference']}, flex read {read_as[-60:]!r}")
                print(f"      …{tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
