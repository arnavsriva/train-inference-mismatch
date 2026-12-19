#!/usr/bin/env python
"""Draw the responses that are hand-labeled to test the flex extractor (DECISIONS.md D-056).

    python scripts/make_flex_labelset.py [--raw-dir DIR] [--out results/flex_labelset]

Population: every saved validation response of the twelve grid runs (run ids q05b__*), each
distinct (problem, response) pair once. Drawn with a fixed seed:

    150  pairs on which the logged strict and flex scores disagree, validation steps 25 and later
     50  pairs on which they disagree, step 0 (the pretrained model, which writes no "####")
    100  pairs on which they agree, any step

Written in one shuffled order:

    items.jsonl   id, problem, reference answer, response. Nothing else: no run id, no
                  condition, no seed, no step, no score. This is the file that is labeled.
    key.jsonl     id -> stratum, and every (run_id, step, uid) the pair came from.

The labels go in labels.jsonl beside them, by hand: {"id", "final_answer", "correct"}.
Refuses to overwrite an existing set: a set that has been labeled is not redrawn.

Two more sets, drawn from the pairs not already in an earlier set, each with its own seed
and its own files (<name>_items.jsonl, <name>_key.jsonl, <name>_labels.jsonl):

    --set bothwrong   30 pairs from step 0 and 15 from later steps that BOTH scorers mark
                      wrong. The first set cannot show an answer that both miss.
    --set holdout     50 / 10 / 20 as the three strata above, plus 15 and 5 both-wrong
                      pairs. Drawn before the extractor is changed and labeled only after
                      the change is final: a test the fix was not designed on.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 20261218
GRID_PREFIX = "q05b__"
SETS = {
    # name: (seed, id prefix, file prefix, draws). A draw from "agree" takes any pair of the
    # strata that start with "agree".
    "main": (SEED, "L", "", (("disagree_later", 150), ("disagree_step0", 50), ("agree", 100))),
    "bothwrong": (SEED + 1, "W", "bothwrong_", (("agree_wrong_step0", 30), ("agree_wrong_later", 15))),
    "holdout": (SEED + 2, "H", "holdout_", (
        ("disagree_later", 50), ("disagree_step0", 10), ("agree", 20), ("agree_wrong_step0", 15), ("agree_wrong_later", 5),
    )),
}  # fmt: skip
ORDER = ("main", "bothwrong", "holdout")  # a set is drawn from what the sets before it left


def stratum(row: dict, step: int) -> str:
    when = "step0" if step == 0 else "later"
    if row["acc_flex"] != row["acc_strict"]:
        return f"disagree_{when}"
    return f"agree_right_{when}" if row["acc_flex"] == 1 else f"agree_wrong_{when}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "flex_labelset")
    parser.add_argument("--set", choices=ORDER, default="main", dest="which")
    args = parser.parse_args()
    seed, id_prefix, file_prefix, draws = SETS[args.which]
    if (args.out / f"{file_prefix}items.jsonl").exists():
        print(f"{args.out / (file_prefix + 'items.jsonl')} exists; not redrawing a set that may be labeled")
        return 1

    pairs: dict[tuple[str, str], dict] = {}
    files = sorted(args.raw_dir.glob(f"{GRID_PREFIX}*/validation/*.jsonl"))
    for path in files:
        run_id, step = path.parts[-3], int(path.stem)
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pair = pairs.setdefault((row["input"], row["output"]), {"gts": row["gts"], "stratum": stratum(row, step), "sources": []})
            pair["sources"].append({"run_id": run_id, "step": step, "uid": row["uid"]})
    taken = set()
    for earlier in ORDER[: ORDER.index(args.which)]:
        earlier_items = args.out / f"{SETS[earlier][2]}items.jsonl"
        if not earlier_items.exists():
            print(f"draw the {earlier} set first: {earlier_items} is missing")
            return 1
        for line in earlier_items.read_text().splitlines():
            item = json.loads(line)
            taken.add((item["problem"], item["response"]))

    rng = random.Random(seed)
    chosen = []
    for name, n in draws:
        pool = sorted(key for key, pair in pairs.items() if pair["stratum"].startswith(name) and key not in taken)
        chosen += [(key, name) for key in rng.sample(pool, n)]
        print(f"{name}: {n} of {len(pool)} distinct pairs")
    rng.shuffle(chosen)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{file_prefix}items.jsonl", "w") as items, open(args.out / f"{file_prefix}key.jsonl", "w") as key:
        for number, ((problem, response), name) in enumerate(chosen, start=1):
            item_id = f"{id_prefix}{number:03d}"
            pair = pairs[(problem, response)]
            items.write(json.dumps({"id": item_id, "problem": problem, "reference": pair["gts"], "response": response}, ensure_ascii=False) + "\n")
            key.write(json.dumps({"id": item_id, "stratum": name, "sources": pair["sources"]}) + "\n")
    print(f"wrote {len(chosen)} items to {args.out} ({args.which}) from {len(files)} files, {len(pairs)} distinct pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
