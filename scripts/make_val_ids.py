#!/usr/bin/env python
"""Write configs/gsm8k_val_ids.json: the fixed 500-problem GSM8K validation subset (DECISIONS.md D-025).

    python scripts/make_val_ids.py [--check]

The subset is drawn once, from the test split at the pinned dataset revision, with a fixed
seed, and the file is committed. Every run validates on exactly these problems. --check
only verifies that the committed file is what this script would write.

The ids are row indices of the test split (`extra_info.index` in the prepared parquet).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "configs" / "gsm8k_val_ids.json"
N_TEST = 1319  # rows of openai/gsm8k main, test split, at the pinned revision (O-003 data prep; checked at run time)
N_VAL = 500
SEED = 0


def build() -> dict:
    task = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text())["task"]
    ids = sorted(int(i) for i in np.random.default_rng(SEED).choice(N_TEST, size=N_VAL, replace=False))
    return {
        "dataset": task["dataset"],
        "config": task["dataset_config"],
        "revision": task["dataset_revision"],
        "split": "test",
        "split_rows": N_TEST,
        "method": f"sorted(numpy.random.default_rng({SEED}).choice({N_TEST}, size={N_VAL}, replace=False)), numpy 2.3.5",
        "n": N_VAL,
        "ids": ids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    text = json.dumps(data, indent=1) + "\n"
    if args.check:
        same = OUT.exists() and json.loads(OUT.read_text()) == data
        print(f"{OUT}: {'matches' if same else 'DIFFERS from'} what this script writes")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"wrote {OUT}: {data['n']} of {data['split_rows']} test problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
