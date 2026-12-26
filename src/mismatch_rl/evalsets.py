"""P8: the three test sets a checkpoint is evaluated on (configs/eval.yaml, DECISIONS.md D-081).

    math500    MATH-500, all 500 problems: the 1.5B runs' validation set (D-069)
    gsm8k500   the fixed 500-problem subset of GSM8K's test split: the 0.5B runs'
               validation set (configs/gsm8k_val_ids.json, D-025)
    aime2024   the 30 problems of AIME 2024 (I and II)

Each problem is asked in its set's own format, whatever the model trained on: GSM8K with
the "####" instruction, MATH-500 and AIME with the \\boxed{} instruction, the prompts of
mismatch_rl.data. A MATH or AIME reference is stored as "\\boxed{...}", which is how
mismatch_rl.reward knows to compare it as LaTeX.

Every loader returns rows in a fixed order: {"dataset", "row", "prompt", "ground_truth"},
`prompt` being the chat messages. The sets come from pinned revisions of public Hugging
Face datasets; nothing else is downloaded.
"""

from __future__ import annotations

import json
from pathlib import Path

from mismatch_rl import data

REPO_ROOT = Path(__file__).resolve().parents[2]


def _row(dataset: str, row: int, prepared: dict) -> dict:
    return {"dataset": dataset, "row": row, "prompt": list(prepared["prompt"]), "ground_truth": str(prepared["reward_model"]["ground_truth"])}


def math500_rows(records: list[dict], repo: str) -> list[dict]:
    """MATH-500 in the file's order, as the 1.5B runs validate on it."""
    return [_row("math500", i, r) for i, r in enumerate(data.math500_rows(records, repo))]


def gsm8k500_rows(test_rows: list[dict], ids: list[int]) -> list[dict]:
    """The validation subset of GSM8K's test split, by the problem's index in the split."""
    by_index = {int(r["extra_info"]["index"]): r for r in test_rows}
    if missing := [i for i in ids if i not in by_index]:
        raise ValueError(f"GSM8K test split has no problem {missing[:5]}")
    return [_row("gsm8k500", i, by_index[i]) for i in sorted(ids)]


def aime_rows(records: list[dict], repo: str) -> list[dict]:
    """AIME 2024 by the dataset's own id. Every answer is a whole number from 0 to 999."""
    rows = []
    for record in sorted(records, key=lambda r: int(r["id"])):
        answer = str(record["answer"]).strip()
        if not (answer.isdigit() and 0 <= int(answer) <= 999):
            raise ValueError(f"AIME problem {record['id']}: answer {answer!r} is not a whole number from 0 to 999")
        prepared = data.math_row(repo, "train", int(record["id"]), record["problem"], "\\boxed{" + str(int(answer)) + "}")
        rows.append(_row("aime2024", int(record["id"]), prepared))
    return rows


def load(spec: dict, data_dir: Path) -> dict[str, list[dict]]:
    """The spec's test sets, downloaded at their pinned revisions and checked for size."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    sets: dict[str, list[dict]] = {}
    for name, d in spec["datasets"].items():
        if name == "math500":
            path = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])
            sets[name] = math500_rows([json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()], d["repo"])
        elif name == "gsm8k500":
            files = data.prepare_gsm8k(Path(data_dir), d["repo"], d["config"], d["revision"])
            ids = json.loads((REPO_ROOT / d["val_ids"]).read_text())
            if ids["revision"] != d["revision"]:
                raise ValueError(f"{d['val_ids']} was drawn from revision {ids['revision']}, not {d['revision']}")
            sets[name] = gsm8k500_rows(pd.read_parquet(files["test"]).to_dict("records"), ids["ids"])
        elif name == "aime2024":
            path = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])
            sets[name] = aime_rows(pd.read_parquet(path).to_dict("records"), d["repo"])
        else:
            raise ValueError(f"configs/eval.yaml names a test set this code does not know: {name}")
        if len(sets[name]) != d["problems"]:
            raise ValueError(f"{name} has {len(sets[name])} problems, not {d['problems']}")
    return sets
