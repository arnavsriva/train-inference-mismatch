"""Dataset preparation.

GSM8K is written in the format verl's RL dataset reads, following verl 0.9.1's
examples/data_preprocess/gsm8k.py: same prompt suffix, same `data_source`, so verl's own
GSM8K reward function (verl/utils/reward_score/gsm8k.py, strict "#### <number>" match) scores it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

GSM8K_INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'
_GSM8K_ANSWER = re.compile(r"#### (\-?[0-9\.\,]+)")


def gsm8k_ground_truth(answer: str) -> str:
    match = _GSM8K_ANSWER.search(answer)
    if match is None:
        raise ValueError(f"no '#### <number>' in GSM8K answer: {answer!r}")
    return match.group(1).replace(",", "")


def gsm8k_files(data_dir: Path) -> dict[str, Path]:
    root = Path(data_dir) / "gsm8k"
    return {"train": root / "train.parquet", "test": root / "test.parquet", "meta": root / "meta.json"}


def prepare_gsm8k(data_dir: Path, dataset: str, config: str, revision: str) -> dict[str, Path]:
    """Write train/test parquet files for GSM8K if they are not already there for this revision."""
    files = gsm8k_files(data_dir)
    if all(p.exists() for p in files.values()):
        meta = json.loads(files["meta"].read_text())
        if meta.get("revision") == revision:
            return files

    import datasets

    raw = datasets.load_dataset(dataset, config, revision=revision)

    def convert(split):
        def fn(example, index):
            question = example["question"]
            return {
                "data_source": dataset,
                "prompt": [{"role": "user", "content": f"{question} {GSM8K_INSTRUCTION}"}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": gsm8k_ground_truth(example["answer"])},
                "extra_info": {"split": split, "index": index, "answer": example["answer"], "question": question},
            }

        return fn

    files["train"].parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for split in ("train", "test"):
        converted = raw[split].map(convert(split), with_indices=True, remove_columns=raw[split].column_names)
        converted.to_parquet(str(files[split]))
        rows[split] = len(converted)
    files["meta"].write_text(
        json.dumps({"dataset": dataset, "config": config, "revision": revision, "rows": rows}, indent=2) + "\n"
    )
    return files
