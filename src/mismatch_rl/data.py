"""Dataset preparation.

GSM8K is written in the format verl's RL dataset reads, following verl 0.9.1's
examples/data_preprocess/gsm8k.py: same prompt suffix ("output the final answer after
'####'"), same `data_source`. It is scored by mismatch_rl.reward (math-verify, D-022).

Validation uses a fixed 500-problem subset of the test split (configs/gsm8k_val_ids.json,
D-025), written as its own parquet file.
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


def prepare_val_subset(files: dict[str, Path], ids_file: Path) -> Path:
    """Write the validation subset listed in `ids_file` next to the test split; return its path.

    Checks that the ids were drawn from this test split (same revision, same row count), and
    that every listed problem is found exactly once.
    """
    import hashlib

    import pandas as pd

    spec = json.loads(Path(ids_file).read_text())
    meta = json.loads(files["meta"].read_text())
    if spec["revision"] != meta["revision"] or spec["split_rows"] != meta["rows"]["test"]:
        raise ValueError(
            f"{ids_file} was drawn from revision {spec['revision']} with {spec['split_rows']} test rows; "
            f"the prepared data is revision {meta['revision']} with {meta['rows']['test']}"
        )
    digest = hashlib.sha256(Path(ids_file).read_bytes()).hexdigest()[:12]
    out = files["test"].with_name(f"test_val{spec['n']}_{digest}.parquet")
    if out.exists():
        return out
    test = pd.read_parquet(files["test"])
    index = test["extra_info"].map(lambda e: int(e["index"]))
    subset = test[index.isin(set(spec["ids"]))]
    found = sorted(int(e["index"]) for e in subset["extra_info"])
    if found != sorted(spec["ids"]):
        raise ValueError(f"validation subset: expected {spec['n']} problems, found {len(found)}")
    tmp = out.with_name(out.name + ".tmp")
    subset.to_parquet(tmp, index=False)
    tmp.rename(out)
    return out
