"""Dataset preparation.

GSM8K is written in the format verl's RL dataset reads, following verl 0.9.1's
examples/data_preprocess/gsm8k.py: same prompt suffix ("output the final answer after
'####'"), same `data_source`. It is scored by mismatch_rl.reward (math-verify, D-022).

Validation uses a fixed 500-problem subset of the test split (configs/gsm8k_val_ids.json,
D-025), written as its own parquet file.

MATH (D-069) follows verl 0.9.1's examples/data_preprocess/math_dataset.py: the same
dataset repository and the same prompt suffix ("output the final answer within \\boxed{}").
Training uses the problems of the chosen levels of the train split; validation is MATH-500,
the 500 test problems of HuggingFaceH4/MATH-500, all of them. A reference answer is
stored as "\\boxed{...}", which is how mismatch_rl.reward knows it is LaTeX.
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


# --- MATH ---------------------------------------------------------------------------------

MATH_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
MATH_TRAIN_FILE = "data/train-00000-of-00001.parquet"
MATH500_FILE = "test.jsonl"


def math_ground_truth(solution: str) -> str:
    """The last \\boxed{...} of a MATH reference solution, as written: the reference answer."""
    from mismatch_rl.reward import last_boxed

    boxed = last_boxed(solution)
    if boxed is None and (bare := re.findall(r"\\boxed\s+([^\s${}]+)", solution)):
        # Two training solutions write "\boxed 2" without braces; verl's own MATH scorer
        # reads that form too (math_reward.last_boxed_only_string).
        boxed = "\\boxed{" + bare[-1] + "}"
    if boxed is None:
        raise ValueError(f"no \\boxed{{...}} in MATH solution: {solution[-200:]!r}")
    return boxed


def math_level(level) -> int | None:
    """3 for "Level 3" or 3; None for the two problems the dataset marks "Level ?"."""
    digits = "".join(ch for ch in str(level) if ch.isdigit())
    return int(digits) if digits else None


def math_row(data_source: str, split: str, index: int, problem: str, ground_truth: str, **info) -> dict:
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": f"{problem} {MATH_INSTRUCTION}"}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"split": split, "index": index, "question": problem, **info},
    }


EMPTY_REFERENCE = "\\boxed{}"


def math_train_rows(records: list[dict], data_source: str, levels: list[int]) -> list[dict]:
    """Training rows from the records of the MATH train split: the problems of `levels`, in the
    split's order. `index` is the problem's row in the whole train split.

    Two level-5 problems (rows 5341 and 5343) have an empty box for an answer in the dataset.
    No response could ever be rewarded on them, so they are left out (D-069).
    """
    wanted, rows = set(levels), []
    for index, r in enumerate(records):
        if math_level(r["level"]) not in wanted:
            continue
        truth = math_ground_truth(r["solution"])
        if truth != EMPTY_REFERENCE:
            rows.append(math_row(data_source, "train", index, r["problem"], truth, level=math_level(r["level"]), subject=r["type"]))
    return rows


def math500_rows(records: list[dict], data_source: str) -> list[dict]:
    """Validation rows from the records of MATH-500, in the file's order, all 500."""
    return [
        math_row(data_source, "test", index, r["problem"], "\\boxed{" + r["answer"] + "}", level=math_level(r["level"]), subject=r["subject"], unique_id=r["unique_id"])
        for index, r in enumerate(records)
    ]  # fmt: skip


def math_files(data_dir: Path) -> dict[str, Path]:
    root = Path(data_dir) / "math"
    return {"train": root / "train.parquet", "test": root / "math500.parquet", "meta": root / "meta.json"}


def prepare_math(data_dir: Path, task: dict) -> dict[str, Path]:
    """Write the MATH training file and the MATH-500 validation file, if they are not
    already there for this task (datasets, revisions and levels)."""
    files = math_files(data_dir)
    wanted = {k: task[k] for k in ("dataset", "dataset_revision", "train_levels", "val_dataset", "val_dataset_revision")}
    if all(p.exists() for p in files.values()):
        if json.loads(files["meta"].read_text()).get("task") == wanted:
            return files

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    train_path = hf_hub_download(task["dataset"], MATH_TRAIN_FILE, repo_type="dataset", revision=task["dataset_revision"])
    val_path = hf_hub_download(task["val_dataset"], MATH500_FILE, repo_type="dataset", revision=task["val_dataset_revision"])
    train = math_train_rows(pq.read_table(train_path).to_pylist(), task["dataset"], list(task["train_levels"]))
    val = math500_rows([json.loads(line) for line in Path(val_path).read_text().splitlines() if line.strip()], task["val_dataset"])
    # The validation problems come from MATH's test split and the training ones from its
    # train split; checked all the same, because a leak would not show in any metric.
    words = lambda row: " ".join(row["extra_info"]["question"].split())  # noqa: E731
    if leaked := {words(r) for r in train} & {words(r) for r in val}:
        raise ValueError(f"{len(leaked)} validation problems are also training problems")
    if len(val) != 500:
        raise ValueError(f"MATH-500 has {len(val)} problems, not 500")

    files["train"].parent.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", val)):
        tmp = files[name].with_name(files[name].name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        tmp.rename(files[name])
    files["meta"].write_text(json.dumps({"task": wanted, "rows": {"train": len(train), "test": len(val)}}, indent=2) + "\n")
    return files
