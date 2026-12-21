"""The fixed validation subset (DECISIONS.md D-025) is cut from the prepared test split."""

from __future__ import annotations

import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from mismatch_rl import data  # noqa: E402


def fake_split(tmp_path, n_rows=20, revision="r1"):
    files = data.gsm8k_files(tmp_path)
    files["test"].parent.mkdir(parents=True)
    rows = [{"data_source": "openai/gsm8k", "prompt": f"q{i}", "extra_info": {"index": i, "split": "test"}} for i in range(n_rows)]
    pd.DataFrame(rows).to_parquet(files["test"])
    files["meta"].write_text(json.dumps({"revision": revision, "rows": {"train": 0, "test": n_rows}}))
    return files


def ids_file(tmp_path, ids, revision="r1", split_rows=20):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({"revision": revision, "split_rows": split_rows, "n": len(ids), "ids": ids}))
    return path


def test_subset_holds_exactly_the_listed_problems(tmp_path):
    files = fake_split(tmp_path)
    out = data.prepare_val_subset(files, ids_file(tmp_path, [1, 5, 19]))
    subset = pd.read_parquet(out)
    assert sorted(int(e["index"]) for e in subset["extra_info"]) == [1, 5, 19]
    assert out.name.startswith("test_val3_") and data.prepare_val_subset(files, tmp_path / "ids.json") == out


def test_subset_refuses_ids_from_another_split(tmp_path):
    files = fake_split(tmp_path)
    with pytest.raises(ValueError, match="revision"):
        data.prepare_val_subset(files, ids_file(tmp_path, [1], revision="r2"))
    with pytest.raises(ValueError, match="test rows"):
        data.prepare_val_subset(files, ids_file(tmp_path, [1], split_rows=1319))
    with pytest.raises(ValueError, match="expected 2 problems"):
        data.prepare_val_subset(files, ids_file(tmp_path, [1, 25]))


# --- MATH (D-069) ---

MATH_TRAIN = [
    {"problem": "Easy one?", "level": "Level 1", "type": "Algebra", "solution": "It is $\\boxed{1}$."},
    {"problem": "Find $x$.", "level": "Level 3", "type": "Algebra", "solution": "First $\\boxed{9}$ is wrong, so $x=\\boxed{\\frac{1}{2}}$."},
    {"problem": "Unrated.", "level": "Level ?", "type": "Geometry", "solution": "$\\boxed{2}$"},
    {"problem": "Which way?", "level": "Level 5", "type": "Geometry", "solution": "It points $\\boxed{\\text{east}}$."},
]
MATH_500 = [
    {"problem": f"Problem {i}?", "solution": f"So $\\boxed{{{i}}}$.", "answer": str(i), "subject": "Algebra", "level": 1 + i % 5, "unique_id": f"test/algebra/{i}.json"}
    for i in range(500)
]
MATH_TASK = {
    "name": "math", "dataset": "org/math", "dataset_revision": "r1", "train_levels": [3, 4, 5],
    "val_dataset": "org/math-500", "val_dataset_revision": "r2",
}  # fmt: skip


def test_math_training_rows_are_the_chosen_levels_with_the_boxed_reference():
    rows = data.math_train_rows(MATH_TRAIN, "org/math", [3, 4, 5])
    assert [r["extra_info"]["index"] for r in rows] == [1, 3]  # the row in the whole train split
    first = rows[0]
    assert first["prompt"] == [{"role": "user", "content": "Find $x$. " + data.MATH_INSTRUCTION}]
    assert first["reward_model"] == {"style": "rule", "ground_truth": "\\boxed{\\frac{1}{2}}"}  # the last box, as written
    assert (first["data_source"], first["extra_info"]["level"], first["extra_info"]["subject"]) == ("org/math", 3, "Algebra")
    assert rows[1]["reward_model"]["ground_truth"] == "\\boxed{\\text{east}}"
    assert data.MATH_INSTRUCTION.endswith("within \\boxed{}.")
    # A problem whose reference box is empty can never be rewarded: left out.
    empty = MATH_TRAIN + [{"problem": "How many?", "level": "Level 5", "type": "Number Theory", "solution": "So there are $\\boxed{}$ primes."}]
    assert data.math_train_rows(empty, "org/math", [3, 4, 5]) == rows
    assert data.math_level("Level ?") is None and data.math_level(4) == 4
    assert data.math_ground_truth("so $x=\\boxed 2$.") == "\\boxed{2}"  # two training solutions have no braces
    with pytest.raises(ValueError, match="no .boxed"):
        data.math_ground_truth("The answer is 5.")


def test_math_500_rows_keep_every_problem_in_order():
    rows = data.math500_rows(MATH_500, "org/math-500")
    assert len(rows) == 500 and [r["extra_info"]["index"] for r in rows] == list(range(500))
    assert rows[7]["reward_model"]["ground_truth"] == "\\boxed{7}" and rows[7]["extra_info"]["unique_id"] == "test/algebra/7.json"
    assert rows[7]["extra_info"]["split"] == "test" and rows[7]["prompt"][0]["content"] == "Problem 7? " + data.MATH_INSTRUCTION


def fake_hub(tmp_path, monkeypatch, train=MATH_TRAIN, val=MATH_500):
    """Stand-ins for the two dataset files, and a count of how often they are fetched."""
    import huggingface_hub

    source = tmp_path / "hub"
    source.mkdir(exist_ok=True)
    pd.DataFrame(train).to_parquet(source / "train.parquet")
    (source / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val))
    calls = []

    def download(repo, filename, repo_type=None, revision=None):
        calls.append((repo, filename, repo_type, revision))
        return str(source / ("train.parquet" if filename == data.MATH_TRAIN_FILE else "test.jsonl"))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return calls


def test_prepare_math_writes_both_files_at_the_pinned_revisions(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    calls = fake_hub(tmp_path, monkeypatch)
    files = data.prepare_math(tmp_path / "data", MATH_TASK)
    assert calls == [("org/math", data.MATH_TRAIN_FILE, "dataset", "r1"), ("org/math-500", data.MATH500_FILE, "dataset", "r2")]
    train, val = pd.read_parquet(files["train"]), pd.read_parquet(files["test"])
    assert len(train) == 2 and len(val) == 500 and files["test"].name == "math500.parquet"
    assert train.iloc[0]["reward_model"]["ground_truth"] == "\\boxed{\\frac{1}{2}}" and train.iloc[0]["prompt"][0]["role"] == "user"
    assert json.loads(files["meta"].read_text())["rows"] == {"train": 2, "test": 500}
    # A second call for the same task reads nothing again; another choice of levels rebuilds.
    assert data.prepare_math(tmp_path / "data", MATH_TASK) == files and len(calls) == 2
    data.prepare_math(tmp_path / "data", MATH_TASK | {"train_levels": [5]})
    assert len(calls) == 4 and len(pd.read_parquet(files["train"])) == 1


def test_prepare_math_refuses_a_validation_problem_in_the_training_set(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    leaked = MATH_TRAIN + [{"problem": "Problem  3?", "level": "Level 4", "type": "Algebra", "solution": "$\\boxed{3}$"}]
    fake_hub(tmp_path, monkeypatch, train=leaked)
    with pytest.raises(ValueError, match="1 validation problems are also training problems"):
        data.prepare_math(tmp_path / "data", MATH_TASK)
    fake_hub(tmp_path, monkeypatch, val=MATH_500[:499])
    with pytest.raises(ValueError, match="499 problems, not 500"):
        data.prepare_math(tmp_path / "data", MATH_TASK)
