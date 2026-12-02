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
