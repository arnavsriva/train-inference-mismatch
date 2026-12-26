"""A downloaded model is checked before a GPU is spent on loading it (D-073)."""

from __future__ import annotations

import json
import struct

import pytest

from mismatch_rl import modelfiles

REPO, REVISION = "Org/Model-1.5B", "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"


def safetensors(n_bytes=64):
    header = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [n_bytes // 4], "data_offsets": [0, n_bytes]}}).encode()
    return struct.pack("<Q", len(header)) + header + bytes(n_bytes)


def cached_model(root, weights=True):
    """A snapshot as the Hugging Face cache lays it out: links into a folder of blobs."""
    blobs, snapshot = root / "blobs", root / "snapshots" / REVISION
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    files = {"config.json": b"{}", "tokenizer.json": b"{}", "model.safetensors": safetensors()}
    for name, content in files.items():
        if weights or name != "model.safetensors":
            (blobs / name).write_bytes(content)
        (snapshot / name).symlink_to(f"../../blobs/{name}")
    return snapshot


def test_a_complete_model_has_no_problems(tmp_path):
    assert modelfiles.problems(cached_model(tmp_path)) == []
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text("{}")
    (plain / "pytorch_model.bin").write_bytes(b"weights")
    assert modelfiles.problems(plain) == []


def test_the_failure_seen_on_colab_is_named(tmp_path):
    # O-065: the weights file was in the snapshot's listing and its content was not there.
    snapshot = cached_model(tmp_path, weights=False)
    assert modelfiles.problems(snapshot) == ["model.safetensors is a link to a file that is not there"]
    assert "model.safetensors -> ../../blobs/model.safetensors: TARGET MISSING" in modelfiles.listing(snapshot)
    assert "config.json -> ../../blobs/config.json: 2 bytes" in modelfiles.listing(snapshot)


def test_missing_empty_and_cut_off_weights_are_problems(tmp_path):
    assert modelfiles.problems(tmp_path / "nowhere") == [f"{tmp_path / 'nowhere'} is not a folder"]
    (tmp_path / "config.json").write_text("{}")
    assert "no weights file" in modelfiles.problems(tmp_path)[0]
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    assert modelfiles.problems(tmp_path) == ["model.safetensors is empty"]
    whole = safetensors()
    weights.write_bytes(whole[:-10])
    assert modelfiles.problems(tmp_path) == [f"model.safetensors has {len(whole) - 10:,} bytes; its header describes {len(whole):,}"]
    weights.write_bytes(b"not a model at all, just text")
    assert modelfiles.problems(tmp_path) == ["model.safetensors does not start with a safetensors header"]
    weights.write_bytes(whole)
    assert modelfiles.problems(tmp_path) == []
    (tmp_path / "config.json").unlink()
    assert modelfiles.problems(tmp_path) == ["no config.json"]


def test_every_shard_of_a_larger_model_is_checked(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    (tmp_path / modelfiles.SHARD_INDEX).write_text(json.dumps({"weight_map": {"a": shards[0], "b": shards[0], "c": shards[1]}}))
    (tmp_path / shards[0]).write_bytes(safetensors())
    assert modelfiles.problems(tmp_path) == [f"{shards[1]} is missing"]
    (tmp_path / shards[1]).write_bytes(safetensors())
    assert modelfiles.problems(tmp_path) == []


def downloader(tmp_path, cache_ok, plain_ok):
    calls = []

    def download(repo, revision, local_dir=None):
        calls.append(local_dir)
        if local_dir is None:
            return str(cached_model(tmp_path / "cache", weights=cache_ok))
        folder = tmp_path / "made" / local_dir.rsplit("/", 1)[-1]
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        if plain_ok:
            (folder / "model.safetensors").write_bytes(safetensors())
        return str(folder)

    return download, calls


def test_a_usable_cache_is_used_as_it_is(tmp_path):
    download, calls = downloader(tmp_path, cache_ok=True, plain_ok=True)
    said = []
    path = modelfiles.fetch(REPO, REVISION, tmp_path / "models", download=download, out=said.append)
    assert path.endswith(f"snapshots/{REVISION}") and calls == [None] and said == []


def test_an_unusable_cache_is_reported_and_a_plain_copy_is_downloaded_once(tmp_path):
    download, calls = downloader(tmp_path, cache_ok=False, plain_ok=True)
    said = []
    path = modelfiles.fetch(REPO, REVISION, tmp_path / "models", download=download, out=said.append)
    plain = str(tmp_path / "models" / "Org--Model-1.5B--4a83ca6e4526")
    assert calls == [None, plain] and path.endswith("Org--Model-1.5B--4a83ca6e4526")
    text = "\n".join(said)
    assert "the cached copy cannot be used: model.safetensors is a link to a file that is not there" in text
    assert "TARGET MISSING" in text and plain in text and "the plain copy is complete" in text

    download, calls = downloader(tmp_path / "again", cache_ok=False, plain_ok=False)
    with pytest.raises(modelfiles.ModelFilesError, match="cannot be used after two downloads: no weights file"):
        modelfiles.fetch(REPO, REVISION, tmp_path / "models2", download=download, out=said.append)
    assert len(calls) == 2


# --- A download that fails for a moment is tried again (D-087, O-082) ---


def test_a_download_that_fails_for_a_moment_is_tried_again_and_one_that_keeps_failing_stops_the_launch():
    import pytest

    from mismatch_rl import modelfiles

    calls, lines, waits = [], [], []

    def flaky(repo, revision=None):
        calls.append(repo)
        if len(calls) < 3:
            raise ConnectionError("Server disconnected without sending a response.")
        return f"/cache/{repo}/{revision}"

    download = modelfiles.patient(flaky, out=lines.append, tries=5, wait=7, sleep=waits.append)
    assert download("Qwen/x", revision="abc") == "/cache/Qwen/x/abc"
    assert len(calls) == 3 and waits == [7, 7] and len(lines) == 2 and "try 2 of 5" in lines[1] and "ConnectionError" in lines[0]

    def dead(repo, revision=None):
        raise TimeoutError("no answer")

    waits.clear()
    with pytest.raises(modelfiles.ModelFilesError, match="could not be downloaded in 3 tries.*TimeoutError: no answer"):
        modelfiles.patient(dead, out=lines.append, tries=3, wait=1, sleep=waits.append)("Qwen/x", revision="abc")
    assert waits == [1, 1]  # no wait after the last try
