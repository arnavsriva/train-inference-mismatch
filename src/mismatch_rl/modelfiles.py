"""Check that a downloaded model is all there before a GPU is spent on loading it (D-073).

scripts/launch.py downloads the model into the Hugging Face cache and hands verl the path
of the snapshot. If a weights file of that snapshot cannot be read (a link whose target is
gone, an empty or cut-off file), verl fails minutes later, inside a Ray worker, with an
error that does not say which file or why. `fetch` checks the snapshot first, prints what
is wrong with it, and downloads a plain copy outside the cache once before giving up.

Standard library only; huggingface_hub is imported where it is used.
"""

from __future__ import annotations

import json
import os
import struct
import time
from collections.abc import Callable
from pathlib import Path

CONFIG_FILE = "config.json"
SHARD_INDEX = "model.safetensors.index.json"
SINGLE_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
MAX_HEADER_BYTES = 100_000_000  # the limit of the safetensors format


class ModelFilesError(RuntimeError):
    pass


def listing(path: str | os.PathLike) -> list[str]:
    """One line per entry of a model folder: its name, what a link points to, its size."""
    path = Path(path)
    if not path.is_dir():
        return [f"{path} is not a folder"]
    lines = []
    for entry in sorted(path.iterdir()):
        link = f" -> {os.readlink(entry)}" if entry.is_symlink() else ""
        if entry.is_dir():
            size = "folder"
        elif entry.exists():
            size = f"{entry.stat().st_size:,} bytes"
        else:
            size = "TARGET MISSING" if link else "MISSING"
        lines.append(f"{entry.name}{link}: {size}")
    return lines or [f"{path} is empty"]


def safetensors_problem(file: Path) -> str | None:
    """What is wrong with a .safetensors file, from its header: the file must be as long as
    the header says its tensors are. A file that was cut off is caught here, not by torch."""
    size = file.stat().st_size
    with open(file, "rb") as handle:
        head = handle.read(8)
        if len(head) < 8:
            return f"{file.name} has {size} bytes: too short to be a safetensors file"
        (header_bytes,) = struct.unpack("<Q", head)
        if header_bytes > min(MAX_HEADER_BYTES, size - 8):
            return f"{file.name} does not start with a safetensors header"
        try:
            header = json.loads(handle.read(header_bytes))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return f"{file.name} does not start with a safetensors header"
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    expected = 8 + header_bytes + max(ends, default=0)
    if size != expected:
        return f"{file.name} has {size:,} bytes; its header describes {expected:,}"
    return None


def weight_files(path: Path) -> list[str] | None:
    """The weights files a model folder must hold, or None if it names none."""
    index = path / SHARD_INDEX
    if index.is_file():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    for name in SINGLE_WEIGHTS:
        if os.path.lexists(path / name):
            return [name]
    return None


def problems(path: str | os.PathLike) -> list[str]:
    """What stops a model folder from being loaded; empty if nothing does."""
    path = Path(path)
    if not path.is_dir():
        return [f"{path} is not a folder"]
    found = [f"{entry.name} is a link to a file that is not there" for entry in sorted(path.iterdir()) if entry.is_symlink() and not entry.exists()]
    if not os.path.lexists(path / CONFIG_FILE):
        found.append(f"no {CONFIG_FILE}")
    try:
        needed = weight_files(path)
    except (OSError, ValueError, KeyError) as error:
        return found + [f"{SHARD_INDEX} cannot be read: {error!r}"]
    if needed is None:
        return found + [f"no weights file: none of {list(SINGLE_WEIGHTS)} and no {SHARD_INDEX}"]
    for name in needed:
        file = path / name
        if os.path.lexists(file) and not file.exists():
            continue  # a link without its target: already listed
        try:
            if not file.is_file():
                found.append(f"{name} is missing")
            elif file.stat().st_size == 0:
                found.append(f"{name} is empty")
            elif name.endswith(".safetensors") and (problem := safetensors_problem(file)):
                found.append(problem)
        except OSError as error:
            found.append(f"{name} cannot be read: {error!r}")
    return found


DOWNLOAD_TRIES = 5
DOWNLOAD_WAIT_SECONDS = 20.0


def patient(download: Callable, out: Callable = print, tries: int = DOWNLOAD_TRIES, wait: float = DOWNLOAD_WAIT_SECONDS, sleep: Callable = time.sleep) -> Callable:
    """`download`, tried again when it fails. A download can fail for a moment's reason (the
    server dropped a connection: OBSERVATIONS.md O-082, where that ended a launch on four
    H100s before it had loaded anything). The files already fetched are kept by the hub
    client, so a new try carries on from them. After `tries` failures the last error is
    raised as a ModelFilesError, which the launcher reports and stops on."""

    def tried(*args, **kwargs):
        for attempt in range(1, tries + 1):
            try:
                return download(*args, **kwargs)
            except Exception as error:  # noqa: BLE001  network errors come in many types
                out(f"model      download failed (try {attempt} of {tries}): {type(error).__name__}: {error}")
                if attempt == tries:
                    raise ModelFilesError(f"the model could not be downloaded in {tries} tries; the last error: {type(error).__name__}: {error}") from error
                sleep(wait)

    return tried


def fetch(repo: str, revision: str, fallback_dir: str | os.PathLike, download: Callable | None = None, out: Callable = print) -> str:
    """The path of a complete copy of `repo` at `revision`: the Hugging Face cache's if it
    is usable, otherwise a plain copy downloaded under `fallback_dir`. Raises ModelFilesError
    if that copy is not usable either, or if the download keeps failing."""
    if download is None:
        from huggingface_hub import snapshot_download

        download = patient(snapshot_download, out)
    path = Path(download(repo, revision=revision))
    found = problems(path)
    if not found:
        return str(path)
    out(f"model      the cached copy cannot be used: {'; '.join(found)}")
    out(f"           {path}")
    for line in listing(path):
        out(f"             {line}")
    plain = Path(fallback_dir) / f"{repo.replace('/', '--')}--{revision[:12]}"
    out(f"model      downloading a plain copy outside the cache: {plain}")
    path = Path(download(repo, revision=revision, local_dir=str(plain)))
    if found := problems(path):
        raise ModelFilesError(f"{repo} at {revision} cannot be used after two downloads: {'; '.join(found)}. Files in {path}: {listing(path)}")
    out("model      the plain copy is complete")
    return str(path)
