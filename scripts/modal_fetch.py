#!/usr/bin/env python
"""Copy a Modal run's logs from the Volume into results/raw/<run_id>/ (checkpoints stay on the Volume).

    python scripts/modal_fetch.py <run_id> [--only metrics.jsonl]

The P8 evaluation runs on Modal and reads checkpoints on the Volume itself (D-082); its
records come home with `fetch_evals` (scripts/modal_sync.py --evals). `fetch_checkpoint`
(scripts/modal_sync.py --checkpoints) copies one checkpoint's model weights, for a check
on another machine.

Fetches run_meta.json, metrics.jsonl, train.log, histograms/, validation/, hydra/ and wandb/;
for a run launched more than once resume_checks.jsonl and val_resumed/ (D-052, D-055); and
modal_attempts.jsonl, the record of each container that ran it (D-059), and gpu_usage.jsonl
(D-071). Safe to run while the
run is still going: Modal commits the Volume every few seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from modal_launch import modal_command  # noqa: E402

VOLUME = "mismatch-rl"
# The last two exist only for a run that was launched more than once (D-052).
PARTS = (
    "run_meta.json", "metrics.jsonl", "train.log", "histograms", "validation", "hydra", "wandb",
    "resume_checks.jsonl", "val_resumed", "modal_attempts.jsonl", "gpu_usage.jsonl",
)  # fmt: skip
# The first two exist only for a run launched more than once; the third only for a run
# launched since D-059; the last only for a run launched since D-071.
OPTIONAL_PARTS = ("resume_checks.jsonl", "val_resumed", "modal_attempts.jsonl", "gpu_usage.jsonl")


def run_dir(run_id: str) -> Path:
    return Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve() / "raw" / run_id


def fetch(run_id: str, parts: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Copy a run's parts from the Volume. Returns the required parts that are not there (yet)."""
    dest = run_dir(run_id)
    dest.mkdir(parents=True, exist_ok=True)
    modal, missing = modal_command(), []
    for part in parts or PARTS:
        remote = f"results/raw/{run_id}/{part}"
        # A directory is downloaded into the destination under its own name.
        target = dest / part if "." in part else dest
        r = subprocess.run([*modal, "volume", "get", "--force", VOLUME, remote, str(target)], capture_output=True, text=True)
        if r.returncode != 0 and part not in OPTIONAL_PARTS:
            missing.append(part)
    return missing


# --- Checkpoints (P8, D-081) ----------------------------------------------------------------

_STEP_DIR = re.compile(r"^global_step_(\d+)$")
_MODEL_SHARD = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
LATEST_FILE = "latest_checkpointed_iteration.txt"
# What an evaluation needs of a checkpoint's actor/ folder besides the model shards. The
# optimizer state (as large again as the model, twice over) and the RNG state stay behind.
CHECKPOINT_CONFIG = "fsdp_config.json"
CHECKPOINT_HF_DIR = "huggingface"


class VolumeError(RuntimeError):
    pass


def volume_listing(remote: str) -> list[dict]:
    """`modal volume ls --json`: {"name", "type", "size"} for each entry of a folder on the Volume."""
    r = subprocess.run([*modal_command(), "volume", "ls", "--json", VOLUME, remote], capture_output=True, text=True)
    if r.returncode != 0:
        raise VolumeError(f"`modal volume ls {VOLUME} {remote}` failed: {(r.stderr or r.stdout).strip()[-300:]}")
    return [{"name": e["filename"].rstrip("/").split("/")[-1], "type": e["type"], "size": int(e.get("size") or 0)} for e in json.loads(r.stdout)]


def volume_get(remote: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([*modal_command(), "volume", "get", "--force", VOLUME, remote, str(target)], capture_output=True, text=True)
    if r.returncode != 0:
        raise VolumeError(f"`modal volume get {VOLUME} {remote}` failed: {(r.stderr or r.stdout).strip()[-300:]}")


def checkpoint_listing(run_id: str) -> tuple[list[int], int | None]:
    """The checkpoints a run kept on the Volume, and its latest complete one (verl's own record)."""
    remote = f"results/raw/{run_id}/checkpoints"
    entries = volume_listing(remote)
    steps = sorted(int(m.group(1)) for e in entries if e["type"] == "dir" and (m := _STEP_DIR.match(e["name"])))
    latest = None
    if any(e["name"] == LATEST_FILE for e in entries):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            volume_get(f"{remote}/{LATEST_FILE}", Path(tmp) / LATEST_FILE)
            text = (Path(tmp) / LATEST_FILE).read_text().strip()
        latest = int(text) if text.isdigit() else None
    return steps, latest


def model_shards(entries: list[dict]) -> list[dict]:
    """The model files of a checkpoint's actor/ folder: one per rank, all of one world size."""
    shards = [(int(m.group(1)), int(m.group(2)), e) for e in entries if (m := _MODEL_SHARD.match(e["name"]))]
    sizes = {world for world, _, _ in shards}
    if len(sizes) != 1:
        raise VolumeError(f"expected the model shards of one world size, found {sorted(e['name'] for _, _, e in shards) or 'none'}")
    world = sizes.pop()
    if sorted(rank for _, rank, _ in shards) != list(range(world)):
        raise VolumeError(f"a checkpoint of world size {world} needs ranks 0 to {world - 1}, found {sorted(e['name'] for _, _, e in shards)}")
    return [e for _, _, e in sorted(shards, key=lambda s: s[1])]


def fetch_checkpoint(run_id: str, step: int, dest: Path) -> Path:
    """Copy a checkpoint's model shards, FSDP config and tokenizer files into
    <dest>/<run_id>/global_step_<step>/actor and return that folder.

    A file already there at the Volume's size is not downloaded again; every file is
    checked against the Volume's size afterwards.
    """
    remote = f"results/raw/{run_id}/checkpoints/global_step_{step}/actor"
    entries = volume_listing(remote)
    names = {e["name"] for e in entries}
    if missing := [n for n in (CHECKPOINT_CONFIG, CHECKPOINT_HF_DIR) if n not in names]:
        raise VolumeError(f"{remote} has no {missing}")
    actor = Path(dest) / run_id / f"global_step_{step}" / "actor"
    actor.mkdir(parents=True, exist_ok=True)
    files = [*model_shards(entries), next(e for e in entries if e["name"] == CHECKPOINT_CONFIG)]
    for entry in files:
        target = actor / entry["name"]
        if not (target.exists() and target.stat().st_size == entry["size"]):
            volume_get(f"{remote}/{entry['name']}", target)
        if target.stat().st_size != entry["size"]:
            raise VolumeError(f"{target} is {target.stat().st_size} bytes; the Volume has {entry['size']}")
    hf_entries = [e for e in volume_listing(f"{remote}/{CHECKPOINT_HF_DIR}") if e["type"] == "file"]
    for entry in hf_entries:
        target = actor / CHECKPOINT_HF_DIR / entry["name"]
        if not (target.exists() and target.stat().st_size == entry["size"]):
            volume_get(f"{remote}/{CHECKPOINT_HF_DIR}/{entry['name']}", target)
        if target.stat().st_size != entry["size"]:
            raise VolumeError(f"{target} is {target.stat().st_size} bytes; the Volume has {entry['size']}")
    return actor


def fetch_evals(run_id: str) -> int:
    """Copy a run's P8 evaluation records (results/raw/<run_id>/evals/) from the Volume.
    Returns how many finished records are here afterwards; 0 if the run has none yet."""
    dest = run_dir(run_id)
    dest.mkdir(parents=True, exist_ok=True)
    # A directory is downloaded into the destination under its own name.
    r = subprocess.run([*modal_command(), "volume", "get", "--force", VOLUME, f"results/raw/{run_id}/evals", str(dest)], capture_output=True, text=True)
    if r.returncode != 0 and "No such file" not in (r.stderr + r.stdout) and "not found" not in (r.stderr + r.stdout).lower():
        raise VolumeError(f"`modal volume get {VOLUME} results/raw/{run_id}/evals` failed: {(r.stderr or r.stdout).strip()[-300:]}")
    return len(list((dest / "evals").glob("step_*/eval.json")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--only", nargs="+", choices=PARTS, help="fetch just these parts")
    args = parser.parse_args()

    missing = fetch(args.run_id, args.only)
    print(f"fetched into {run_dir(args.run_id)}" + (f"; not on the Volume (yet): {missing}" if missing else ""))
    return 0 if "metrics.jsonl" not in missing else 1


if __name__ == "__main__":
    sys.exit(main())
