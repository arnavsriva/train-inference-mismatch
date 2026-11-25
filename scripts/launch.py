#!/usr/bin/env python
"""Launch one run from one YAML in configs/runs/.

    python scripts/launch.py --config configs/runs/<run_id>.yaml [--dry-run]

What it does:
  1. resolves base + model + condition + run into verl overrides (src/mismatch_rl/runconfig.py);
  2. writes run_meta.json: git commit, config hash, platform, GPU, library versions;
  3. prepares the dataset and the model snapshot at their pinned revisions;
  4. runs `python -m mismatch_rl.train` (verl's GRPO trainer plus the mismatch hook);
  5. checks that every step logged every required metric. If not, the run has failed.

Outputs go to $RESULTS_DIR/raw/<run_id>/ (default: results/raw/<run_id>/). Re-running the
same command resumes from the latest checkpoint.

Local and Colab single-GPU runs only. Modal launches are separate and need
scripts/modal_budget.py to approve the cost first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import runconfig  # noqa: E402
from mismatch_rl.pins import installed_version, read_pins  # noqa: E402

EXTRA_VERSIONS = ("numpy", "tokenizers", "huggingface-hub", "accelerate", "ray", "flashinfer-python", "triton", "tensordict")


def sh(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict:
    commit = sh("git", "rev-parse", "HEAD")
    status = sh("git", "status", "--porcelain")
    diff = sh("git", "diff", "HEAD") if commit else None
    return {
        "commit": commit,
        "dirty": bool(status) if commit else None,
        # Identifies uncommitted changes to tracked files, when there are any.
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "untracked_or_modified": status.splitlines() if status else [],
    }


def gpu_info() -> list[dict]:
    rows = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    gpus = []
    for row in (rows or "").splitlines():
        name, memory, driver = (x.strip() for x in row.split(","))
        gpus.append({"name": name, "memory_total": memory, "driver_version": driver})
    return gpus


def toolchain() -> dict:
    """Compilers vLLM's sampler kernels are built with at engine start (DECISIONS.md Q5)."""
    nvcc = sh("nvcc", "--version")
    gcc = sh("gcc", "--version")
    return {
        "nvcc": nvcc.splitlines()[-1] if nvcc else None,
        "gcc": gcc.splitlines()[0] if gcc else None,
        "ninja": sh("ninja", "--version"),
    }


def library_versions() -> tuple[dict, list[dict]]:
    pins = read_pins()
    versions = {name: installed_version(name) for name in list(pins) + list(EXTRA_VERSIONS)}
    mismatches = [{"package": n, "pinned": v, "installed": versions[n]} for n, v in pins.items() if versions[n] != v]
    return versions, mismatches


def child_env(run_dir: Path, run_id: str, hist_freq: int) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH")]))
    # Tools installed next to the interpreter (ninja) must be on PATH for vLLM (DECISIONS.md D-007).
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MISMATCH_RUN_DIR"] = str(run_dir)
    env["MISMATCH_RUN_ID"] = run_id
    env["MISMATCH_HIST_FREQ"] = str(hist_freq)
    env.setdefault("WANDB_DIR", str(run_dir))
    if "WANDB_API_KEY" not in env and "WANDB_MODE" not in env:
        # No credentials: log to disk so the run does not stop at a login prompt. Sync later with `wandb sync`.
        env["WANDB_MODE"] = "offline"
    return env


def check_complete(run_dir: Path, total_steps: int) -> list[str]:
    """Problems with the run's metrics; empty if every step logged every required metric."""
    from mismatch_rl.runlog import METRICS_FILE, missing_required, read_metrics

    path = run_dir / METRICS_FILE
    if not path.exists():
        return [f"{path} does not exist"]
    train = {r["step"]: r for r in read_metrics(path) if r.get("kind") == "train"}
    problems = [f"step {s} was not logged" for s in range(1, total_steps + 1) if s not in train]
    for step, record in sorted(train.items()):
        # nan was written as null; a null headline metric counts as missing.
        present = {k: v for k, v in record.items() if v is not None}
        if missing := missing_required(present, is_val_step=False):
            problems.append(f"step {step} is missing {missing}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path, help="a YAML in configs/runs/")
    parser.add_argument("--dry-run", action="store_true", help="resolve and print, then stop")
    args = parser.parse_args()

    resolved = runconfig.resolve(args.config)
    run, model, task = resolved["run"], resolved["model"], resolved["task"]
    run_id = run["run_id"]
    results_dir = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve()
    data_dir = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()
    run_dir = results_dir / "raw" / run_id

    print(f"run        {run_id} ({run['phase']}, condition {resolved['condition']['id']}, model {model['id']}, seed {run['seed']})")
    print(f"config     {resolved['config_hash']}")
    print(f"run dir    {run_dir}")
    if args.dry_run:
        for line in runconfig.hydra_overrides(resolved["verl"]):
            print("  " + line)
        return 0

    versions, mismatches = library_versions()
    if mismatches:
        print(f"ERROR: installed packages differ from requirements.txt: {mismatches}")
        return 1
    gpus = gpu_info()
    if len(gpus) != 1:
        print(f"ERROR: expected exactly one GPU for a local/Colab run, found {len(gpus)}")
        return 1

    run_dir.mkdir(parents=True, exist_ok=True)
    launch_record = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git": git_info(),
        "platform": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "colab_release": os.environ.get("COLAB_RELEASE_TAG"),
        },
        "gpu": gpus,
        "toolchain": toolchain(),
        "library_versions": versions,
        "wandb_mode": os.environ.get("WANDB_MODE", "online" if "WANDB_API_KEY" in os.environ else "offline"),
    }
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["config_hash"] != resolved["config_hash"]:
            print(f"ERROR: {run_dir} holds a run with a different config hash ({meta['config_hash']}).")
            print("A run id is one configuration. Use a new run_id, or remove the old run directory.")
            return 1
        print(f"resuming   launch #{len(meta['launches']) + 1}")
    else:
        meta = {
            "run_id": run_id,
            "phase": run["phase"],
            "purpose": run.get("purpose"),
            "condition": resolved["condition"]["id"],
            "condition_fields": resolved["condition_fields"],
            "model": {k: model.get(k) for k in ("id", "hf_repo", "hf_revision")},
            "task": task,
            "seed": run["seed"],
            "total_steps": run["total_steps"],
            "hist_freq": run["hist_freq"],
            "config_hash": resolved["config_hash"],
            "verl_overrides": resolved["verl"],
            "launches": [],
        }
    meta["launches"].append(launch_record)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    from huggingface_hub import snapshot_download

    from mismatch_rl.data import prepare_gsm8k

    if task.get("name") != "gsm8k":
        print(f"ERROR: unknown task {task.get('name')!r}")
        return 1
    files = prepare_gsm8k(data_dir, task["dataset"], task["dataset_config"], task["dataset_revision"])
    model_path = snapshot_download(model["hf_repo"], revision=model["hf_revision"])

    overrides = runconfig.hydra_overrides(
        {
            **resolved["verl"],
            "actor_rollout_ref.model.path": model_path,
            "data.train_files": str(files["train"]),
            "data.val_files": str(files["test"]),
            "trainer.experiment_name": run_id,
            "trainer.default_local_dir": str(run_dir / "checkpoints"),
            "trainer.total_training_steps": run["total_steps"],
        }
    ) + [f"hydra.run.dir={run_dir / 'hydra'}"]
    command = [sys.executable, "-m", "mismatch_rl.train", *overrides]

    log_path = run_dir / "train.log"
    print(f"log        {log_path}")
    print("$ " + " ".join(command), flush=True)
    with open(log_path, "a") as log:
        log.write(f"\n===== launch {launch_record['started_utc']} =====\n$ {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=child_env(run_dir, run_id, run["hist_freq"]),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = process.wait()

    problems = check_complete(run_dir, run["total_steps"])
    if code != 0:
        print(f"FAILED: training exited with code {code}")
    for problem in problems[:20]:
        print(f"FAILED: {problem}")
    if code != 0 or problems:
        return code or 1
    print(f"OK: {run['total_steps']} steps, every required metric logged at every step. {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
