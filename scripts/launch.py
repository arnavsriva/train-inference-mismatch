#!/usr/bin/env python
"""Launch one run from one YAML in configs/runs/.

    python scripts/launch.py --config configs/runs/<run_id>.yaml [--dry-run]

What it does:
  1. resolves base + model + condition + run into verl overrides (src/mismatch_rl/runconfig.py);
  2. refuses a grid run on anything but an A100, unless the run YAML sets allow_gpu (D-019),
     refuses a condition that names a GPU requirement (C3: Hopper) on any other GPU (D-034),
     and refuses a machine that does not have exactly the run's number of GPUs (D-069);
  3. writes run_meta.json: git commit, config hash, platform, GPU, library versions;
  4. prepares the dataset and the model snapshot at their pinned revisions;
  5. runs `python -m mismatch_rl.train` (verl's GRPO trainer plus the mismatch hook), and
     samples GPU utilisation into gpu_usage.jsonl while it runs (D-071);
  6. checks that every step logged every required metric and every validation saved its
     per-problem results. If not, the run has failed.

A smoke test whose run file sets `stop_after_step` (D-072) is stopped by this script once
that step is checkpointed and started again by it; the second launch resumes, and step 6
also requires the resume check of that step to have passed.

Outputs go to $RESULTS_DIR/raw/<run_id>/ (default: results/raw/<run_id>/). Re-running the
same command resumes from the latest checkpoint.

This script runs on the machine with the GPU. For Modal, scripts/modal_launch.py asks
scripts/modal_budget.py to approve the cost and then runs this script inside a container.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
# Secrets come only from environment variables (CLAUDE.md). On a local machine .env supplies
# WANDB_API_KEY; on Colab and Modal there is no .env and this does nothing, and a variable
# that is already set (a Colab or Modal secret) is never overridden. Nothing here reads,
# prints or stores a secret's value.
load_dotenv(REPO_ROOT / ".env", override=False)
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import gpu_usage, modelfiles, runconfig, selfstop  # noqa: E402
from mismatch_rl.pins import installed_version, read_pins  # noqa: E402
from mismatch_rl.provenance import git_info  # noqa: E402

EXTRA_VERSIONS = ("numpy", "tokenizers", "huggingface-hub", "accelerate", "ray", "flashinfer-python", "triton", "tensordict")


def sh(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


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


def wandb_mode() -> str:
    """How wandb will start: WANDB_MODE if set, else online with a key and offline without one."""
    return os.environ.get("WANDB_MODE") or ("online" if os.environ.get("WANDB_API_KEY") else "offline")


def unsynced_wandb_dirs(run_dir: Path) -> list[Path]:
    """Offline wandb segments of this run that have not been uploaded yet."""
    segments = sorted((run_dir / "wandb").glob("offline-run-*"))
    return [d for d in segments if not any(d.glob("*.synced"))]


def child_env(run_dir: Path, run_id: str, hist_freq: int, wandb: dict, launch: int = 1) -> dict:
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
    env["MISMATCH_LAUNCH"] = str(launch)  # names the resume check of a later launch (D-052)
    # wandb (DECISIONS.md D-015). verl passes project and name itself (trainer.project_name,
    # trainer.experiment_name = run_id); group, tags and the run id go through the environment.
    # The wandb run id is the run id, so a relaunch after a disconnect continues the same
    # wandb run instead of starting a second one.
    env.setdefault("WANDB_DIR", str(run_dir))
    env["WANDB_RUN_GROUP"] = wandb["group"]
    env["WANDB_TAGS"] = ",".join(wandb["tags"])
    env["WANDB_RUN_ID"] = run_id
    env["WANDB_RESUME"] = "allow"
    env["WANDB_SILENT"] = "true"
    # No key: log to disk so the run does not stop at a login prompt. A key that does not
    # work is handled inside the training process (src/mismatch_rl/wandb_guard.py).
    env["WANDB_MODE"] = wandb_mode()
    return env


def check_complete(run_dir: Path, total_steps: int, val_steps: list[int]) -> list[str]:
    """Problems with the run's logs; empty if every step logged every required metric and
    every validation step saved its per-problem results."""
    from mismatch_rl.runlog import METRICS_FILE, VALIDATION_DIR, missing_required, missing_validation_dumps, read_metrics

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
    for step in missing_validation_dumps(run_dir, val_steps):
        problems.append(f"validation at step {step} left no per-problem file in {run_dir / VALIDATION_DIR}")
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
    print(f"wandb      {wandb_mode()}: project {resolved['verl']['trainer.project_name']}, name {run_id}, "
          f"group {resolved['wandb']['group']}, tags {resolved['wandb']['tags']}")  # fmt: skip
    print(f"gpu rule   {runconfig.required_gpu(run) or 'any GPU (smoke test)'}")
    if runconfig.is_reduced(run):
        print("SMOKE ONLY reduced configuration, not its model's: it checks that the code runs. Its speed and memory")
        print("           say nothing about a real run and go into no projection (DECISIONS.md D-072).")
        for key, value in (run.get(runconfig.SMOKE_OVERRIDES) or {}).items():
            print(f"           {key} = {value}")
    if resolved["condition"].get("requires_gpu"):
        print(f"           condition {resolved['condition']['id']} runs only on {resolved['condition']['requires_gpu']}")
    if args.dry_run:
        for line in runconfig.hydra_overrides(resolved["verl"]):
            print("  " + line)
        return 0

    # Imported here, not at the top: runlog needs torch, and a dry run must work without it.
    from mismatch_rl.runlog import VALIDATION_DIR, validation_steps

    versions, mismatches = library_versions()
    if mismatches:
        print(f"ERROR: installed packages differ from requirements.txt: {mismatches}")
        return 1
    gpus = gpu_info()
    # The run's own number of GPUs, no more and no fewer: with more, verl would leave the
    # rest idle and they would still be paid for.
    wanted = runconfig.gpu_count(resolved["verl"])
    if len(gpus) != wanted:
        print(f"ERROR: {run_id} runs on {wanted} GPU(s) ({runconfig.N_GPUS_KEY}); this machine has {len(gpus)}")
        return 1
    for gpu in gpus:
        if problem := runconfig.gpu_problem(run, gpu["name"], resolved["condition"]):
            print(f"ERROR: {problem}")
            return 1
    print(f"gpu        {len(gpus)} x {gpus[0]['name']}, {gpus[0]['memory_total']}" if len(gpus) > 1 else f"gpu        {gpus[0]['name']}, {gpus[0]['memory_total']}")
    if runconfig.required_gpu(run) == runconfig.GRID_GPU and "80GB" not in gpus[0]["name"]:
        print("           note: grid runs prefer the A100 80GB; the 40GB is for when the 80GB is unavailable (D-019)")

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
            # Set inside a Modal container (modal/app.py); None elsewhere.
            "modal": {k: os.environ.get(k) for k in ("MODAL_TASK_ID", "MODAL_IMAGE_ID", "MODAL_REGION", "MODAL_CLOUD_PROVIDER")}
            if os.environ.get("MODAL_TASK_ID")
            else None,
        },
        "gpu": gpus,
        "toolchain": toolchain(),
        "library_versions": versions,
        "wandb_mode": wandb_mode(),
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
            "wandb": {"project": resolved["verl"]["trainer.project_name"], **resolved["wandb"]},
            "launches": [],
        }
    meta["launches"].append(launch_record)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    from mismatch_rl.data import prepare_gsm8k, prepare_math, prepare_val_subset

    if task["name"] == "math":
        files = prepare_math(data_dir, task)
        val_file = files["test"]
    else:
        files = prepare_gsm8k(data_dir, task["dataset"], task["dataset_config"], task["dataset_revision"])
        val_file = prepare_val_subset(files, REPO_ROOT / task["val_ids"]) if task.get("val_ids") else files["test"]
    print(f"train set  {files['train']}")
    print(f"val set    {val_file}")
    # A snapshot with an unreadable weights file fails here, with the file named, and not
    # minutes later inside a Ray worker (D-073).
    try:
        model_path = modelfiles.fetch(model["hf_repo"], model["hf_revision"], data_dir / "models")
    except modelfiles.ModelFilesError as error:
        print(f"ERROR: {error}")
        return 1

    overrides = runconfig.hydra_overrides(
        {
            **resolved["verl"],
            "actor_rollout_ref.model.path": model_path,
            "data.train_files": str(files["train"]),
            "data.val_files": str(val_file),
            "trainer.experiment_name": run_id,
            "trainer.default_local_dir": str(run_dir / "checkpoints"),
            "trainer.total_training_steps": run["total_steps"],
            # verl writes every validation problem's prompt, answer and score here, one file
            # per validation step. The bootstrap resamples validation problems (D-021).
            "trainer.validation_data_dir": str(run_dir / VALIDATION_DIR),
        }
    ) + [f"hydra.run.dir={run_dir / 'hydra'}"]
    command = [sys.executable, "-m", "mismatch_rl.train", *overrides]
    # A smoke test's resume test (D-072): this launch stops itself after that step.
    stop_after = selfstop.wanted(run, run_dir)
    stopped = threading.Event()

    log_path = run_dir / "train.log"
    print(f"log        {log_path}")
    print("$ " + " ".join(command), flush=True)
    # GPU utilisation every 15 s, beside the run's logs (D-071): a measurement of the machine.
    with open(log_path, "a") as log, gpu_usage.Sampler(run_dir / gpu_usage.USAGE_FILE):
        log.write(f"\n===== launch {launch_record['started_utc']} =====\n$ {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=child_env(run_dir, run_id, run["hist_freq"], resolved["wandb"], launch=len(meta["launches"])),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=stop_after is not None,  # so that it can be stopped with all it started
        )
        if stop_after is not None:

            def watch() -> None:
                while process.poll() is None:
                    if selfstop.reached(run_dir, stop_after):
                        stopped.set()
                        selfstop.stop_group(process)
                        return
                    stopped.wait(2.0)

            print(f"resume test: this launch stops itself once step {stop_after} is checkpointed, then the run starts again", flush=True)
            threading.Thread(target=watch, daemon=True).start()
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = process.wait()

    if stopped.is_set():
        print(f"resume test: stopped after step {stop_after}; starting the run again to resume from its checkpoint", flush=True)
        os.execv(sys.executable, [sys.executable, *sys.argv])

    if pending := unsynced_wandb_dirs(run_dir):
        print(f"wandb      {len(pending)} offline segment(s) not uploaded yet; upload with:")
        print(f"           python scripts/wandb_sync.py {run_id}")
    val_steps = validation_steps(
        run["total_steps"], resolved["verl"]["trainer.test_freq"], bool(resolved["verl"].get("trainer.val_before_train", True))
    )
    problems = check_complete(run_dir, run["total_steps"], val_steps)
    if code == 0:
        problems += selfstop.resume_problems(run, run_dir, launches=len(meta["launches"]))
    if code != 0:
        print(f"FAILED: training exited with code {code}")
    for problem in problems[:20]:
        print(f"FAILED: {problem}")
    if code != 0 or problems:
        return code or 1
    print(f"OK: {run['total_steps']} steps, every required metric logged at every step, "
          f"{len(val_steps)} validations saved per problem. {run_dir}")  # fmt: skip
    if "stop_after_step" in run:
        print(f"OK: resume test: stopped after step {run['stop_after_step']}, resumed from its checkpoint with the model and "
              f"the optimizer restored; {selfstop.resume_line(selfstop.resume_check(run, run_dir))}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
