#!/usr/bin/env python
"""P8: evaluate saved checkpoints independently of training, with vLLM on one GPU (D-081, D-082).

    python scripts/eval_ckpt.py --plan [--job <job>]         # which checkpoints, which are done
    python scripts/eval_ckpt.py --job <job>                  # in a Modal container: evaluate a job's checkpoints
    python scripts/eval_ckpt.py --run-id <run_id> --step <N> # in a Modal container: one checkpoint

One checkpoint: read its model shards from the Modal Volume, merge the trainer's shards
into a Hugging Face model in BF16 (verl's own merger, `python -m verl.model_merger`), load
it in vLLM, answer MATH-500, the GSM8K validation subset and AIME 2024 greedily and with
four samples at temperature 0.6, grade with math-verify (mismatch_rl.reward), and write
results/raw/<run_id>/evals/step_<N>/ on the Volume. scripts/modal_sync.py --evals brings
the records home and scripts/build_evals.py turns them into results/evals.parquet.

The engine is the same for every checkpoint of every condition: the pinned vLLM, BF16, no
quantisation, one GPU (configs/eval.yaml, D-066). So the evaluation adds no difference
between conditions of its own; only the weights differ.

Where it runs (D-082, the user: "use modal directly leave colab"): in a Modal container
started by `scripts/modal_launch.py --eval-job <job>`, which gets the cost approved first.
Anywhere else this refuses all but --plan. The container has the Volume mounted, so a
checkpoint is read where the run wrote it and nothing is downloaded; this script never
writes to or deletes anything under a run's checkpoints/.

A job (configs/eval_jobs.yaml) names grid runs. Of each: every 100th checkpoint and the
last one (configs/eval.yaml). A checkpoint with a record under results/raw/ or rows in
results/evals.parquet, under the present configs/eval.yaml, is skipped, so a job that
was stopped is launched again and carries on. Each checkpoint runs in its own process,
so the GPU is free again before the next. A job stops at its first failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mismatch_rl import evalplan, runconfig  # noqa: E402
from mismatch_rl.pins import installed_version, read_pins  # noqa: E402
from mismatch_rl.provenance import git_info  # noqa: E402

VERSIONS = ("vllm", "verl", "torch", "transformers", "math-verify", "datasets", "numpy", "tokenizers", "huggingface-hub")
MAX_TOKENS_KEY = "data.max_response_length"
VOLUME = "mismatch-rl"
APPROVAL_ENV = "MISMATCH_MODAL_APPROVAL"  # set by modal/app.py for what it starts


def results_dir() -> Path:
    return Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def in_modal_container() -> bool:
    return bool(os.environ.get("MODAL_TASK_ID"))


def gpus() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [[x.strip() for x in line.split(",")] for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []
    return [{"name": name, "memory_total": memory, "driver_version": driver} for name, memory, driver in rows]


def refusal(found_gpus: list[dict]) -> str | None:
    """Why no evaluation may run here; None if it may."""
    if not in_modal_container():
        return "evaluations run in a Modal container (D-082): launch one with scripts/modal_launch.py --eval-job <job>. --plan works anywhere"
    if not os.environ.get(APPROVAL_ENV):
        return "this container was not started through the budget guard (scripts/modal_launch.py --eval-job <job>)"
    if len(found_gpus) != 1:
        return f"an evaluation uses one GPU (D-066); this machine shows {len(found_gpus)}"
    pinned = read_pins()["vllm"]
    if installed_version("vllm") != pinned:
        return f"vllm {installed_version('vllm')} is installed; the evaluation uses the runs' vllm=={pinned} (configs/eval.yaml)"
    return None


def table_rows() -> list[dict]:
    """The rows of results/evals.parquet, from the checkout and from RESULTS_DIR, if either is there."""
    rows: list[dict] = []
    for path in {REPO_ROOT / "results" / "evals.parquet", results_dir() / "evals.parquet"}:
        if path.exists():
            import pandas as pd

            rows += pd.read_parquet(path, columns=["run_id", "step", "dataset", "mode", "spec_hash"]).to_dict("records")
    return rows


def checkpoints_dir(run_id: str) -> Path:
    return results_dir() / "raw" / run_id / "checkpoints"


def checkpoints_of(run_ids: list[str]) -> dict[str, tuple[list[int], int | None]]:
    """Each run's kept checkpoints and its latest complete one: from the mounted Volume in
    a Modal container, through the Modal CLI anywhere else."""
    if in_modal_container():
        from mismatch_rl import checkpoints

        return {r: (checkpoints.checkpoint_steps(checkpoints_dir(r)), checkpoints.latest_step(checkpoints_dir(r))) for r in run_ids}
    import modal_fetch

    return {run_id: modal_fetch.checkpoint_listing(run_id) for run_id in run_ids}


def the_plan(spec: dict, job: str | None = None) -> tuple[list[dict], dict]:
    """The checkpoints to evaluate, with what is done; and the job (empty: every grid run)."""
    run_ids, the_job = [r["run_id"] for r in evalplan.grid_runs()], {}
    if job:
        jobs = evalplan.load_jobs()
        if job not in jobs:
            raise SystemExit(f"{job!r} is not an evaluation job of configs/eval_jobs.yaml (it has {sorted(jobs)})")
        the_job = jobs[job]
        run_ids = evalplan.job_runs(the_job, run_ids)
    entries = evalplan.plan(checkpoints_of(run_ids), spec, results_dir() / "raw", table_rows())
    return (evalplan.job_entries(the_job, entries) if the_job else entries), the_job


def print_plan(entries: list[dict]) -> None:
    for run_id in sorted({e["run_id"] for e in entries}):
        mine = [e for e in entries if e["run_id"] == run_id]
        steps = "  ".join(f"{e['step']}{'*' if e['final'] else ''} {'done' if e['done'] else 'to do'}" for e in mine)
        print(f"{run_id:<20} {steps}")
    todo = sum(not e["done"] for e in entries)
    print(f"{len(entries)} checkpoints in {len({e['run_id'] for e in entries})} runs; {len(entries) - todo} done, {todo} to do (* = the run's last checkpoint)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def merge(actor: Path, target: Path) -> None:
    """The trainer's FSDP shards -> one Hugging Face model in BF16, with verl's own merger."""
    from mismatch_rl import modelfiles

    if target.exists():
        shutil.rmtree(target)
    command = [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--local_dir", str(actor), "--target_dir", str(target)]
    print("$", " ".join(command), flush=True)
    if subprocess.run(command).returncode != 0:
        raise SystemExit(f"verl's model merger failed on {actor}")
    if problems := modelfiles.problems(target):
        raise SystemExit(f"the merged model in {target} is not complete: {problems}")


def evaluate_one(args: argparse.Namespace, spec: dict) -> int:
    from transformers import AutoTokenizer

    from mismatch_rl import evalrun, evalsets, reward

    found_gpus = gpus()
    if problem := refusal(found_gpus):
        print(f"REFUSED: {problem}")
        return 2
    resolved = runconfig.resolve(REPO_ROOT / "configs" / "runs" / f"{args.run_id}.yaml")
    run, max_tokens = resolved["run"], int(resolved["verl"][MAX_TOKENS_KEY])
    raw = results_dir() / "raw"
    folder = evalplan.record_dir(raw, args.run_id, args.step)
    if args.limit:
        folder = folder.with_name(folder.name + "_smoke")
    elif evalplan.record_problem(evalplan.read_record(raw, args.run_id, args.step), spec) is None and not args.again:
        print(f"{args.run_id} step {args.step}: already evaluated under this configs/eval.yaml ({folder}); --again to repeat")
        return 0

    started, seconds, clock = now(), {}, time.monotonic()
    work = Path(args.work_dir)
    (kept, latest), = checkpoints_of([args.run_id]).values()
    if args.step not in kept or latest is None or args.step > latest:
        print(f"REFUSED: {args.run_id} has no complete checkpoint at step {args.step}; the Volume has {kept}, latest complete {latest}")
        return 2
    # Read where the run wrote it, on the mounted Volume. Nothing under checkpoints/ is written or deleted.
    actor = checkpoints_dir(args.run_id) / f"global_step_{args.step}" / "actor"
    files = [{"name": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for f in sorted(actor.glob("model_world_size_*.pt"))]
    seconds["read"], clock = time.monotonic() - clock, time.monotonic()

    merged = work / "merged" / f"{args.run_id}__step_{args.step}"
    merge(actor, merged)
    seconds["merge"], clock = time.monotonic() - clock, time.monotonic()

    sets = evalsets.load(spec, Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")))
    tokenizer = AutoTokenizer.from_pretrained(str(merged))
    requests = evalrun.build_requests(sets, spec, evalrun.chat_encoder(tokenizer), limit=args.limit)
    engine = evalrun.VllmEngine(str(merged), spec, max_tokens)
    seconds["load"], clock = time.monotonic() - clock, time.monotonic()
    generations = engine.generate(requests)
    seconds["generate"], clock = time.monotonic() - clock, time.monotonic()
    rows = evalrun.grade(requests, generations)
    seconds["grade"] = time.monotonic() - clock

    record = {
        "run_id": args.run_id, "step": args.step, "last_checkpoint_step": latest, "final": args.step == latest,
        "smoke": bool(args.limit), "limit": args.limit,
        "spec_version": spec["spec_version"], "spec_hash": evalplan.spec_hash(spec), "spec": spec,
        "run": {
            "phase": run.get("phase"), "purpose": run.get("purpose"), "condition": resolved["condition"].get("id"),
            "model": resolved["model"].get("id"), "scale": resolved["model"].get("scale"), "hf_repo": resolved["model"].get("hf_repo"),
            "seed": run["seed"], "total_steps": run["total_steps"], "config_hash": resolved["config_hash"],
        },
        "max_tokens": max_tokens, "flex_version": reward.FLEX_VERSION,
        "checkpoint": {"volume": VOLUME, "path": f"results/raw/{args.run_id}/checkpoints/global_step_{args.step}/actor", "files": files},
        "merged": {"with": "verl.model_merger merge --backend fsdp", "dtype": "bfloat16"},
        "engine": {**spec["engine"], "version": installed_version("vllm"), "max_model_len": engine.max_model_len},
        "library_versions": {name: installed_version(name) for name in VERSIONS},
        "gpu": found_gpus,
        "platform": {
            "name": "modal", "python": platform.python_version(), "os": platform.platform(),
            "modal_task_id": os.environ.get("MODAL_TASK_ID"), "modal_approval": os.environ.get(APPROVAL_ENV),
        },
        "git": git_info(), "started_utc": started, "finished_utc": now(),
        "seconds": {k: round(v, 1) for k, v in seconds.items()},
        "results": evalrun.results(rows, spec),
    }  # fmt: skip
    evalrun.write_record(folder, record, rows)
    shutil.rmtree(merged)  # the merged copy on the container's disk; the checkpoint itself is never touched
    for r in record["results"]:
        print(f"  {r['dataset']:<9} {r['mode']:<6} flex {r['acc_flex']:.3f} | strict {r['acc_strict']:.3f} | at the token limit {100 * r['truncated_frac']:.1f}% | {r['response_tokens_mean']:.0f} tokens a response")
    took = " ".join(f"{k} {v:.0f}s" for k, v in record["seconds"].items())
    print(f"{args.run_id} step {args.step}{' (SMOKE: not a result)' if args.limit else ''}: written to {folder}; {took}")
    return 0


def evaluate_job(args: argparse.Namespace, spec: dict) -> int:
    if problem := refusal(gpus()):
        print(f"REFUSED: {problem}")
        return 2
    entries, job = the_plan(spec, args.job)
    print_plan(entries)
    limit = job.get("limit")
    todo = [e for e in entries if limit or not e["done"]]
    for number, entry in enumerate(todo, 1):
        print(f"\n===== [{number}/{len(todo)}] {entry['run_id']} step {entry['step']} =====", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--run-id", entry["run_id"], "--step", str(entry["step"]), "--work-dir", str(args.work_dir)]
        if limit:
            command += ["--limit", str(limit)]
        code = subprocess.run(command, cwd=REPO_ROOT).returncode
        if code != 0:
            print(f"FAILED: {entry['run_id']} step {entry['step']} exited with code {code}; stopping")
            return code
    print(f"job {args.job}: evaluated {len(todo)} checkpoint(s)" + (f" on {limit} problems a set (SMOKE: not results)" if limit else ""))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", action="store_true", help="print which checkpoints are evaluated and which are done; evaluates nothing")
    parser.add_argument("--job", help="an evaluation job of configs/eval_jobs.yaml: evaluate its checkpoints that are not done (with --plan: print them)")
    parser.add_argument("--run-id")
    parser.add_argument("--step", type=int)
    parser.add_argument("--limit", type=int, help="smoke test: the first problems of each test set only; written apart and never a result")
    parser.add_argument("--again", action="store_true", help="evaluate a checkpoint that already has a record")
    parser.add_argument("--work-dir", type=Path, default=Path(os.environ.get("EVAL_WORK_DIR", "/tmp/eval_work")), help="the container's own disk, for the merged model")
    args = parser.parse_args()

    spec = evalplan.load_spec()
    if args.plan:
        print_plan(the_plan(spec, args.job)[0])
        return 0
    if args.job:
        return evaluate_job(args, spec)
    if not args.run_id or args.step is None:
        parser.error("give --plan, --job, or --run-id with --step")
    return evaluate_one(args, spec)


if __name__ == "__main__":
    sys.exit(main())
