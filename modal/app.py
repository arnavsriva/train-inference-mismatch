"""Run one run YAML inside a Modal container.

Do not call `modal run` on this file by hand. Use the launcher, which gets the cost
approved first (CLAUDE.md: never launch on Modal without scripts/modal_budget.py approving
the cost):

    python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5

This file refuses to define the app unless MISMATCH_MODAL_APPROVAL names a fresh, unused
approval in modal/ledger.jsonl. GPU type, GPU count, container size and hours come from
that approval, so what runs is exactly what was approved.

Inside the container the run is started the same way as anywhere else:
`python scripts/launch.py --config <yaml>`. A P8 evaluation job (--eval-job, DECISIONS.md
D-082) runs `python scripts/eval_ckpt.py --job <id>` instead, under the same approval,
hours and container rules. Outputs go to the Modal Volume `mismatch-rl`:
    /vol/results/raw/<run_id>/   run directory (metrics, logs, checkpoints, modal_attempts.jsonl)
    /vol/approvals/<id>.json     when an approval's first container started, and how many have run
    /vol/hf, /vol/data           model and dataset caches

One launch, several containers (DECISIONS.md D-059). A container runs for at most
`attempt_hours` (8). Five minutes before that the run is stopped from inside and the call
fails on purpose, so that Modal retries it: a new container starts, and launch.py resumes
the run from its latest checkpoint. The same happens by itself if a container is
preempted or stopped (`modal container stop`): Modal reschedules the call. The approval's
hours count on the wall clock from the first container's start, and no container runs
past them. A run that fails by itself is not retried. Launching the same config again
by hand also resumes from the latest checkpoint.

The stop rule (DECISIONS.md D-076: a NaN, or reward under half its peak for 50 steps in a
row) is applied inside the container, once a minute, to the run's own metrics.jsonl
(D-084). A run that meets it is stopped there and then, keeps everything it has written,
ends with the reason `stop_rule` in modal_attempts.jsonl and is not retried.

The container image is the pinned stack (requirements.txt + requirements.lock) on NVIDIA's
CUDA 13.0 development image: the same Ubuntu 24.04, gcc 13.3 and CUDA 13.0 compiler as the
Colab runtime, which vLLM needs to build its sampling kernels at engine start.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import modal

LOCAL = modal.is_local()
REPO = Path(__file__).resolve().parents[1]  # meaningful on the launching machine only
VOLUME_NAME = "mismatch-rl"
# Modal secrets a run gets if the workspace has them: the wandb key (D-015) and the Hugging
# Face token (P5 spec; the Qwen models are public and do not need it). Their values never
# pass through this machine or this repository.
SECRET_NAMES = ("wandb", "huggingface-secret")
ATTACHED_SECRETS = "MISMATCH_MODAL_SECRETS"  # image env var: the names the launcher attached
CUDA_IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"

# Defaults are placeholders for the copy of this module imported inside the container,
# where the function's resources are already fixed.
approval: dict = {"gpu": "A100-40GB", "n_gpus": 1, "max_hours": 1.0, "attempt_hours": 8.0, "cpu_cores": 4, "memory_gib": 40}
secrets: list = []
attached_names: list[str] = []
if LOCAL:
    sys.path.insert(0, str(REPO / "scripts"))
    import modal_budget

    try:
        approval = modal_budget.claim(os.environ.get("MISMATCH_MODAL_APPROVAL", ""))
    except modal_budget.BudgetRefused as e:
        raise SystemExit(f"REFUSED: {e}") from None
    # The wandb key reaches the container only as the Modal secret `wandb` (DECISIONS.md
    # D-015). If that secret does not exist the run logs to wandb offline, on the Volume.
    for name in SECRET_NAMES:
        try:
            secret = modal.Secret.from_name(name)
            secret.hydrate()
            secrets.append(secret)
            attached_names.append(name)
        except modal.exception.NotFoundError:
            print(f"note: no Modal secret named {name!r}" + ("; wandb will log offline" if name == "wandb" else ""))
else:
    # The container must declare the same objects the launcher sent, or Modal refuses to start
    # it ("Function has 2 dependencies but container got 3 object ids", OBSERVATIONS.md O-021).
    # It cannot look the secrets up itself, so the launcher records its choice in the image.
    secrets = [modal.Secret.from_name(name) for name in os.environ.get(ATTACHED_SECRETS, "").split(",") if name]

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("git")
    .pip_install("uv")
    .add_local_file(REPO / "requirements.txt", "/repo/requirements.txt", copy=True)
    .add_local_file(REPO / "requirements.lock", "/repo/requirements.lock", copy=True)
    .run_commands(
        "cd /repo && uv pip install --python $(command -v python) --compile-bytecode "
        "-r requirements.txt -c requirements.lock"
    )
    .env({ATTACHED_SECRETS: ",".join(attached_names)})
    # Code is added last and not baked in, so changing it does not rebuild the image.
    # Listed one by one: the repo root holds .env and results/raw, which must never be sent.
    .add_local_dir(REPO / "src", "/repo/src", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "configs", "/repo/configs")
    .add_local_dir(REPO / "tests", "/repo/tests", ignore=["**/__pycache__/**"])
    .add_local_file(REPO / "pytest.ini", "/repo/pytest.ini")
    .add_local_file(REPO / "modal" / "budget.yaml", "/repo/modal/budget.yaml")
)

app = modal.App("mismatch-rl")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# The hours of an approval, as the container needs them. Sent with the call, because the
# copy of this module inside the container does not have the approval.
MAX_HOURS, ATTEMPT_HOURS = float(approval["max_hours"]), float(approval.get("attempt_hours", 8.0))
if LOCAL:
    TIMEOUT = modal_budget.container_timeout_seconds(MAX_HOURS, ATTEMPT_HOURS)
    # One retry per container the hours can need, plus one to spare.
    RETRIES = modal_budget.attempts_needed(MAX_HOURS, ATTEMPT_HOURS)
else:
    TIMEOUT, RETRIES = 3600, 1


STOP_RULE_SECONDS = 60.0  # how often a run's container applies the stop rule to its own log


class AttemptLimit(RuntimeError):
    """Raised on purpose when a container reaches its time limit, so that Modal retries the call."""


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _stop(process: subprocess.Popen) -> None:
    """Stop launch.py and everything it started (the trainer, Ray, vLLM)."""
    for sig, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 15)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=wait)
            break
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue
    # Ray starts its daemons in sessions of their own; a later attempt in this container
    # must find the GPU free.
    subprocess.run(["ray", "stop", "--force"], capture_output=True, timeout=120, check=False)


def gpu_request(gpu: str, n_gpus: int) -> str:
    """The GPU string Modal is asked for. An H100 is asked for as "H100!": a plain "H100"
    may be given an H200 ("automatic upgrade", modal.com/docs/guide/gpu), on which
    launch.py refuses a run that names the H100 (allow_gpu), so the container starts,
    fails and is billed for nothing done (OBSERVATIONS.md O-071, DECISIONS.md D-077)."""
    kind = "H100!" if gpu == "H100" else gpu
    return kind if n_gpus == 1 else f"{kind}:{n_gpus}"


@app.function(
    image=image,
    gpu=gpu_request(approval["gpu"], approval["n_gpus"]),
    cpu=approval["cpu_cores"],
    memory=int(approval["memory_gib"] * 1024),
    timeout=TIMEOUT,
    retries=modal.Retries(max_retries=RETRIES, initial_delay=1.0, backoff_coefficient=1.0),
    volumes={"/vol": volume},
    secrets=secrets,
    max_containers=1,
)
def train(config: str, git_info: dict, approval_id: str, hours: dict) -> int:
    sys.path.insert(0, "/repo/scripts")
    import modal_budget  # the copy in the image; only its time arithmetic is used here

    volume.reload()
    started = _utcnow()
    run_dir = Path("/vol/results/raw") / hours["run_id"]
    state_path = Path("/vol/approvals") / f"{approval_id}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {"approval_id": approval_id, "first_start_utc": started.isoformat(), "attempts": 0}
    state["attempts"] += 1
    state_path.write_text(json.dumps(state) + "\n")
    attempt = state["attempts"]
    plan = modal_budget.attempt_plan(hours["max_hours"], hours["attempt_hours"], dt.datetime.fromisoformat(state["first_start_utc"]), started)

    def record(event: str, **fields) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        row = {"event": event, "approval_id": approval_id, "attempt": attempt, "time_utc": _utcnow().isoformat(timespec="seconds"),
               "task_id": os.environ.get("MODAL_TASK_ID"), **fields}  # fmt: skip
        with open(run_dir / "modal_attempts.jsonl", "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        volume.commit()

    record("start", seconds_left=round(plan["seconds_left"]), run_seconds=round(plan["run_seconds"]))
    print(
        f"[modal] approval {approval_id}, attempt {attempt}: {plan['seconds_left'] / 3600:.2f} h of {hours['max_hours']} h left; "
        f"this container runs for at most {plan['run_seconds'] / 3600:.2f} h",
        flush=True,
    )
    if plan["run_seconds"] < 60:
        print("[modal] the approved hours are used; not starting", flush=True)
        record("end", reason="no_hours_left", exit_code=3)
        return 3

    env = dict(os.environ)
    # Modal puts its own client on PYTHONPATH; the run must see only the pinned stack.
    env.pop("PYTHONPATH", None)
    env.update(
        RESULTS_DIR="/vol/results",
        DATA_DIR="/vol/data",
        HF_HOME="/vol/hf",
        MISMATCH_GIT_INFO=json.dumps(git_info),
        MISMATCH_MODAL_APPROVAL=approval_id,
    )
    if attempt == 1:
        print("[modal] running tests on the pinned stack", flush=True)
        # Tests marked repo_files need the repository checkout (the ledger, results/, the
        # notebook), which is not in the image: the launcher's preflight runs those checks on
        # the launching machine instead (scripts/modal_preflight.py, DECISIONS.md D-062).
        tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not repo_files"], cwd="/repo", env=env)
        if tests.returncode != 0:
            print("[modal] tests failed on this image; not starting the run", flush=True)
            record("end", reason="tests_failed", exit_code=tests.returncode)
            return tests.returncode

    # A run is started with launch.py. A P8 evaluation job (D-082) sends its own command:
    # scripts/eval_ckpt.py --job <id>, which evaluates the job's checkpoints one after
    # another and skips those already done, so a new container carries on where the last stopped.
    command = hours.get("command") or ["scripts/launch.py", "--config", config]
    process = subprocess.Popen([sys.executable, *command], cwd="/repo", env=env, start_new_session=True)
    # The stop rule (a NaN, or reward under half its peak for 50 steps; D-076) is applied
    # here, in the run's own container, once a minute, so that it does not depend on the
    # launching machine being awake (D-084). An evaluation job logs no training steps and
    # has no rule.
    sys.path.insert(0, "/repo/src")
    from mismatch_rl import stoprule

    shown = {"mark": None}

    def show(result: dict) -> None:
        # One line every 25 steps, and whenever the rule is met.
        mark = None if result["last_step"] is None else result["last_step"] // 25
        if result["stop"] or mark != shown["mark"]:
            shown["mark"] = mark
            print(f"[modal] stop rule: step {result['last_step']}, reward {result['reward']}, peak {result['peak']} (step {result['peak_step']}), "
                  f"steps in a row under half the peak {result['low_run']}" + "".join(f"; STOP {r}" for r in result["stop"]), flush=True)  # fmt: skip

    watched = {"checks": 0, "reasons": []}
    try:
        watched = stoprule.wait(
            process,
            None if hours.get("command") else run_dir / "metrics.jsonl",
            max(1.0, plan["run_seconds"] - (_utcnow() - started).total_seconds()),
            interval=STOP_RULE_SECONDS,
            on_check=show,
        )
        if watched["outcome"] == "exited":
            code = watched["code"]
            reason = "finished" if code == 0 else "failed"
        elif watched["outcome"] == "stop":
            # The run ends here with everything it has written kept. Returning, not raising:
            # Modal does not run the call again.
            _stop(process)
            code = 5
            reason = "stop_rule"
        else:
            _stop(process)
            code = 4
            reason = "approval_hours_used" if plan["ends_the_approval"] else "attempt_limit"
    except BaseException:
        # The container is being stopped or preempted: Modal cancels the call here and
        # runs it again in another container.
        _stop(process)
        record("end", reason="interrupted", exit_code=None, stop_rule_checks=watched["checks"])
        raise
    record("end", reason=reason, exit_code=code, stop_rule_checks=watched["checks"], **({"stop_reasons": watched["reasons"]} if watched["reasons"] else {}))
    print(f"[modal] attempt {attempt} ended: {reason}; {command[0]} exited with code {code}", flush=True)
    if reason == "attempt_limit":
        raise AttemptLimit(f"container time limit reached on attempt {attempt}; the run resumes in a new container")
    return code


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(REPO / "src"))
    from mismatch_rl.provenance import git_info

    print(
        f"approval {approval['approval_id']}: {approval['run_id']} on {approval['n_gpus']} x {approval['gpu']}, "
        f"at most {approval['max_hours']} h, worst-case bill ${approval['worst_case_usd']:.2f}"
    )
    # spawn, not remote: a call made with remote() belongs to this client, and Modal cancels
    # it about two minutes after the client goes quiet (a laptop going to sleep is enough,
    # OBSERVATIONS.md O-042), --detach or not. A spawned call runs to its end by itself.
    hours = {"run_id": approval["run_id"], "max_hours": MAX_HOURS, "attempt_hours": ATTEMPT_HOURS}
    if approval.get("kind") == "eval":
        hours["command"] = ["scripts/eval_ckpt.py", "--job", approval["run_id"]]
    call = train.spawn(approval["config"], git_info(), approval["approval_id"], hours)
    # The app id ties the approval to Modal's bill (scripts/modal_sync.py).
    modal_budget.record_started(approval["approval_id"], app.app_id, call.object_id)
    print(f"[modal] app {app.app_id}, function call {call.object_id}; the run continues on Modal without this client")
