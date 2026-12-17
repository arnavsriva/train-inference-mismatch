"""Run one run YAML inside a Modal container.

Do not call `modal run` on this file by hand. Use the launcher, which gets the cost
approved first (CLAUDE.md: never launch on Modal without scripts/modal_budget.py approving
the cost):

    python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5

This file refuses to define the app unless MISMATCH_MODAL_APPROVAL names a fresh, unused
approval in modal/ledger.jsonl. GPU type and timeout come from that approval, so what runs
is exactly what was approved.

Inside the container the run is started the same way as anywhere else:
`python scripts/launch.py --config <yaml>`. Outputs go to the Modal Volume `mismatch-rl`:
    /vol/results/raw/<run_id>/   run directory (metrics, logs, checkpoints)
    /vol/hf, /vol/data           model and dataset caches
Relaunching the same config resumes from the latest checkpoint on the Volume.

The container image is the pinned stack (requirements.txt + requirements.lock) on NVIDIA's
CUDA 13.0 development image: the same Ubuntu 24.04, gcc 13.3 and CUDA 13.0 compiler as the
Colab runtime, which vLLM needs to build its sampling kernels at engine start.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

LOCAL = modal.is_local()
REPO = Path(__file__).resolve().parents[1]  # meaningful on the launching machine only
VOLUME_NAME = "mismatch-rl"
WANDB_SECRET = "wandb"
USES_WANDB_SECRET = "MISMATCH_USES_WANDB_SECRET"  # image env var: "1" if the launcher attached the secret
CUDA_IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"

# Defaults are placeholders for the copy of this module imported inside the container,
# where the function's resources are already fixed.
approval: dict = {"gpu": "A100-40GB", "n_gpus": 1, "max_hours": 1.0, "cpu_cores": 4, "memory_gib": 40}
secrets: list = []
if LOCAL:
    sys.path.insert(0, str(REPO / "scripts"))
    import modal_budget

    try:
        approval = modal_budget.claim(os.environ.get("MISMATCH_MODAL_APPROVAL", ""))
    except modal_budget.BudgetRefused as e:
        raise SystemExit(f"REFUSED: {e}") from None
    # The key reaches the container only as the Modal secret `wandb` (DECISIONS.md D-015).
    # If that secret does not exist the run logs to wandb offline, on the Volume.
    try:
        secret = modal.Secret.from_name(WANDB_SECRET)
        secret.hydrate()
        secrets = [secret]
    except modal.exception.NotFoundError:
        print(f"note: no Modal secret named {WANDB_SECRET!r}; wandb will log offline")
elif os.environ.get(USES_WANDB_SECRET) == "1":
    # The container must declare the same objects the launcher sent, or Modal refuses to start
    # it ("Function has 2 dependencies but container got 3 object ids", OBSERVATIONS.md O-021).
    # It cannot look the secret up itself, so the launcher records its choice in the image.
    secrets = [modal.Secret.from_name(WANDB_SECRET)]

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
    .env({USES_WANDB_SECRET: "1" if secrets else "0"})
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


@app.function(
    image=image,
    gpu=approval["gpu"] if approval["n_gpus"] == 1 else f"{approval['gpu']}:{approval['n_gpus']}",
    cpu=approval["cpu_cores"],
    memory=int(approval["memory_gib"] * 1024),
    timeout=int(approval["max_hours"] * 3600),
    volumes={"/vol": volume},
    secrets=secrets,
    max_containers=1,
)
def train(config: str, git_info: dict, approval_id: str) -> int:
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
    print(f"[modal] approval {approval_id}; running tests on the pinned stack", flush=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd="/repo", env=env)
    if tests.returncode != 0:
        print("[modal] tests failed on this image; not starting the run", flush=True)
        return tests.returncode
    code = subprocess.run([sys.executable, "scripts/launch.py", "--config", config], cwd="/repo", env=env).returncode
    volume.commit()
    print(f"[modal] launch.py exited with code {code}", flush=True)
    return code


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(REPO / "src"))
    from mismatch_rl.provenance import git_info

    print(
        f"approval {approval['approval_id']}: {approval['run_id']} on {approval['n_gpus']} x {approval['gpu']}, "
        f"timeout {approval['max_hours']} h, worst case ${approval['worst_case_usd']:.2f}"
    )
    # spawn, not remote: a call made with remote() belongs to this client, and Modal cancels
    # it about two minutes after the client goes quiet (a laptop going to sleep is enough,
    # OBSERVATIONS.md O-042), --detach or not. A spawned call runs to its end by itself.
    call = train.spawn(approval["config"], git_info(), approval["approval_id"])
    print(f"[modal] spawned function call {call.object_id}; the run continues on Modal without this client")
