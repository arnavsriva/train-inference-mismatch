# mismatch-rl

A controlled study of train–inference mismatch in LLM RL post-training. Rollouts come from
vLLM; gradients come from an FSDP trainer. The two compute slightly different
log-probabilities for the same tokens. We ask whether that mismatch lowers RL's reward
plateau, slows learning, or both, and whether correcting for it fixes either.

Framework: [verl](https://github.com/verl-project/verl) (GRPO). Target: ICML 2027.

## Conditions

- **C0** HF sampling (no-mismatch reference, 0.5B only)
- **C1** vLLM BF16 + FSDP BF16 (default)
- **C2** vLLM FP16 + FSDP FP16
- **C3** vLLM FP8 rollouts + FSDP BF16 (H100 only)
- **C4** C1 + truncated importance sampling

## Layout

```
configs/conditions/   the only fields allowed to differ between conditions
configs/models/       model definitions
configs/runs/         one YAML per run
src/mismatch_rl/      library code
scripts/              entry points (env_check.py; launch.py and modal_budget.py to come)
notebooks/            colab_runner.ipynb
modal/                Modal launch code (multi-GPU and FP8 only)
results/              env_report.json, summary.parquet; results/raw/ is not in git
tests/
DECISIONS.md          every decision, append only
OBSERVATIONS.md       every observation, append only
```

## Environment

Linux x86_64, Python 3.12, NVIDIA driver 580 or newer. The stack is pinned in
`requirements.txt` (direct dependencies) and `requirements.lock` (everything); the reasons
are in `DECISIONS.md` D-001. Changing a pin needs a decision entry and invalidates earlier
runs.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -c requirements.lock
python -m pytest -q tests/test_env.py
python scripts/env_check.py
```

Activate the virtualenv; do not just call `.venv/bin/python`. vLLM compiles its sampler
kernels at engine start with the `ninja` installed in the venv, so `.venv/bin` must be on
`PATH` (DECISIONS.md D-007).

`scripts/env_check.py` loads Qwen2.5-0.5B-Instruct in vLLM and in HF transformers,
greedy-generates 64 tokens on 3 prompts with each, and writes `results/env_report.json`:
GPU, CUDA and library versions, the first token where the two engines diverge, and the mean
absolute log-prob gap per token. That gap is the object of study.

## Running on Colab

Open `notebooks/colab_runner.ipynb`, pick an A100 runtime, set `REPO_URL` and `CONFIGS` in
the Parameters cell, and run all. It mounts Drive, puts `HF_HOME` and `RESULTS_DIR` there,
clones or updates the repo, installs the pinned stack into a virtualenv, runs the
environment check, then runs each config in order.

Colab is single-GPU only. Multi-GPU and FP8 runs go to Modal, and only after
`scripts/modal_budget.py` approves the cost.

## Rules

`CLAUDE.md` is the source of truth. In short: one YAML per run; a 20-step smoke test before
any full run; checkpoint every 25 steps; missing metrics mean a failed run; figures come
only from `results/summary.parquet`; results are never edited by hand.
