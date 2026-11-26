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
configs/base.yaml     settings shared by every run
configs/conditions/   the only fields allowed to differ between conditions
configs/models/       model identity and size-dependent settings
configs/runs/         one YAML per run: id, phase, condition, model, seed, steps
src/mismatch_rl/      library code (metrics, trainer hook, run logging, config resolution)
scripts/              env_check.py, launch.py, wandb_sync.py, build_summary.py, plot_mismatch.py,
                      plot_training.py, modal_budget.py, modal_launch.py, modal_fetch.py
notebooks/            colab_runner.ipynb
modal/                Modal app, budget rules and spending ledger (multi-GPU and FP8 only)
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

## Running a run

Every run is one YAML in `configs/runs/`, launched by `scripts/launch.py`:

```bash
python scripts/launch.py --config configs/runs/p1_smoke_c1_qwen05b_gsm8k_s0.yaml
```

The launcher resolves `base.yaml` + model + condition + run into overrides for verl's GRPO
trainer, writes `run_meta.json` (git commit, config hash, platform, GPU, library versions),
prepares the dataset and model at their pinned revisions, and starts training. Running the
same command again resumes from the latest checkpoint. Add `--dry-run` to see the resolved
settings without starting anything.

Outputs go to `$RESULTS_DIR/raw/<run_id>/` (default `results/raw/`, not in git):

```
run_meta.json                    what ran, where, on which code
metrics.jsonl                    one line per step: everything verl logs plus mismatch/*
histograms/step_NNNNNN.parquet   per-token log-ratio histogram, every hist_freq steps
train.log                        full console output
checkpoints/                     every 25 steps
```

A step that does not log every required metric stops the run, and the launcher exits
non-zero if any step is missing: missing metrics mean a failed run.

## wandb and secrets

Runs log to the private wandb project `train-inference-mismatch`: run name = run id,
group = condition, tags = scale, condition, seed (DECISIONS.md D-015). wandb is a viewer;
`metrics.jsonl` is the source of truth.

The only secret is `WANDB_API_KEY`, and it reaches a run only as an environment variable:

- local machine: copy `.env.example` to `.env` and fill it in; `scripts/launch.py` loads it;
- Colab: the Colab secret `WANDB_API_KEY` (the notebook exports it);
- Modal: the Modal secret `wandb`.

`.env` is ignored by git. Never commit it, and never put the key in a config, a log or a
notebook cell.

A wandb problem never stops a run. With no key, or if wandb cannot start, the run logs
offline into its run directory; `python scripts/wandb_sync.py <run_id>` uploads it later.

## What is measured

At every training step, for every response token, the trainer's log-prob of the token minus
the log-prob vLLM reported when it sampled it (`log ratio`; its exponential is the
importance ratio). `src/mismatch_rl/metrics.py` turns that into: mean and 99th percentile of
|log ratio|, a k3 estimate of KL(rollout ‖ trainer), max and 99th percentile of the
importance ratio, and the share of tokens with |log ratio| > 0.1, for all tokens and for
response positions 0-127, 128-511 and 512+. Where this sits in verl's loop and why is in
`DECISIONS.md` D-008 and D-009.

## Figures

```bash
python scripts/build_summary.py                       # raw logs -> results/summary.parquet
python scripts/plot_mismatch.py --run-id <run_id>     # summary -> results/smoke/<run_id>_mismatch_curve.png
python scripts/plot_training.py --run-id <run_id>     # summary -> results/check/<run_id>_training_curve.png
```

Figures are made from `results/summary.parquet` only, and only `build_summary.py` writes it.

## Running on Colab

Open `notebooks/colab_runner.ipynb`, pick an A100 runtime, set `REPO_URL` and `CONFIGS` in
the Parameters cell, and run all. It mounts Drive, puts `HF_HOME` and `RESULTS_DIR` there,
clones or updates the repo, installs the pinned stack into a virtualenv, runs the
environment check, then runs each config in order.

Colab is single-GPU only. Multi-GPU and FP8 runs go to Modal, and only after
`scripts/modal_budget.py` approves the cost.

## Running on Modal

```bash
python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5
python scripts/modal_fetch.py <run_id>          # copy the logs back into results/raw/
```

The launcher refuses unless `scripts/modal_budget.py` approves: the run must belong on
Modal (multi-GPU, FP8, or a listed exception) and its worst-case cost must fit in the cap
in `modal/budget.yaml`. Details are in `modal/README.md` and DECISIONS.md D-017.

## Rules

`CLAUDE.md` is the source of truth. In short: one YAML per run; a 20-step smoke test before
any full run; checkpoint every 25 steps; missing metrics mean a failed run; figures come
only from `results/summary.parquet`; results are never edited by hand.
