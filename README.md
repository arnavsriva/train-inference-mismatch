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
configs/models/       model identity and size-dependent settings; a model's own task (D-069)
configs/runs/         one YAML per run: id, phase, condition, model, seed, steps
src/mismatch_rl/      library code (metrics, trainer hook, run logging, config resolution,
                      learning-curve fit)
scripts/              env_check.py, launch.py, wandb_sync.py, build_summary.py, plot_mismatch.py,
                      plot_training.py, modal_budget.py, modal_preflight.py, modal_launch.py, modal_fetch.py,
                      modal_sync.py, modal_stop.py, modal_stop_all.py,
                      make_grid.py, status.py, quicklook.py, build_resume_checks.py, step_check.py
notebooks/            colab_runner.ipynb
modal/                Modal app, budget rules and spending ledger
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

`configs/base.yaml` is frozen (DECISIONS.md D-018): its values hold for every condition and
seed, and none changes without a new decision entry.

Two models (D-069). `qwen2.5-0.5b` trains on GSM8K, the task in `base.yaml`. `qwen15b_math`
(Qwen2.5-Math-1.5B) brings its own task in its model file: MATH train levels 3 to 5,
validation on MATH-500, the reward on the last `\boxed{...}` of the response. A model file
changes a `base.yaml` value only by naming it under `replaces_base` (for 1.5B: 2,048 response
tokens, 1,024 prompt tokens, 2 GPUs); anything else it sets must be a field `base.yaml` does
not set. The launcher requires exactly the run's number of GPUs. A smoke test, and only a
smoke test, may also set `train_batch_size`, `n_gpus` and `save_freq` in its run file, other
verl fields under `smoke_overrides`, and `stop_after_step` to stop itself at a checkpoint and
resume (D-072). A run file that opens with "SMOKE ONLY" is a cut-down configuration that
checks the code path; its speed, memory and accuracies are not measurements of anything.

Before training starts, the launcher checks that the model it downloaded is complete (every
weights file present and as long as its header says). If the cached copy is not, it says what
is wrong and downloads a plain copy to `$DATA_DIR/models/` once (D-073).

GPU type (D-019): grid runs use an A100, the 80GB model where there is one. The launcher
refuses to start a run on any other GPU unless the run is a smoke test (`purpose: smoke`,
which may use an L4) or its YAML names the GPU type with `allow_gpu` (C3 and its matched C1
baseline set `allow_gpu: H100`). The GPU each run used and the platform it ran on (`gpu`, `platform`: modal, colab or local)
are columns of the summary.

Outputs go to `$RESULTS_DIR/raw/<run_id>/` (default `results/raw/`, not in git):

```
run_meta.json                    what ran, where, on which code
metrics.jsonl                    one line per step: everything verl logs plus mismatch/*
histograms/step_NNNNNN.parquet   per-token log-ratio histogram, every hist_freq steps
validation/<step>.jsonl          every validation problem at that step: prompt, answer, score
train.log                        full console output
checkpoints/                     every 25 steps
```

A step that does not log every required metric stops the run, and the launcher exits
non-zero if any step is missing, or if a validation left no per-problem file: missing
metrics mean a failed run.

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
python scripts/regrade_validation.py                  # saved validation text -> results/validation_problems.parquet
python scripts/build_summary.py                       # raw logs + that table -> results/summary.parquet
python scripts/plot_mismatch.py --run-id <run_id>     # summary -> results/smoke/<run_id>_mismatch_curve.png
python scripts/plot_training.py --run-id <run_id>     # summary -> results/check/<run_id>_training_curve.png
```

Figures are made from `results/summary.parquet` only, and only `build_summary.py` writes it.

One validation stands per (run, step): the original launch's (DECISIONS.md D-052). A launch
that resumes validates its checkpoint again; that repeat is a resume check, written to the
run's `resume_checks.jsonl` and `val_resumed/step_<n>.jsonl`, never to `metrics.jsonl` or
`validation/`, and collected by `python scripts/build_resume_checks.py` into
`results/resume_checks.parquet`. A resume made by code from before this rule is read
from the run's saved console (`modal_console*.log`) when no other file shows it (D-053).
A repeat more than 0.01 from the original in `val_acc_flex` is flagged, and the run stops
there unless the checkpoint restored model, optimizer, LR scheduler, RNG and dataloader
position.

Validation accuracy has three columns in the summary (DECISIONS.md D-055 to D-058).
`val_acc_strict` is the training reward's scorer. `val_acc_flex` is the fixed flex extractor
(the last answer the response marks, graded by math-verify), computed by
`regrade_validation.py` from the saved text of every validation step of every run.
A response that hit the token limit is read without its cut-off last line, and scores 0
if what is left marks no answer (no `####`, `\boxed{`, "answer is", "answer:" or
"Output:"). The re-grade finds such responses by counting each saved response in tokens of
the run's model against the run's `data.max_response_length`; it records `truncated` and
`marks_answer` per response, and the summary carries the truncated share per step as
`val_truncated_frac`. A run cannot tell at the time which responses hit the limit, so the
`val_acc_flex` in its own log is without these two rules; the summary's is with them.
`val_acc_flex_v1` is the value the first flex extractor gave, as the twelve grid runs
logged it; the paper's appendix reports both. `val_text_source` is `resumed` where a later
launch overwrote a step's saved text: the fixed flex is then filled only if that text's
strict accuracy is within 0.01 of the step's standing strict accuracy. `build_summary.py`
stops if the table is not the re-grade of the files on disk, so run the re-grade first.

The extractor was checked against hand labels made without run ids or conditions:
`python scripts/score_flex_labelset.py` scores strict, flex v1, flex v2 and flex on
`results/flex_labelset/` (drawn by `scripts/make_flex_labelset.py`).

## The grid (P4)

Twelve runs: C0, C1, C2, C4 x seeds 0, 1, 2 x 300 steps, ids `q05b__<condition>__s<seed>`.

```bash
python scripts/make_grid.py        # write the 12 run files (or confirm them) and print the launch order
python scripts/status.py           # one row per run: done / partial / not started, last step, val accuracy, A100-hours
python scripts/regrade_validation.py   # after each finished run: grade its saved validation text (all runs, cached)
python scripts/build_summary.py    # then rebuild results/summary.parquet from results/raw/ and the re-grade
python scripts/quicklook.py        # summary -> results/figures/quicklook_<date>.png
```

Launch order: C1 and C2 for all seeds first (alternating, so each seed's pair completes
together), then C4, then C0. `status.py` reads the raw logs, so a run made elsewhere is
fetched first. `quicklook.py` draws finished runs only: validation accuracy and the k3 KL
against the step, one line per condition (mean over seeds) with a band from the lowest to
the highest seed. Each batch of finished runs gets a quicklook figure and an
OBSERVATIONS.md entry (DECISIONS.md D-044); differences between conditions are recorded
there, not concluded from.

## Analysis (pre-registered)

The analysis is fixed before the grid is run (DECISIONS.md D-021). Each seed's greedy
validation accuracy is fitted with `R(t) = A - (A - R0) * exp(-t / tau)`, with `R0` fixed
to the measured step-0 accuracy. Reported: the plateau `A` and `t90 = tau * ln(10)`, with
95% intervals from a hierarchical bootstrap over seeds and validation problems, and
Holm-corrected comparisons of C1 with C0, C2 and C4, and of C3 with C1 on the same H100.
The code is `src/mismatch_rl/fit.py`, tested on synthetic curves. It is not run on real
data until the grid is complete.

## Running on Colab

Open `notebooks/colab_runner.ipynb`, pick an A100 runtime, set `REPO_URL` and `CONFIGS` in
the Parameters cell, and run all. It mounts Drive, puts `HF_HOME` and `RESULTS_DIR` there,
clones or updates the repo, installs the pinned stack into a virtualenv, runs the
environment check, then runs each config in order.

Colab is single-GPU only. Multi-GPU and FP8 runs go to Modal, and only after
`scripts/modal_budget.py` approves the cost. A grid run needs an A100 runtime; on an L4
the launcher stops with an error.

## Running on Modal

```bash
python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5 --max-usd 12
python scripts/modal_sync.py <run_id>           # logs back, ledger settled with Modal's bill, summary rebuilt
python scripts/modal_budget.py --projection     # the plan costed; spend to date, remaining plan, total against the 85% line
```

The launcher first runs a local preflight (`scripts/modal_preflight.py`; `--preflight-only`
runs it alone): the files the image needs, the ledger and its table, the run config, the
Modal CLI, the container's tests run in a copy of the image's files, and the budget. If any check fails nothing is recorded and Modal is not called.
The budget check is `scripts/modal_budget.py`: the run must belong on Modal, and its
worst-case cost must be within `--max-usd` and fit in the cap of its budget line in
`modal/budget.yaml`. Cost is an estimate of what Modal will bill: $0.20 a launch plus
1.12 x GPU-hours x the GPU's price, fitted to Modal's bills (D-062). It also refuses a
launch that would take spending past 85% of the Modal credit recorded there.

Stopping. Both commands exit non-zero with the reason if the stop is refused or fails,
and check afterwards that what they stopped is gone:

```bash
python scripts/modal_stop.py --container ta-...   # this container; the run resumes in a new one
python scripts/modal_stop.py --app ap-...         # this app, for good
python scripts/modal_stop_all.py                  # emergency: every running app of this project
```

The Modal commands behind them work only with `--yes`. Without it Modal asks for
confirmation, aborts with exit code 1 when there is no terminal, and stops nothing:

```bash
modal container stop --yes ta-...
modal app stop --yes ap-...
```

After stopping an app, settle its launch: `python scripts/modal_sync.py <run_id> --settle-unfinished`.
 A container runs for at most 8 hours; a longer run, or one
whose container is stopped, resumes in a new container from its latest checkpoint. The
ledger is `modal/ledger.jsonl`; `results/modal_ledger.csv` is the same as a table.
There are two lines. The main line ($130) is for multi-GPU runs, FP8 (C3) and the listed
exceptions, which include C3's matched C1 baseline on an H100. The fallback line ($250) is
for single-GPU runs moved from Colab: only after Colab has failed to assign an A100 for 24
hours or its quota is exhausted, only in a batch the user approved, only on an A100 80GB,
and only once the reason is logged in OBSERVATIONS.md. Details are in `modal/README.md`
and DECISIONS.md D-017, D-019 and D-020.

## Rules

`CLAUDE.md` is the source of truth. In short: one YAML per run; a 20-step smoke test before
any full run; checkpoint every 25 steps (a smoke test's run file may set `save_freq`, D-061); missing metrics mean a failed run; figures come
only from `results/summary.parquet`; results are never edited by hand.
