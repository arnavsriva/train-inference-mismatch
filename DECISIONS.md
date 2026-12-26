# DECISIONS

Append only. Never rewrite or delete an entry; supersede it with a new one.

Entry format: date, title, decision, why, alternatives considered, what would make us
revisit it, phase ID (P0-P11).

---

## D-001 — Pin the stack to verl 0.9.1's tested set

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** Target Linux x86_64, Python 3.12, CUDA 13.0. `requirements.txt` pins:

  | package | version | source of the choice |
  |---|---|---|
  | verl | 0.9.1 | newest release on PyPI (2026-09-20) |
  | vllm | 0.24.0 | exact pin in verl 0.9.1's `vllm` extra |
  | torch | 2.11.0 | exact pin in verl 0.9.1's `vllm` and `fsdp` extras |
  | transformers | 5.9.0 | exact pin in verl 0.9.1 (project-wide override) |
  | flash-attn | 2.8.3 | exact pin in verl 0.9.1's `fsdp` extra (wheel: D-002) |
  | datasets | 5.0.0 | verl 0.9.1 `uv.lock` |
  | math-verify | 0.9.0 | verl 0.9.1 `uv.lock` (also the newest release) |
  | pandas | 3.0.3 | verl 0.9.1 `uv.lock` |
  | pyarrow | 24.0.0 | verl 0.9.1 `uv.lock` |
  | scipy | 1.17.1 | verl 0.9.1 `uv.lock` |
  | matplotlib | 3.11.0 | verl 0.9.1 `uv.lock` |
  | wandb | 0.27.2 | verl 0.9.1 `uv.lock` |
  | pytest | 9.1.0 | verl 0.9.1 `uv.lock` |
  | modal | 1.6.4 | not in verl's lock; newest release that resolves with the rest |

  `requirements.lock` pins all 260 transitive packages for the same target. 248 of its 259
  PyPI packages match verl 0.9.1's `uv.lock` exactly; the exceptions are numpy (see
  OBSERVATIONS O-002), modal and its dependencies, and verl itself. Install with
  `uv pip install -r requirements.txt -c requirements.lock`.
- **Why:** verl hard-pins vllm, torch and transformers to exact versions, so "the newest
  versions verl supports together" is whatever its newest release pins: there is no newer
  combination verl has released or tested. For the packages verl leaves unbounded
  (datasets, pandas, pyarrow, ...) the only set verl's CI actually ran together on the
  0.9.1 tag is its `uv.lock`, so we take those rather than today's newest. The study
  measures small numerical differences between engines; an untested library combination is
  a confound we can avoid for free. The transitive lock exists for the same reason: an
  unpinned numpy, tokenizers or flashinfer could drift between runs weeks apart.
- **Alternatives considered:**
  - *verl `main`* (torch 2.13.0, vllm 0.32.0, transformers 5.16.1): newer, but unreleased,
    so only pinnable by commit and not an official release.
  - *Newest of everything on PyPI* (vllm 0.34.0, torch 2.15.0, transformers 5.24.1):
    violates verl 0.9.1's exact pins.
  - *Newest PyPI release of the unbounded packages* (pandas 3.1.1, pyarrow 26.0.1,
    datasets 5.2.0, scipy 1.18.1, ...): these do resolve with verl 0.9.1, but verl has not
    run that combination.
  - *Installing verl's extras* (`verl[vllm,fsdp]`): pulls git-sourced and wheelhouse-only
    packages (mbridge, cupy-cuda13x, liger-kernel, trl) that plain pip cannot resolve the way
    verl's uv configuration does. Not installed for now; see Open question Q4.
- **Revisit if:** verl ships a release with newer pins and no run has completed yet; a bug
  in this set blocks the study; or the pinned wheels cannot run on the available GPUs
  (Open question Q2). Any change is a new entry and invalidates earlier runs.

## D-002 — Install flash-attn from verl's wheelhouse release, by URL and hash

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** `requirements.txt` installs flash-attn 2.8.3 from the direct URL
  `https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.11.0/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl`
  with `sha256=578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c`.
- **Why:** flash-attn 2.8.3 has only an sdist on PyPI, and a source build on Colab is slow
  and needs a matching CUDA toolkit. verl builds its own cp312 / torch 2.11.0 / cu130 wheel
  and this is the one published the day verl 0.9.1 was released. The wheelhouse's package
  index can no longer be used for it (OBSERVATIONS O-001), so the release asset is pinned
  directly; the hash makes a silent replacement fail the install.
- **Alternatives considered:** the wheelhouse simple index (now serves a torch 2.13 build
  under the same version number); building from the PyPI sdist; flash-attn 2.8.3.post2 from
  PyPI (not the version verl pins, also sdist-only); the 2026-11-13 rebuild
  `...-py3.12-torch2.11.0-cu130/flash_attn-2.8.3+cute.split.d51a4a1-...` (a patched variant
  that postdates verl 0.9.1).
- **Revisit if:** the release asset disappears (then mirror the wheel to Drive, or build
  from source and record the build), or P1 shows the trainer never imports flash-attn.

## D-003 — Colab installs into an isolated Python 3.12 virtualenv

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** `notebooks/colab_runner.ipynb` creates `/content/venv` with
  `uv venv --python 3.12`, installs the pinned stack there, and runs every script with that
  interpreter as a subprocess. Drive holds only `HF_HOME` and `RESULTS_DIR`. The notebook
  refuses to continue unless exactly one GPU is present and the NVIDIA driver is 580 or
  newer. It passes run configs to the launcher as `scripts/launch.py --config <yaml>`.
- **Why:** Colab's system Python ships its own torch and numpy and changes monthly;
  installing over it would leave a mix of our pins and Colab's packages. A venv makes the
  recorded library versions the whole truth, and `uv venv --python 3.12` keeps working if
  Colab moves its default Python past 3.12 (verl 0.9.1 requires <3.13). The driver check
  turns an obscure "CUDA not available" into a clear stop before a long install.
- **Alternatives considered:** `pip install -r requirements.txt` into the system Python
  (simpler, but not isolated); a venv on Drive (Drive is slow and has no symlinks);
  a Docker image (not available on Colab).
- **Revisit if:** the per-session install is too slow to be practical, or the launcher's
  command-line interface is designed differently in P1.

## D-004 — How env_check measures the vLLM-vs-HF gap

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** `scripts/env_check.py` compares the two engines as follows.
  - Both load `Qwen/Qwen2.5-0.5B-Instruct` with bf16 weights. The resolved model revision
    is recorded.
  - Prompts are chat-templated and tokenised once; both engines receive the same token ids.
  - Both decode greedily with every logit-shaping option off (vLLM: temperature 0, top_p 1,
    top_k 0, repetition_penalty 1; HF: a hand-written argmax loop, no `generate()`).
  - **First divergence** = first index where the two greedy continuations differ.
  - **Mean absolute log-prob gap per token** (the headline number) = vLLM's reported
    log-prob of each token it generated, minus HF's log-prob of that same token from one
    teacher-forced forward pass over prompt + vLLM tokens. All 64 tokens of all 3 prompts.
  - Also reported: the same gap against HF's free-running decode on the common prefix, max
    gap, signed mean, argmax flips, and the top-2 margin of each engine at the divergence.
  - vLLM gets the 3 prompts in one batched call; HF runs batch size 1 with its default
    attention implementation; log-softmax is taken in float32.
- **Why:** The teacher-forced comparison is the rollout-vs-trainer gap that CLAUDE.md
  requires every training step to log: the rollout engine picks the tokens, the trainer
  re-scores them. It is defined on all 64 tokens no matter where the greedy paths split,
  whereas comparing two free-running decodes is only meaningful before the first
  divergence. Sampling options are forced off because the model's own
  `generation_config.json` sets repetition_penalty 1.05, top_p 0.8 and top_k 20; picking
  those up on one side only would create a gap that is a configuration artefact, not
  numerics. Sharing token ids removes tokenisation as a second artefact.
- **Alternatives considered:** `model.generate(do_sample=False)` (applies the repetition
  penalty unless overridden, and its API moves between transformers versions); comparing
  only free-running decodes; forcing 64 tokens with `ignore_eos` / `min_new_tokens` (the two
  engines implement these differently, which would manufacture a divergence).
- **Revisit if:** P1 defines the per-step training metric differently (env_check should
  then match it), or Q3 below is answered in a way that changes the HF side.

## D-005 — "FSDP BF16" in C1 means verl's default FSDP precision

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** In C1, "FSDP BF16" is verl 0.9.1's FSDP engine at its defaults: fp32 master
  weights (`model_dtype: fp32`), parameters cast to bf16 for the forward and backward pass
  (FSDP `MixedPrecision(param_dtype=bf16, reduce_dtype=fp32, buffer_dtype=fp32)`), and the
  forward pass under `torch.autocast(dtype=bf16)`. It does not mean bf16 master weights.
  `scripts/env_check.py` now runs its HF side the same way: load fp32, cast parameters to
  `--dtype`, forward under autocast of `--dtype` (no cast and no autocast for float32).
  This supersedes the "both load bf16 weights" bullet of D-004; the rest of D-004 stands.
- **Why:** Answer to Q3 from the project owner. C1 is the default condition, and this is
  what verl does when nothing is overridden, so it is the mismatch people running verl
  actually have. Confirmed in verl 0.9.1 source: `verl/workers/engine/fsdp/transformer_impl.py`
  (`_build_module`, `_build_fsdp_module`, the autocast in the forward step) and
  `verl/trainer/config/engine/fsdp.yaml`.
- **Alternatives considered:** bf16 master weights (`model_dtype: bf16`): matches vLLM's
  weight dtype exactly, but is not verl's default and stores the optimizer's target in bf16.
- **Not settled by this entry:** C2 ("FSDP FP16"). By the same reading it would be verl with
  `mixed_precision.param_dtype: fp16` over fp32 master weights; confirm when
  `configs/conditions/` is written.
- **Known remaining differences between env_check's HF side and the real trainer:** no FSDP
  wrapper; batch size 1 with no sequence packing (verl's `use_remove_padding` path); no
  `torch.compile` (verl default `use_torch_compile: true`); log-probs from a float32
  log-softmax, where verl uses flash-attn's cross-entropy kernel when available. The
  per-step training metric in P1 must come from the real trainer, not from this script.
- **Revisit if:** a later pinned verl changes these defaults, or the gap env_check reports
  differs materially from the gap the trainer itself logs in P1.

## D-006 — Correction to D-001: verl's extras are installable from PyPI

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** One sentence in D-001, under "Alternatives considered", is wrong and is
  corrected here. It says installing `verl[vllm,fsdp]` "pulls git-sourced and
  wheelhouse-only packages (mbridge, cupy-cuda13x, liger-kernel, trl) that plain pip cannot
  resolve". In fact mbridge, cupy-cuda13x, liger-kernel, trl and TransferQueue are all
  published on PyPI (checked 2026-11-25). The accurate statement: the extras add about a
  dozen more packages; verl's own setup takes mbridge from a git commit and flash-attn from
  its wheelhouse through uv settings that a requirements file does not carry; and none of
  them is needed to prove the stack. The decision in D-001 is unchanged: the extras are not
  installed for now (Open question Q4).
- **Why:** The original sentence was written before checking PyPI. The log is append only,
  so the fix is a new entry rather than an edit to D-001.
- **Alternatives considered:** editing D-001 in place before the first commit (breaks the
  append-only rule).
- **Revisit if:** not applicable. Q4 remains the place where the extras question is decided.

## D-007 — Scripts run with the virtualenv activated and a headless plot backend

- **Date:** 2026-11-25
- **Phase:** P0
- **Decision:** Everything that launches project code (the notebook's `sh` helper, the
  README instructions, and later `scripts/launch.py`) runs it with the virtualenv
  activated: `VIRTUAL_ENV` set and `<venv>/bin` first on `PATH`, plus `MPLBACKEND=Agg`.
  This amends D-003, which said only "runs every script with that interpreter".
- **Why:** Found in the L4 dry run (OBSERVATIONS O-004). vLLM's sampler compiles its
  kernels at engine start using the `ninja` executable that lives in the venv's `bin`, so
  calling `<venv>/bin/python` directly fails. Colab's kernel also exports a matplotlib
  backend that does not exist in the venv, which breaks `import matplotlib` there.
- **Alternatives considered:** having each script prepend its interpreter's directory to
  `PATH` (works, but every entry point would need it, and it changes `env_check.py` after
  the dry run); installing ninja system-wide (unpinned).
- **Revisit if:** the pinned set gains prebuilt flashinfer kernels (see Q5), which would
  remove the need for ninja at run time.

## D-008 — Where rollout and trainer log-probs meet in verl 0.9.1's GRPO loop (data flow)

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** This entry records how verl 0.9.1 moves log-probs through one GRPO step,
  read from the source before any P1 code was written. P1 measures at step 4 below.
  All paths are in the `verl` package at tag v0.9.1.

  verl's default trainer is the "V1" trainer (`trainer.use_v1: true`,
  `trainer.v1.trainer_mode: sync`): `trainer/main_ppo.py` builds a `PPOTrainerSync`
  (`trainer/ppo/v1/trainer_sync.py`, base class in `trainer/ppo/v1/trainer_base.py`) and
  calls `fit()`. Tensors travel between components through a key-value store
  (TransferQueue), not as function arguments. One step (`_step_once`) is:

  1. **Rollout (vLLM).** `AgentLoopManagerTQ.generate_sequences`
     (`trainer/ppo/v1/agent_loop_tq.py`) sends each prompt with `temperature`, `top_p`,
     `top_k` from the rollout config, `repetition_penalty=1.0`, and
     `logprobs=rollout.calculate_log_probs` (default `True`). The vLLM server
     (`workers/rollout/vllm_rollout/vllm_async_server.py`) turns that into
     `SamplingParams(logprobs=0)`, which makes vLLM return the log-prob of the sampled
     token only, and reads `logprobs[token_id].logprob` for every generated token. The
     engine runs with `logprobs_mode=processed_logprobs`: the log-prob is taken after
     temperature, top-k and top-p have been applied. The list becomes the float32 tensor
     `rollout_log_probs` (`experimental/agent_loop/agent_loop.py`) and is stored with
     `responses` and `response_mask`.
  2. **Sample and reward.** The trainer takes a batch of keys from the replay buffer,
     scores it, and `_balance_batch` may append padding samples (tagged `is_padding`).
  3. **Recompute (FSDP actor).** `_compute_old_log_prob` calls
     `actor_rollout_wg.compute_log_prob(batch)` unless
     `algorithm.rollout_correction.bypass_mode` is true (default false; in bypass mode
     verl copies `rollout_log_probs` into `old_log_probs` and nothing is recomputed). The
     worker (`workers/engine_workers.py`, `infer_batch`) runs the FSDP engine in eval mode
     (`workers/engine/fsdp/transformer_impl.py`): bf16 parameters cast from the fp32
     masters, bf16 autocast (D-005), logits divided by the rollout temperature, then
     `logprobs_from_logits`, which uses flash-attn's cross-entropy kernel when flash-attn
     is importable and a plain log-softmax otherwise. The result is cut to the response
     tokens and stored as `old_log_probs`, with `entropy`.
  4. **The meeting point.** At the end of `_compute_old_log_prob` the trainer holds
     `rollout_log_probs`, `old_log_probs`, `responses` and `response_mask` for the same
     tokens. verl already calls `calculate_debug_metrics` here
     (`utils/debug/metrics.py`), which logs `training/rollout_probs_diff_{max,mean,std}`
     and a Pearson correlation. Those compare probabilities, not log-probabilities.
  5. **Advantages.** `_compute_advantage` reads both log-prob tensors again and always
     calls `compute_rollout_correction_and_add_to_batch`
     (`trainer/ppo/rollout_corr_helper.py`), which logs `rollout_corr/kl`,
     `rollout_corr/k3_kl`, perplexities and chi-squared in float32. Importance weights are
     only produced when `rollout_is` is set (default null).
  6. **Update.** `_update_actor` runs the PPO/GRPO loss with `old_log_probs` as the
     denominator of the policy ratio.
  7. **Weight sync.** `PPOTrainerSync.on_step_end` pushes the actor's weights to vLLM
     (`checkpoint_manager.update_weights`). vLLM starts with `load_format: dummy`, so its
     weights only ever come from the trainer.
  8. **Logging.** `_compute_metrics` adds reward, length and timing metrics, and
     `fit()` sends the whole dict to the tracking backends.

- **Why this matters for the study:**
  - In the default mode vLLM's log-probs never enter the loss. The loss ratio is
    trainer-over-trainer. The mismatch acts only through the data: tokens are sampled
    from the vLLM distribution and then treated as samples from the trainer's.
  - Rollout at step k and the recompute at step k use the same parameters (the weights
    synced at the end of step k-1), so `old_log_probs - rollout_log_probs` is engine and
    precision mismatch only, with no policy staleness mixed in. This holds for the sync
    trainer; it would not for the async trainers.
  - With `top_p < 1` or `top_k > 0`, vLLM's processed log-probs are renormalised over
    the truncated vocabulary while the trainer's are not, which would create a large gap
    that is configuration, not numerics. verl's defaults (`top_p: 1`, `top_k: -1`,
    `temperature: 1.0`) avoid this and C1 must keep them.
- **Alternatives considered:** n/a (a description, not a choice).
- **Revisit if:** the pinned verl version changes, or a run uses bypass mode or an async
  trainer mode, where steps 3-5 behave differently.

## D-009 — Design of the P1 measurement layer

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:**
  - **Definitions.** Per response token, `log ratio = trainer_logp - rollout_logp`
    (`old_log_probs - rollout_log_probs`); the importance ratio is its exponential,
    trainer probability over rollout probability. This is verl's own sign convention and
    the weight C4 will truncate. `src/mismatch_rl/metrics.py` computes, over the tokens
    where the response mask is on: mean and p99 of |log ratio|, the k3 KL estimate
    `mean(exp(x) - x - 1)` (an estimate of KL(rollout || trainer)), max and p99 of the
    importance ratio, and the fraction with |log ratio| > 0.1; the same for response
    positions 0-127, 128-511 and 512+. All arithmetic is float64.
  - **Hook.** A subclass of verl's `PPOTrainerSync` (`src/mismatch_rl/trainer.py`)
    overrides `_compute_old_log_prob`: it calls verl's method unchanged, then reads
    `rollout_log_probs`, `old_log_probs` and `response_mask` back from the key-value store
    the same way verl's `_compute_advantage` does, drops padding samples, and adds the
    metrics to the step's metric dict under `mismatch/`. It overrides `_compute_metrics`
    to write the complete per-step dict to a JSONL file after verl has assembled it.
    `src/mismatch_rl/train.py` is verl's own entry point with one change: it installs
    this subclass under the registry name `sync`.
  - **Outputs** in `$RESULTS_DIR/raw/<run_id>/`: `metrics.jsonl` (one line per step, every
    metric verl logs plus ours), `histograms/step_NNNNNN.parquet` (per-token log-ratio
    histogram, every `hist_freq` steps, default 100), `run_meta.json`. The same metrics go
    to wandb through verl's logger. A step that lacks a required metric raises.
- **Why:**
  - Step 4 of D-008 is the only place the two tensors exist for identical tokens under
    identical parameters, and it runs before any correction or rejection modifies the
    mask.
  - Subclassing keeps the pinned verl untouched and leaves verl's own computation of
    `old_log_probs` exactly as it is, so the measurement cannot change the training.
  - The trainer mode name must stay `sync` because verl branches on that string in six
    places (replay buffer choice, checkpointing); registering under a new name would
    silently change behaviour.
  - float64: at the gap sizes seen in P0 (about 1e-2) `exp(x) - x - 1` is about 5e-5,
    close to float32 rounding of `exp(x)`. verl's own `rollout_corr/k3_kl` is float32 and
    is kept in the log as a cross-check.
- **Alternatives considered:** monkeypatching `calculate_debug_metrics` (gets the tensors
  for free, but has no access to the step number or the run directory); reading verl's
  `rollout_corr/*` metrics only (no percentiles, no position buckets, float32, and they
  run after rejection sampling can alter the mask); forking verl (breaks the pin).
- **Revisit if:** the async trainers are used (the hook is written for `sync` only and
  asserts `parameter_sync_step == 1`), or metrics per sequence are needed, not per
  token.

## D-010 — Add TransferQueue to the pinned stack (answers Q4)

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** `requirements.txt` adds
  `TransferQueue @ git+https://github.com/Ascend/TransferQueue.git@434f8c476b4be24bc087e6e95070e64efcc739f9`
  and `requirements.lock` gains that one line (261 packages; every other pin unchanged).
  No other package from verl's extras is added.
- **Why:** verl 0.9.1's default trainer imports `transfer_queue` at module level
  (`trainer/ppo/v1/trainer_base.py`), so a GRPO run cannot start without it, yet it is not
  among verl's PyPI dependencies. The commit is the one verl 0.9.1's `uv.lock` resolves the
  package to, following the rule of D-001. Checked on a Colab VM: it installs, the import
  and pin tests pass, and verl's config composes. Its dependencies were already in the
  lock. This is a pin addition made before any run exists, not an upgrade.
- **Alternatives considered:** the PyPI release `TransferQueue>=0.1.10` that verl's PyPI
  metadata names (a later build than the one verl's lockfile tested); verl's legacy
  trainer (`trainer.use_v1=false`), which needs no TransferQueue but is deprecated and is
  not what verl runs by default.
- **Revisit if:** the smoke test shows another missing package (it would be added the
  same way, from verl's lockfile), or the git commit becomes unreachable.

## D-011 — The fields that define a condition, and provisional shared settings

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:**
  - **Condition fields.** `configs/conditions/c1.yaml` sets seven verl fields, and these
    are the only fields any condition may set: rollout engine (`rollout.name`), rollout
    precision (`rollout.dtype`), trainer master-weight precision
    (`actor.fsdp_config.model_dtype`), trainer forward precision
    (`actor.fsdp_config.mixed_precision`), and the correction settings
    (`rollout_correction.rollout_is`, `rollout_is_threshold`, `bypass_mode`).
    `src/mismatch_rl/runconfig.py` rejects a run whose base, model or run file sets any of
    them, and requires every condition file to set exactly the same keys. Only C1 is
    written; C0, C2, C3 and C4 are not, because their exact settings are not decided.
  - **Run structure.** run = `configs/base.yaml` + model file + condition file + run
    file. The run file may hold only: run_id, phase, purpose, condition, model, seed,
    total_steps, hist_freq. The seed drives verl's four seed fields. The config hash covers
    task, model identity, condition, all verl overrides, seed, steps and hist_freq, and not
    the run id or machine paths.
  - **Shared settings (provisional).** GRPO with no KL term and no entropy bonus,
    lr 1e-6, 64 prompts x 8 samples per step, one gradient update per step, prompts up to
    512 and responses up to 1024 tokens, temperature 1 with no top-p/top-k, validation and
    checkpoint every 25 steps. Chosen so the smoke test fits one Colab GPU; see Q6.
  - **Task for P1.** GSM8K in verl's own format (`src/mismatch_rl/data.py` mirrors verl's
    `examples/data_preprocess/gsm8k.py`), dataset revision pinned, scored by verl's GSM8K
    reward (strict `#### <number>` match). Model revision pinned to the one P0 measured.
- **Why:** CLAUDE.md says conditions differ only in the fields listed in the condition
  files, so the list has to exist before the first run and has to be enforced by code, not
  by review. The seven fields are the ones the five conditions are defined by (engine,
  the two precisions, correction). Responses up to 1024 tokens are needed for the 512+
  position bucket to have any tokens. One update per step keeps the trainer's weights
  equal to the rollout weights at every measurement (D-008).
- **Alternatives considered:** leaving `mixed_precision` out of the condition (verl's
  default equals C1, but C2 has to change it, so it must be a condition field);
  math-verify as the GSM8K scorer (it is in the pinned set, but verl's GSM8K reward is the
  one verl's examples and published numbers use); response length 512 (verl's quickstart;
  leaves the last bucket empty).
- **Revisit if:** a condition turns out to need a field outside the seven (C3's FP8
  rollouts probably need a quantisation field: add it to every condition file in one
  change), or Q6 is answered.

---

## D-012 — The P1 smoke test is not re-run from the committed tree

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** The P1 smoke run `p1_smoke_c1_qwen05b_gsm8k_s0` stands as it ran: on
  commit `9f43f2b` plus uncommitted changes (diff sha256 `369745b4ec20…` and the list of
  untracked files are in its `run_meta.json`), on an L4. It is not repeated from the P1
  commit `97d2a99`. Decided by the user.
- **Why:** The smoke test's job is to show that the measurement layer works end to end,
  and it did. Its numbers are not study results. The P1 commit holds the same code the
  run used, apart from files written after the run (logs, summary, plot).
- **Alternatives considered:** re-running 20 steps from `97d2a99` for a clean
  `git_dirty: false` record (about 25 minutes of L4 time; adds no information about
  whether the layer works).
- **Revisit if:** a smoke-run number is ever quoted outside this repo, or a later run
  from committed code disagrees with it beyond the run-to-run spread in O-011. Every run
  whose numbers enter `results/summary.parquet` as study data must start from a clean
  tree.

---

## D-013 — Shared GRPO hyperparameters for the 0.5B grid (answers Q6)

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** (the user's answer to Q6; values live in `configs/base.yaml`)
  - **Design goal.** Rollout-vs-trainer mismatch must be the ONLY off-policy source.
  - **One gradient update per rollout batch.** `ppo_mini_batch_size` = `train_batch_size`
    = 64 prompts, 8 rollouts each (512 sequences), `ppo_epochs` 1.
  - **Lengths.** `max_prompt_length` 512, `max_response_length` 1024.
  - **Sampling.** Training rollouts: temperature 1.0, top_p 1.0, top_k -1 (no truncation).
    Validation: greedy (`val_kwargs.do_sample` false, temperature 0), one response each.
  - **Optimiser.** Actor lr 1e-6, constant after 10 warmup steps
    (`optim.lr_scheduler_type: constant`, `optim.lr_warmup_steps: 10`); gradient clip 1.0
    (`optim.clip_grad`, the key verl 0.9.1's FSDP engine reads; `grad_clip` is its
    deprecated alias); weight decay 0.
  - **Loss.** `clip_ratio` 0.2 symmetric (`clip_ratio_low` = `clip_ratio_high` = 0.2, no
    clip-higher); `loss_agg_mode` token-mean; `use_kl_loss` false; KL coefficients 0
    (`actor.kl_loss_coef`, `algorithm.kl_ctrl.kl_coef`, `use_kl_in_reward` false);
    `entropy_coeff` 0.
  - **Length of a study run.** 300 steps (`total_steps` in the run YAML), validation every
    25 steps, checkpoint every 25.
  - **Before freezing.** Run C1 seed 0 for 100 steps
    (`configs/runs/p1_check_c1_qwen05b_gsm8k_s0.yaml`). If reward does not rise or training
    is unstable, propose ONE change (learning rate first) with evidence and wait for the
    user's approval. After that these values are frozen for all conditions and seeds.
  - **Enforced in code.** `runconfig.off_policy_problems` rejects a run unless
    `ppo_epochs` is 1, `ppo_mini_batch_size` equals `train_batch_size`, and training
    rollouts are sampled with top_p 1.0 and top_k -1. `tests/test_runconfig.py` pins every
    value above, so an edit of `base.yaml` fails a test.
- **Details the answer did not specify, set by Claude and open to correction:**
  - verl's warmup starts from zero: update k uses lr x (k-1)/10 for k <= 10, so the first
    update changes nothing and the full 1e-6 applies from update 11.
  - `clip_ratio_c` stays at verl's default 3.0 (the outer "dual clip" bound for negative
    advantages) and is written into `base.yaml` so it is recorded. With one update per
    batch the PPO ratio is new-trainer over old-trainer log-probs on unchanged weights,
    i.e. 1, so no clip bound is ever active in C0 to C3.
  - AdamW with verl's defaults for everything not listed (betas 0.9/0.999).
  - The token limit per micro-batch (4096, `configs/models/qwen2.5-0.5b.yaml`, O-008) is
    part of what gets frozen: micro-batches are accumulated into the one update, so it
    changes memory use and floating-point summation order, not the algorithm.
  - `rollout.do_sample: true` and `rollout.full_determinism: false` (D-014) are written
    out explicitly; both equal verl's defaults.
- **Why:** With one update per batch on the weights that produced the rollouts, the only
  difference between the distribution the tokens were sampled from and the one the
  gradient is taken under is the rollout-vs-trainer mismatch. More epochs or mini-batches
  would add ordinary PPO off-policy drift on top of it; truncated sampling would add a
  renormalisation gap (D-008); a KL or entropy term would pull on the policy for reasons
  other than reward.
- **Alternatives considered:** several mini-batches or epochs per rollout batch (standard
  PPO, more sample-efficient, but confounds the study); top_p < 1 for rollouts; a KL term
  against the initial policy for stability; cosine decay of the learning rate (makes the
  first 100 steps of a 300-step run differ from a 100-step run; constant does not).
- **Revisit if:** the 100-step check fails (then exactly one proposed change, with
  evidence, approved by the user), or a larger model needs different values (a new entry;
  these are the 0.5B values).

## D-014 — full_determinism stays off for all grid runs; noise is measured with seeds (answers Q7)

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** (the user's answer to Q7)
  - `rollout.full_determinism` is OFF for every grid run.
  - Instead: 3 seeds per condition. The noise floor is the seed-to-seed spread of the
    fitted A and tau within each condition.
  - Optional one-off: a 20-step run with `full_determinism` on, only to confirm the code
    path is correct. Its result goes in OBSERVATIONS.md; it is not a condition. Not run
    yet.
  - Possible future condition: batch-invariant kernels (`VLLM_BATCH_INVARIANT=1`, what
    verl's `full_determinism` switches on in vLLM). Not numbered and not part of the grid;
    adding it would be a new decision and must not change the meaning of C0 to C4.
- **Why:** Deterministic kernels change the numerics being studied, so turning them on
  would be a separate condition and not a neutral setting; they also slow training.
  O-011 already shows the size of the problem they would solve: the same weights and seed
  give validation results that differ by a problem or two, and step-1 rewards that differ.
- **Consequence:** a seed labels an independent repeat; it does not replay a run. Claims
  about a difference between conditions have to be compared against the within-condition
  spread over the 3 seeds.
- **Alternatives considered:** `full_determinism` on for all conditions (reproducible
  runs, but every condition would then be measured under kernels nobody trains with);
  one seed per condition (no noise floor).
- **Revisit if:** the seed-to-seed spread turns out as large as the differences between
  conditions (then more seeds, or the batch-invariant condition, would be needed).

## D-015 — wandb destination, how the key reaches a run, and .env handling (answers Q8)

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** (the user's answer to Q8)
  - **Destination.** Private project `train-inference-mismatch` under the user's personal
    entity (academic licence). Run name = run_id, group = condition, tags = [scale,
    condition, seed], e.g. `0.5b`, `C1`, `seed0`.
  - **Source of truth.** The local `metrics.jsonl` stays the source of truth; figures come
    only from `results/summary.parquet`. wandb is a viewer.
  - **Key.** `WANDB_API_KEY` is in `.env` in the repo root on the local machine.
    `scripts/launch.py` calls `load_dotenv()` at the top. On Colab the same variable comes
    from the Colab secret `WANDB_API_KEY`, on Modal from the Modal secret `wandb`;
    `load_dotenv()` does nothing there (no `.env`), and never overrides a variable that
    is already set.
  - **.env is off limits.** Never read, print, copy or edit `.env`; never write the key
    anywhere else. Added to CLAUDE.md: "Never read, print or edit .env; secrets come only
    from environment variables."
  - **Failures.** If wandb fails, the run switches to `WANDB_MODE=offline` and is synced
    later. A wandb failure never stops a run.
  - **Repo hygiene.** `.gitignore` covers `.env`, `.env.*`, `!.env.example`, `.netrc`,
    `wandb/`, `results/raw/`, `checkpoints/`, `__pycache__/`, `*.pt`, `*.safetensors`.
    `.env.example` holds only `WANDB_API_KEY=`.
  - **Pin.** `python-dotenv==1.2.2` added to `requirements.txt`. It was already in
    `requirements.lock` at that version (a dependency of vLLM's server stack, and the
    version in verl 0.9.1's own lock), so nothing installed changes and no earlier run is
    invalidated.
- **How it is implemented (Claude's choices, open to correction):**
  - verl passes project and name to `wandb.init` itself (`trainer.project_name`,
    `trainer.experiment_name` = run_id). Group and tags go through `WANDB_RUN_GROUP` and
    `WANDB_TAGS`, set by the launcher. The scale tag is a new `scale` field in the model
    YAML.
  - The wandb run id is set to the run_id with `WANDB_RESUME=allow`, so relaunching a run
    after a disconnect continues the same wandb run instead of creating a second one.
  - The entity is not written in the repo. wandb uses `WANDB_ENTITY` if it is set and
    otherwise the default entity of the key's account, which is assumed to be the personal
    one. Project visibility is a server-side setting; code cannot make a project private.
  - `src/mismatch_rl/wandb_guard.py` wraps `wandb.init`, `wandb.log` and `wandb.finish`
    inside the training process: a failed init retries offline, then disabled; a failed
    log or finish is reported (exception class name only) and swallowed.
  - With no key at all the launcher starts wandb offline, as before.
    `scripts/wandb_sync.py <run_id>` uploads a run's offline segments.
- **Why:** one private place to watch runs, grouped the way the grid is laid out, without
  the key ever entering the repo, a log or a results file; and without wandb, an outside
  service, being able to cost a run.
- **Alternatives considered:** `wandb login` on each machine (writes the key to `.netrc`,
  another place for it to live); reading `.env` by hand in the launcher (more code that
  touches the secret than one library call); a connectivity check before the run (an extra
  network round trip, and it cannot cover failures later in the run; the in-process guard
  covers both).
- **Revisit if:** the default entity turns out not to be the personal one (then set
  `WANDB_ENTITY` next to the key), or runs are moved to another tracker.
- **Note on the P1 smoke run:** its offline wandb segment was recorded under the old
  project name `mismatch-rl`. Syncing it as is would create a project of that name; it is
  better left unsynced.

---

## D-016 — Correction to D-013: the PPO ratio is close to 1 but not exactly 1

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:** One sentence in D-013 is wrong and is corrected here; D-013 is left as
  written. D-013 says that with one update per batch the PPO ratio is 1, "so no clip bound
  is ever active in C0 to C3". The P1 smoke run shows otherwise: `actor/pg_clipfrac` was
  nonzero in most steps (mean 3.8e-4, max 1.4e-3 of response tokens) and `actor/ppo_kl`
  ranged from -1.9e-4 to +1.3e-4 (OBSERVATIONS O-013). The outer bound `clip_ratio_c` was
  never active (`pg_clipfrac_lower` was 0 at every step).
- **Why:** The trainer computes log-probs for the same tokens on the same weights twice,
  once without gradients to get `old_log_probs` and once in the update, and the two passes
  do not agree exactly. So there is a third, small numerical gap inside the trainer, next
  to the rollout-vs-trainer gap this study is about, and the 0.2 clip acts on a few tokens
  in a few thousand because of it.
- **What does not change:** the values in D-013 and `configs/base.yaml`. The clip settings
  are the user's; `actor/pg_clipfrac`, `actor/pg_clipfrac_lower` and `actor/ppo_kl` are
  already logged at every step, so the size of this effect is on record for every run.
- **Alternatives considered:** editing D-013 in place (the log is append only).
- **Revisit if:** the clipped share grows during a run or differs between conditions; then
  it is a confound and needs its own measurement (see Q11).

---

## D-017 — The 100-step C1 check runs on Modal (one exception), with a $30 cap enforced by modal_budget.py

- **Date:** 2026-11-25
- **Phase:** P1
- **Decision:**
  - **Exception.** The 100-step pre-freeze check `p1_check_c1_qwen05b_gsm8k_s0` (D-013)
    runs on Modal, on one A100 40GB. Decided by the user ("use modal") after Colab refused
    both an A100 and an L4 for about 25 minutes (`Service Unavailable`). GPU type chosen by
    the user. CLAUDE.md's rule is unchanged: Modal is for multi-GPU and FP8 runs, and this
    run is neither. It is allowed as a named exception, not as a new rule.
  - **Budget.** Total Modal cap for the project: $30, set by the user. This launch was
    approved by the user at about $3.30 expected and at most $6.52 (2.5 h timeout x
    $2.61/h: A100 40GB $2.10, 4 cores $0.19, 40 GiB RAM $0.32; prices from
    modal.com/pricing read 2026-11-25).
  - **How the cost rule is enforced (new code).** `scripts/modal_budget.py` approves a
    launch only if (1) the run is multi-GPU, or FP8 (condition C3), or listed under
    `exceptions` in `modal/budget.yaml` with its decision id; (2) the GPU has a price in
    that file; (3) the worst case, hourly rate x timeout, fits in what is left of the cap.
    Approvals go to the append-only `modal/ledger.jsonl`. `modal/app.py` refuses to define
    the Modal app without a fresh, unused approval id, and takes GPU type and timeout from
    the approval. `scripts/modal_launch.py` does both steps. After a run,
    `modal_budget.py --settle` replaces the worst case with the hours actually used.
  - **Same run, different host.** Inside the container the run starts exactly as on
    Colab: `python scripts/launch.py --config <yaml>`, same YAML, same pinned stack
    (`requirements.txt` + `requirements.lock`). Outputs go to the Modal Volume
    `mismatch-rl`; `scripts/modal_fetch.py` copies the logs back. The git commit and
    uncommitted-change hash are read on the launching machine and recorded in
    `run_meta.json`, together with Modal's task and image ids.
- **Platform differences from Colab (recorded, not controlled):** base image
  `nvidia/cuda:13.0.2-devel-ubuntu24.04` with Modal's Python 3.12 (Colab: its own Ubuntu
  24.04 image, Python 3.12.3 from uv); host driver 610.57.04 / CUDA 13.3 (Colab: 580.82.07
  / CUDA 13.0); the compiler that builds vLLM's sampling kernels comes from that image
  (Q5). Each run's `run_meta.json` records GPU, driver, nvcc and gcc.
- **wandb.** D-015 expects a Modal secret named `wandb`. It does not exist in the Modal
  workspace, and creating it would mean copying the key out of `.env`, which Claude must
  not do. This run therefore logs to wandb offline on the Volume; the user can create the
  secret, and `scripts/wandb_sync.py` uploads the offline run.
- **Client version.** `requirements.txt` pins modal 1.6.4; the launching machine has 1.4.2
  installed. `scripts/modal_launch.py` runs the pinned client through `uvx` instead of
  changing the local installation.
- **Why:** the check blocks the P2 runs and Colab had no GPU to give. A cap enforced in
  code, against the worst case and before anything starts, is what CLAUDE.md asks for
  ("never launch on Modal without scripts/modal_budget.py approving the cost").
- **Alternatives considered:** keep waiting for Colab (free of extra cost, unknown delay);
  an L4 on Modal (same GPU as the smoke test, about $2.60, slower); changing CLAUDE.md so
  single-GPU runs may go to Modal in general (a larger decision than one run needs; see
  Q12).
- **Revisit if:** Colab stays unavailable for the grid (then Q12 has to be answered), or
  the $30 cap is reached.

---

## D-018 — The shared hyperparameters in configs/base.yaml are frozen

- **Date:** 2026-11-26
- **Phase:** P1
- **Decision:** (the user's) `configs/base.yaml` is frozen as of the 100-step C1 check: the
  values of D-013, unchanged, for all conditions and seeds. The file's status comment now
  reads "frozen 2026-11-26, see DECISIONS.md". From here no hyperparameter changes without
  the user's explicit approval and a new DECISIONS.md entry.
- **Why:** the check D-013 asked for passed (OBSERVATIONS O-015, run
  `p1_check_c1_qwen05b_gsm8k_s0`): training reward rose from 0.013 (steps 1-10) to 0.645
  (steps 76-100), greedy validation accuracy from 0.000 to 0.527, with no non-finite
  values and no collapse, so no change was proposed. Conditions are only comparable if
  everything outside the condition fields is identical, and a value changed after the
  first grid run would invalidate that run.
- **How it is held in place:** `tests/test_runconfig.py` pins the D-013 values and checks
  the status line, so an edit of the file fails a test. The config hash of the check run
  (`372835dd…`) is pinned in a test too: adding the launcher features of D-019 and D-021
  did not move it. CLAUDE.md now carries the rule.
- **Alternatives considered:** a longer check before freezing (300 steps would show the
  plateau, but that is P2's run and it must already use the final values); freezing only
  the optimiser settings and leaving logging keys free (one frozen file is easier to
  check than a list of which keys count).
- **Revisit if:** the P2 300-step run shows instability the 100-step check could not (the
  gradient norm reached the 1.0 clip in 4 of the last 35 steps, O-015), or a larger model
  needs different shared values. Either way: the user's approval and a new entry first.

---

## D-019 — GPU type: the grid runs on A100; C3 gets a matched C1 baseline on H100 (answers Q10)

- **Date:** 2026-11-26
- **Phase:** P1
- **Decision:** (the user's answer to Q10)
  - **Grid.** All 0.5B grid runs (C0, C1, C2, C4, all seeds) run on an A100 80GB. An A100
    40GB only if the 80GB is unavailable, and the GPU type is recorded in every row.
  - **L4.** Only for smoke tests and evaluation, never for grid runs.
  - **Launcher.** `scripts/launch.py` refuses to start a grid run if the GPU is not an
    A100, with a clear error, unless the run config sets `allow_gpu` explicitly.
  - **C3 baseline.** C3 needs Hopper, so there is a matched baseline: C1 at 0.5B on Modal
    H100:1, seeds 0-2, run ids `q05b__c1h100__s{0,1,2}`. C3 is compared ONLY against this
    baseline. The same runs serve as a cross-hardware check (C1 on A100 vs C1 on H100),
    reported in the paper.
- **Why:** the GPU type changes the numbers, not just the speed. P0 found the same engine
  giving different log-probs on an A100 and an L4, by about as much as the vLLM-vs-HF gap
  (O-007); in P1 the trainer's two passes agreed exactly on the A100 and not on the L4
  (O-013, O-017). Mixing GPU types inside a comparison would confound condition with
  hardware. C3 cannot run on an A100, so it gets its own same-hardware reference instead
  of being compared across hardware.
- **How it is implemented (Claude's choices, open to correction):**
  - *What counts as a grid run.* Every run except one with `purpose: smoke`. A run file
    that leaves `purpose` out is therefore held to the rule. No evaluation-only run type
    exists yet; when one is added its purpose joins the any-GPU list.
  - *The check.* `runconfig.gpu_problem()`: the GPU's name as `nvidia-smi` reports it must
    contain `A100`, or, if the run file has `allow_gpu: <type>`, that type (C3 and the
    baseline will set `allow_gpu: H100`). It runs in `launch.py` before the run directory
    is created. 40GB and 80GB are both accepted; on a 40GB the launcher prints that the
    80GB is preferred. `--dry-run` prints the rule.
  - *`allow_gpu` is not in the config hash.* So `q05b__c1h100__s0` has the same config
    hash as the A100 C1 seed-0 run, which is what "matched" means and can be checked.
  - *Recorded in every row.* `results/summary.parquet` already had a `gpu` column from
    `run_meta.json`. It now lists every GPU a run used across relaunches, not only the
    first, so a relaunch on other hardware cannot go unseen. Existing rows are unchanged.
  - *Modal.* The three baseline run ids are listed under `exceptions` in
    `modal/budget.yaml`, tied to H100; `modal_budget.py` refuses them, and C3, on any
    other GPU type. CLAUDE.md's Modal rule now names the baseline.
  - *Not done yet.* The three run YAMLs are not written: a run file needs a `phase`, and
    which phase holds C3 and its baseline has not been stated (Q15). In wandb they will
    sit in group `C1` with the A100 runs; the run id and the recorded GPU tell them apart.
- **Alternatives considered** (from Q10): whatever GPU Colab hands out, with GPU type as a
  nuisance factor (cheaper to schedule, but hardware noise is the size of the effect);
  L4 throughout because it is the one that can always be had (slowest, and the trainer
  disagrees with itself there, O-013); comparing C3 on H100 with C1 on A100 (confounds
  FP8 with Hopper).
- **Revisit if:** A100s cannot be had in practice even with the fallback of D-020; or the
  A100 40GB and 80GB turn out to give different numbers (Q14), which would make "A100" two
  hardware types.

---

## D-020 — Single-GPU runs may fall back to Modal, under conditions, with a separate $150 cap (answers Q12)

- **Date:** 2026-11-26
- **Phase:** P1
- **Decision:** (the user's answer to Q12)
  - CLAUDE.md is updated: single-GPU runs may go to Modal only if (a) Colab has failed to
    assign an A100 for 24 hours or the Colab quota is exhausted, AND (b) the user approves
    each batch.
  - Fallback runs use Modal A100-80GB (not H100) to keep the hardware identical.
  - Total fallback cap: $150, tracked as a separate line in the ledger and enforced by
    `scripts/modal_budget.py`.
  - Every fallback run and its reason is logged in OBSERVATIONS.md.
- **Why:** Colab refused GPUs repeatedly in P0 and P1 (O-006, O-012, O-014), and the grid
  is 12 single-GPU runs that all need the same GPU type (D-019). Without a fallback the
  grid depends on Colab's supply; with an unconditional one, the "Colab first" rule and
  the spending limit would mean nothing.
- **How it is enforced (Claude's choices, open to correction):**
  - `modal/budget.yaml` has a `fallback` block: `cap_usd: 150`, `gpu: A100-80GB`, and a
    list of `batches`, empty today. One batch is one approval by the user: an id, the day
    it was approved, the reason (`colab_no_a100_24h` or `colab_quota_exhausted`), the id of
    the OBSERVATIONS.md entry that records it, and the run ids. Claude adds a batch only
    after the user approves it in the conversation.
  - `modal_budget.py` approves a single-GPU, non-FP8, non-exception run only if it is in
    such a batch, the batch has all four fields, the observation id exists as a heading in
    OBSERVATIONS.md, the GPU asked for is A100-80GB, and the worst case fits in what is
    left of the $150. Anything else is refused with the reason.
  - The script cannot verify the 24 hours itself. That claim lives in the observation
    entry, which has to exist before a launch is approved, and in the user's approval.
  - **Ledger.** The user's message names `modal_ledger.csv`. The ledger that exists and is
    committed is `modal/ledger.jsonl` (D-017), append only, with three kinds of record per
    launch. It is kept, and every new approval carries `budget_line: main` or `fallback`;
    records from before this decision count as main. `modal_budget.py --status` shows the
    two lines separately: main $30.00 cap, $2.35 committed; fallback $150.00 cap, $0.00
    committed. If a CSV is wanted, it can be produced from the JSONL.
  - The $30 cap of D-017 is unchanged and is now the main line: multi-GPU, FP8 and the
    listed exceptions.
- **Alternatives considered:** one combined cap (a slow week on Colab could then use up
  the money meant for C3); letting any single-GPU run go to Modal (CLAUDE.md's rule would
  mean nothing); fallback on whatever GPU Modal has free (breaks D-019).
- **Revisit if:** the fallback line is used up before the grid is complete, or Colab's
  supply makes the fallback the normal path, in which case running the whole grid on
  Modal A100-80GB would be the cleaner design.

---

## D-021 — Pre-registered analysis: the learning-curve fit, its uncertainty and the comparisons (answers Q9)

- **Date:** 2026-11-26
- **Phase:** P1
- **Decision:** (the user's answer to Q9, recorded as given; fixed before any grid run exists)
  - **Primary metric:** greedy validation accuracy, evaluated every 25 steps.
  - **Model:** R(t) = A - (A - R0) * exp(-t / tau), t in training steps, R0 fixed to the
    measured step-0 accuracy; fit A in [0, 1], tau > 0 with scipy `curve_fit`, one fit per
    seed.
  - **Report:** A (plateau) and t90 = tau * ln(10) (steps to 90% of the gain).
  - **Saturation flag:** if fitted A exceeds the max observed validation accuracy by more
    than 0.05, mark the run "unsaturated" and report A as a lower bound.
  - **Uncertainty:** hierarchical bootstrap (resample seeds, then validation problems),
    10,000 resamples, 95% CIs.
  - **Primary comparisons, with Holm correction:** C1 vs C0, C1 vs C2, C1 vs C4 (all
    A100), and C3 vs C1-H100.
  - **Secondary (report, no tests):** the same fit on training reward; a power-law fit
    compared by AIC.
  - **Timing:** the fit is implemented now in `src/mismatch_rl/fit.py` with tests on
    synthetic curves, and is not run on real data until the grid is complete.
- **Why:** the study's two questions map onto the two fitted numbers: does mismatch lower
  the plateau (A), and does it slow learning (t90). Fixing the model, the flag, the
  resampling scheme and the list of comparisons before the data exists removes the
  freedom to choose them after seeing which way the results point. Q9's earlier reading
  (D-014 spoke of "the fitted A and tau") is replaced by this.
- **How it is implemented:**
  - `fit.fit_curve(steps, values)`: R0 is the value at step 0; the fit uses the points
    after step 0 (the curve passes through step 0 by construction), bounds A in [0, 1]
    and tau >= 1e-6. Returns A, tau, t90, the unsaturated flag, RSS and AIC.
  - `fit.bootstrap_condition(...)`: takes, per seed, a 0/1 array (validation steps x
    validation problems). Each resample draws seeds with replacement, then problems with
    replacement within each drawn seed, refits, and averages A and t90 over its seeds.
    10,000 resamples of 3 seeds x 1319 problems take about 15 seconds.
  - `fit.interval`, `fit.compare`, `fit.holm`, `fit.fit_power_law`, `fit.aic_difference`.
  - `tests/test_fit.py` (16 tests, synthetic curves only): exact and noisy recovery of A
    and tau, R0 taken from step 0, the unsaturated flag on both sides of the 0.05 margin,
    the bounds, flat and falling curves, AIC choosing the model that generated the data,
    bootstrap coverage and reproducibility, seeds being resampled, a real difference
    found and an absent one not, Holm on a worked example.
  - The module reads no files, so it cannot be pointed at real data without new code.
- **A consequence for the runs (new launcher behaviour):** resampling validation problems
  needs each problem's outcome at each validation, and until now only the accuracy was
  saved. `scripts/launch.py` now sets verl's `trainer.validation_data_dir` to
  `<run_dir>/validation/`, where verl writes one JSONL per validation step with every
  problem's prompt, answer and score, and it fails a run in which a validation left no
  such file. This is a launcher path, not a value in `configs/base.yaml`; it changes no
  computation and no config hash. It has not been exercised on a GPU yet: the 20-step
  smoke test before the P2 run will do that.
- **Details the answer does not fix** (implemented in the simplest form, listed as Q13,
  to be confirmed before the grid is complete): the power-law form; how a comparison's
  p-value is computed; whether Holm covers the four comparisons per quantity or all eight
  across A and t90; the condition-level estimate being the mean of its per-seed fits.
- **Alternatives considered:** fitting R0 as a third parameter (step 0 is measured, and
  three parameters on 12 points fit worse); reporting tau itself (t90 reads directly as
  steps); a pooled fit per condition (hides seed-to-seed spread, which is the noise floor
  of D-014); bootstrap over seeds only (ignores that 1319 problems are a sample).
- **Revisit if:** most runs are flagged unsaturated at 300 steps (then A is a lower bound
  everywhere and the plateau question is not answered by this design), or the exponential
  is clearly the worse model by AIC across conditions. A change after grid data exists
  must be reported as a deviation from this entry, not made silently.

---

## D-022 — The training reward is math-verify on the answer after the last "####" (changes D-018, answers Q17)

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (the user's answer to Q17)
  - **Training reward:** math-verify on the text after the last `####`; 1 if it equals
    the ground truth, 0 otherwise. This replaces verl's built-in GSM8K scorer (an exact
    string match on `#### <number>`), which D-011 chose and D-018 froze. It is a change to
    the frozen setup, approved by the user, and recorded here as such.
  - **Validation** logs two metrics every 25 steps on the same greedy generations:
    `val_acc_strict` (the training reward's extractor) and `val_acc_flex` (math-verify on
    the last answer anywhere in the response, no format requirement).
  - **Tests:** 20 hand-written cases covering both extractors, including `#### 18.00`,
    `#### $18`, `#### 1,000`, a missing `####`, and several `####` (the last one counts).
  - **Re-check:** because the reward changed, the 100-step C1 check (seed 0, A100) is run
    again before P2. If reward still rises and training is stable, the freeze is
    re-confirmed in a new entry; if not, work stops and the result is reported.
  - **Observation to log:** step-0 accuracy under both metrics, and the share of step-0
    responses that contain `####`.
- **Why:** verl's string match scores correct answers as wrong when they are written as
  `18.00`, `$18` or `1,000`. math-verify compares values. Keeping the `####` requirement
  keeps the training signal close to the one the 100-step check measured.
- **How it is implemented (Claude's choices, open to correction):**
  - `src/mismatch_rl/reward.py`. *Strict*: the first non-empty line after the last
    `####` (so `#### 18` followed by more text is read as 18, not as the last number
    further down; `####` with nothing after it scores 0). *Flex*: the whole response;
    math-verify takes a `\boxed{}` answer if there is one, else the last number or
    expression. The model's answer is parsed with math-verify's expression and LaTeX
    extractors, the ground truth with the expression extractor; `math_verify.verify`
    decides equality.
  - verl calls the reward from a thread pool, and math-verify's time limits use
    `signal.alarm`, which only works in a main thread. Grading therefore runs in a pool of
    two spawned worker processes, where math-verify's own 5-second limits work, with a
    30-second limit per response on top. A response that is not graded in time scores 0 on
    both metrics and is counted in `reward_timeout`. 512 responses of about 4,800
    characters take 0.4 s through the pool on a laptop.
  - `compute_score` returns `score` (= strict, the training reward), `acc` (= strict, so
    verl's headline `val-core` metric is the strict accuracy), `acc_strict`, `acc_flex`,
    `has_hashes` and `reward_timeout`. verl writes every field into the per-problem
    validation files, so the bootstrap can use either metric. The trainer hook renames
    verl's per-field means to `val_acc_strict`, `val_acc_flex` and `val_has_hashes`; a
    validation step without both accuracies fails the run.
  - Wired in through `reward.custom_reward_function` in `configs/base.yaml`
    (`pkg://mismatch_rl.reward`, `compute_score`). `math-verify==0.9.0` was already in
    `requirements.txt` and the lock, so no package changes.
- **Consequences:** the config hash of every run changes. The P1 run YAMLs now resolve to
  a configuration they did not run with; `launch.py` refuses to relaunch them because
  their recorded hash no longer matches. Their results stay valid for what they were.
  D-018's freeze is suspended until the re-check passes.
- **Alternatives considered:** math-verify on the last answer anywhere as the training
  reward (no format learning at all; a larger change from what the check measured); keep
  verl's scorer (marks some correct answers wrong).
- **Revisit if:** `reward_timeout` is ever nonzero for more than a handful of responses
  in a run, or strict and flex disagree in a way that shows an extraction mistake (for
  example the model regularly putting its answer on a later line than the one read).

---

## D-023 — Update to the pre-registration (D-021): the primary metric is val_acc_flex

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (the user's) the primary metric for the A and t90 fit of D-021 is
  `val_acc_flex`: greedy validation accuracy under math-verify on the last answer
  anywhere in the response. `val_acc_strict` is secondary and is reported alongside,
  fitted the same way. Everything else in D-021 stands: model, R0 fixed to the measured
  step-0 value, the saturation flag, the hierarchical bootstrap over seeds and validation
  problems, the comparisons and the Holm correction.
- **Why:** with a strict-format reward, early gains are dominated by format learning
  (the model learning to write `####`), which would contaminate t90: t90 would measure how
  fast a format is picked up, not how fast reasoning improves. The flex metric does not
  depend on the format, so its curve reflects whether answers are right.
- **Status:** an amendment made before any grid run exists, not a deviation from the
  pre-registration.
- **What changes in code:** nothing in `src/mismatch_rl/fit.py`, which takes any 0/1
  matrix. The analysis will build those matrices from `acc_flex` (primary) and
  `acc_strict` (secondary) in each run's `validation/<step>.jsonl`.
- **Alternatives considered:** strict as primary (matches the training reward exactly,
  but mixes format learning into t90); fitting only flex (strict is needed to see how much
  of the reward curve is format).
- **Revisit if:** the flex extractor turns out to misread answers often enough to bias
  the curve (to be checked on the step-0 and step-100 validation files of the re-check).

---

## D-024 — Checkpoints: every 25 steps, keep the last 2 plus every 100th; on Drive on Colab

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (P2 spec item 4) checkpoint every 25 steps (unchanged), keep the last 2
  and every 100th step. On Colab the run directory, and with it the checkpoints, is on
  Google Drive (`RESULTS_DIR`); on Modal it is the Volume. `scripts/launch.py` resumes
  from the latest checkpoint automatically (verl's `resume_mode: auto`, unchanged).
- **How it is implemented (Claude's choices):**
  - verl's rotation (`trainer.max_actor_ckpt_to_keep`) is turned off (`null`). It keeps
    its list of checkpoints in memory, so after a resume it no longer knows about the
    checkpoints written before it, and it cannot keep every 100th. The P1 check on Modal
    shows the first point: after its rotation, `global_step_25` and `global_step_50`
    still exist, holding only `data.pt` (it deletes the `actor/` folder, not the step
    folder).
  - `src/mismatch_rl/checkpoints.py` reads the folder after every save and deletes
    whole `global_step_N` folders that are neither among the last 2 complete ones (up to
    the step in `latest_checkpointed_iteration.txt`) nor a multiple of 100. A folder newer
    than that step (a save cut short) is left alone, and nothing is deleted while no
    complete checkpoint is recorded. Called from the trainer hook's `_save_checkpoint`.
  - A 300-step run ends with steps 100, 200, 275 and 300.
- **Size:** one checkpoint of the 0.5B model is 6.5 GB (FSDP weights in fp32, 2.5 GB;
  AdamW state, 3.95 GB; read from the P1 check's checkpoint on the Modal Volume). A
  finished 300-step run keeps four, about 26 GB. A grid of 12 single-GPU runs would keep
  about 310 GB on Drive.
- **Alternatives considered:** keeping verl's rotation and copying every 100th aside (a
  6.5 GB copy on Drive, and stale checkpoints after a resume remain); keeping every 100th
  as weights only, 2.5 GB instead of 6.5 GB (not what the spec asks; possible if Drive
  space runs short).
- **Revisit if:** Drive space runs short, or writing 6.5 GB to Drive every 25 steps costs
  a large share of the run time (measured in P2).

---

## D-025 — Validation on a fixed 500-problem subset of the GSM8K test split

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (P2 spec item 3) validation every 25 steps, greedy, on a fixed subset of
  500 of the 1,319 GSM8K test problems. The ids are in `configs/gsm8k_val_ids.json`.
- **How it is implemented (Claude's choices):**
  - Drawn once by `scripts/make_val_ids.py`: `sorted(numpy.random.default_rng(0)
    .choice(1319, size=500, replace=False))`, numpy 2.3.5. The ids are test-split row
    indices at the pinned dataset revision. `--check` verifies the committed file.
  - `configs/base.yaml` names the file (`task.val_ids`). The config hash includes a
    SHA-256 of its contents, so a different subset is a different configuration.
  - `src/mismatch_rl/data.py` writes `test_val500_<digest>.parquet` from the prepared
    test split. It checks that the ids file was drawn from the same revision and row
    count, and that all 500 problems are found.
- **Why (from the spec):** a fixed subset makes every validation in every run use the
  same problems, and costs less than the full test split.
- **Cost to precision:** at accuracy 0.5 one validation's standard error is about 0.022
  on 500 problems, against 0.014 on 1,319. The bootstrap of D-021 resamples from these
  500 problems.
- **Alternatives considered:** the full test split (tighter intervals, slower
  validation); a subset stratified by problem difficulty (no difficulty labels in GSM8K).
- **Revisit if:** the intervals on A or t90 come out too wide to separate the conditions.

---

## D-026 — Every training setting of the 0.5B runs and where it comes from

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (P2 spec item 1) the record below. It lists every setting of a C1 run of
  Qwen2.5-0.5B-Instruct on GSM8K and its source: the user's decisions, CLAUDE.md, choices
  Claude made and recorded earlier, or verl 0.9.1's defaults (read from the pinned
  wheel's `_generated_ppo_trainer.yaml`). Nothing here changes a value.
- **File name:** the spec names `configs/models/qwen05b.yaml`. The model file already
  exists as `configs/models/qwen2.5-0.5b.yaml`, and it is kept under that name: renaming
  it changes no setting, would break the references in the P1 and P2 run files, and the
  `model` column of the summary already says `qwen2.5-0.5b`.

  | Setting | Value | Source |
  |---|---|---|
  | Model | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae5576` | project scope; revision measured in P0 (D-004) |
  | Rollout and actor on one GPU | verl hybrid engine (colocated), 1 node x 1 GPU | verl default `hybrid_engine: true`; CLAUDE.md (Colab = single GPU) |
  | GPU | A100, 80GB preferred, 40GB if no 80GB | user, D-019 |
  | Algorithm | GRPO, advantages normalised by the group's std | user, D-013; normalisation is verl's default |
  | Prompts x rollouts per step | 64 x 8 | user, D-013 |
  | Updates per step | 1 (mini-batch 64 = batch 64, 1 epoch) | user, D-013; enforced by `runconfig.py` |
  | Learning rate | 1e-6, linear warmup from 0 over 10 updates, then constant | user, D-013 |
  | Optimiser | AdamW, betas (0.9, 0.999), eps 1e-8 | verl defaults; eps is torch's (verl does not set it) |
  | Weight decay | 0 | user, D-013 (verl's default is 0.01) |
  | Gradient clipping | global norm 1.0 | user, D-013 |
  | PPO clip | 0.2 both sides; dual-clip bound 3.0 | user, D-013; 3.0 is verl's default |
  | Loss aggregation | token-mean | user, D-013 |
  | KL penalty / reference model | none: no KL loss, no KL in reward; no reference model is built | user, D-013 |
  | Entropy bonus | 0 | user, D-013 |
  | Prompt / response length | 512 / 1024 tokens; overlong prompts dropped, never cut | user, D-013; dropping is Claude's (D-011) |
  | Training sampling | temperature 1.0, top-p 1.0, top-k off | user, D-013; why: D-008 |
  | Validation | greedy, 1 sample, every 25 steps, before step 1 too | user, D-013; CLAUDE.md |
  | Validation set | 500 fixed test problems | P2 spec, D-025 |
  | Reward | math-verify after the last `####`, 1 or 0 | user, D-022 |
  | Steps | 300 (100 for the re-check) | user, D-013 |
  | Rollout engine and precision | vLLM, bf16 | condition C1 (D-011) |
  | Trainer precision | FSDP, fp32 master weights, bf16 compute, fp32 reduce | condition C1 (D-005) |
  | Deterministic kernels | off | user, D-014 |
  | Seeds | run seed drives data, rollout, data-loader and FSDP seeds | Claude, D-011 |
  | vLLM memory share | 40% of GPU memory | Claude, model file (sized for the 24 GB L4 in P1); kept on the A100 so the check and grid run identically |
  | Micro-batch tokens | 4,096 in the update, 8,192 in the no-gradient pass | Claude, model file (O-008) |
  | Sequence packing | dynamic batch size, padding removed | Claude, D-011 |
  | Gradient checkpointing | off | Claude, model file |
  | vLLM scheduling | up to 256 sequences, 8,192 batched tokens, prefix caching, chunked prefill | verl defaults |
  | Data order | training set shuffled; validation not shuffled | verl defaults |
  | Checkpoints | every 25 steps; last 2 + every 100th | CLAUDE.md; P2 spec, D-024 |
  | Resume | automatic, from the latest checkpoint | CLAUDE.md |
  | Correction | none (C1) | condition C1 |

- **Why:** the spec asks for every hyperparameter and its source in one place.
- **Alternatives considered:** larger micro-batches on the A100 (faster, but the batch
  shape changes the trainer's numerics, O-017; the measured mismatch depends on them).
- **Revisit if:** any row changes; that needs its own entry first (D-018).

---

## D-027 — The P2 A100 runs go to Modal now: the user waives D-020's 24-hour condition for this batch

- **Date:** 2026-11-27
- **Phase:** P2
- **Decision:** (the user's: "go ahead and do it on modal") the 100-step re-check and
  the 300-step P2 run run on Modal, one A100-80GB, as fallback batch F1, charged to the
  $150 fallback line. Colab had refused an A100 twice in about 20 minutes (O-019), so
  condition (a) of D-020 (24 hours without an A100, or the quota exhausted) was not met.
  The user waived it for this batch; the waiver is recorded as such, not as a 24-hour
  failure. CLAUDE.md's rule is unchanged for later batches.
- **Expected cost** (prices in `modal/budget.yaml`, A100-80GB with 4 cores and 40 GiB:
  $3.01/h): re-check about 1 h, about $3 (worst case 2.5 h, $7.52); P2 run about 2.8 h
  over two launches because of the deliberate kill and resume, about $8.50 (worst case
  1.5 h + 4 h, $16.54). About $11.50 expected, $24.06 reserved at most.
- **How it is enforced:** `modal_budget.py` accepts a third fallback reason,
  `user_waived_24h_rule`, only together with the decision entry that records the waiver.
  The batch lists exactly the two run ids above.
- **Consequences:** checkpoints are on the Modal Volume, not Drive (D-024 allows either).
  The kill and resume test becomes: stop the Modal app mid-run, launch again with a new
  approval, resume from the Volume. The 20-step smoke test runs on a Colab L4 (smoke
  tests may use any GPU, D-019).
- **Alternatives considered:** keep retrying Colab for up to 24 hours (free in money, an
  unknown delay); the main line's exceptions list (would use $24 of the $27.65 left there,
  which the H100 runs need, Q16).
- **Revisit if:** the grid needs the same waiver; then the fallback rule itself should be
  changed.


## D-028 — The P2 300-step run goes ahead as a diagnostic; the freeze is not re-confirmed yet (answers Q19)

- **Date:** 2026-12-01
- **Phase:** P2
- **Decision:** (the user's: "Run P2 as diagnostic", option (c) of Q19) the 300-step P2
  run `p2_c1_qwen05b_gsm8k_s0` runs on the unchanged `configs/base.yaml` (D-022 to D-026),
  including the kill and resume of spec item 5. The freeze of D-018 as changed by D-022 to
  D-025 is **not** re-confirmed by the 100-step re-check (O-022). It is decided from
  val_acc_flex at step 300, in a new entry once the run is done.
- **Why:** the re-check was stable and matched the P1 check, but its primary metric,
  val_acc_flex, rose only 0.470 to 0.504 (McNemar p = 0.17). A 300-step curve shows
  whether flex keeps rising slowly or is flat, which decides whether the pre-registered
  fit (D-021, D-023) can measure anything on this setup. P2 needs this run anyway, so
  the diagnostic costs nothing extra.
- **Cost:** two launches on Modal A100-80GB under fallback batch F1 (D-027). At the
  re-check's 22.8 s per step: launch 1 to about step 57, then killed, about 0.5 h
  (timeout 1.0 h, worst case $3.01); launch 2 resumes from the step-50 checkpoint and
  finishes, about 1.8 h (timeout 2.5 h, worst case $7.52). About $7 expected, $10.53
  reserved, within D-027's $24.06.
- **Alternatives considered:** (a) re-confirm the freeze now and look at flex later;
  (b) change the setup before P2 (harder task, larger model, more steps or a higher
  learning rate), which would need new entries before any evidence that 300 steps are
  not enough.
- **Revisit if:** val_acc_flex at step 300 is still within noise of step 0. Then
  option (b) comes back as a question before any grid run.


## D-029 — Measured cost of one 300-step 0.5B run (P2 spec item 6)

- **Date:** 2026-12-01
- **Phase:** P2
- **Decision:** budget a 300-step Qwen2.5-0.5B GSM8K run at **3.0 A100-80GB hours** and
  set each Modal launch's timeout to **3.5 h**. That is **$9.03** expected and $10.54
  worst case per run at Modal's $3.01/h. On Colab the same hours count against compute
  units.
- **Measured** (O-022, O-023):
  - Seconds per training step (verl `timing_s/step`), median: 22.6 s (re-check, A100
    80GB PCIe, steps 1-100); 32.8 s (P2 run, A100-SXM4-80GB, steps 1-299). Steps 51-100
    of the two runs: 20 s against 36 s on the same config.
  - A validation over the 500 problems takes 12 to 16 s; 13 per 300-step run.
  - Per launch: the test suite, Ray start and model load take 5 to 7 minutes before
    step 1.
  - P2 run, training steps only: 2.78 h for 299 steps. All three launches: 3.35 A100-hours
    and $10.07, including the 7 + 13 re-executed steps of the two resumes and 3 starts.
  - One clean run: 2.0 h on the fast host, 2.9 h on the slow one.
- **Why:** the run-length estimate must cover the slow host, or a launch times out as
  launch 2 did (2.5 h for 238 steps). The 3.5 h timeout leaves about 20% headroom over
  the slow case.
- **Grid implication:** a grid of 5 conditions x 3 seeds x 300 steps at 3 A100-hours each
  is about 45 A100-hours (C3 and its baseline run on H100, D-019). On Modal that would
  be about $135, near the whole $150 fallback line, which is why the grid stays on Colab
  (D-020).
- **Alternatives considered:** budgeting from the re-check alone (2.0 h, $6), which the
  P2 run showed is too low.
- **Revisit if:** the slow-host speed is explained and avoidable, or the run length
  changes (Q22).


## D-030 — configs/base.yaml is frozen again, as changed by D-022 to D-025 (answers Q21)

- **Date:** 2026-12-01
- **Phase:** P2
- **Decision:** (the user's: "Re-confirm") the shared values in `configs/base.yaml` are
  frozen again, with the changes of D-022 to D-025: the math-verify reward after the last
  "####", the fixed 500-problem validation subset, and checkpoint retention by the
  trainer hook. D-018's rule applies unchanged: no value changes without the user's
  explicit approval and a new entry, and a change invalidates every earlier run.
- **Why:** D-028 made the freeze depend on val_acc_flex over the 300-step P2 run. Flex
  rose from 0.460 to 0.594 by step 275 (+0.128 on the same 500 problems, McNemar
  p = 9.5e-8, O-023). Training was stable throughout: no non-finite values, grad norm
  above the clip at 5 of 300 steps, the learning rate as configured. The 100-step
  re-check (O-022) had seen only the format-learning phase.
- **Alternatives considered:** leave it unfrozen until the run-length question (Q22) is
  settled. Not needed: the step count is `total_steps` in each run YAML, not in
  base.yaml, so Q22 does not touch the frozen values.
- **Revisit if:** Q22 is answered with a change to anything in base.yaml (a learning rate
  or task), which would need its own approval and entry.


## D-031 — Conditions C0 to C4 are config overlays over eight fields; scripts/diff_conditions.py checks every pair

- **Date:** 2026-12-01
- **Phase:** P3
- **Decision:**
  - `configs/conditions/{c0,c1,c2,c3,c4}.yaml` each set the same eight verl fields and
    nothing else that reaches a run. Seven are D-011's. The eighth is new:
    `actor_rollout_ref.rollout.quantization` (C3: `fp8`; null elsewhere), added to every
    file in one change, as D-011's revisit note said it would be.

    | | rollout.name | rollout.dtype | rollout.quantization | trainer param_dtype | rollout_is |
    |---|---|---|---|---|---|
    | C0 | hf | bfloat16 | null | bf16 | null |
    | C1 | vllm | bfloat16 | null | bf16 | null |
    | C2 | vllm | float16 | null | fp16 | null |
    | C3 | vllm | bfloat16 | fp8 | bf16 | null |
    | C4 | vllm | bfloat16 | null | bf16 | token |

    In all five: fp32 master weights (`model_dtype: fp32`), `reduce_dtype` and
    `buffer_dtype` fp32, `rollout_is_threshold: 2.0`, `bypass_mode: false`.
  - A condition file may also hold `id`, `description` and `requires_gpu` (a launch guard,
    D-034). `runconfig.py` refuses any other key, an unknown rollout engine or precision,
    and a C0 file whose rollout precision differs from the trainer's.
  - `scripts/diff_conditions.py A B` (or `--all`) resolves the same run under two
    conditions, prints every value that differs, and exits 1 if any differs outside the
    eight fields. It compares two levels: the resolved overrides plus task and model
    (always), and with `--composed` verl's full config as Hydra composes it (919 values),
    which also catches a field that changes another setting through verl's defaults.
  - Run files for the four smoke tests: `configs/runs/p3_smoke_{c0,c1,c2,c4}_qwen05b_gsm8k_s0.yaml`
    (seed 0, 20 steps). This phase is recorded as P3.
- **Result of the check** (2026-12-01, against verl 0.9.1's config files): all 10 pairs
  pass at both levels. The composed level found two values outside the eight fields that
  differ: `distillation.teacher_models.teacher_model.inference.name` and `.dtype`. verl
  defines them as `${oc.select:actor_rollout_ref.rollout.name}` and `...rollout.dtype`,
  and distillation is off. The script reports a value that verl defines as one reference
  to an allowed field as "a copy of an allowed field" and does not fail on it; anything
  else outside the fields fails.
- **Why:** CLAUDE.md: conditions differ only in the fields listed in the condition files,
  and a diff outside them is a bug. Overlays make that true by construction at the level
  of our files; the composed comparison checks it at the level verl actually reads.
- **Consequence for existing runs:** the new field changes what a C1 run file resolves
  to, so every C1 run's config hash changes although `quantization: null` is verl's
  default and nothing a run computes changes. The P1 and P2 runs keep the hashes
  recorded in their `run_meta.json`; `launch.py` would refuse to resume them, and none
  needs resuming. No grid run exists yet, so no grid run is affected.
- **Alternatives considered:** letting a condition file list only the fields it changes
  (C1's hash would stay, but "every file sets the same keys" is what makes a stray key
  visible); a quantisation setting outside the condition files (it defines C3, so it is a
  condition field); checking the overlays only (would have missed the distillation
  copies).
- **Revisit if:** a condition needs a ninth field (add it to all five in one change), or
  the pinned verl changes its config tree (re-run `diff_conditions.py --all --composed`).

## D-032 — C0 samples with the trainer's own model, in the trainer's process

- **Date:** 2026-12-01
- **Phase:** P3
- **Decision:** In C0 (`rollout.name: hf`) there is no second engine. Rollouts are
  sampled from the FSDP-wrapped actor module itself, in the trainer's worker process:
  - **Where.** `src/mismatch_rl/hf_rollout.py` registers three classes with verl 0.9.1
    under the name `hf`: a worker (`HFSamplingActorWorker`, verl's actor worker plus one
    method, `hf_sample`), a server (`HFSamplingServer`, a small Ray actor with no model,
    which collects verl's 512 single-prompt requests per step into batches of up to 256,
    sorted by prompt length), and an adapter whose weight sync does nothing, because
    there are no second weights. The trainer hook swaps the worker class only when the
    rollout name is `hf`; C1 to C4 never load this code.
  - **Precision.** `hf_sample` calls the module exactly as the trainer's log-prob pass
    does (`FSDPEngine.forward_step`): eval mode, `torch.autocast` at the engine's dtype,
    FSDP's mixed precision casting the fp32 masters to bf16. So "same precision as the
    actor" holds by construction, and `rollout.dtype` in `c0.yaml` only names it.
  - **Sampling.** `src/mismatch_rl/hf_sampler.py`: one forward pass per new token with a
    key-value cache; prompts left-padded, each numbered from position 0; log-softmax in
    float32; temperature only. Top-p, top-k and repetition penalty are refused. A response
    ends at `<|im_end|>` or `<|endoftext|>` (the tokenizer's and generation_config's end
    tokens, the set vLLM stops on), which is kept, or at verl's token limit. Validation
    (temperature 0) is greedy. Finished sequences are dropped from a batch once a quarter
    of it has finished.
  - **Not `model.generate()`.** It applies Qwen's generation_config (top_p 0.8, top_k 20,
    repetition_penalty 1.05) unless every option is overridden, and returns no log-probs
    without storing all logits (D-004 made the same choice in P0).
- **What C0 does not remove:** the sampler and the trainer's scoring pass still compute
  differently on the same weights: cached one-token steps on a padded batch against one
  packed pass over whole sequences (`use_remove_padding`). C0's mismatch is therefore
  small, not zero by construction; D-036 gives the measured size.
- **Why:** the P3 spec: "HF transformers sampling in the same process and precision as
  the actor". verl 0.9.1 has no HF rollout in its current trainer (its `HFRollout` class
  belongs to the removed legacy trainer and returns no log-probs), so C0 needs its own.
- **Tested on a CPU with a tiny random Qwen2 model** (`tests/test_hf_sampler.py`): sampled
  log-probs equal a plain forward pass within 2e-5; dropping finished rows does not
  change that; greedy equals `generate(do_sample=False)`; 4,000 draws follow the
  model's distribution; batching returns each request its own answer.
- **Alternatives considered:** verl's `bypass_mode` (copies rollout log-probs into the
  trainer's, so the gap is zero by definition, but the rollouts still come from vLLM);
  vLLM and the trainer both in fp32 (still two engines); a separate HF process (not "the
  same process", and a second copy of the weights to keep in sync).
- **Cost:** slow, as expected. 0.5B only: one forward pass per token does not scale to
  1.5B within the budget.
- **Revisit if:** C0's measured mismatch is not clearly below C2's (D-036), or C0 is
  wanted at a larger model size.

## D-033 — C2 is fp16 in both engines over fp32 master weights, with verl's own loss scaling

- **Date:** 2026-12-01
- **Phase:** P3
- **Decision:** C2 sets `rollout.dtype: float16` (vLLM loads and runs fp16) and
  `mixed_precision.param_dtype: fp16` (the trainer casts its fp32 masters to fp16 and
  runs under fp16 autocast). Master weights stay fp32, as D-005 foresaw for C2.
- **Loss scaling:** with `param_dtype: fp16`, verl 0.9.1's FSDP engine creates a
  `ShardedGradScaler(growth_interval=400)` by itself (`_build_fsdp_module`): the loss is
  multiplied by a scale before the backward pass; gradients are unscaled before clipping
  (so the 1.0 clip acts on true gradient norms); a step with non-finite gradients is
  skipped and the scale halved. Nothing is added by this project and no hyperparameter
  changes. bf16 conditions have no scaler. A skipped step is a way C2 can differ from C1
  that is not mismatch, so C2 runs must report the count of skipped steps.
- **Weights reach vLLM in fp32** in both conditions (`get_per_tensor_param` yields the
  masters) and vLLM casts them to its own dtype, so in C2 both engines round the same
  fp32 weights to fp16.
- **Why:** the P3 spec ("vLLM FP16, actor FP16, with loss scaling if needed; document
  it") and the reading recorded in D-005.
- **Alternatives considered:** fp16 master weights (`model_dtype: fp16`): AdamW updates of
  lr 1e-6 are below fp16's resolution for most weights and would be lost.
- **Revisit if:** the user means fp16 master weights (Q23), or fp16 produces non-finite
  log-probs or skipped steps in a 300-step run.

## D-034 — C3 is verl's on-the-fly FP8 in vLLM; it starts on a Hopper GPU or not at all

- **Date:** 2026-12-01
- **Phase:** P3
- **Decision:**
  - C3 sets `rollout.quantization: fp8` and is otherwise C1. In verl 0.9.1 that makes
    vLLM quantise the trainer's weights at every sync: format E4M3, linear-layer weights
    in 128 x 128 blocks, activations quantised dynamically (`_apply_quantization` in
    `vllm_async_server.py`, with verl's patches so freshly synced weights are re-quantised).
  - Guard: `c3.yaml` carries `requires_gpu: [H100, H200]`. `runconfig.gpu_problem` refuses
    the run if the GPU's name contains neither, before anything is loaded, with the
    message "condition C3 ... runs only on a GPU whose name contains one of ['H100',
    'H200'] (Hopper generation); this machine has '<name>' ...". It applies to smoke tests,
    and `allow_gpu` in a run file cannot lift it: it is added to the run's own GPU rule
    (D-019), not put in its place.
  - C3 is not run in this phase (H100 means Modal, and Q16's budget is open).
- **Why:** CLAUDE.md defines C3 as H100 only, and compares it only with a C1 baseline on
  H100. FP8 kernels also run on Ada GPUs such as the L4, so without a guard a C3 smoke
  test would start on Colab and produce numbers from other hardware.
- **Not verified yet:** that FP8 rollouts work with weight sync on the pinned stack, and
  what the quantised layers are for Qwen2.5. The first C3 smoke test on an H100 has to
  show both.
- **Alternatives considered:** matching the GPU by compute capability (would admit Ada);
  putting the guard in the run files (`allow_gpu`), which a smoke run does not need to
  set; a pre-quantised FP8 checkpoint (cannot follow the trainer's weights).
- **Revisit if:** the user wants weight-only FP8 (Q25; verl's switch also quantises
  activations), or another Hopper GPU name appears.

## D-035 — C4 truncates the importance weight per token at a cap of 2

- **Date:** 2026-12-01
- **Phase:** P3
- **Decision:** C4 sets `rollout_correction.rollout_is: token` and is otherwise C1; the
  cap is `rollout_correction.rollout_is_threshold`, 2.0. verl 0.9.1 then computes, for
  each response token, w = min(exp(trainer log-prob - rollout log-prob), 2.0) from the
  same two tensors the mismatch metrics read (D-009), detaches it, and multiplies the
  token's policy-gradient loss by it (`compute_rollout_correction_weights`,
  `core_algos.compute_policy_loss_*`). No batch normalisation of the weights, no
  rejection sampling, no lower bound. The PPO ratio inside the loss is unchanged
  (trainer over trainer, D-008).
- **Why:** the P3 spec: "truncated importance sampling on the policy loss, using rollout
  vs trainer log-probs, with the cap as a config value (start at 2)". The cap is already
  one of the eight condition fields, so changing it later needs no new field.
- **What to expect:** the largest per-token ratio seen in C1 so far is 13.1 (O-022), and
  the 99th percentile is about 1.12 (O-016), so a cap of 2 touches very few tokens; most
  of C4's effect is the reweighting below the cap.
- **Alternatives considered:** per-sequence weights (`rollout_is: sequence`: the product
  over a response's tokens; unbiased but its variance grows with length, and with 200 to
  1,000 tokens it would hit the cap often) (Q24); verl's `bypass_mode` variants (change
  which log-probs the PPO ratio uses, which is a different algorithm).
- **Revisit if:** the user means per-sequence weights (Q24), or the cap is tuned (a new
  entry; it changes C4's meaning for every earlier C4 run).

---

## D-036 — The mismatch ordering check fails (C2 < C0 = C1); P3 stops here and C0 as built is not a no-mismatch reference

- **Date:** 2026-12-02
- **Phase:** P3
- **The check (P3 spec, item 4):** "mismatch should order C0 < C2 < C1. If it doesn't,
  stop and report rather than continuing."
- **Numbers** (four 20-step smoke runs, Qwen2.5-0.5B, GSM8K, seed 0, one NVIDIA L4, mean
  over the 20 steps; O-027 has the full table):

  | | C0 (HF sampling, bf16) | C2 (vLLM fp16, trainer fp16) | C1 (vLLM bf16, trainer bf16) |
  |---|---|---|---|
  | mean \|log ratio\| | 0.01503 | 0.001931 | 0.01504 |
  | k3 KL | 6.41e-4 | 1.09e-5 | 6.41e-4 |
  | frac \|log ratio\| > 0.1 | 0.0369 | 7.6e-6 | 0.0367 |
  | step 1 only: mean \|log ratio\| | 0.01416 | 0.001652 | 0.01358 |

  Observed order: **C2 < C0 = C1**. C2 < C1 holds (7.8 times lower). C0 < C2 does not:
  C0 is 7.8 times above C2 and indistinguishable from C1.
- **Decision:**
  1. The check is recorded as **failed**. Nothing that builds on it goes ahead: no
     further C0 work, no A100 smoke tests, no grid run. P3's acceptance is not met on
     this item; the other three items are (`diff_conditions.py --all` passes for all 10
     pairs at both levels; the four smoke runs completed with every metric).
  2. C0 as built in D-032 (HF sampling in the trainer's process, bf16) is **not** a
     no-mismatch reference, and is not to be used or described as one. The code and
     `configs/conditions/c0.yaml` stay as they are until Q26 is answered: changing C0's
     precision changes what the condition means, which is the user's call (CLAUDE.md:
     conditions never change their meaning).
  3. **Correction to D-032.** It said C0's mismatch "is therefore small, not zero by
     construction", and that "same precision as the actor" was enough. Measured, it is
     not small: it equals C1's. Same weights, same process and same precision do not
     give the same log-probs when the precision is bf16 and the two passes compute by
     different routes.
- **Why it fails (O-028):** a diagnostic on the same GPU shows the sampler is exact in
  fp32 (2e-6 per token against a plain forward pass), so this is not a sampler bug. In
  bf16, two plain forward passes that differ only in batching disagree by 0.0091 per
  token, the same as the sampler against either; fp16 passes disagree by 0.0011. The
  mismatch follows the number of significant bits (8 in bf16, 11 in fp16: a factor of
  2^3), and the engine (vLLM or HF) adds nothing these runs can resolve.
- **What this means for the study, stated as a reading and not yet a result:** in C1 the
  rollout-vs-trainer gap looks like bf16 rounding between two computation routes, not
  something specific to vLLM. One seed, 20 steps, an L4; the diagnostic used plain
  transformers, not verl's FSDP path.
- **Alternatives considered (instead of stopping):** switching C0 to fp32 at once and
  re-running (it would pass the check, but it redefines C0 without approval and makes C0
  differ from C1 in trainer precision as well as engine); recording the order as
  "C2 < C0" and carrying on (the spec says stop); re-running on an A100 first (O-017
  found the trainer's two passes agree exactly there, so the level may differ, but the
  refusals of O-025 make that a wait, and the diagnostic already explains the L4 result).
- **Revisit if:** Q26 is answered; or an A100 run of C0 shows a mismatch well below C1's.

## D-037 — C0 is fp32 on both sides: sampler and trainer (answers Q26)

- **Date:** 2026-12-07
- **Phase:** P3
- **Decision (the user's, option (a) of Q26: "Make C0 fp32"):** C0 keeps its engine (HF
  sampling with the trainer's own model, in the trainer's process, D-032) and changes its
  precision from bf16 to fp32 on both sides:
  - `configs/conditions/c0.yaml`: `mixed_precision.param_dtype: fp32` (was bf16) and
    `rollout.dtype: float32` (was bfloat16). Master weights were fp32 already. No field is
    added: both are among the eight condition fields of D-031.
  - What verl 0.9.1 then does (read in its FSDP engine): parameters stay fp32 in the
    forward and backward pass; `forward_step` skips autocast when `param_dtype` is fp32;
    the loss scaler exists only for fp16. The model loads with transformers' default
    attention, not flash-attention, so fp32 is supported. The sampler takes its precision
    from the same engine attribute and runs without autocast.
  - `runconfig.condition_problems` now refuses `rollout.name: hf` with any trainer
    precision but fp32, so C0 cannot drift back to a precision where it is not a
    no-mismatch reference.
  - C0's meaning in CLAUDE.md is unchanged: "HF sampling (no-mismatch reference, 0.5B
    only)". What changed is the precision that makes the second half true.
- **Why:** D-036 and O-028. In bf16, C0's mismatch equalled C1's (0.01503 vs 0.01504),
  because two bf16 passes over the same weights by different routes disagree by about
  0.009 per token. In fp32 the sampler agrees with a plain forward pass to 2e-6. fp32 is
  the only precision at which HF sampling is a no-mismatch reference.
- **The cost, accepted with the decision:** C0 now differs from C1 in **two** things: the
  rollout engine and the trainer's precision (fp32 gradients against bf16). A C0-vs-C1
  difference in reward or plateau cannot be split between "no mismatch" and "fp32
  gradients" from these two conditions alone. C2 (fp16 on both sides, mismatch 8 times
  below C1's) is the nearest check on the precision effect. This belongs in the
  pre-registration (D-021) when it is next updated.
- **Also changed with it:**
  - fp32 keys and values take twice the memory of bf16 ones, so on a GPU with less than
    32 GiB the sampler takes each batch of up to 256 sequences in two passes of 128
    (`hf_sampler.rows_per_pass`). On an A100 nothing changes. This affects memory and the
    order of the random draws, not the distribution sampled from.
  - The bf16 smoke run keeps its id and results (`p3_smoke_c0_qwen05b_gsm8k_s0`, config
    hash a110b803...); its run file now resolves to the fp32 config and is marked "do not
    relaunch". The fp32 smoke test is `p3_smoke_c0fp32_qwen05b_gsm8k_s0`. In
    `results/summary.parquet` both carry condition "C0"; they are told apart by run id
    and config hash, and the bf16 run must be left out of any C0 figure.
  - `scripts/diff_conditions.py --all --composed` still passes for all 10 pairs; C0 now
    differs from C1 in three fields (engine, rollout dtype, trainer precision).
- **Alternatives considered (Q26):** keep C0 in bf16 as an engine control (no no-mismatch
  reference left); both versions as separate conditions (one more grid condition); verl's
  `bypass_mode` (zero by definition only).
- **Revisit if:** the fp32 smoke test does not put C0 well below C2 (the next entry
  records it); fp32 C0 turns out too slow or too large for the grid's GPU; or a bf16
  engine control is wanted after all.

## D-038 — Two more condition fields so that C0 can run in fp32: the trainer's attention kernel and batch layout (changes base.yaml; corrects D-037)

- **Date:** 2026-12-07
- **Phase:** P3
- **What happened:** the first fp32 C0 launch failed at its first batch with
  `RuntimeError: FlashAttention only support fp16 and bf16 data type` (O-029). verl 0.9.1
  loads the trainer's model with `attn_implementation="flash_attention_2"` unless
  `actor_rollout_ref.model.override_config.attn_implementation` says otherwise
  (`verl/workers/config/model.py`), and flash-attention has no fp32 mode.
- **Correction to D-037 and to Q26.** D-037 said "The model loads with transformers'
  default attention, not flash-attention, so fp32 is supported", and Q26 said fp32 "needs
  only fields that are already condition fields". Both were wrong. I had searched verl's
  source for the attention setting and read only the first 30 matches; the line that sets
  the default was further down. The user chose option (a) of Q26 on that wrong statement,
  so the consequence was put to them again (below) before anything changed.
- **Decision (the user's, 2026-12-07: "Approve both changes"):**
  1. Two fields join the eight of D-031, so a condition now sets **ten**:
     - `+actor_rollout_ref.model.override_config.attn_implementation`: `flash_attention_2`
       in C1 to C4 (verl's default, written out), `sdpa` (PyTorch's own attention) in C0.
     - `actor_rollout_ref.model.use_remove_padding`: `true` in C1 to C4 (as before),
       `false` in C0. With `true`, verl lays the sequences of a micro-batch end to end
       with no padding and relies on flash-attention to keep them apart; sdpa cannot do
       that, so C0's trainer uses padded batches with an attention mask.
  2. **`configs/base.yaml` changes** (it is frozen, D-018 and D-030; this is the approval
     and the entry the freeze asks for): the line
     `actor_rollout_ref.model.use_remove_padding: true` is removed from it, because a key
     cannot be both shared and a condition field. No other value changes, and C1 to C4
     still run with `true`.
  3. `runconfig` refuses the combinations that cannot work: flash-attention with an fp32
     trainer; sdpa with packed batches; flash-attention with padded batches (not verl's
     pairing; kept out so C1 to C4 cannot drift); any other kernel name.
- **What changes for C1 to C4:** nothing in what they compute. Their **config hashes
  change**, because the attention kernel is now written out (C1: ef6c57da... to
  9a2d09bf...; C2: 64a75589... to 7de6a1d8...; C4: 39ebf218... to 2a8eb9d0...). This is
  the second such change in P3 (D-031 was the first). Earlier runs keep the hash they ran
  with; none is invalidated, since the effective settings are the same. One side effect:
  verl copies every `override_config` key onto the model's config object, so the trainer's
  config now carries an `attn_implementation` attribute with the value it already used.
- **What C0 is now:** HF sampling with the trainer's own model, fp32 on both sides, sdpa
  attention in both the sampler and the trainer, padded batches in the trainer. It differs
  from C1 in five fields: engine, rollout dtype, trainer precision, attention kernel,
  batch layout. The last three are all consequences of "fp32"; they are the same
  arithmetic done by different code, and in fp32 different routes agree to about 2e-6
  (O-028). The confound named in D-037 (fp32 gradients against bf16) stands and is now
  wider by these two: a C0-vs-C1 difference cannot be attributed to the absence of
  mismatch alone.
- **Why:** there is no fp32 flash-attention, and D-036 showed that no 16-bit C0 is a
  no-mismatch reference.
- **Alternatives considered:** go back to bf16 C0 as an engine control (offered, not
  chosen); pause C0 (offered, not chosen); switch the kernel inside C0's worker code
  without a config field (the recorded config would then not say what ran; rejected);
  sdpa for all conditions (changes C1 to C4's trainer and invalidates P1 and P2).
- **Revisit if:** the fp32 smoke test fails or does not put C0 well below C2; padded fp32
  batches do not fit the grid GPU's memory or budget; verl gains an fp32-capable packed
  attention path.

## D-039 — Micro-batch sizes of the 0.5B model halved for every condition (2048 update / 4096 scoring)

- **Date:** 2026-12-07
- **Phase:** P3
- **What happened:** fp32 C0 ran out of memory at step 1 on an L4 (O-031) and on an
  A100-40GB (O-032), in the trainer's scoring pass. fp32 logits take 608 KB per position
  (152k vocabulary), padded micro-batches hold far more positions than real tokens, and
  the entropy step holds three such tensors: 38.8 GiB for one micro-batch of the old size.
- **Decision (the user's, 2026-12-07: "Lower for all conditions"):** in
  `configs/models/qwen2.5-0.5b.yaml`,
  `actor_rollout_ref.actor.ppo_max_token_len_per_gpu` goes from 4096 to **2048** and
  `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` from 8192 to **4096**, for
  every condition. If the A100 smoke test shows that half still does not fit, they go to
  a quarter (1024 / 2048) under the same approval, recorded in a further entry.
- **Why for all conditions and not for C0 alone:** every condition keeps the same
  batching, and C0 differs from C1 only in the five fields of D-038. The alternative
  (two more condition fields, C0 only) would have left C1 to C4 untouched but put a
  model-size setting into the condition files.
- **What it changes:**
  - Nothing in what is computed. verl normalises the policy loss by the whole batch's
    token count (`batch_num_tokens`), not per micro-batch, so the gradient is the same sum
    however the batch is cut; the scoring pass treats each sequence on its own. In bf16
    and fp16 a different cut changes the rounding of individual log-probs at the level
    already measured (O-028), not their distribution.
  - Speed: more, smaller micro-batches. To be measured on the A100 against
    p3_smoke_c1a100 and p3_smoke_c2a100 (old sizes) and recorded with the smoke results;
    D-029's cost per 300-step run (3.0 A100-hours) was measured at the old sizes and
    needs re-measuring before the grid is budgeted.
  - Config hashes of every condition change again (C1: 9a2d09bf... to f118eae7...; C2:
    7de6a1d8... to 90a26a52...; C4: 2a8eb9d0... to 4c360341...; C0: 20e7f158... to
    191e4819...). This is the third change in P3 (D-031, D-038). Earlier runs keep the
    hash they ran with. The P1 and P2 runs used 4096 / 8192.
  - `configs/base.yaml` is not touched; the two keys live in the model file.
- **Alternatives considered:** lower for C0 only (offered, not chosen); go back to bf16
  C0 (offered, not chosen); pause C0 (offered, not chosen); run C0 only on 80 GB cards
  (a worst-case micro-batch would need about 75 GB even there); verl's chunked entropy
  (`entropy_from_logits_with_chunking`: lowers the peak by two of the three tensors, but
  is another shared setting and does not bound the logits themselves).
- **Revisit if:** half is not enough on an A100-40GB (then a quarter); the slowdown for
  C1 to C4 is large enough to matter for the grid's budget; a second model size is added
  (its file sets its own sizes).

## D-040 — The mismatch ordering check passes with fp32 C0 (C0 < C2 < C1); C0 stands as the no-mismatch reference

- **Date:** 2026-12-07
- **Phase:** P3
- **Decision:** C0 as defined in D-037 to D-039 (HF sampling with the trainer's own
  model, fp32 on both sides, sdpa attention, padded batches) is the study's no-mismatch
  reference. The P3 sanity check "mismatch should order C0 < C2 < C1", which failed with
  the bf16 C0 (D-036), passes with the final config. This is the entry D-037 said would
  record it.
- **Numbers** (O-033; 20-step smoke runs, seed 0, all three on one NVIDIA
  A100-SXM4-40GB, final config hashes C0 191e4819..., C2 90a26a52..., C1 f118eae7...;
  mean over the 20 steps):

  | | C0 (fp32) | C2 (fp16) | C1 (bf16) |
  |---|---|---|---|
  | mean abs log ratio per token | 2.68e-6 | 1.91e-3 | 1.49e-2 |
  | 99th percentile abs log ratio | 2.41e-5 | 0.0187 | 0.140 |
  | k3 KL per token | 1.61e-11 | 1.08e-5 | 6.29e-4 |
  | share of tokens with abs log ratio > 0.1 | 0 | 1.1e-5 | 0.0362 |
  | largest importance ratio in any step | 1.00014 | 1.204 | 3.75 |
  | mean abs log ratio at step 1 | 2.49e-6 | 1.71e-3 | 1.30e-2 |

  C2 is 712 times C0; C1 is 7.8 times C2 and 5,500 times C0. The order holds at each
  of the 20 steps separately (largest C0 step 3.18e-6, smallest C2 step 1.60e-3; largest
  C2 step 2.50e-3, smallest C1 step 1.27e-2) and on every metric in the table.
- **Why this counts as passing:** the three runs share GPU, seed, code and every
  setting outside the condition fields (`scripts/diff_conditions.py --all --composed`:
  OK for all 10 pairs). The gaps between conditions (factors of 8 and 700) are far
  larger than anything seen between two runs of one condition (C1 on L4, A100 and A100
  with half micro-batches: 0.0150, 0.0148, 0.0149).
- **What P3 has and has not run at the final config:** C0, C1 and C2 ran on an A100
  (O-033). C4's only smoke test is the L4 run of 2026-12-02 at the old micro-batch
  sizes and old hash; C4 uses C1's rollouts, so its mismatch is C1's, but its final
  hash (4c360341...) has not run. C3 is not run in this phase (D-034). The bf16 C0 run
  (p3_smoke_c0_qwen05b_gsm8k_s0, hash a110b803...) stays in `results/summary.parquet`
  with condition "C0"; it is the first definition and must be excluded by config hash
  from any figure about C0.
- **What C0 costs** (measured on the A100-40GB, O-033): 212 s per step against 55 s for
  C1, and 34.0 GiB allocated (38.4 reserved) of 39.5. A 300-step C0 run is therefore
  about 18 A100-hours, an estimate from 20 steps. On a 40 GB card it runs within about
  1 GiB of the limit; a worse micro-batch than any in these 20 steps could fail there.
- **Known limit of this reference (from Q26, unchanged):** C0 differs from C1 in five
  fields (sampler engine, rollout dtype, trainer precision, attention kernel, batch
  layout). A C0-against-C1 difference in learning cannot be split between "no mismatch"
  and "fp32 forward and backward pass". O-034 shows why this matters: in the smoke runs
  reward after 20 steps already differs by precision.
- **Alternatives considered:** those of Q26 (bf16 C0 as an engine control; both; verl's
  `bypass_mode`), decided by the user in D-037.
- **Revisit if:** fp32 C0 fails for memory on an A100-40GB during a longer run (then
  80 GB cards only, or quarter micro-batches as allowed by D-039); the grid cannot
  afford C0 at 18 A100-hours per run (Q29); or a later phase needs to separate mismatch
  from gradient precision (then a further condition, which changes CLAUDE.md's list).

## D-041 — Micro-batch sizes become condition fields: half for C0, the old sizes again for C1 to C4 (changes D-039; answers part of Q29)

- **Date:** 2026-12-16
- **Phase:** P3
- **Decision (the user's, 2026-12-16: "Yes, C0 only", to the question "Restore the old
  micro-batch sizes for C1–C4 and keep half only for C0 (Q29 option b)?"):**
  `actor_rollout_ref.actor.ppo_max_token_len_per_gpu` and
  `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` move from
  `configs/models/qwen2.5-0.5b.yaml` into the five condition files. C0 keeps
  **2048 / 4096**; C1, C2, C3 and C4 go back to **4096 / 8192**, the sizes of the P1 and
  P2 runs. The condition files now set twelve fields (eight from D-031, two from D-038,
  these two).
- **Why:** halving the sizes for every condition (D-039) made C1 and C2 about 40% slower
  on an A100 (55 and 53 s per step against 39 and 37, O-033) while they used 11 of
  40 GiB. Only C0 needs the smaller sizes: fp32 logits over padded batches ran out of
  memory at 4096 / 8192 (O-032) and fit at half (O-033).
- **What it changes:**
  - Nothing in what is computed, for the reason given in D-039: verl normalises the
    policy loss over the whole batch, and the scoring pass treats each sequence on its
    own. C0 and C1 now cut the same batch into micro-batches of different size; that
    changes memory, speed and the order of rounding, not the loss.
  - C0 differs from C1 in seven fields: sampler engine, rollout dtype, trainer
    precision, attention kernel, batch layout, and the two micro-batch sizes.
  - Config hashes. C0 is unchanged (191e4819...): its two values moved between files
    and stayed the same, so the fp32 smoke run of 2026-12-08 (O-033) is a run of the
    current C0. C1, C2 and C4 return to the hashes they had between D-038 and D-039
    (9a2d09bf..., 7de6a1d8..., 2a8eb9d0...), which no run has used. The hashes of the
    half-size runs (C1 f118eae7..., C2 90a26a52...) belong to no current config; their
    run files (`p3_smoke_c1half`, `p3_smoke_c2half`) are marked "DO NOT RELAUNCH" and
    their results stay in `results/summary.parquet`.
  - `scripts/launch.py` now refuses a model file that sets either key, as it does for
    every condition field; `runconfig` checks that both are positive whole numbers.
  - `configs/base.yaml` is not touched.
- **Smoke tests:** C1, C2 and C4 need a 20-step run at the restored config before any
  full run (CLAUDE.md). Run files `p3_smoke_c1full`, `p3_smoke_c2full`,
  `p3_smoke_c4full`; results in the observation that follows this entry (O-035).
- **What it leaves open (the rest of Q29):** the grid still costs more than the Colab
  balance, because of C0. From the 20-step runs: about 3.3 A100-hours per 300-step run
  of C1, C2 or C4 and about 18 for C0; for three seeds about 30 + 54 = 84 hours, roughly
  800 compute units against 671. Whether to buy units or cut C0's seeds or steps, and
  whether C0 grid runs go on 80 GB cards only (D-040), is not decided.
- **A cost of putting these sizes in the condition files:** they are token counts that
  fit the 0.5B model. CLAUDE.md limits C0 to 0.5B, but C1 to C4 at another model size
  would need other sizes, which one value per condition cannot express.
- **Alternatives considered:** those listed in Q29: (a) keep D-039 and buy the extra
  units; (c) one size for all, with verl's chunked entropy to lower C0's peak; (d) fewer
  seeds or steps for C0.
- **Revisit if:** a second model size is added (then the sizes need to depend on model
  and condition together); C0 fails for memory at 2048 / 4096 in a longer run (D-040);
  or the restored sizes fail for memory on an A100-40GB in C1 to C4 (not expected: 14.4
  of 40 GiB in O-030).

## D-042 — The three D-041 smoke runs go to Modal now: the user waives D-020's 24-hour condition for batch F2

- **Date:** 2026-12-16
- **Phase:** P3
- **Decision (the user's: "just use modal now, don't wait for colab"):** the 20-step
  smoke runs of C1, C2 and C4 at the config of D-041 (`p3_smoke_c1full`,
  `p3_smoke_c2full`, `p3_smoke_c4full`, each `_qwen05b_gsm8k_s0`) run on Modal, one
  A100-80GB each, as fallback batch F2, charged to the $150 fallback line. Colab had
  refused an A100 once in about seven minutes (O-035), so condition (a) of D-020 was not
  met. The user waived it for this batch; it is recorded as a waiver, not as a 24-hour
  failure. CLAUDE.md's rule is unchanged for later batches.
- **Expected cost** (A100-80GB with 4 cores and 40 GiB: $3.01/h): about 25 minutes per
  run, about $1.25 each and $3.75 in all; each launch is capped at 1 hour, $3.01 worst
  case, $9.03 reserved at most. The fallback line had $136.93 left before this batch.
- **How it is enforced:** as for F1 (D-027). `modal/budget.yaml` lists batch F2 with the
  reason `user_waived_24h_rule`, this decision and O-035; `scripts/modal_budget.py`
  approves each launch before `modal/app.py` will start.
- **Consequences:** these three runs are on an A100-80GB at Modal, not on the Colab
  A100-SXM4-40GB of the earlier P3 A100 runs. The mismatch has not depended on the GPU
  so far (L4 and A100 agree, O-030). Seconds per step are a weaker comparison: two
  A100-80GB hosts differed by a factor of 1.6 in P2 (D-029). Smoke tests may use any
  GPU (D-019).
- **Alternatives considered:** keep asking Colab (free in money; the earlier waits for
  an A100 in this phase were 20 to 40 minutes); a Colab L4 (allowed for smoke tests,
  refused as often as the A100 on 2026-12-07, and not the grid's hardware).
- **Revisit if:** the grid needs the same waiver; then the fallback rule itself should
  change (as D-027 already says).

## D-043 — One C0 smoke run on Modal to price C0 there: the user waives D-020's 24-hour condition for batch F3

- **Date:** 2026-12-16
- **Phase:** P3
- **Decision (the user's: "Yes, measure C0"):** `p3_smoke_c0modal_qwen05b_gsm8k_s0`, 20
  steps of C0 at its current config (hash 191e4819..., unchanged since O-033), runs on
  Modal on one A100-80GB as fallback batch F3, charged to the $150 fallback line. No
  Colab A100 was requested for it and condition (a) of D-020 was not met; the user
  waived it for this batch. CLAUDE.md's rule is unchanged for later batches.
- **Why:** the user asked why the grid should not run on Modal instead of buying Colab
  units. C0 is most of the grid's cost, and its speed and memory are known only for a
  Colab A100-40GB, where it ran within 1 GiB of the card's limit. The same day's Modal
  runs of C1 were faster per step than the Colab ones (27 against 39 s, different hosts,
  O-036), so C0's Modal cost cannot be taken from the Colab number.
- **Expected cost:** the Colab run took 76 minutes; about $3 to $4 at $3.01/h. The
  launch is capped at 2 hours, $6.02 worst case. The fallback line had $134.71 left.
- **What it does not decide:** where the grid runs. Running C0's grid runs on Modal
  would need the fallback cap raised and CLAUDE.md's Modal rule changed, which is the
  user's decision and a further entry.
- **Alternatives considered:** estimate from the Colab number (the hosts differ too
  much, D-029); wait for a Colab A100 (measures the wrong hardware for this question).
- **Revisit if:** not applicable; one run.

## D-044 — For the grid (P4): no aggregate.py, and "the results doc" is a dated figure plus an OBSERVATIONS.md entry

- **Date:** 2026-12-16
- **Phase:** P4 (decided before the phase starts)
- **Decision (the user's, in answer to two points raised about the P4 spec):**
  1. `scripts/aggregate.py` is not created. `scripts/build_summary.py` stays the only
     writer of `results/summary.parquet`. Wherever a spec says `aggregate.py` (P4 step 4;
     `modal_sync.py` in P5), `build_summary.py` is called instead. It rebuilds the file
     from `results/raw/` and must be idempotent, so that running it after every finished
     run is safe.
  2. "The results doc" is not a separate document. Each quicklook figure is saved to
     `results/figures/quicklook_<YYYY-MM-DD>.png`, and each batch of finished runs gets
     one OBSERVATIONS.md entry: the runs included, key numbers, the figure's path, and
     anything surprising. Reward comparisons between conditions are recorded, not
     reported as conclusions yet.
- **Why:** one writer for the summary keeps "figures come only from
  results/summary.parquet" checkable (CLAUDE.md); a second script appending to the same
  file could disagree with a rebuild. The log files already are the project's record,
  so a separate results document would duplicate them.
- **Checked the same day:** two rebuilds of the current `results/raw/` give identical
  tables (797 rows), equal to the file in the repository.
- **Alternatives considered:** `aggregate.py` as a thin wrapper around
  `build_summary.py` (not chosen: a second name for one job).
- **Revisit if:** rebuilding from all raw logs becomes too slow to run after every run
  (17 runs take a few seconds now), or raw logs stop being kept on the machine that
  builds the summary.

## D-045 — The grid's tooling: run files, launch order, what "done" and "A100-hours" mean, and the quicklook figure

- **Date:** 2026-12-16
- **Phase:** P4
- **Decision (Claude's choices where the P4 spec left them open):**
  - `scripts/make_grid.py` writes the 12 run files `q05b__<condition>__s<seed>.yaml`
    (phase P4, purpose `grid`, 300 steps, histogram every 100 steps as in P2). It never
    overwrites a file whose contents differ, since a run may have used it. The grid is
    defined once, in `src/mismatch_rl/grid.py`.
  - **Launch order:** C1 s0, C2 s0, C1 s1, C2 s1, C1 s2, C2 s2, then C4 s0 to s2, then C0
    s0 to s2. The spec says "C1 and C2 for all seeds first"; alternating the two means
    every finished pair is a complete C1-against-C2 comparison for one seed.
  - **`scripts/status.py`, "done":** the run has logged its last planned training step
    and the validation at that step. Anything less with a metrics file is "partial".
  - **"A100-hours used":** for each launch, the time from its start (`run_meta.json`)
    to the last metric it logged, summed over the launches on an A100. This counts
    start-up, model load and the steps a resume repeats; it leaves out the shutdown after
    the last metric (about a minute) and launches that died before logging anything.
    Hours on any other GPU are shown beside it, not added in.
  - **`results/summary.parquet` gains a column, `total_steps`** (the run's planned
    length, from `run_meta.json`), so that a figure script can tell a finished run from
    a partial one using the summary alone. `build_summary.py` is still the only writer
    (D-044); the existing rows are rebuilt with the column filled.
  - **`scripts/quicklook.py`:** two panels on one step axis, validation accuracy (flex,
    the primary metric, D-023) and the k3 KL on a log scale (the conditions span seven
    decades). One line per condition, the mean over its finished grid runs, with a band
    from the lowest to the highest seed; a condition with one finished run has no band.
    Colours are fixed per condition (C1 blue, C2 orange, C0 aqua, C4 yellow; checked for
    colour-blind separation on the chart background) and each line is named at its end.
- **Why:** each is the smallest reading of the spec that can be checked by a test
  (`tests/test_grid.py`).
- **Alternatives considered:** C1 for all seeds, then C2 (a failure in C2 would show
  three runs later); "done" by step count alone (would pass a run that died in its last
  validation); hours from Colab's or Modal's billing (not available in the raw logs, and
  not per run on Colab); partial runs in the quicklook (the spec says finished runs).
- **Revisit if:** the grid changes (more seeds, another model size), or billing hours
  turn out to differ from logged hours by more than start-up and shutdown explain.

## D-046 — The grid's C1 and C2 runs go to Modal: the user waives D-020's 24-hour condition for batch F4

- **Date:** 2026-12-16
- **Phase:** P4
- **Decision (the user's: "if colab keeps refusing, use modal for C1 and C2"):** the six
  runs q05b__c1__s{0,1,2} and q05b__c2__s{0,1,2} run on Modal, each on one A100-80GB, as
  fallback batch F4, charged to the $150 fallback line. Colab refused an A100 six times
  in 30 minutes (O-038); the 24-hour condition of D-020 was not met and the user waived
  it for this batch. CLAUDE.md's rule is unchanged for later batches; C4 and C0 are not
  part of this batch.
- **How (Claude's choices):**
  - Each run is its own container, so the six run side by side. The seed-0 pair starts
    first; the other four start once that pair has passed its tests in the container and
    logged training steps. The launch order of D-045 is kept as the order of starting.
  - Each launch is capped at 4.0 hours. The P2 run of the same length needed about 3.3
    hours of container time on the slower A100-SXM4 hosts (238 steps in a 2.5 hour
    launch, O-023) and about 2 on the faster PCIe ones. A run that hits the cap resumes
    from its last checkpoint in a new launch, with a new approval.
  - Checkpoints stay on the Modal Volume `mismatch-rl` (D-024), four per finished run.
  - The code is uploaded from the working tree at commit d250291 plus uncommitted
    changes to DECISIONS.md, OBSERVATIONS.md, modal/budget.yaml, modal/ledger.jsonl and
    tests/test_grid.py (a test that skips where the notebook is absent, as in the Modal
    image). None of them is read by a run; each run records the commit, the dirty flag
    and the list of changed files.
- **Expected cost:** worst case 6 x 4.0 h x $3.01 = $72.24 reserved, which takes the
  fallback line from $21.30 to $93.54 committed of $150 (the $21.30 includes $6.01
  reserved for the C0 measurement, not yet settled). Expected actual cost: about 2 to
  3.3 hours per run, $36 to $60 for the six.
- **Why:** the user's decision. C1 against C2 is the core comparison, and Colab has not
  assigned an A100 in seven requests today.
- **What it means for the comparison:** C1 and C2 now run on the same platform and card
  size as each other. Modal's A100-80GB hosts come in two models (SXM4 and PCIe) that
  differed in speed by nearly 2x in P2 (O-023); the model is recorded in every run and
  cannot be chosen. Mismatch levels did not depend on the GPU in the smoke runs (L4,
  A100-40GB, A100-80GB: O-030, O-036).
- **Alternatives considered:** keep asking Colab (seven refusals today, and every
  earlier attempt but one); run them one after another in one container (no cheaper,
  six times slower, and one failure would hold up the rest).
- **Revisit if:** the first pair fails or diverges, or the batch's actual cost passes
  $72.

## D-047 — The grid's C4 runs go to Modal after C1 and C2: the user waives D-020's 24-hour condition for batch F5

- **Date:** 2026-12-16
- **Phase:** P4
- **Decision (the user's: "C4 on Modal"):** q05b__c4__s0, q05b__c4__s1 and q05b__c4__s2
  run on Modal, each on one A100-80GB, as fallback batch F5, charged to the $150
  fallback line. They start once the six C1 and C2 runs (batch F4) have finished, as
  the question put it and as the grid's order has it. No Colab A100 was requested for
  them; the user waived the 24-hour condition for this batch. CLAUDE.md's rule is
  unchanged for later batches, and C0 is not part of this one.
- **How (Claude's choices):** as for F4 (D-046): one container per run, side by side,
  each capped at 4.0 hours, checkpoints on the Modal Volume.
- **Why:** C4 is C1 plus the correction and is compared with C1, so it runs on the same
  platform and card size as C1. Colab refused an A100 at all seven requests today.
- **Expected cost:** worst case 3 x 4.0 h x $3.01 = $36.09 reserved; expected actual
  $18 to $30 (C4 ran at C1's speed in the smoke runs, O-036). With F4 expected at $36
  to $60, the fallback line would stand at about $73 to $109 of $150 after both.
- **Alternatives considered:** ask Colab first (the other answer offered; not chosen);
  start C4 now beside C1 and C2 (the budget allows it, but the question asked was "once
  C1 and C2 finish", and a problem in the C1 runs would also be a problem for C4).
- **Revisit if:** a C1 run fails or diverges before C4 starts, or the two batches
  together would pass $110.

## D-048 — q05b__c2__s0 is relaunched on Modal to resume from its step-250 checkpoint

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision (Claude's, inside batch F4 as the user approved it):** q05b__c2__s0, cancelled
  at step 252 of 300 (O-041), gets a second launch on Modal with the same run file,
  the same GPU type (one A100-80GB) and a 1.5 hour cap, as a new approval from
  `scripts/modal_budget.py` charged to the fallback line. It resumes from
  `checkpoints/global_step_250`. Nothing in the run file or the code changes.
- **Why:** P4's acceptance is that a run that crashed is rerun or explained. The run did
  not diverge or fail a check; its container was cancelled from outside. Every run
  resumes from its latest checkpoint by rule, resuming was exercised in P2 (O-023,
  O-024), and 50 steps are left. D-046 already provides for a second launch when a
  run hits its cap; a cancellation is the same case as far as the run is concerned.
  The run is one of batch F4's six, so no new batch is needed.
- **Expected cost:** worst case 1.5 h x $3.01 = $4.51; expected about $1.50 to $3 (50
  steps at 20 to 44 s, plus start-up, the tests and the last validation). Batch F4
  then stands at about $40 to $43 against D-046's revisit mark of $72.
- **Alternatives considered:** rerun from step 0 (about $6 more, and it would replace a
  run that has nothing wrong in its first 250 steps); leave the run at step 250 and
  report five finished runs (fails the acceptance); wait to ask whether the user
  stopped it (the user was told twice that a run cut short would be relaunched to
  resume, and a launch of at most $4.51 can be stopped at any time).
- **What is recorded so the two launches can be told apart:** `run_meta.json` lists both
  launches with their start times and GPUs; the first launch's console is kept as
  `modal_console_launch1.log`.
- **Revisit if:** the second launch is cancelled too, the resumed steps do not join up
  with the first 250 (a jump in reward, mismatch or validation at step 251), or the
  user says they stopped the run on purpose.

## D-049 — Modal launches spawn the run instead of waiting on it, so a run no longer depends on the launching machine staying awake

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision (Claude's; a launcher change, no run file, condition or hyperparameter is
  touched):** `modal/app.py`'s local entrypoint calls `train.spawn(...)` and returns,
  where it called `train.remote(...)` and waited. `scripts/modal_launch.py` therefore
  returns once the run has started and prints the app id and the function call id. The
  budget check, the approval record, the GPU type, the timeout, the tests in the
  container and `scripts/launch.py` inside it are unchanged. The console is read back
  with `modal app logs <app id>`; a run is over when it shows "[modal] launch.py exited
  with code <n>", and is settled from the app's start and stop times.
- **Order of use:** q05b__c4__s0 is launched first this way. If it is still training
  after this laptop has been asleep for five minutes or more, q05b__c4__s1 and
  q05b__c4__s2 follow. Each is a new approval inside batch F5, as the user approved it
  (D-047), on one A100-80GB with a 4.0 hour cap.
- **Why:** four containers were cancelled about two minutes after the launching laptop
  went to sleep (O-041, O-042). The user approved C4 on Modal and the laptop is closed
  for the night; a run that needs it awake for two hours cannot finish.
- **Expected cost:** as D-047: worst case 3 x $12.03 reserved, expected $18 to $30. If
  the spawned call is cancelled as well, the loss is a few minutes of one container
  (about $0.30) and nothing else is launched.
- **Alternatives considered:** wait until the laptop is open again and launch as before
  (loses the night, and the next closed lid cancels runs again); change the laptop's
  sleep settings (a system setting, the user's to change, and no help on battery);
  deploy the app with `modal deploy` and call the deployed function (a larger change to
  how approvals bind to an app, for the same effect).
- **What is lost:** the launch command no longer streams the console or returns the
  run's exit code. Both are still on Modal (`modal app logs`, and the function call's
  result), and the run's own check line ("OK: 300 steps, ...") is in that console.
- **Revisit if:** a spawned run is cancelled without anyone stopping it, or
  `modal app logs` stops returning the end of a finished run's console.

## D-050 — The grid's C0 runs go to Modal as batch F6; the $150 cap is unchanged, so only seed 0 starts now

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision (the user's: "run on modal"):** q05b__c0__s0, q05b__c0__s1 and
  q05b__c0__s2 run on Modal, each on one A100-80GB, as fallback batch F6. Asked "Where
  should the three C0 grid runs go?", with "Try Colab" and "Raise Modal cap" as the
  answers offered, the user wrote "run on modal". No Colab A100 was requested for them;
  the user waived the 24-hour condition for this batch. CLAUDE.md's rule is unchanged
  for later batches.
- **What the answer does not settle (Claude's reading):** the answer names the platform
  and no amount, so the fallback cap stays at $150 until the user names a new one (Q32).
  `scripts/modal_budget.py` therefore decides how many runs start: $70.77 is uncommitted
  and one C0 run reserves $48.11, so seed 0 starts now and seeds 1 and 2 are refused
  until the cap changes.
- **How (Claude's choices):** one container, capped at 16.0 hours (worst case 16.0 x
  $3.007 = $48.11), launched with the spawning launcher of D-049, checkpoints on the Modal
  Volume every 25 steps. 16 hours covers the estimate of O-039 (12.7 hours, 15 if
  responses stay long) with an hour to spare. A run that reaches the cap is cut by Modal
  and resumes from its last checkpoint in a new launch with a new approval.
- **Why:** C0 is the last condition of the grid's order (D-045) and the nine other runs
  are done. Colab refused an A100 at every request on 2026-12-16 (O-035, O-038). The
  20-step C0 smoke run on this card passed (O-039), with the config the grid run uses.
- **Expected cost:** $38 to $45 for seed 0 (O-039). All three seeds: $115 to $135
  expected, $144.33 reserved at 16 hours each; with $79.23 already committed that is
  $194 to $214 expected and $223.56 reserved, against the cap of $150.
- **Alternatives considered:** raise the cap without asking, reading "run on modal" as
  the "Raise Modal cap" answer (not done: no amount was named, and the cap is CLAUDE.md's
  rule); wait and start nothing until the cap is settled (seed 0 fits today and takes
  13 hours or more, so waiting only delays it); cap each run at 11.7 hours so two fit
  (below the estimated run time, so both would be cut before step 300 and need money
  the cap does not have).
- **Revisit if:** the host is slow enough that seed 0 cannot finish in 16 hours (more
  than about 185 s per step on average); the user sets a new cap or sends seeds 1 and 2
  elsewhere; C0's mismatch is not at the level of O-039 (k3 KL about 1e-11).

## D-051 — The fallback cap rises from $150 to $250 so that all three C0 seeds can run on Modal (answers Q32)

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision (the user's: "Raise to $250"):** the fallback line's cap in
  `modal/budget.yaml` is $250, up from the $150 of D-020. Asked "Raise the Modal
  fallback cap from $150 to $250 so the other two C0 runs can start?", with "Use Colab
  instead" as the other answer, the user answered "Raise to $250". Everything else in
  D-020 stands: the conditions, batch approval, the A100-80GB, and the check by
  `scripts/modal_budget.py` before every launch. The main line's $30 cap is unchanged.
- **What changed with it (Claude's edits):** `modal/budget.yaml` (the cap), the sentence
  in CLAUDE.md that names the cap ($150 to $250, nothing else in that file), the same
  figure in README.md, and the assertion in `tests/test_modal_budget.py` that pins the
  repository's cap. Entries written before today keep "$150"; it was the cap when they
  were written.
- **How (Claude's choices):** q05b__c0__s1 and q05b__c0__s2 start now, side by side with
  q05b__c0__s0, each capped at 18.0 hours rather than 16.0: seed 0's host runs about 20%
  slower than the estimate assumed and is projected to end within minutes of its
  16-hour limit (O-046), and a cut-and-resume costs a second start-up and leaves two
  validations of the resumed step (Q31). Worst case 18.0 x $3.007 = $54.12 each.
- **Why:** three C0 seeds are the grid's no-mismatch reference (acceptance for P4 is 12
  runs); they do not fit under $150 (D-050), and the user chose Modal over Colab for
  them.
- **Expected cost:** $38 to $48 per run. The line stands at $127.34 committed with seed
  0's reservation; with two more reservations, $235.58, leaving $14.42 until runs
  settle. Expected after all three settle: $195 to $225.
- **Alternatives considered:** Colab for seeds 1 and 2 (offered, not chosen); a cap of
  $225, which covers three 16-hour reservations with $1.44 to spare and no relaunch;
  16-hour limits for seeds 1 and 2 (reserves $12 less, but risks the cut described
  above).
- **Revisit if:** a C0 run needs a relaunch that does not fit in what is left; a run's
  host is slower than about 205 s per step on average (it would not finish in 18
  hours); the line's actual spend passes $230.

## D-052 — One validation stands per (run, step), the original launch's; a resumed launch's repeat is a resume check kept out of the results (answers Q31)

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision (the user's, in full):** "First launch's validation stands. In
  results/summary.parquet and every analysis, keep exactly one validation row per
  (run_id, step): the one from the original launch. On resume, still run validation at
  the resume step, but write it to results/resume_checks.parquet (run_id, step,
  first_val_acc_flex, resumed_val_acc_flex, same for strict, and the max abs difference
  in mismatch metrics if computed), not to the main results. build_summary.py must
  ignore these rows. Log each resume in OBSERVATIONS.md with the step, the reason (e.g.
  16-hour limit) and the two validation values. If they differ by more than 0.01 in
  val_acc_flex, flag it and check that the resume restores optimizer, LR scheduler,
  dataloader position and RNG state before continuing."
- **How it is built (Claude's choices):**
  - *In the run.* The trainer hook treats a launch's first validation as a resume check
    when it is of the weights the launch loaded and `metrics.jsonl` already holds a
    validation of that step. The check goes to `<run>/resume_checks.jsonl`; its
    per-problem dump goes to `<run>/validation_resume/launch_<n>/<step>.jsonl`;
    `metrics.jsonl` and `validation/<step>.jsonl` are not touched. The metrics handed
    back to verl's trackers (wandb, console) carry the prefix `resume_check/`.
  - *The table.* `scripts/build_resume_checks.py` writes `results/resume_checks.parquet`
    from the raw run folders, as `build_summary.py` writes the summary. Columns: the ones
    named above, plus `launch`, `abs_diff_val_acc_flex`, `flagged`, `restore_ok`, `source`
    and `per_problem_file`. `max_abs_diff_mismatch` is always empty: mismatch is measured
    on training rollouts, and a validation samples none.
  - *The summary.* `build_summary.py` reads `metrics.jsonl` only, skips any record of kind
    `resume_check`, and stops if a run has two validation rows for one step.
  - *A launch that starts again from step 0* (no checkpoint yet) validates the same
    untrained weights, so it is treated the same way: the first launch's step-0 validation
    stands. Training steps keep their last record as before: the steps a resume
    re-executes belong to the run that went on.
  - *The flag.* Above 0.01 the trainer prints `[resume-check] FLAGGED` and checks the
    checkpoint it loaded: model, optimizer, LR scheduler and RNG states (in verl's extra
    state) and the dataloader position (`data.pt`) must each be in the checkpoint and
    among the contents verl loads. If one is missing the run stops with an error; if all
    are there it goes on, and the flag stays in the table for the observation entry. At
    step 0 there is no checkpoint and nothing to restore.
  - *Runs logged before this decision* are read from what they left: a second step-0
    record in `metrics.jsonl`, or a `validation/<step>.jsonl` that no longer matches the
    validation standing at its step. Five checks result (O-048).
- **What the restore check does not cover:** the rollout engine's sampling seed. It is
  not in a checkpoint; its per-batch count starts again in every launch, for vLLM and for
  C0's sampler alike (`src/mismatch_rl/hf_sampler.py`, D-014). A resumed run therefore
  continues with restored weights, optimizer, scheduler, trainer RNG and data order, but
  not with the sampling stream the original launch would have used.
- **Why:** two validations of the same weights have differed by 4 to 6 problems of 500
  (O-043, O-044), and before this the accuracy row and the per-problem file of a resumed
  step came from different launches (Q31).
- **Alternatives considered:** the resumed launch's values for both files; keeping both,
  marked by launch (the other two options of Q31; not chosen by the user). For the build:
  writing the repeat into `metrics.jsonl` under another kind and filtering it in
  `build_summary.py` (a filter that has to hold in every reader, against a separate file
  that no reader of the results opens); stopping every flagged run (a run flagged for
  validation noise alone would stop unattended with its checkpoint intact and nothing to
  fix).
- **Revisit if:** flags turn out to follow validation noise and not restore failures
  (Q34); a per-problem analysis needs one of the overwritten files (Q33); verl's
  checkpoint layout changes with an upgrade.

## D-053 — A resume made by code from before D-052 is read from the run's saved console when nothing else shows it

- **Date:** 2026-12-17
- **Phase:** P4
- **Decision:** `scripts/build_resume_checks.py` gets a fourth source, the run's saved
  consoles (`results/raw/<run>/modal_console_launch<n>.log`, then `modal_console.log`).
  After a `Resuming from .../global_step_<N>` line, the first step line printed is the
  resumed launch's validation of step N; its `val_acc_flex` and `val_acc_strict` are the
  repeat, and the standing record in `metrics.jsonl` is the original. The row's `source`
  is `console (<file>)`; `restore_ok` is empty, as for every run logged before D-052.
  The user chose this ("Read from console") over leaving the row out.
- **Why:** Modal preempted q05b__c0__s1 at step 39 and restarted it inside the same
  function call, which runs the code as it was at launch, before D-052 (O-049). That
  launch overwrote `validation/25.jsonl` and wrote no `resume_checks.jsonl`. Source 3
  detects an overwritten file only by an accuracy that differs from the standing record,
  and this repeat scored the same (0.480 and 0.496 both times), so the console is the
  only trace of the resume. D-052 asks for a row per resume. Any later preemption of the
  three C0 runs resumes with the same old code.
- **How it is built (Claude's choices):**
  - The order of sources is unchanged and the console comes last. It adds no row at a
    step where an earlier source found a repeat without knowing its launch, so the five
    existing rows keep their sources; the table rebuilt from the 27 local run folders is
    identical to the one before.
  - `launch` is the count of `[modal] approval` lines read up to the resume, over all
    the run's consoles, and is left empty when that count differs from the launches in
    `run_meta.json`.
  - A step line whose validation keys are prefixed (`resume_check/`, D-052's own
    resumes) is not read; the trainer's `resume_checks.jsonl` covers those.
  - The values are the ones verl printed (`np.float64(0.48)`), not a mean recomputed
    from per-problem answers.
- **Tested:** two tests in `tests/test_resume_checks.py` (199 passed, 34 skipped in the
  local suite). Run on the three C0 consoles as they stood at 22:50 UTC: one resume
  found, q05b__c0__s1 step 25, launch 2, 0.480 to 0.480 and 0.496 to 0.496, not flagged;
  none in q05b__c0__s0 and q05b__c0__s2, which started again from step 0 (their repeats
  are step-0 records in `metrics.jsonl`, source 2).
- **Alternatives considered:** leaving the row out (the resume would be in
  OBSERVATIONS.md only, against D-052); cancelling the three runs and launching them
  again so that restarts run D-052's code (it would cost the steps since the last
  checkpoint and a new approval each, and a preemption inside the new call would still
  restart that call's own code, which would then be D-052's); writing the row by hand
  (results are never edited by hand).
- **What this does not do:** the row exists only once the console has been saved into
  the run's folder, which is done when a run is fetched. A console saved with a
  `--since` later than a resume does not contain it. The original launch's per-problem
  answers at that step are lost either way (Q33).
- **Revisit if:** verl's step line or its `Resuming from` line changes with an upgrade;
  a run's console is lost or cut short; saving the console becomes part of
  `scripts/modal_fetch.py`.

## D-054 — P4 acceptance: the twelve grid runs are complete; the interrupted launches are explained here and none is rerun

- **Date:** 2026-12-18
- **Phase:** P4
- **Decision:** the grid is taken as complete as it stands. All twelve runs
  (q05b__{c0,c1,c2,c4}__s{0,1,2}) reached step 300 and passed the run's own check (300
  steps, every required metric at every step, 13 validations saved per problem). No run
  crashed or diverged: no non-finite log ratio, loss or gradient in any of them. Seven
  runs had more than one launch; each is explained below and none is rerun.
- **The interrupted launches:**

  | Run | Launches | What interrupted it | Continued from | Logged in |
  |---|---|---|---|---|
  | q05b__c2__s0 | 2 | container cancelled when the launching laptop slept, at step 252 | checkpoint, step 250 | D-048, O-041, O-043 |
  | q05b__c4__s0 | 2 | container cancelled when the launching laptop slept, before its step-0 validation | step 0 | D-049, O-042, O-044 |
  | q05b__c4__s1 | 2 | same, at step 4 | step 0 | D-049, O-042, O-044 |
  | q05b__c4__s2 | 2 | same, before step 1 | step 0 | D-049, O-042, O-044 |
  | q05b__c0__s0 | 3 | Modal preemption at step 22 and at step 289 | step 0, then checkpoint, step 275 | O-049, O-051 |
  | q05b__c0__s1 | 3 | Modal preemption at step 39 and at step 106 | checkpoints, steps 25 and 100 | O-049, O-050 |
  | q05b__c0__s2 | 4 | Modal preemption at step 15, before step 1 and at step 18 | step 0 each time | O-049, O-052 |

- **Why none is rerun:** a launch that starts again from step 0 trains from the same
  pretrained weights with the same config and seed, and its records replace the cut
  launch's for the steps both wrote (`read_metrics` keeps the last training record of a
  step), so the run in the summary is one launch's trajectory from step 1 on. A resume
  from a checkpoint restores model, optimizer, LR scheduler and RNG (the consoles show
  each loaded) and the steps after the checkpoint are the resumed launch's. What a resume
  does not restore is the rollout sampler's seed count, by design (D-014): a resumed run
  is a valid run of its condition but not the run an uninterrupted launch would have
  been, as no two launches of one seed are (O-044). Every repeated validation is in
  `results/resume_checks.parquet` (twelve rows; D-052, D-053); the two flagged ones are
  step-0 restarts with nothing to restore (O-048).
- **Against the acceptance line of the P4 spec:** 12 runs complete (`scripts/status.py`:
  12 done of 12, 59.78 A100-hours); the figure is
  `results/figures/quicklook_2026-12-18.png` with its entry O-052 (D-044: the dated
  figure and the observation entry are "the results doc"); interrupted runs explained
  above.
- **What is left open by this:** Q33 (per-problem files overwritten by later launches),
  Q34 (the size of the resume flag) and Q35 (the flex extractor's misreads in
  q05b__c0__s0 and q05b__c2__s1, which bears on the primary metric of D-023). None stops
  the grid from being complete; Q35 should be answered before the pre-registered fit.
- **Alternatives considered:** rerunning the three preempted C0 runs until each
  goes through uninterrupted (11 to 15 hours each on preemptible capacity, so
  another interruption is likely, and about $40 a run with $49.23 left under the cap);
  rerunning only the runs resumed from a checkpoint (nothing suggests the resumes changed
  them: all three C0 checkpoint resumes repeated their validation exactly).
- **Revisit if:** the analysis finds a step change at a resume step in any resumed run;
  the user wants every run to be a single launch; Q33 is answered in a way that needs
  the original per-problem files.

## D-055 — Q36 resolved: where the original launch's validation text is gone, the later launch's text is re-graded if its strict accuracy is within 0.01 of the standing one; a resumed launch can no longer write over a validation file

- **Date:** 2026-12-18
- **Phase:** P4
- **Decision (the user's, in full):** "Q36: Later launch stands, conditionally. 1. At
  each of the three run-steps, re-grade the later launch's saved text with the STRICT
  scorer and compare with the standing (first-launch) strict accuracy. If |difference|
  <= 0.01 at a step, use the later launch's text for fixed flex at that step. If > 0.01,
  leave fixed flex empty (NaN) at that step and tell me. 2. Add a column val_text_source
  = {original, resumed} to the validation rows, and set it to "resumed" for these steps.
  Strict stays the standing first-launch value everywhere, per the earlier rule. 3.
  Sensitivity check for the paper's appendix: when we fit A and t90 later, also fit with
  these three points dropped, and report both. 4. Root cause: change the validation
  writer so a resumed launch writes to results/raw/<run_id>/val_resumed/step_<n>.jsonl
  and never overwrites the original files. Add a test that resuming at a validation step
  leaves the original file byte-identical. 5. Log the decision as a DECISIONS.md entry
  (Q36 resolved) and the three comparisons in OBSERVATIONS.md. Then continue with the
  extractor fix plan from rule 1 onward."
- **The three comparisons (O-053):** q05b__c2__s0 step 250, 0.564 on the saved text
  against 0.572 standing, difference 0.008; q05b__c4__s1 step 0, 0.002 against 0.004,
  difference 0.002; q05b__c4__s2 step 0, 0.004 against 0.002, difference 0.002. All
  three are within 0.01, so the later launch's text is used for the fixed flex at all
  three, and no fixed flex is left empty.
- **Why (the user's rule, as understood):** the re-grade can only read saved text. Where
  that text is a later launch's, it is used only if it scores like the validation that
  stands; strict is the yardstick because the fix does not touch it. The column says
  which rows this applies to, and the sensitivity fit shows whether they matter.
- **How it is built (Claude's choices, open to correction):**
  - *The rule in code, not by hand:* the summary builder finds a step whose
    `validation/<step>.jsonl` was written over by a later launch with the logic of
    `scripts/build_resume_checks.py`, re-grades strict on that file, and applies the 0.01
    limit (with 1e-9 of slack for floating point). The three steps are not listed
    anywhere in code.
  - *`val_text_source` is "resumed" at eight run-steps, not three.* The file is a later
    launch's at five more: q05b__c0__s0 steps 0 and 275, q05b__c0__s1 steps 25 and 100,
    q05b__c0__s2 step 0 (Q36). Their strict and flex accuracies equal the standing ones
    exactly, so the 0.01 rule passes at 0.000, but the text is still a resumed launch's
    and the column says where the text came from. The three of the user's rule are the
    ones whose text scores differently from the standing validation.
  - *`val_acc_flex_v1` is the standing, logged value everywhere*, as the user's rule 3 of
    the extractor fix says ("keep the old values"). At the three run-steps it therefore
    comes from the first launch's text and the fixed `val_acc_flex` from the later
    launch's; the change the fix makes at those rows is read on one text in the
    per-problem table, not from the two summary columns.
  - *The writer:* `MismatchTrainerSync` hands verl a folder inside `val_resumed/` for a
    repeated validation and renames verl's `<step>.jsonl` to `step_<n>.jsonl` in verl's
    own dump thread, right after the file is written (verl writes dumps asynchronously,
    so a rename from the trainer's thread could run before the file exists). A second
    repeat of one step, by a later launch, is named `step_<n>.launch_<k>.jsonl` so that
    the first repeat is not written over either. This replaces D-052's
    `validation_resume/launch_<n>/<step>.jsonl`, which no run ever wrote.
    `scripts/modal_fetch.py` and `scripts/build_resume_checks.py` read the new place.
  - *Tests:* `tests/test_trainer_resume.py` (needs verl; 6 passed against verl 0.9.1)
    resumes twice at a validated step through verl's real dump queue and writer and
    checks the original file's bytes and modification time are unchanged;
    `tests/test_runlog.py` tests the renaming without verl.
- **What this does not do:** it does not bring back the eight original files, and it
  cannot stop a container that still runs code from before this entry (none is running).
  A launch that re-trains a step an earlier launch also trained (resumed from an older
  checkpoint) still replaces that step's record and its file together, as before: there
  the later launch's validation is the standing one, and row and file agree.
- **Sensitivity check, owed at the fit:** A and t90 are fitted with and without the three
  run-steps above and both are reported in the appendix (the user's point 3). The five
  identical-score run-steps can be dropped as a second variant from `val_text_source`.
- **Alternatives considered (the user's Q36 options):** leave the fixed flex empty at the
  three rows whatever the text scores (two are step 0, the fit's R0); add the fix's
  change on the later text to the standing value (mixes two launches in one number).
- **Revisit if:** a later resumed-text step differs by more than 0.01 in strict (its
  fixed flex is then empty, and the user is told); the sensitivity fit moves A or t90.

## D-056 — Q35 resolved: the flex extractor is fixed to read the last marked answer; every run is re-graded from its saved text; the old values are kept as val_acc_flex_v1

- **Date:** 2026-12-18
- **Phase:** P4
- **Decision (the user's, Q35):** "Fix the extractor", under six rules: confirm the saved
  text first (done, Q36, D-055); a labeled set built blind to condition; the fix made
  against D-023's definition with every real failure pattern as a unit test and the
  accuracy before and after; all twelve runs re-graded at every validation step, old
  values kept as `val_acc_flex_v1`, new ones as `val_acc_flex`, strict unchanged; the
  bug and the effects logged; no fit of A or t90 yet.
- **The bug:** D-023 defines flex as "greedy validation accuracy under math-verify on the
  last answer anywhere in the response". The first extractor handed the whole response
  to math-verify and let it choose what to read. math-verify 0.9.0 does not choose the
  last answer: it takes a `\boxed{}` if there is one, else the last LaTeX expression
  (a pair of dollar signs counts as one, so two dollar amounts in a sentence are read as
  LaTeX), else the last number in the text. So (1) a closing sentence after
  `#### <answer>` that ends on another number is read as that number
  ("#### 3 / So, Jon needs 3 tune-ups in that 30-day month." is read as 30); (2) a
  `#### 120` at the very end is passed over for an earlier LaTeX result; (3) units,
  currency and percent signs inside `\boxed{}` or after a minus sign make a right answer
  unequal to the reference.
- **Found after seeing results.** The bug was found on 2026-12-18 in the finished grid:
  q05b__c0__s0's flex accuracy ran below its strict accuracy from step 100 on (O-051,
  Q35), with all twelve runs done and their validation curves drawn (O-052). This is a
  correction to the code of a pre-registered metric made after the data existed, and
  the paper has to say so.
- **Why the fix is not outcome-driven:**
  1. *The definition did not change.* D-023's sentence stands word for word; the code
     now does what it says. What counts as "the last answer" is fixed by rules written
     below, not by any run's curve.
  2. *The target was hand labels made blind.* 300 responses were drawn from all twelve
     runs and labeled with the last answer each states and whether it equals the
     reference. The labeling file held only an id, the problem, the reference answer
     and the response: no run id, condition, seed, step or score. All 300 labels, and
     45 more on a both-scorers-wrong set, were written before any line of the extractor
     was changed. The extractor was then changed until it agreed with the labels, and
     with nothing else.
  3. *A held-out set.* 100 more responses were drawn before the fix and labeled only
     after `src/mismatch_rl/reward.py` was frozen (its checksum was recorded at the
     freeze and is unchanged). The extractor was not touched after those labels.
  4. *Applied to every run by one script.* `scripts/regrade_validation.py` grades the
     saved text of every run that has any (28 runs, 202 validation steps, 101,000
     responses; the grid is 12 runs, 156 steps, 78,000 responses) with the same code.
     No run or step is chosen. The first extractor's values are kept beside the new
     ones in every row, and the appendix reports both.
  5. *No outcome was consulted.* During the work the extractor was scanned over all
     72,596 distinct (problem, response) pairs of the grid without run ids, to find
     patterns; per-run and per-condition accuracies under the fixed extractor were
     computed only after the freeze. A and t90 have not been fitted under either
     extractor. Strict, which is also the training reward, is untouched.
  - *Limits of this, stated plainly:* the labels are Claude's, one labeler; the user
    spot-checks 20 (`results/flex_labelset/spot_check_20.md`). The labeler knew from
    O-051 what kind of misreading prompted the fix and that it was concentrated in two
    runs, and a run's style of answer can sometimes be recognised in a response, so
    "blind" means the file carried no run information, not that none could be guessed.
    The 300 are a development set: the extractor was tuned on them, so its score on
    them flatters it. The held-out 100 is the clean number.
- **Accuracy on the labeled sets** (extractor's 0/1 equals the label's; the sets
  over-sample disagreements, so these are not population accuracies):

  | Set | Stratum | n | Strict | Flex v1 (before) | Flex (after) |
  |---|---|---|---|---|---|
  | Main, labeled before the fix | all | 300 | 184 | 216 | 297 |
  | | strict and v1 disagree, steps 25 to 300 | 150 | 84 | 66 | 147 |
  | | strict and v1 disagree, step 0 | 50 | 0 | 50 | 50 |
  | | strict and v1 agree (random) | 100 | 100 | 100 | 100 |
  | Both wrong, labeled before the fix | all | 45 | 45 | 45 | 45 |
  | Held out, labeled after the freeze | all | 100 | 65 | 75 | 98 |
  | | strict and v1 disagree, steps 25 to 300 | 50 | 25 | 25 | 48 |
  | | the other strata (10 + 20 + 20) | 50 | 40 | 50 | 50 |

  Before and after: 216 to 297 of 300 (72.0% to 99.0%) on the main set, 75 to 98 of 100
  on the held-out set, 45 to 45 of 45 on the both-wrong set. Scored by
  `python scripts/score_flex_labelset.py`.
- **How the sets were drawn (Claude's choices; the user asked for 200 disagreements and
  100 others):** by distinct (problem, response) pair over all 156 grid files, seed
  20261218, `scripts/make_flex_labelset.py`. The 200 disagreements are 150 from steps
  25 to 300 and 50 from step 0, because step 0 holds 734 of the 1,159 disagreeing pairs
  and all of one kind (no `####`, strict wrong, v1 right): drawn in proportion they
  would have left about 73 for the kind the bug is about. The 100 others are random
  pairs where the two agree. Two sets were added beyond what was asked: the both-wrong
  set (45; a random "agree" draw is two-thirds both-right, and a fix that reads more
  answers could start crediting wrong ones) and the held-out set (100). No pair is in
  two sets. Labels: 254 of 300 correct in the main set, 0 of 45 in the both-wrong set,
  67 of 100 in the held-out set.
- **The fixed extractor** (`flex_answer_text` in `src/mismatch_rl/reward.py`,
  `FLEX_VERSION = 2`): math-verify is given the last *marked* answer instead of the
  whole response.
  - An answer is marked by `####`, by "answer is" or "Answer:", or by `\boxed{}`. The
    one that ends last in the response is taken.
  - A marker counts only if a number follows it. "#### Conclusion:" and a list item
    ("#### 1. First, ...") mark nothing.
  - The answer is the number or expression right after the marker, up to the first word
    ("16 hours" gives 16); if the marker is followed by an equation, the part after the
    last "=".
  - It is cleaned before math-verify sees it: currency signs, markdown, brackets and
    LaTeX delimiters are removed, `\%` becomes `%`, a clock time H:MM becomes hours
    (2:00 is 2, 2:40 is 2.6667), and an answer that is not a plain number is passed as
    LaTeX so that "80 + x" is not read as 80.
  - One exception, taken from three labeled cases: if the text after the marked answer
    restates the same number with the other sign ("#### -100 ... the loss is 100"),
    the restated one is the answer.
  - A response with no marked answer is graded as before, whole. Every step-0 pair
    gets the same score from v1 and the fixed extractor (1,852 distinct pairs).
- **Known misses of the fixed extractor** (kept as tests under `KNOWN_MISSES`): an
  intermediate result marked with `####` while the final answer is stated unmarked
  (L069, L163); a response cut off before any answer, where the whole-response reading
  takes a stray number (L107, H055; v1 has the same miss); `#### 74.00000000000001`
  against 74, which math-verify calls unequal and the label calls right (H044); a
  `####` followed by words, which falls back to the whole response.
- **Judgement calls in the labels, for the spot check:** a clock time on the hour is the
  reference's number ("2:00 pm" for 2 is right; "2:40 pm" is wrong); "230 miles for the
  first train and 150 for the second" for a reference of 230 is right; where `####`
  carries a negative number and the closing sentence the positive reference, the
  closing sentence is the last answer; an answer stated in full before the response
  restarts and is cut off is the answer.
- **Noticed about strict, not changed:** strict gives math-verify the line after the
  last `####`, and math-verify reads "2:20 pm" as 2 and "2M + 17" as the number in it.
  So strict credits a few answers the labels call wrong: on the grid's later steps
  strict is 1 and the fixed flex 0 on 24 distinct pairs of 70,744, a mix of these and
  of the fixed extractor's own misses. Strict is the training reward of every run and
  stays exactly as it was (the user's rule 3).
- **Re-grade and summary (rules 3 and 5):**
  - `scripts/regrade_validation.py` writes `results/validation_problems.parquet`, one
    row per (run, step, problem): strict, flex v1 and fixed flex on the saved text,
    whether the text is the original launch's, the file's checksum and the extractor
    version. It refuses to write if today's strict and v1 do not reproduce the scores
    stored in a file; they did on all 101,000 rows.
  - `scripts/build_summary.py`, still the only writer of `results/summary.parquet`,
    fills three columns on validation rows: `val_acc_flex` (fixed, the mean over the
    step's 500 rows of the table), `val_acc_flex_v1` (the value the run logged) and
    `val_text_source` (D-055). It stops if the table is not the re-grade of the files
    on disk, or if text marked "original" does not give the step's standing strict and
    v1 accuracies. Nothing else in the summary changed: 4,430 rows, every other column
    identical to the file before.
  - `val_acc_strict` is the standing first-launch value everywhere, as before.
  - Runs made from now on log both: `acc_flex` (fixed) and `acc_flex_v1` per problem,
    `val_acc_flex` and `val_acc_flex_v1` per step. The reward (`score`) is strict, as it
    was; no condition field and nothing in `configs/base.yaml` is touched.
  - `results/resume_checks.parquet` stays in the first extractor's terms: its flags
    (D-052) were raised on the values the launches logged. A resume made by the new
    code compares the fixed flex.
  - `scripts/status.py` reads the raw logs and shows each run's value as logged, v1 for
    the twelve grid runs; its column now says so.
- **Tests:** `tests/test_reward.py` holds 31 real failure patterns found in the labeled
  responses and the scan (each with its strict, fixed and v1 score), the known misses,
  and the 20 earlier hand-written cases; case 11 of those expected the bug
  (a number after the `####` line winning) and now expects the fix, with a note.
  `tests/test_regrade.py` covers the re-grade, the three summary columns, D-055's 0.01
  rule at and above the limit, and the refusals. Whole suite: 242 passed, 34 skipped
  without verl; 249 passed, 32 skipped with verl 0.9.1.
- **Effect on the grid (O-054):** on the same saved text, 267 of 78,000 responses change
  score: 246 from wrong to right, 21 from right to wrong. 107 of the 246 are in
  q05b__c0__s0 and 38 in q05b__c2__s1, the two runs of Q35; every run has some.
- **Alternatives considered:** Q35's other options, keeping flex as it was and reporting
  strict beside it, or making strict primary (D-023's reason against strict stands: at
  step 0 strict is 0.002 to 0.006 because the model does not write `####`). A narrower
  fix, the `####` line when there is one and the whole response otherwise: it leaves
  `\boxed{25\%}`, "The answer is 12" after an earlier `####`, and clock times misread.
  A last-number regular expression without math-verify: not the definition. An LLM as
  judge: not reproducible, and a second model in the metric.
- **Revisit if:** the user's spot check disagrees with labels; a larger model (1.5B and
  up) writes answers in forms these rules do not cover, which is checked by labeling a
  fresh blind sample for each new model before its runs are analysed; the known misses
  turn out to be common in some run. Any further change to the extractor raises
  `FLEX_VERSION`, needs a new entry, a re-grade of every run and a fresh held-out set.

## D-057 — The spot check passed; flex reads a response that hit the token limit without its cut-off last line; truncation is recorded per response

- **Date:** 2026-12-19
- **Phase:** P4
- **Decision (the user's, in full):** "All 20 labels are right, with one rule to make
  explicit for L194. Rule for truncated responses (add to DECISIONS.md and the flex
  extractor): if a response hit max_new_tokens, remove its last incomplete line before
  extraction. So L194 extracts 8000 (correct), not the cut-off "8". Record truncated =
  true/false per response and report truncation rate per run and condition in
  OBSERVATIONS.md (L194 is a degenerate-repetition case). Add unit tests for: L194's
  pattern (repeated answer cut mid-number), L134 (#### -100 then a boxed 100 later: last
  answer wins -> 100), and L193 (empty trailing ####: ignore it -> 2325). Re-run the
  extractor's accuracy on the labeled set and re-grade all 12 runs if this rule changes
  any outputs, then update the summary and figure."
- **The spot check of D-056:** the user read the 20 labels of
  `results/flex_labelset/spot_check_20.md` and found all 20 right.
- **Why (the user's rule, as understood):** a line the token limit cut is not something
  the model finished saying. "#### 8000" cut at "#### 8" is not the answer 8, and the
  last answer of such a response is the last one it stated in full.
- **The rule in code** (`flex_answer_text(response, truncated)` in
  `src/mismatch_rl/reward.py`, `FLEX_VERSION = 3`): when `truncated` is true, the text
  after the last line break is dropped, and the extractor of D-056 then reads what is
  left. A response that ends on a line break has no unfinished line and is read as it
  is. A response that is one line loses all of it and scores 0. Nothing else in the
  extractor changed. Strict and flex v1 never use the rule: strict is the training
  reward, v1 is the record of what the runs logged.
- **How "hit max_new_tokens" is known (Claude's choices, open to correction):** a run
  saves the decoded text of a validation response, not its tokens or why generation
  stopped. `scripts/regrade_validation.py` therefore tokenizes each saved response again
  with the run's own tokenizer (`run_meta.json`: `model.hf_repo` at `model.hf_revision`;
  for all 28 runs Qwen/Qwen2.5-0.5B-Instruct at 7ae5576) and compares the count with the
  run's `data.max_response_length` (1,024 in all 28).
  - *truncated = the text is 1,024 tokens long.* A response that stopped by itself has at
    most 1,023 tokens of text, because its last generated token is the end marker, which
    is not text. So a count of 1,024 can only be a response the limit cut.
  - *It misses a few.* Decoded text does not always tokenize back to the same number of
    tokens. In the grid 1,132 responses are at 1,024 tokens; 15 more are at 1,020 to
    1,023 and, read by eye, end in the middle of a sentence. They are counted as not
    truncated, because a finished response can be that long too and would lose its last
    line, which is where the answer is. Checked: counting every response of 990 to
    1,023 tokens as truncated (24 in the 28 runs) changes no flex score.
  - *A run cannot apply the rule itself.* verl hands the reward function the decoded
    text only. So `acc_flex` as a run logs it is without the rule, and the summary's
    `val_acc_flex` comes from the re-grade, which applies it. This was already so for
    every run with saved text (D-056).
- **Recorded:** `results/validation_problems.parquet` has `response_tokens` and
  `truncated` for each of the 101,000 responses; `results/summary.parquet` has
  `val_truncated_frac` on validation rows, the share of the step's 500 responses that hit
  the limit. Nothing else in the summary changed except `val_acc_flex` at the run-steps
  listed in O-055.
- **Unit tests** (`tests/test_reward.py`): L134 (the `####` line carries -100, a box
  after it 100: 100), L193 (`#### #### 2325` followed by hashes with nothing after
  them: 2325), L194 as it is and L194's pattern in the two forms where the rule decides
  the score: "Output: 8000" repeated and cut at "Output: 8" with no marker, and the
  marker itself repeated and cut at "#### 8". Also: a wrong answer repeated and cut
  where it looks like the reference, a cut in a sentence after the answer, a response
  cut right after a line break, a one-line response, and that strict and v1 do not
  move. L134, L193 and L194 itself were already read correctly by the extractor of
  D-056 (L194 marks 8000 with `####` before it starts repeating); the tests now pin
  that. `tests/test_regrade.py` covers the token count, the limit and the summary column.
- **Accuracy on the labeled sets, without and with the rule**
  (`python scripts/score_flex_labelset.py`):

  | Set | n | Hit the limit | Strict | Flex v1 | Flex of D-056 | Flex with the rule |
  |---|---|---|---|---|---|---|
  | Main | 300 | 12 | 184 | 216 | 297 | 297 |
  | Both wrong | 45 | 2 | 45 | 45 | 45 | 45 |
  | Held out | 100 | 5 | 65 | 75 | 98 | 99 |

  One labeled item changes: H055, cut off mid-sentence with no answer stated and
  labeled wrong, was credited through its cut-off line ("... is \( 4 -") and is now
  scored wrong. The remaining misses are L069, L107, L163 and H044 (D-056).
- **About the held-out set:** D-056 said a further change to the extractor needs a fresh
  held-out set. None was drawn, and the 99 of 100 above is not a clean held-out number:
  the set had been read before this rule was written. What stands instead: the rule was
  stated by the user from a main-set item, not tuned on any set; the extractor of D-056
  scored 98 of 100 on the set while it was untouched; and the rule changes 24 of
  101,000 responses, every one of which was read and is described in O-055. A sample
  could not say more about the rule than that complete list. Flagged as a departure
  from D-056's own wording, for the user to overrule.
- **Effect (O-055):** 24 of 101,000 responses change score, 20 up and 4 down; in the grid
  14 of 78,000, 12 up and 2 down, moving `val_acc_flex` by 0.002 at 12 of the 156
  run-steps (11 up, 1 down).
- **A side effect the user should know of (Q37):** only 6 of the 24 are the case the
  rule is about, a marked answer repeated and cut mid-number; all 6 are now right. The
  other 18 are responses that hit the limit without ever marking an answer. Those are
  still handed whole to math-verify (D-056), which takes the last number it finds;
  dropping the cut-off line changes which number that is. 14 are newly credited and 4
  no longer are. Read one by one, the 4 are right to lose their credit, and 12 of the
  14 are not answers (a given restated, an intermediate result, the "5." of a list item
  before "Final answer:"). The rule is implemented exactly as stated; whether unmarked
  responses that hit the limit should be read differently is Q37.
- **Alternatives considered:** a margin on the token count (catches the 15, but would
  cut the last line of finished responses); guessing truncation from length in
  characters or from how the text ends; working out truncation inside the reward
  function during a run (it would need the tokenizer and the limit there, a change to
  the reward path of every run for a number the re-grade already has); scoring every
  response that hit the limit 0 (the labels say no: L004, L026, H002 and H058 hit the
  limit after stating their answer and are right); applying the rule to strict (the
  user: strict is unchanged).
- **Revisit if:** Q37 is answered; a model or tokenizer for which re-tokenized text falls
  short of the limit more often than here (the count of responses within 34 tokens of
  the limit is printed by the check above and belongs in each model's first
  observation); a run whose tokenizer revision can no longer be obtained.

## D-058 — Q37 resolved: a response that hit the token limit and marks no answer scores 0 under flex; "marks an answer" is defined

- **Date:** 2026-12-19
- **Phase:** P4
- **Decision (the user's, in full):** "Q37: Score it 0. A truncated response (hit
  max_new_tokens) that never marks an answer gets flex = 0, even if its last number
  matches the reference. 1. Define "marked answer" explicitly in DECISIONS.md and the
  extractor, e.g.: "#### <x>", \boxed{<x>}, "answer is <x>", "Output: <x>" (list exactly
  what you implement). Non-truncated responses keep the current flex behavior (last
  answer anywhere). 2. Unit tests: truncated with no marker -> 0; truncated with a
  marker before the cut -> marker's value (L194 case); non-truncated with no marker ->
  last number (unchanged). 3. Report how many responses this rule affects, per run and
  condition, in OBSERVATIONS.md, and how many of them would have been "correct" by luck
  under the old rule. 4. Re-grade all 12 runs, rebuild the summary and figure, and
  re-run extractor accuracy on the labeled set. 5. Mark Q37 resolved."
- **Why (the user's rule, as understood):** a response that ran out of tokens before
  marking any answer did not answer. A number from the middle of its working that
  happens to equal the reference is luck, not an answer.
- **What is implemented, exactly** (`marks_an_answer` and `flex_answer_text` in
  `src/mismatch_rl/reward.py`, `FLEX_VERSION = 4`).
  - *A response marks an answer* if its text contains at least one of these four:

    | Marker | Matches | Examples |
    |---|---|---|
    | `####` | four or more `#` in a row | "#### 18", "#### Final Answer: ...", "#####" |
    | `\boxed{` | a LaTeX box | "\(\boxed{18}\)" |
    | answer is / answer: | the word "answer" followed by "is" or by a colon, any capitalisation | "The final answer is 18", "Answer: 18", "Final Answer:" |
    | Output: | the word "output" followed by a colon, any capitalisation | "Output: 8000" |

    For a response that hit the limit, the text looked at is the text without its
    cut-off last line (D-057), so a marker that appears only in the cut-off line does
    not count.
  - *The marked answer* is the value flex reads, as in D-056 and unchanged: what
    follows the last `####`, "answer is" or "answer:" that has a number after it, or
    the content of the last `\boxed{}`, whichever ends later. "Output:" carries no value
    of its own, and neither does a marker followed by words.
  - *What flex reads, case by case:*

    | Response | Flex reads |
    |---|---|
    | Did not hit the limit, has a marked answer | the marked answer (D-056) |
    | Did not hit the limit, has none | the whole response; math-verify takes a box, else the last LaTeX expression, else the last number (unchanged, "last answer anywhere") |
    | Hit the limit, has a marked answer before the cut-off line | the marked answer (D-057; L194) |
    | Hit the limit, marks an answer but none with a value | what is left of the response, whole, as in the second row |
    | Hit the limit, marks no answer | nothing: flex is 0 (this entry) |

  - Strict and flex v1 do not use any of this.
- **Why a marker anywhere counts, not only a marker with a number after it (Claude's
  choice, the option as it was put to the user: "Score it 0 unless a `####` or "answer"
  marker appears anywhere"):** four labeled responses (L004, L026, H002, H058) hit the
  limit after stating their answer as "#### Final Answer: Ahito ran 16 miles." and then
  starting over. They have no marked value, are right by label, and are read right
  when read whole. Requiring a value would score them 0. The cost is one known wrong
  credit in the grid: q05b__c1__s1 at step 200, where the last full line is
  "5. **Final answer:**" and the list number 5 is the reference.
- **"Output:" in the list:** it is in the user's example and in L194's pattern. In the 28
  runs no response that hit the limit has "Output:" as its only marker (it always
  follows a `####`), so listing it changes no score today. It is there so that
  "Output: 8000" repeated and cut at "Output: 8", without hashes, counts as having
  answered; such a response is then read whole and gives 8000.
- **Effect (O-056):** the rule concerns 891 of 101,000 responses, 672 of them in the
  grid: those that hit the limit and mark no answer. All now score 0. 16 had been
  credited under D-057 (grid: 10), 7 under D-056 (grid: 4). Checked: every score that
  changed is one of these going from 1 to 0, and no response that did not hit the limit
  changed. In the summary `val_acc_flex` falls by 0.002 at 10 grid run-steps.
- **Accuracy on the labeled sets** (`python scripts/score_flex_labelset.py`):

  | Set | n | Strict | Flex v1 | Flex of D-056 | With D-057 | With D-057 and D-058 |
  |---|---|---|---|---|---|---|
  | Main | 300 | 184 | 216 | 297 | 297 | 298 |
  | Both wrong | 45 | 45 | 45 | 45 | 45 | 45 |
  | Held out | 100 | 65 | 75 | 98 | 99 | 99 |

  L107 (cut off mid-derivation, labeled as stating no answer, credited through an
  equation that ends "= 5") is now scored wrong, as labeled. Four labeled items fall
  under the rule (L107, W014, W039, H055); all four are labeled as stating no answer.
  The misses left are L069, L163 and H044 (D-056). As D-057 said of its own rule, the
  held-out figure is no longer a clean one: the set had been read before these two
  rules were written. The clean figure remains 98 of 100 for the extractor of D-056.
- **Recorded:** `results/validation_problems.parquet` has `marks_answer` per response
  (on the text flex reads), beside `truncated` and `response_tokens`; the responses the
  rule concerns are those with `truncated` true and `marks_answer` false.
- **As before, a run cannot apply this itself** (D-057): the reward function does not
  know which responses hit the limit, so a run's own logged `val_acc_flex` is without
  D-057 and D-058, and the summary's comes from the re-grade.
- **Unit tests** (`tests/test_reward.py`): hit the limit with no marker, 0, though the
  last number is the reference; the same text not cut by the limit, the last number,
  as before; hit the limit with a marker before the cut, the marker's value (L194);
  also a marker only in the cut-off line (0), L107's pattern (0), a restated given
  (0), L004's pattern (read whole, right), and what does and does not count as a
  marker. `tests/test_regrade.py` checks the `marks_answer` column and the score in the
  re-grade.
- **Alternatives considered (Q37):** leaving D-057 as it was; reading unmarked responses
  with their cut-off line, as D-056 did; requiring a marker with a number after it
  (above).
- **Revisit if:** a model that states its answers without any of the four markers and
  often runs to the limit (the pretrained model at step 0 writes no `####`, but its 81
  step-0 responses that hit the limit in the grid were credited once in all before this
  rule); the one known wrong credit turns out to have company.

## D-059 — P5: the Modal path is audited against the P5 list and its gaps are closed: 8-hour containers that resume by themselves, a dollar limit per launch, Modal's bill in the ledger, modal_sync.py

- **Date:** 2026-12-19
- **Phase:** P5
- **Context:** the user: "Start P5. The Modal path already exists from the C0 fallback
  runs, so first audit it against the P5 spec in the playbook and list what is done,
  partial or missing (GPU specs H100:1/2/4, Volume layout, 8-hour timeout + auto-resume,
  budget guard, ledger, modal_sync.py -> build_summary.py). Fix only the gaps." The
  playbook is not in the repository and its P5 section was never pasted into a session,
  so the audit is against the six items the message names, not against the playbook's
  text (Q38).
- **Audit, before this entry's changes:**

  | Item | State | What was there | What was missing |
  |---|---|---|---|
  | GPU specs H100:1/2/4 | partial | `modal/app.py` asks Modal for `<gpu>:<n>`, `n` from the run's own config; the guard prices `n` GPUs; C3 and the `c1h100` baseline are held to the H100 | the container's cores and memory did not grow with `n`; `launch.py` refused any machine with more than one GPU; no model file asks for 2 or 4 GPUs, so nothing has run on more than one; the H100's price was out of date |
  | Volume layout | done as built | `results/raw/<run_id>/` (logs, validation text, checkpoints), `hf/`, `data/` on the Volume `mismatch-rl` | nothing found; not compared with the playbook's layout (Q38) |
  | 8-hour timeout + auto-resume | missing | the timeout was whatever `--max-hours` said (up to 24); a run resumed only when the same config was launched again by hand, each time with a new approval | a limit per container; resuming without a person |
  | Budget guard | partial | nothing starts without an approval; the worst case must fit the line's cap; two lines; GPU rules per run | no `--max-usd`; prices read on 2026-11-25 and since changed |
  | Ledger | partial | `modal/ledger.jsonl` (the name since D-017; D-020 already noted the message's `modal_ledger.csv`), append only: approved, launched, settled | "actual" cost was hours typed in by hand x the rate at approval, not Modal's bill; no record tied a launch to its Modal app, so the bill could not be read per launch |
  | modal_sync.py -> build_summary.py | missing | `modal_fetch.py` copied one run's logs; settling and rebuilding the summary were separate steps by hand | the script |

- **Decision (Claude's, within "fix only the gaps"; each can be overruled):**
  1. **One launch, several containers.** `--max-hours` is what a launch may use in all,
     counted on the wall clock from its first container's start. A container runs for at
     most `attempt_hours: 8` (`modal/budget.yaml`; `--attempt-hours` can lower it for a
     launch, never raise it). Modal's own timeout for the container is 8 hours (or the
     launch's hours, if fewer). Five minutes before it, `modal/app.py` stops the run and
     raises on purpose; the function has `retries`, so Modal starts the same call in a
     new container, where `launch.py` resumes from the latest checkpoint as it always
     has (`trainer.resume_mode: auto`; the repeated validation goes to the resume
     checks, D-052, D-055). A container that Modal preempts or that is stopped with
     `modal container stop` is replaced by Modal itself. No container starts, and none
     runs on, once the approved hours are used. A run that fails by itself returns its
     exit code and is not started again. Retries: one per container the hours can need,
     plus one. At most ten containers per launch. The limit of 24 hours per launch is
     unchanged.
  2. **What each container leaves.** `results/raw/<run_id>/modal_attempts.jsonl` gets a
     start and an end record per container (approval, attempt number, Modal task id,
     time, how it ended: finished, failed, tests_failed, attempt_limit, interrupted,
     approval_hours_used, no_hours_left). `approvals/<approval_id>.json` on the Volume
     holds the first start and the count. The test suite runs in the first container
     only.
  3. **`--max-usd`** on `modal_launch.py` and `modal_budget.py`: the launch is refused
     if its worst case, hourly rate x `--max-hours`, is above it. It is a second limit,
     not a way round the cap.
  4. **Modal's bill is the cost.** A launch now writes a `started` record with its
     Modal app id. `scripts/modal_sync.py` settles an ended launch with the hours in its
     attempt records and then appends a `billed` record with what `modal billing report`
     says for that app. For a settled launch the latest `billed` amount is what counts
     against the cap; hours x rate is kept beside it. Until a launch is settled its
     worst case counts, whatever has been billed so far.
  5. **The past launches are reconciled once per line.** The 27 launches before today
     have no app id. Modal's bill for the apps named `mismatch-rl` is $216.08 against
     $203.12 in the ledger (O-057). One `reconciled` record per line carries the
     difference: main +$0.04 (the P1 check, the only A100-40GB app), fallback +$12.92
     (the other 26 apps, 26 launches). The lines now stand at $2.39 of $30 and $213.69
     of $250. The 26 are not matched to runs one by one: several were launched within
     seconds of each other and ran about as long.
  6. **Prices.** `modal/budget.yaml` now holds the prices `modal billing rates` gives
     today: A100-80GB $2.69 an hour (was $2.50), H100 $4.29 (was $3.95), A100-40GB
     $2.19 (was $2.10), L4 $0.74 (was $0.80). With 4 cores and 40 GiB a container costs
     $3.20 an hour on an A100-80GB and $4.80 on an H100. Earlier ledger records keep
     the rate they were approved at.
  7. **Container size per GPU.** `resources` in `budget.yaml` is per GPU: H100:2 gets 8
     cores and 80 GiB ($9.60 an hour), H100:4 16 cores and 160 GiB ($19.20). `launch.py`
     accepts as many GPUs as the run's config asks for, all of one type. Untested: no
     model file asks for more than one.
  8. **`scripts/modal_sync.py [<run_id> ...]`**: fetch, settle, bill, then
     `regrade_validation.py` and `build_summary.py` (D-044: the summary has one writer;
     the re-grade comes first because `build_summary.py` refuses a stale problems
     table). `modal_fetch.py` and `modal_budget.py --settle` remain.
- **Why:** the six H100 runs of P5 and anything longer need a path that does not
  depend on a person noticing that a container has ended (O-041, O-042: four grid
  launches were cancelled when the launching laptop slept, before D-049). The cap is only as good as the
  cost it counts: by hours x an old price the fallback line read $200.77 when Modal had
  billed $213.69.
- **Alternatives considered:** leaving the timeout to `--max-hours` and relying on
  Modal's retry after a timeout (the run would lose up to 25 steps of work at a hard
  kill and could not write its end record; kept as the backstop); a supervising
  function that calls the trainer in a loop (a second container to pay for and to keep
  alive); matching the 26 past apps to runs by launch time (ambiguous for launches made
  within the same minute); taking prices from `modal billing rates` at each approval
  (an approval would then depend on a network call; the bill settles it instead);
  renaming the ledger to `modal_ledger.csv` (it is append-only history under its
  present name; not done).
- **Not verified yet:** everything in 1 and 2 on Modal itself. The time arithmetic,
  the guard and the sync are unit-tested (`tests/test_modal_budget.py`,
  `tests/test_modal_sync.py`); `modal/app.py` has run only as far as compiling. The C3
  smoke test of P5 is the test (Q41 on what it can show).
- **Revisit if:** the playbook's P5 section says otherwise on any item (Q38); the smoke
  test shows that a stopped container is not replaced, or that a retried call reuses a
  container whose GPU the stopped run still holds; a run needs more than 24 hours or
  more than ten containers; Modal's hourly report turns out to lag by more than a few
  hours.

## D-060 — The playbook's compute rules and P5 spec, as the user gave them; $1,900 of Modal credit remains; the audit of D-059 is re-read against the spec

- **Date:** 2026-12-19
- **Phase:** P5
- **Decision (the user's; answers Q38 and Q39).** The user pasted the playbook's
  sections ("current, including later decisions") and the credit:
  - **Compute rules.** "One rule: if a job fits on one GPU and doesn't need FP8, it runs
    on Colab; otherwise Modal. Exception (Q12, updated): single-GPU fallback to Modal
    A100-80GB only when Colab fails, cap $250 total; $121.54 already spent on the C0
    batch." Planned Modal workloads, with the original estimates: 0.5B C3 x 3 seeds on
    H100:1, about $50; 0.5B C1-H100 baseline x 3 seeds on H100:1, about $50; the 1.5B
    grid, C1 to C4 x 3 seeds on H100:2, 12 runs, about $760 (about 16 H100-hours each);
    the 7B confirmation, C1 against C2 x 1 seed on H100:4, 2 runs, about $475 (about 60
    H100-hours each); reruns and failed jobs from a buffer. "Price assumption: ~$3.95
    per H100-hour; replace with measured cost." "If over budget, cut in this order: 1)
    1.5B C3 to 2 seeds 2) shorten both 7B runs (fewer steps, still C1 vs C2). Never cut
    the core C1/C2/C4 comparison at 1.5B below 3 seeds." "Every launch goes through
    modal_budget.py; stop and ask me if cumulative spend passes 85% of remaining
    credit."
  - **P5 spec.** "1. modal/app.py: image from requirements.txt; train(config_path) with
    GPU spec H100:1 / H100:2 / H100:4 (and A100-80GB for fallback); Modal Volume for HF
    cache, checkpoints, results; HF and wandb secrets; 8-hour timeout per call;
    auto-resume from latest checkpoint; no warm containers. 2. Reuse scripts/launch.py
    unchanged; tag rows platform=modal + GPU type. 3. scripts/modal_budget.py: estimate
    dollars from measured seconds-per-step, GPU count and price; refuse above --max-usd;
    ledger in results/modal_ledger.csv (separate line for the fallback cap). 4.
    scripts/modal_sync.py: download results to results/raw/, then run build_summary.py
    (the only writer of summary.parquet). Resumed-launch validation goes to
    val_resumed/, never overwriting originals. 5. First Modal job: C3 at 0.5B on
    H100:1, 20-step smoke test. Acceptance: smoke test runs, resumes after forced stop,
    appears in the ledger with real cost, and the guard refuses an over-budget launch."
  - **Credit.** "remaining credit - $1900", as of 2026-12-19. 85% of it is $1,615.
- **The spec against what stands after D-059:**

  | Spec | State | Note |
  |---|---|---|
  | 1. Image from requirements.txt; GPU spec; Volume for cache, checkpoints, results | done | |
  | 1. HF and wandb secrets | partial | the app attaches `wandb`; the workspace also has `huggingface-secret`, which the app does not attach (the Qwen models are public, so nothing has needed it) |
  | 1. 8-hour timeout per call; auto-resume | written, not yet run on Modal | D-059 |
  | 1. No warm containers | done | the function keeps no idle containers; each launch is its own short-lived app |
  | 2. launch.py unchanged | done again | D-059's item 7 changed its GPU-count check; that change is withdrawn here and the file is as committed. A run on more than one GPU will need it, with the first model file that asks for two |
  | 2. Rows tagged platform=modal and GPU type | partial | the summary has `gpu`; it has no `platform` column (`run_meta.json` records the platform per launch) |
  | 3. Estimate from measured seconds per step, GPU count and price | missing | the guard prices `--max-hours` at the hourly rate; it does not take a measured speed |
  | 3. Refuse above --max-usd | done | D-059 |
  | 3. Ledger in results/modal_ledger.csv, fallback on its own line | differs | the ledger is `modal/ledger.jsonl` (D-017), with the fallback line separate (D-020) |
  | 4. modal_sync.py, then build_summary.py; val_resumed/ | done | D-059, D-055 |
  | 5. C3 smoke test on H100:1, and the acceptance | not run | waits for the user's approval of the budget (Q40, Q41) |

- **Measured so far** (seconds per step, 0.5B on an A100-80GB, mean over three seeds x
  300 steps, `perf/time_per_step` in the summary): C1 22.2, C2 26.9, C4 24.7, C0 136.8;
  a C1 run is 1.85 hours of steps. Nothing is measured on an H100, at 1.5B or at 7B.
- **Projection against $1,900** (per H100-hour: $4.29 for the GPU, $4.80 with the
  container's 4 cores and 40 GiB per GPU; the playbook assumed $3.95):

  | Workload | GPU | Runs | H100-hours (playbook) | At $3.95 | At $4.80 |
  |---|---|---|---|---|---|
  | 0.5B C3 | H100:1 | 3 | 12.7 | $50 | $61 |
  | 0.5B C1-H100 | H100:1 | 3 | 12.7 | $50 | $61 |
  | 1.5B grid, C1 to C4 | H100:2 | 12 | 192 | $758 | $921 |
  | 7B, C1 and C2 | H100:4 | 2 | 120 | $474 | $576 |
  | All | | 20 | 337.3 | $1,332 | $1,619 |

  With about $70 for the smoke tests CLAUDE.md requires before each kind of full run
  (a guess), the plan is about $1,690: inside the $1,900, 89% of it, and about $75 past
  the 85% line of $1,615, with about $210 left for reruns. Cut 1 (1.5B C3 to 2 seeds)
  saves $77 and brings it to about $1,612. Each tenth cut from the two 7B runs saves
  $58. The 0.5B rows are likely high: at the A100's measured speed a C1 run is under 2
  hours where the playbook's figure allows 4.2, which would make the six runs about $60
  rather than $122.
- **Not counted:** up to $36.31 still open on the fallback line, which draws on the same
  credit; Volume storage, so far wholly covered by Modal's free storage. A 0.5B
  checkpoint is 6.5 GB (2.5 GB of weights, 4.0 GB of optimizer state) and a finished
  run keeps four; by parameter count that is about 20 GB a checkpoint at 1.5B and about
  100 GB at 7B, so the planned runs would keep about 1.8 TB, $160 a month at $0.09 a
  GiB if Modal charges for it.
- **Why logged:** the rules were not in the repository; every later budget decision
  refers to them.
- **Alternatives considered:** none; these are the user's rules.
- **Revisit if:** the smoke tests give measured seconds per step (the projection is
  then redone from them, as the playbook says); the playbook changes.

## D-061 — The user approves the staged Modal budget: main cap $130 for the 0.5B work on the H100, the 85% credit stop in the guard, smoke tests may checkpoint every 5 steps, and the P5 spec's four gaps are closed (answers Q40, Q41, Q42)

- **Date:** 2026-12-19
- **Phase:** P5
- **Decision (the user's: "Approve").** Asked "Do you approve raising the main-line cap
  to $130, adding the $1,615 stop to the guard, letting smoke runs checkpoint every 5
  steps, and closing the four spec gaps as proposed?", the user answered "Approve".
  1. **Main line: $130**, up from the $30 of D-017 (`total_cap_usd` in
     `modal/budget.yaml`). It is for the 0.5B work on the H100: two smoke tests, C3 x 3
     and C1-H100 x 3 reserved at 3 hours each ($86.40), and one rerun. The caps for the
     1.5B grid and the 7B runs are not set; they are proposed to the user once their
     smoke tests have given a measured speed.
  2. **The 85% stop is in the guard.** `modal/budget.yaml` holds the credit as the user
     gave it ($1,900 on 2026-12-19) and the fraction (0.85). `modal_budget.py` refuses a
     launch if what both lines have committed since then, plus the launch's worst case,
     would pass $1,615, and says "stop and ask the user". `--status` shows the figure.
  3. **Cuts, in the playbook's order, as conditions.** The third seed of 1.5B C3 is
     launched last of the 1.5B grid and only if the projection from measured speeds
     stays under $1,615. Shortening the 7B runs is decided after the 7B smoke test. The
     C1, C2 and C4 runs at 1.5B stay at three seeds.
  4. **A smoke test may set its own checkpoint interval.** New run-file key `save_freq`,
     accepted only with `purpose: smoke`; it overrides `trainer.save_freq` for that
     run and is part of its config hash. `configs/base.yaml` is not changed and every
     other run checkpoints every 25 steps as before. `p5_smoke_c3_qwen05b_gsm8k_s0`
     sets 5, so that a stop part of the way through finds a checkpoint. CLAUDE.md's
     sentence "Every run checkpoints every 25 steps" is not edited by Claude; this
     entry is the exception's record.
  5. **The spec's gaps (Q42).** (a) `results/modal_ledger.csv` is written by
     `modal_budget.py` from `modal/ledger.jsonl` whenever the ledger changes: one row
     per launch with its budget line, hours, hours x rate, Modal's bill and the cost
     that counts, and one row per reconciliation. The JSON lines remain the record.
     (b) `--sec-per-step` on `modal_budget.py` and `modal_launch.py`: the launch is
     estimated as (the run's steps x seconds per step + `overhead_hours`, 0.25) x the
     hourly rate; `--max-usd` is then checked against the estimate, and a launch whose
     estimate does not fit in `--max-hours` is refused. Without it `--max-usd` is
     checked against the worst case. The reservation against the cap is the worst case
     either way. (c) The summary has a `platform` column (modal, colab or local, from
     each launch's record in `run_meta.json`) beside `gpu`. (d) `modal/app.py`
     attaches the workspace's `huggingface-secret` beside `wandb`, if it exists.
     `scripts/launch.py` is as committed (D-060).
- **Why:** the plan fits the credit but sits on the 85% line (D-060), so the stop has
  to be something the code enforces and the larger commitments have to wait for
  measured speeds. A 20-step run that saves only at step 20 cannot show a resume (Q41).
- **Alternatives considered:** one cap for the whole plan now (about $1,690 on
  estimates nobody has measured); cutting 1.5B C3 to two seeds outright (the measured
  speeds may make it unnecessary); a 50-step smoke test instead of the new key; moving
  the ledger to a CSV file (it would lose the append-only event history).
- **Revisit if:** the 0.5B work needs more than $130; the user reads a different
  credit figure on the dashboard (the guard's figure is then replaced, with a decision
  entry); a smoke test's speed changes the projection.

## D-062 — Modal cost is estimated as Modal's bill, $0.20 a launch + 1.12 x GPU-hours x the GPU's price; stops go through checked scripts; a local preflight, with the container's tests run in a copy of the image's files, precedes every launch

- **Date:** 2026-12-19
- **Phase:** P5
- **Decision:** the user's instructions after the P5 smoke test ("Before P6, fix these
  three things": billing overhead, stopping, startup failure), carried out as follows.
  1. **Billed-cost formula.** Every dollar figure of `scripts/modal_budget.py` (worst
     case, estimate from `--sec-per-step`, `--max-usd`, the caps, the 85% stop) is now an
     estimate of what Modal bills:
     `billed = fixed_per_launch + rate_multiplier x (GPU-hours x the GPU's price)`,
     with GPU-hours = the launch's hours x its GPU count. Least squares over the three
     H100 launches of this morning (O-058, O-059) gives fixed $0.1304 and multiplier
     1.1144. Both are rounded up as the user asked: the multiplier to 1.12, the fixed
     part to $0.20. At the next cent, $0.14, the formula is $0.06 under the second
     bill; at $0.20 it is at or above all three. The numbers are in `modal/budget.yaml`
     (`billed_cost`); `modal_budget.py --fit-billed H100` repeats the fit from the
     ledger. For a GPU type with no bills of its own the multiplier is the larger of
     1.12 and that type's own cores-and-memory ratio (1.19 on an A100-80GB), so no
     launch is estimated below its container's rate.
  2. **The ledger holds the estimate and the bill of each launch.** An approval records
     the formula it was made with; settling writes `estimated_usd` (the formula at the
     hours used) beside `actual_usd` (hours x the container's rate); `billed` records
     hold Modal's bill. The three launches settled before the formula got an `estimated`
     record each, appended. `results/modal_ledger.csv` has the columns
     `estimated_billed_usd` and `billed_usd`. A settled launch counts at its estimate
     until its bill is read, then at the bill.
  3. **The plan is in `modal/budget.yaml` (`plan`)** and `modal_budget.py --projection`
     costs it with the formula against the credit: the playbook's GPU-hours (D-060), and
     the measured hours where a smoke test has given a speed (so far 0.5B C3). It
     approves nothing.
  4. **Stops.** `scripts/modal_stop.py --container ta-...` (the call is rescheduled; the
     run resumes) and `--app ap-...` (final), and `scripts/modal_stop_all.py`, which
     stops every running app named `mismatch-rl` and no other app of the workspace.
     Each passes `--yes`, then checks in Modal's listing that what it stopped is gone,
     and exits 1 with the reason if the stop is refused, fails, is accepted but not
     carried out, or the listing cannot be read. The working commands, `modal container
     stop --yes ta-...` and `modal app stop --yes ap-...`, are in README.md,
     modal/README.md and CLAUDE.md, as the user asked. `modal_sync.py
     --settle-unfinished` now refuses while the launch's app is running and counts a
     cut-off launch's hours up to the time its app stopped, never past `--max-hours`.
  5. **Preflight.** `scripts/modal_preflight.py`, run by `modal_launch.py` before it
     records an approval or calls Modal (`--preflight-only` runs it alone): the files
     `modal/app.py` sends to the image exist (the list is read from `app.py`); the
     ledger is well formed and inside both caps and `results/modal_ledger.csv` is that
     ledger; the run YAML is in `configs/runs/`, named after its run id, and resolves;
     the pinned Modal CLI is there; **the tests the container will run pass first in a
     temporary copy of exactly the files the image gets**; the budget approves. Tests
     that need the checkout are marked `repo_files` (pytest.ini) and the container runs
     `pytest -m "not repo_files"`. The launcher now needs pytest where it runs.
- **Why:** (1) Modal billed 9% more than hours x rate for the smoke launches. The fit
  shows where: the rate is right (1.1144 fitted against 1.119 for an H100 with 4 cores
  and 40 GiB), and the difference is a fixed amount per launch, the time Modal bills
  before a container's first record and after its last. (4) The first forced stop of
  this morning was refused for want of `--yes` and the watcher went on as if it had
  worked (O-058). (5) Two launches today started a container only to fail a test that
  needed a file the image does not have: this morning's ledger table (O-058), and this
  afternoon a test of the new preflight itself, which read `modal/app.py` (O-059).
  Marking tests is not enough, because the mark can be forgotten, as it was the second
  time; running the container's own test selection in a copy of the image's files
  catches the unmarked case too, in five seconds and for nothing.
- **Alternatives considered:** fixed part at the next cent, $0.14 (under one of the
  three bills); a fixed part per container rather than per launch (closer to the cause,
  but the user specified per launch, and the third launch, with two containers, was
  billed less overhead than the second, with one); multiplying the container's rate
  instead of the GPU's price (the same thing on an H100; the user specified the GPU's
  price); skipping absent files inside the image's tests (what O-058's fix did: it
  hides the check rather than making it where it can be made); a preflight that needs
  no pytest (it could not run the container's tests); a CPU-only container for the stop
  test (it would be a launch outside the budget guard and the run-file rule; the test
  used the C3 smoke configuration on an H100 for about three minutes instead).
- **Revisit if:** the 0.5B runs have bills: fit again (`--fit-billed H100`), since three
  launches of at most 32 minutes say little about a 2-hour or a 15-hour one; a
  multi-GPU launch is billed (the formula assumes cores and memory scale with GPUs, and
  nothing has run on more than one); Modal's prices change (`modal billing rates`); a
  test fails in a container that passed in the local copy.

## D-063 — The user approves the projection made with the billed-cost formula; the budget rules of D-061 stand unchanged (answers Q45)

- **Date:** 2026-12-19
- **Phase:** P5
- **Decision:** asked "Do you approve the projection, with the D-061 budget rules
  unchanged?", the user answered "Approve". So:
  1. The projection of O-059 is the plan of record: $1,689.76 at the playbook's hours
     with the formula $0.20 a launch + 1.12 x GPU-hours x $4.29 (D-062), 89% of the
     $1,900 of credit and about $80 past the $1,615 stop with what is already committed
     ($4.77 once the stop tests were billed, O-060).
  2. Nothing of D-061 changes. Main cap $130, for the 0.5B work on the H100. Caps for
     the 1.5B grid and the 7B runs are proposed after their smoke tests give a speed.
     Cut 1 stays a condition: the third seed of 1.5B C3 is launched last, and only if
     the projection from measured speeds is under $1,615. Cut 2, shorter 7B runs, is
     decided after the 7B smoke test. The core C1/C2/C4 comparison at 1.5B keeps 3 seeds.
  3. The guard still refuses any launch that would take what is committed past $1,615
     and says to stop and ask.
  This approves a projection and the rules. It launches nothing: each launch still goes
  through the preflight and the guard, and each new cap needs the user.
- **Why:** the formula moved the plan by about $6 against D-060's figure, so the
  conclusions of D-061 hold: the plan fits in the credit, passes the 85% line at the
  playbook's hours, and comes under it with cut 1 once measured speeds replace the
  playbook's. Only one row has a measured speed so far.
- **Alternatives considered:** cutting 1.5B C3 to two seeds now (offered to the user;
  it may prove unnecessary once the 1.5B smoke test gives a speed, and the third seed
  is launched last in any case); raising the stop above 85% (the playbook's rule; not
  proposed).
- **Revisit if:** a smoke test gives a speed for C1 on the H100, for 1.5B or for 7B
  (`plan` in `modal/budget.yaml` takes `measured_gpu_hours_each`); the formula is fitted
  again (O-060: with the two stop tests the fit's multiplier is 1.149, which would add
  about $43 to the plan); the user reads a different credit from the dashboard.

## D-064 — CLAUDE.md is no longer kept in git

- **Date:** 2026-12-20
- **Phase:** P5
- **Decision:** the user asked to put `CLAUDE.md` in `.gitignore`. `.gitignore` now lists
  it, and the user removes it from the index with `git rm --cached CLAUDE.md` (the file
  was tracked, so the ignore line alone would change nothing). The file stays on this
  machine, unchanged, and Claude Code goes on loading it; the rules in it are in force
  as before.
- **Why:** the user asked for it; no reason was given.
- **What follows from it:**
  1. The commits up to `150af6b` still hold the file as it was; this does not remove it
     from the history or from the remote's past commits.
  2. A fresh clone (a Colab runtime, another machine) no longer gets the file. Nothing
     reads it as a file: code, configs and tests only cite it in comments and messages.
  3. Changes to the rules are no longer recorded by git, so a change to a rule in
     `CLAUDE.md` needs its own entry here, as hyperparameter changes already do.
  4. `README.md` still calls `CLAUDE.md` the source of truth; a reader of the remote
     will not find it there. Not changed, the user did not ask.
- **Alternatives considered:** leaving it tracked (the state until now);
  `.git/info/exclude` or `git update-index --skip-worktree`, which keep the committed
  copy on the remote and only hide local edits (not what was asked).
- **Revisit if:** a collaborator or a second machine needs the rules, or a script or
  test comes to read the file.

## D-065 — q15b__c1__s0 is seed 0 of 1.5B C1, one of the plan's nine; the P8 evaluations run on Colab and have no row in the Modal plan; the plan names its runs

- **Date:** 2026-12-20
- **Phase:** P5
- **Decision:** the user, closing P5: "confirm q15b__c1__s0 counts as seed 0 of 1.5B C1
  and that the P8 evals run on Colab", and "under the budget table, add spend to date,
  remaining plan, and the total against the 85% line".
  1. **q15b__c1__s0 is seed 0 of 1.5B C1.** It is one of the nine launches of the plan's
     row "1.5B C1, C2, C4 x 3 seeds" (H100:2, 16 GPU-hours each), not a tenth. Whenever
     it is launched, for whatever reason it is launched first, its cost comes out of
     that row. The 20-step smoke test CLAUDE.md requires before it is a different run
     with its own id and comes out of the row "smoke tests still to run".
  2. **The P8 evaluations run on Colab.** They are single-GPU jobs, so CLAUDE.md sends
     them to Colab ("Colab = single GPU"; an L4 is allowed for evaluation). The Modal
     plan has no evaluation row and the projection counts no Modal credit for them.
  3. **The plan names its runs.** Each row of `plan` in `modal/budget.yaml` may list
     `run_ids`, one per launch. `modal_budget.py --projection` takes a run out of the
     "remaining plan" once the ledger has a launch of it settled as `finished`; its
     cost is by then in the spend to date. A run that was cut off stays in the plan.
     A row whose `run_ids` do not name each of its launches once, or name a run of
     another row, is refused. Rows named now: 0.5B C3 (`q05b__c3__s{0,1,2}`), 0.5B
     C1-H100 (`q05b__c1h100__s{0,1,2}`, D-019), 1.5B C1/C2/C4
     (`q15b__c{1,2,4}__s{0,1,2}`), 1.5B C3 (`q15b__c3__s{0,1}`, and `q15b__c3__s2` in
     the row cut first). The 7B row is not named: its run ids are not fixed.
  4. **Under the projection's table** the command now prints the spend to date (every
     launch since the credit was read), the remaining plan, their total, the total as a
     share of the credit, and the total against the 85% line, for the playbook's hours
     and for measured hours, and again without the rows marked cut 1.
- **Why:** before this the projection added the whole plan to what was spent, so the
  first finished run of the plan would have been counted twice, and a run launched ahead
  of its grid could have been read as extra to it. Naming the runs makes item 1 something
  the command and a test check, not something remembered. Item 2 is recorded because the
  plan's total is under the stop only by about $25 with cut 1, so a workload missing from
  it matters.
- **What was checked, and what was not:**
  - The plan holds `q15b__c1__s0` in exactly one row, with nine launches on two GPUs
    (`tests/test_modal_budget.py`, on the repository's own `budget.yaml`).
  - Nothing of 1.5B exists yet: no model file, no grid, no run YAML with this id. That
    the run is the frozen configuration with seed 0, and so can stand as a grid run, is
    for P6 to make true; the id format `q15b__<condition>__s<seed>` follows the 0.5B
    grid's (`q05b__...`, `src/mismatch_rl/grid.py`) and the user's own use of it. The
    0.5B C3 ids `q05b__c3__s{0,1,2}` are that format too; no run file has them yet.
  - The P8 spec has not been given to a session and is not in the repository (the
    playbook is not, Q38). Item 2 rests on the user's statement and on CLAUDE.md's
    rule, with one assumption, written as Q46.
- **Alternatives considered:** printing the three lines under the table and leaving the
  plan as it was (right today, wrong at the first finished run); subtracting from a row
  whatever its runs have cost so far, finished or not (a run cut off at step 250 would
  then leave the plan although it must still be finished); a separate "pilot" row for
  q15b__c1__s0 (what item 1 rules out).
- **Revisit if:** the 7B run ids are fixed (name them in the plan); a run of the plan has
  to be repeated after finishing (it then needs a row, or the allowance); an evaluation
  needs FP8 or more than one GPU (Q46).

## D-066 — The P8 evaluations are all single-GPU and BF16, C3's checkpoints included; they stay on Colab (answers Q46)

- **Date:** 2026-12-20
- **Phase:** P5
- **Decision:** asked "Are all P8 evaluations single-GPU in BF16, C3's checkpoints
  included?", the user answered "Yes, all BF16". So every P8 evaluation uses one GPU and
  a BF16 engine, for the checkpoints of every condition; a C3 checkpoint is not
  evaluated with FP8 sampling. By CLAUDE.md's rule they run on Colab. The assumption
  under item 2 of D-065 is now the user's statement: the Modal plan keeps no evaluation
  row and the projection of O-061 stands as printed.
- **Why:** the user's answer. One engine for every condition also keeps the evaluation
  from differing between conditions in anything but the checkpoint.
- **Alternatives considered:** evaluating C3's checkpoints in FP8, their rollout
  precision (it would need an H100 on Modal, a plan row, and would compare C3 with the
  others across engines); not chosen by the user.
- **Revisit if:** the P8 spec, when it is given, asks for an evaluation on more than one
  GPU or in another precision; a 7B evaluation does not fit the Colab GPU it is given.

## D-067 — Spend to date counts every row of the ledger; every launch has its own bill; the C3 cut and the 7B runs are left as they are until P6 is done, then the plan is projected again

- **Date:** 2026-12-20
- **Phase:** P5
- **Decision (the user's):** "Spend to date is missing the C0 batch: the 0.5B FP32
  reference runs on Modal A100-80GB, $121.54. Check that those launches are in
  results/modal_ledger.csv with their billed costs from Modal's billing report, and that
  modal_budget.py counts every ledger row in spend to date, not only P5 launches."
  "Don't apply the C3 cut and don't touch the 7B runs yet. After P6, re-project and stop
  for my decision if the total is still above the 85% line."
  1. **Spend to date is every row of the ledger, on both lines** (`spent_total`):
     $220.88 (O-062). `modal_budget.py --projection` prints it first under the table,
     split into what Modal billed before the credit was read and what since, then the
     remaining plan, the project's total (spend to date + remaining plan), and what
     comes out of the credit against the 85% line.
  2. **Every launch has its own bill.** The 27 launches made before app ids were
     recorded (D-059) are now tied to their Modal apps by a new ledger event,
     `identified` (the app and how it was found), and each has a `billed` record from
     Modal's billing report. The two lump-sum reconciliations of 2026-12-19 (+$0.04 on
     the main line, +$12.92 on the fallback line) are withdrawn by a `reconciled` record
     marked `withdrawn`: their amounts are now in the launches' own bills, and counting
     both would count them twice. Nothing in the ledger was rewritten; 56 lines were
     appended. `modal_budget.py --identify` and `--withdraw-reconciliation` do this.
  3. **The plan is not changed.** 1.5B C3 keeps three seeds and the two 7B runs keep
     their 60 H100-hours each. The lines "without the rows marked cut 1" stay in the
     printout, headed "for information, not applied".
  4. **After P6 the plan is projected again**, with every speed measured by then. If
     what comes out of the credit is still above the 85% line, Claude stops and waits
     for the user's decision: no cut is applied and nothing further is launched on
     Modal until the user has decided. (D-063's condition on the third 1.5B C3 seed is
     under this: the decision is the user's, at that point.)
- **Claude's reading, to be confirmed (Q47):** the 85% line is 85% of the credit that
  remained on 2026-12-19. The 27 earlier launches ended by 09:27 UTC on 2026-12-18 and
  Modal's report already carried their bills when the lines were reconciled at 07:52
  UTC on the 19th (O-057), so the $1,900 read that day should already be net of them.
  The comparison with the line therefore uses the spend since the reading ($4.77) plus
  the remaining plan, as before, and the guard's stop is unchanged. The printout shows
  the project's total with all spend as well, so both figures are in front of the user.
  `spent_since` now assigns a reconciliation to the launches it covers (its `through`
  day), not to the moment it was written; otherwise the withdrawals, written after the
  reading, would have lowered the spend since by $12.96.
- **Why:** "spend to date" that leaves out $216 of the project's $221 is not the spend
  to date, whatever the comparison uses. A lump sum per line also hid what each launch
  cost: the C0 batch stood at $121.54, its hours at November's prices, where Modal
  billed $129.18.
- **Alternatives considered:** showing the per-launch bills beside the old costs and
  keeping the reconciliations (two figures per launch, and a table whose bill column
  would sum to twice the line); adding all spend to date to the plan and comparing that
  with the line (if the $1,900 is net of the earlier launches this counts them twice:
  $1,910.64, above the credit itself; Q47); pairing apps and launches by cost alone (the
  three grid launches of 04:11 on 2026-12-17 differ by cents; their console logs name
  their apps, so it was not needed).
- **Revisit if:** the user answers Q47 otherwise (then the line is compared with
  everything, and the guard's stop with it); the credit is read again from the dashboard
  (a new `credit` block resets the split); Modal's report changes a bill.

## D-068 — The $1,900 is the project's total Modal credit and all $220.88 of spend counts against it (answers Q47); P6 goes ahead under a $120 cap with a step-25 check; after P6 the plan is projected again and Claude stops

- **Date:** 2026-12-20
- **Phase:** P5
- **Decision (the user's):** "Use $1,900 as total credit and count all $220.88 of spend
  against it. Re-run the projection with the corrected lines, commit-ready. Then proceed
  to P6 with the $120 cap and the step-25 check. After P6, re-project and stop for my
  decision. Don't apply cuts or change the 7B runs without asking me."
  1. **The credit is a total.** `credit` in `modal/budget.yaml` is now `total_usd:
     1900.0` with `stop_fraction: 0.85`; the date the figure was read is gone. Every row
     of the ledger counts against it, on both lines: $220.88 to date (O-062). This
     replaces Claude's reading in D-067, which counted only the $4.77 since 2026-12-19.
  2. **The guard's stop moves with it.** A launch is refused, with "stop and ask the
     user", if the spend to date plus its worst case passes $1,615. $1,394.12 is left
     before that, where D-061's reading left $1,610.23.
  3. **The projection** compares spend to date + remaining plan with the 85% line and
     with the credit itself (O-063): $1,910.64 at the playbook's hours, $295.64 over the
     line and $10.64 over the credit.
  4. **P6 goes ahead** under a $120 cap and with a step-25 check, as its prompt will
     give them (Q48). Nothing of P6 is started in this session: the user sends the P6
     prompt when Claude reports ready.
  5. **After P6** the plan is projected again with the speeds measured by then, and
     Claude stops for the user's decision, whatever the total is.
  6. **No cut and no change to the 7B runs without asking.** The plan keeps three seeds
     of 1.5B C3 and both 7B runs at 60 H100-hours. This holds although the plan no
     longer fits: which cuts to make is the user's decision after P6.
- **Why:** the user's answer to Q47. The cap of item 4 and the stop of item 5 keep P6
  from committing more than the user has seen.
- **What it changes in what was approved before:** D-063 approved a plan that was $79.53
  over the line and would come under it with cut 1 at measured speeds. With all spend
  counted, cut 1 alone leaves it $218.56 over the line at the playbook's hours ($191.61
  at measured hours); it is under the credit itself by $66.44. Bringing the plan under
  the line takes about $296 of cuts or of speeds better than the playbook's. D-063's
  condition on the third 1.5B C3 seed is superseded by item 5: the user decides.
- **Alternatives considered:** keeping both readings in the code, chosen by a field in
  `budget.yaml` (one rule is easier to check than two; the other reading is in D-067 and
  git); treating the $216.11 from before 2026-12-19 as outside the credit (Claude's
  reading, not the user's).
- **Revisit if:** the user reads a new figure from the dashboard and says what it
  includes; a bill in Modal's report changes.

## D-069 — P6: Qwen2.5-Math-1.5B on MATH is ported. A model file may bring its own task and replace named base.yaml values; every difference from a 0.5B run is listed here

- **Date:** 2026-12-20
- **Phase:** P6
- **Decision:** the second model of the study is `configs/models/qwen15b_math.yaml`
  (the user's P6 prompt: "MATH train levels 3-5, 8 rollouts per prompt, 2,048 max
  response tokens, validation every 25 steps on MATH-500 (greedy). Same hyperparameter
  logic as 0.5B; record changes in DECISIONS.md."). `configs/base.yaml` is not touched
  and no condition file is touched.
  1. **What differs from a 0.5B run, all of it.** A test compares the resolved
     `q15b__c1__s0` with `q05b__c1__s0` and fails on any other difference.

     | | 0.5B | 1.5B | Whose choice |
     |---|---|---|---|
     | Model | Qwen/Qwen2.5-0.5B-Instruct | Qwen/Qwen2.5-Math-1.5B, revision `4a83ca6e…` | the user's (P6 prompt) |
     | Training data | GSM8K train | MATH train, levels 3, 4 and 5 | the user's |
     | Validation | 500 GSM8K test problems (D-025) | MATH-500, all 500 | the user's |
     | Reward | math-verify on the line after the last "####" | math-verify on the last `\boxed{...}` | follows from the task |
     | `data.max_response_length` | 1,024 | 2,048 | the user's |
     | `data.max_prompt_length` | 512 | 1,024 | Claude's, see item 4 |
     | `trainer.n_gpus_per_node` | 1 | 2 | the playbook's (1.5B on H100:2) |
     | `total_steps` (run file) | 300 | 400 | the user's |

     Unchanged, because the user's "same hyperparameter logic" asks for it: 64 prompts a
     step, 8 rollouts per prompt, one update per rollout batch, lr 1e-6 constant with 10
     warm-up steps, clip 0.2, no KL or entropy term, rollouts sampled at T=1 untruncated,
     validation greedy n=1 every 25 steps and before training, checkpoints every 25
     steps, gradient checkpointing off, vLLM's share of each GPU 0.4, and every condition
     field, the micro-batch sizes of D-041 included (item 6).
  2. **How a model file says so.** `base.yaml` stays frozen (D-018) and a model file's
     `verl:` block still may not set a key `base.yaml` sets. Two new blocks in a model
     file (`src/mismatch_rl/runconfig.py`):
     - `task:` replaces `base.yaml`'s task for that model. A task is `gsm8k` or `math`
       and must hold exactly its own keys; it is part of the config hash, as before.
     - `replaces_base:` changes values `base.yaml` sets. Every key in it must be one
       `base.yaml` sets, and none may be a condition field, a seed field or a launcher
       field; the one-update rule of D-013 is still checked on the result.
     A model file with any other key is refused. The 0.5B model file has neither block,
     and all 33 run files that existed before resolve to the same config hash with the
     code of commit `054ee4b` and with today's (checked by resolving each with both).
  3. **The model is the base model, not `-Instruct`.** The user named
     "Qwen2.5-Math-1.5B". Its tokenizer has a chat template whose default system line is
     "Please reason step by step, and put your final answer within \boxed{}."; verl
     applies that template. The model's eos token is `<|endoftext|>` and it ends an
     answer with it (O-064), so a rollout stops where the answer does.
  4. **Prompts up to 1,024 tokens (Claude's addition).** With the chat template the
     longest MATH-500 prompt is 834 tokens and three are over 512. verl drops a prompt
     that is over `data.max_prompt_length` from validation as it does from training, so
     at `base.yaml`'s 512 validation would run on 497 problems and would not be
     MATH-500. At 1,024 all 500 stay, and 6 of the 5,584 training problems are dropped
     (59 at 512). 1,024 + 2,048 = 3,072 tokens, inside the model's 4,096 positions.
  5. **Data** (`src/mismatch_rl/data.py`, `prepare_math`). Training problems come from
     `DigitalLearningGmbH/MATH-lighteval` (revision `0530c786…`), the repository verl
     0.9.1's own MATH example uses, and the prompt is the problem followed by that
     example's sentence, "Let's think step by step and output the final answer within
     \boxed{}.". Validation is `HuggingFaceH4/MATH-500` (revision `6e4ed1a2…`). The
     reference answer is the last `\boxed{...}` of the dataset's solution, kept as
     written; for MATH-500 it is the file's `answer` field in a box, which is the same
     thing for all 500. Numbers (O-064): 7,500 train problems, 5,586 at levels 3 to 5.
     - Two of them (rows 5341 and 5343, level 5) have an empty box for an answer in the
       dataset. No response can be rewarded on them; they are left out: 5,584 problems.
     - Two solutions (rows 888 and 1011) write `\boxed 2` without braces; the reference
       is read as `\boxed{2}`, which verl's own MATH scorer also does.
     - Preparation fails if a validation problem is also a training problem (none is)
       or if MATH-500 is not 500 problems.
  6. **Reward** (`src/mismatch_rl/reward.py`). One function for both tasks, as
     `base.yaml` names it; it tells them apart by the reference answer, which is a plain
     number for GSM8K and `\boxed{...}` for MATH. For MATH:
     - strict, the training reward and `val_acc_strict`: math-verify on the last
       complete `\boxed{...}` of the response; no complete box scores 0;
     - flex (`val_acc_flex`): the last complete box if there is one, else the whole
       response; a response that hit the token limit is read as D-057 and D-058 say;
     - flex v1: the whole response, always.
     The reference is parsed as LaTeX and the answer as LaTeX or a plain expression,
     the pairing of verl's own math-verify scorer. `has_boxed` is logged beside
     `has_hashes` (`val_has_boxed`). GSM8K grading is unchanged: its tests pass as they
     were, with the one new field added to the expected output.
  7. **Micro-batch sizes stay the condition files' (4,096 tokens in the update, 8,192
     in scoring).** D-041 expected a second model to need its own. The longest sequence
     is 3,072 tokens, under both, so the runs are valid as they are; whether the sizes
     are too small to use an H100 well is for the smoke test's timings to show. A change
     would be a new decision made before `q15b__c1__s0` starts, since it changes the
     run's config hash.
  8. **GPUs.** `scripts/launch.py` now requires exactly the run's number of GPUs
     (`trainer.n_gpus_per_node` x `trainer.nnodes`) and applies the GPU-type rule to each
     of them; before, it required exactly one. The 1.5B grid runs name their GPU with
     `allow_gpu: H100` (D-019).
  9. **Smoke tests may be smaller.** Two more run-file keys that only a run with
     `purpose: smoke` may set, like `save_freq` (D-061): `train_batch_size` (sets
     `data.train_batch_size` and `ppo_mini_batch_size` together, so there is still one
     update per rollout batch) and `n_gpus`. Both are part of the config hash.
  10. **Run files.** `q15b__c1__s0` (400 steps, C1, seed 0, H100; hash `3f02d960b2f9`);
      `p6_smoke_c1_qwen15b_math_a100_s0` (the user's step 2: 10 steps on one Colab A100,
      16 prompts a step, checkpoints every 5 steps; `a212c41f530a`);
      `p6_smoke_c1_qwen15b_math_h100x2_s0` (20 steps of the full run's configuration on
      Modal H100:2, required by CLAUDE.md before a full run and the first multi-GPU run
      of the project; `70f59f1d6cd6`).
- **Why:** the 1.5B stage needs a harder task than GSM8K and the user chose it. Keeping
  `base.yaml` frozen and making a model name each value it replaces keeps the rule that
  a difference between runs is always written down in one place.
- **Alternatives considered:**
  - Editing `base.yaml` or adding a second base file (the first breaks D-018 and every
    0.5B hash; the second lets the two drift apart silently).
  - Letting a model's `verl:` block override base values (an accidental override would
    no longer be an error).
  - Qwen2.5-Math-1.5B-Instruct (not the model the user named; it is already trained to
    answer in this format, which leaves RL less to learn).
  - Keeping 512 prompt tokens (validation would not be MATH-500), or 2,048 (no validation
    problem needs it, and six training problems are too few to matter).
  - verl's built-in MATH scorer (string normalisation, not math-verify; the study's
    reward is math-verify, D-022).
  - Accepting `\boxed 2` without braces in a response (the prompt asks for
    `\boxed{}`; a rule with one form is easier to audit).
  - Raising the micro-batch sizes for 1.5B now, by a per-model factor (no measurement
    yet says it is needed; see item 7).
  - Generalising `src/mismatch_rl/grid.py` to the 1.5B grid (left for the phase that
    launches that grid; P6 needs one run).
- **Checked:** 348 tests pass locally (355 with verl installed), 27 of them new;
  `scripts/diff_conditions.py --all --composed` passes for both models (10 pairs each);
  verl composes the 1.5B run's overrides into its full config; `prepare_math` was run
  on the real files; the local Modal preflight passes for both Modal run files (nothing
  launched, nothing recorded).
- **Not checked yet:** anything on a GPU. Memory at 2,048 response tokens, the speed,
  and the two-GPU path are what the smoke tests are for.
- **Revisit if:** a smoke test runs out of memory or shows the trainer idle most of a
  step (items 7 and 1: gradient checkpointing, vLLM's share, micro-batch sizes); the
  user wants the `-Instruct` model, another prompt limit, or the two dropped problems
  kept; validation at step 0 shows the base model does not answer in a box often enough
  for the strict reward to give a signal (O-064).

## D-070 — Q48 answered: $120 is the most P6 may commit on Modal, and q15b__c1__s0 is stopped at step 25 and checked before it runs on

- **Date:** 2026-12-20
- **Phase:** P6
- **Decision (the user's):** to Claude's question "Is the $120 cap P6's Modal limit, with
  a pause at step 25 to check the run before it continues?" the user answered "Yes,
  that's it". Claude had described the check as a pause "for a look at its first
  validation, mismatch metrics and projected cost".
  1. **The cap.** Everything P6 launches on Modal together commits at most $120: the
     20-step H100:2 smoke test and every launch of `q15b__c1__s0`. Each launch is given
     `--max-usd` equal to $120 less what P6 has committed by then (a settled launch at
     its bill, an unsettled one at its worst case), so the guard refuses the launch that
     would pass the cap. The main line's own cap ($130, $122.84 left) and the 85% stop
     of D-068 hold as they are.
  2. **The pause.** `q15b__c1__s0` is launched for the full 400 steps. Once step 25 has
     its validation and its checkpoint, its app is stopped with
     `scripts/modal_stop.py --app` (the stop counts only at exit code 0), the run is
     synced and its bill read. Nothing is billed while it is stopped.
  3. **The check**, on the synced logs of steps 0 to 25:
     - every required metric is logged at each of the 25 steps, and the validations at
       steps 0 and 25 each saved 500 problems;
     - the mismatch metrics are finite and of the size the smoke tests showed;
     - the run is learning from something: the share of responses with a boxed answer,
       the share cut at 2,048 tokens, the training reward and both validation accuracies
       are recorded, and none shows a collapse;
     - seconds per step give a projected bill for the remaining 375 steps, and that
       bill plus what P6 has committed stays inside $120.
  4. **After the check.** The numbers go to OBSERVATIONS.md whatever they are. If every
     point holds, Claude relaunches the same run file, which resumes from the step-25
     checkpoint, with `--max-usd` as in item 1. If any point fails, the run stays
     stopped and Claude asks the user. *Claude's reading:* the user's words do not say
     who lets the run continue; this takes "check" to mean the criteria above, not a
     second approval. The user can say otherwise before the run starts.
- **Why:** the 400-step run is the first multi-GPU run and the largest single spend so
  far; 25 steps cost a sixteenth of it and show a wrong configuration, a wrong speed
  estimate or a dead reward. A cap on the phase bounds what a mistake can cost.
- **Alternatives considered:** watching step 25 without stopping (not a pause: a run
  that is wrong keeps spending while it is read); a separate 25-step run file (its
  steps could not be reused: a run id is one configuration, and `total_steps` is part
  of it); stopping the container instead of the app (the run would resume by itself).
- **Revisit if:** the user wants to approve the continuation themselves; the smoke
  test's speed shows that 400 steps cannot fit in what is left of the $120.

## D-071 — GPU utilisation is sampled beside every run, and the step-25 check is a script

- **Date:** 2026-12-20
- **Phase:** P6
- **Decision:**
  1. `scripts/launch.py` samples `nvidia-smi` every 15 seconds while the training
     process runs and appends each sample to `<run dir>/gpu_usage.jsonl` (per GPU:
     utilisation in percent, memory used). `scripts/modal_fetch.py` fetches the file.
     It is a measurement of the machine: it is not in the config hash, the summary does
     not read it, and a run without it is complete. A failed sample writes nothing and
     never stops the run (`src/mismatch_rl/gpu_usage.py`).
  2. `scripts/step_check.py <run_id> --through N [--gpu H100] [--cap-left USD]` is the
     check of D-070 item 3 (`src/mismatch_rl/stepcheck.py`): each of steps 1 to N has a
     finite value for every metric CLAUDE.md lists, each validation up to N saved its
     500 problems, and it prints seconds per step (wall clock between logged steps,
     validation and checkpoints included; an interval in which a launch started is left
     out), the medians of verl's own timings, trainer memory, GPU utilisation, the
     mismatch metrics and the reward over the first and last third of the steps, and the
     estimated bill of the remaining steps by the formula of D-062. It exits 1 if
     anything required is missing or, with `--cap-left`, if that bill is above the sum
     given. It reads `results/raw/<run_id>/` and changes nothing.
- **Why:** P6's step 4 asks for GPU utilisation, which no log held. The pause of D-070
  should be minutes, and the same numbers are wanted again at the end of the run and
  for every later run; a script gives the same reading each time.
- **Alternatives considered:** `perf/mfu/actor`, which verl logs (it is the trainer's
  share of the GPU's peak arithmetic rate during the update, not whether the GPU was
  busy over the step); sampling inside `modal/app.py` only (a Colab run would have
  none); a wandb system-metrics panel (not in the run's own files, and absent offline).
- **Checked:** on the logs of `p5_smoke_c3_qwen05b_gsm8k_s0` the script gives 25.7 s a
  step over 19 intervals, the launch that resumed it left out (O-058 measured 25.2 s);
  7 new tests. No run has written `gpu_usage.jsonl` yet.
- **Revisit if:** the sampler is seen to cost time in a step, or utilisation needs to
  be split by the phase of the step (rollout, scoring, update).

## D-072 — The Colab smoke test of the 1.5B port is a reduced, smoke-only configuration with a resume test; its timing feeds no projection (answers Q49)

- **Date:** 2026-12-21
- **Phase:** P6
- **Decision (the user's):** "Don't run it as is. Make a smoke-only config for Colab:
  micro-batch 1, max_response 512, 8 prompts × 4 rollouts, gradient checkpointing on,
  vLLM gpu_memory_utilization 0.4, 3 steps with a checkpoint at step 2 and a resume
  test. Mark it clearly as smoke only. It doesn't touch base.yaml and its timing isn't
  used in any projection. If it still runs out of memory, add FSDP CPU offload for the
  optimizer. If it still fails after that, skip Colab and tell me; we'll do the smoke
  test as the first minutes of the P6 run on Modal under the $120 cap."
  1. **The run file** `configs/runs/p6_smoke_colab_c1_qwen15b_math_s0.yaml`
     (hash `ff8a30483480`), which opens with "SMOKE ONLY". Against `q15b__c1__s0`:
     8 prompts x 4 rollouts (64 x 8); 512 response tokens (2,048); one sequence per
     micro-batch in the update and in the scoring pass (`use_dynamic_bsz: false`,
     `ppo_micro_batch_size_per_gpu: 1`, `log_prob_micro_batch_size_per_gpu: 1`, in place
     of the conditions' 4,096 and 8,192 tokens, which are still set and no longer read);
     gradient checkpointing on (off); 1 GPU (2); 3 steps (400); a checkpoint at step 2
     (`save_freq: 2`; verl also saves at the last step). vLLM's share stays 0.4.
     `base.yaml`, the model file and the condition files are not changed, and
     `q15b__c1__s0` keeps its hash (`3f02d960b2f9`).
  2. **Validation at steps 0, 2 and 3** (`trainer.test_freq: 2`): Claude's addition. A
     resume is tested in this project by repeating the validation of the checkpoint's
     step on the restored weights and comparing it with the original (D-052); without a
     validation at step 2 there would be nothing to compare, and the resumed launch
     would leave a stray `validation/2.jsonl` (Q43).
  3. **`smoke_overrides`**, a new block of a run file, for `purpose: smoke` only: verl
     fields the smoke test sets for itself over `base.yaml` and its model file. It may
     not set a condition field, a seed field or a launcher field, and the one-update
     rule of D-013 is checked on the result. A smoke test that sets it, or
     `train_batch_size`, or `n_gpus`, is "reduced" (`runconfig.is_reduced`):
     `scripts/launch.py` prints "SMOKE ONLY" with each changed field, and
     `scripts/step_check.py` refuses to project a bill from it. Nothing reads its timing:
     `modal/budget.yaml`'s measured hours are entered by hand from named runs, and this
     run is not one of them.
  4. **The resume test** is `stop_after_step: 2`, a new run-file key for smoke tests
     only (it must be a checkpointed step before the last one; it is not in the config
     hash). The first launch watches the run's own files, and once step 2 is logged and
     its checkpoint is the one a resume would load, `scripts/launch.py` stops the
     training process with everything it started (Ray, vLLM) and starts itself again.
     The second launch resumes from step 2, repeats the validation of step 2 as a resume
     check, and runs step 3. The run then passes only if, besides the usual completeness
     check, it took two launches, `resume_checks.jsonl` has the check of step 2, and the
     checkpoint restored the model and the optimizer. A difference between the two
     validations above the trainer's limit (0.01 in `val_acc_flex`) is printed as
     FLAGGED and is not by itself a failure, which is the trainer's own rule (D-052):
     greedy answers of up to 512 tokens can differ between two vLLM engines.
  5. **The fallback** `configs/runs/p6_smoke_colab_offload_c1_qwen15b_math_s0.yaml`
     (hash `5b50b2f1f613`): the same file plus
     `actor_rollout_ref.actor.fsdp_config.optimizer_offload: true`. Run only if the
     first runs out of memory. What it does in verl 0.9.1
     (`workers/engine/fsdp/transformer_impl.py`): the optimizer state is moved to the
     CPU after each update and back to the GPU for the next, so GPU memory is freed
     during rollouts and scoring and not during the update. verl disables FSDP's own
     `CPUOffload` for the actor ("it causes incorrect results when using grad
     accumulation"), so that is not offered.
  6. **If the fallback also runs out of memory,** Colab is skipped, Claude tells the
     user, and the smoke test is the first minutes of the P6 run on Modal under the
     $120 cap of D-070.
  7. **The first Colab smoke file** of D-069 item 10
     (`p6_smoke_c1_qwen15b_math_a100_s0`, 16 prompts x 8 rollouts at 2,048 tokens) is
     removed. It was never run, and by the estimate of Q49 it could not finish.
- **Why:** the Colab A100 has 40 GiB and a 1.5B update with AdamW in fp32 does not fit
  beside vLLM at the full configuration (Q49). The smoke test is there to catch errors
  in the code path before Modal credit is spent, and a cut-down configuration walks the
  same path: data, reward, validation, rollouts, scoring, update, checkpoint, resume.
- **Claude's estimate of whether it fits, for the record (not a measurement):** vLLM
  reserves 0.4 x 40 = 16 GiB. The trainer holds fp32 weights, their gradients and
  AdamW's two moments, 16 bytes a parameter: 23 GiB for 1.54 billion parameters, and
  the bf16 copy of the forward pass about 3 GiB more, before any activation. That is 39
  to 42 GiB of 40 at the first optimizer step, whatever the micro-batch. The settings
  of item 1 remove nearly all of the activation memory, which is what they can do. The
  optimizer offload of item 5 does not lower the peak inside the update. So both runs
  may still fail at step 1; the test decides, and item 6 covers that outcome.
- **Alternatives considered:** lowering vLLM's share (the user fixed it at 0.4; it is
  the one setting that would give the update room); a separate smoke model file (a
  file in `configs/models/` could be named by a grid run; a block that only a smoke run
  may hold cannot); stopping the run by hand in the notebook for the resume test (not
  repeatable, and "Run all" would not finish); failing the smoke test on a flagged
  resume check (stricter than the trainer's rule, on the noisiest setting yet).
- **Checked (nothing on a GPU yet):** 362 tests pass locally and 369 with verl
  installed, 7 of them new; verl composes both files' overrides into its full config
  with the micro-batch sizes, gradient checkpointing and the offload flag where
  expected; the re-grading behind `build_summary.py` reproduces the scores of a MATH
  validation file; every earlier run file resolves to the hash it had.
- **Revisit if:** Colab assigns an A100 with more memory; the user allows a smaller
  vLLM share for the smoke test.

## D-073 — The launcher checks a model's files before it starts training; the Colab smoke test keeps its model and checkpoints on the VM's disk

- **Date:** 2026-12-21
- **Phase:** P6
- **Decision (Claude's, after the failed launch of O-065; nothing in `base.yaml`, the
  condition files, the model files or any run file changes, and every config hash is the
  same):**
  1. **`scripts/launch.py` checks the model it downloaded** (`src/mismatch_rl/modelfiles.py`),
     for every run on every platform: no link in the snapshot without its target, a
     `config.json`, and the weights file, or every shard named in
     `model.safetensors.index.json`, present, not empty, and exactly as long as its
     safetensors header says. If the check fails, the launcher prints what is wrong and
     the folder's listing, downloads a plain copy of the same repository and revision to
     `$DATA_DIR/models/` (outside the cache), checks that, and trains from it. If that copy
     fails too, it exits with "ERROR" before anything starts on the GPU. The model path
     is a launcher field and not part of a run's configuration.
  2. **`notebooks/colab_p6_smoke.ipynb` keeps the model cache and the run's files on the
     VM's disk** (`/content/p6_smoke`), not on Drive. Its last cell copies the run's folder
     to Drive without the checkpoints, and its run cell first copies the logs of earlier
     launches from Drive, so one run folder holds every launch, the failed one of O-065
     included. `colab_runner.ipynb` and every real run are unchanged: their checkpoints
     stay on Drive, where a later session can resume them.
  3. **`stop_after_step`:** a launch stops itself while the run has no checkpoint at that
     step, whichever launch it is. (D-072 had "only the first launch".) A launch that
     failed before the step leaves the resume test to the next one.
  4. **The notebook's report** also shows the lines the launcher itself printed, reads
     only the last launch's part of `train.log` when it decides between out-of-memory and
     another failure, and prints the state of the model in the Drive cache.
- **Why:** the failure of O-065 was found by a Ray worker a minute into the launch, with an
  error that named neither the file's state nor the cause, and it costs a half-hour
  round trip on Colab each time (on Modal it would cost GPU minutes on two H100s). A
  check takes milliseconds and names the file. The smoke test has no use for Drive: it
  resumes within the session, and by Claude's arithmetic a 1.5B checkpoint with its
  optimizer is about 19 GB (16 bytes a parameter minus the gradients: 12 bytes x 1.54
  billion), of which it writes two.
- **Alternatives considered:** moving the Hugging Face cache off Drive in
  `colab_runner.ipynb` too (its 0.5B runs worked with it; to be decided once the cause is
  known, before P8 uses Colab again); downloading again into the same cache (the same
  filesystem); failing with a message and no second download; asking the user to run a
  diagnostic cell before changing anything (one more round trip, and nothing gained if the
  fault does not repeat).
- **Checked:** 369 tests pass locally, 7 of them new and one changed
  (`tests/test_modelfiles.py`, `tests/test_selfstop.py`, one in `tests/test_grid.py`); the
  check passes the real snapshots of Qwen2.5-0.5B-Instruct, Qwen2.5-Math-1.5B and the
  four-shard Qwen2.5-7B-Instruct in the local cache and names two incomplete ones; the
  notebook's own cells run against a fake launcher for six outcomes (pass, fallback pass,
  both out of memory, another failure, each of the last two with an earlier launch's logs
  on Drive). Not run on Colab or on a GPU.
- **Revisit if:** the report shows why the file was unreadable; P8 loads 1.5B checkpoints
  on Colab.

## D-074 — The 1.5B runs keep the conditions' micro-batch sizes; how q15b__c1__s0 was launched and when it is stopped for the step-25 check

- **Date:** 2026-12-21
- **Phase:** P6
- **Decision (Claude's, inside D-069 item 7 and D-070):**
  1. **No per-model micro-batch sizes.** `q15b__c1__s0` runs with the condition files'
     4,096 tokens per micro-batch in the update and 8,192 in scoring, as the smoke test
     did. Its config hash stays `3f02d960b2f9`.
  2. **The launch:** `scripts/modal_launch.py --config configs/runs/q15b__c1__s0.yaml
     --gpu H100 --max-hours 6 --sec-per-step 37.7 --max-usd 116`. The guard approved it at
     a worst case of $57.86 and an estimate of $42.86. $116 is the $120 of D-070 less the
     smoke test at its estimate of $3.15, which is used until Modal's bill for it is
     final ($0.89 so far).
  3. **When it is stopped:** when step 26 is in `metrics.jsonl`. Step 25 then certainly
     has its validation and its checkpoint, whatever order the trainer writes them in.
     The resumed launch repeats step 26, as any resume repeats the steps after its
     checkpoint.
- **Why:** D-069 left the sizes open "for the smoke test's timings to show" whether they
  use an H100 badly. They do not show that: the update is 15.7 s of a 33.7 s step, both
  GPUs are busy about two thirds of the time, and memory peaks at 51 GiB of 80 (O-067).
  Larger micro-batches would change a field that belongs to the conditions, for every
  condition of the 1.5B grid, to save part of 16 seconds a step.
- **Alternatives considered:** doubling both sizes for 1.5B (possible within memory; not
  needed, and it would have to be measured first); stopping exactly at the end of step
  25 (needs the checkpoint's own marker, which is not among the files fetched during a
  run).
- **Revisit if:** the 400-step run's step time grows with longer responses so that the
  run no longer fits the cap; a later model does not fit in memory at these sizes.

## D-075 — P6's measurements: a 1.5B run is 8.7 H100-hours and about $42; the plan projects to $1,566.93, under the 85% line; recommendation: keep the plan (for the user to approve)

- **Date:** 2026-12-21
- **Phase:** P6
- **Decision (Claude's: the record, and the measured hours in `modal/budget.yaml`. The
  recommendation in item 4 is a proposal: nothing in it is applied until the user
  approves it, and no cut and no change to the 7B runs is made, D-068):**
  1. **What one real 1.5B run costs** (`q15b__c1__s0`: Qwen2.5-Math-1.5B, C1, seed 0,
     400 steps, two H100s on Modal; O-068, O-069, O-070):

     | | measured |
     |---|---|
     | seconds per step, wall clock, validations and checkpoints included | 36.8 (35.3 in launch 1, 37.0 in launch 2) |
     | median step without validation or checkpoint | 34.8 s: generation 14.3, scoring 4.3, update 14.6, weight sync 1.1 |
     | a validation (500 problems, greedy) / a checkpoint | 14.7 s / 38.0 s |
     | GPU utilisation, each of the two GPUs | mean 50%, median 64% and 66%, at 50% or more in 66% of samples during training |
     | GPU memory, peak | 52.1 and 52.0 GiB of 80; trainer 24.8 GB allocated per GPU |
     | container-hours / H100-hours, the run | 4.303 / 8.606 (two launches, because of the stop at step 25) |
     | dollars, the run, billed by Modal | $41.69 ($3.26 + $38.43): $4.84 an H100-hour, $0.104 a step |
     | dollars, all of P6 on Modal, billed | $44.93 with the 20-step smoke test ($3.24), against the cap of $120 |

     The Colab smoke test (O-066) used no Modal credit. The learning curve is in O-069
     and `results/check/q15b__c1__s0_training_curve.png`: validation (flex) 0.640 at
     step 0, 0.716 at step 200, between 0.696 and 0.722 from there to step 400.
  2. **Measured hours in the plan.** `modal/budget.yaml` now has
     `measured_gpu_hours_each: 8.68` for the row "1.5B C1, C2, C4 x 3 seeds": 2 GPUs x
     (400 steps x 36.8 s + 0.25 h outside the steps), the same rule as the 0.5B C3 row.
     The playbook had 16. The two 1.5B C3 rows keep the playbook's 16: FP8 rollouts have
     not run on two H100s. The 7B row keeps the playbook's 60 an H100:4 run: nothing has
     run at 7B. The smoke allowance is $61.76, the $65.00 less the $3.24 of the 1.5B
     smoke test, which is now in the spend to date.
  3. **The projection** (`scripts/modal_budget.py --projection`, 14:44 UTC, after Modal's
     bill for the last launch was complete; billed cost = $0.20 a launch + 1.12 x
     GPU-hours x $4.29):

     | workload | GPU | launches | finished | at playbook hours | at measured hours |
     |---|---|---|---|---|---|
     | 0.5B C3 x 3 seeds | H100 | 3 | 0 | $61.43 | $34.47 |
     | 0.5B C1-H100 x 3 seeds | H100 | 3 | 0 | $61.43 | same |
     | 1.5B C1, C2, C4 x 3 seeds | H100:2 | 9 | 1 | $693.69 | $377.15 |
     | 1.5B C3, seeds 0 and 1 | H100:2 | 2 | 0 | $154.15 | same |
     | 1.5B C3, seed 2 (cut 1) | H100:2 | 1 | 0 | $77.08 | same |
     | 7B C1 and C2, 1 seed | H100:4 | 2 | 0 | $576.98 | same |
     | smoke tests still to run | | | | $61.76 | same |

     | against the $1,900.00 of credit | playbook hours | measured hours |
     |---|---|---|
     | spend to date (every row of the ledger, both lines) | $265.81 | $265.81 |
     | remaining plan (19 of 20 launches, and the allowance) | $1,609.44 | $1,301.12 |
     | total | $1,875.25 | $1,566.93 |
     | as a share of the credit | 98.7% | 82.5% |
     | against the 85% line of $1,615.00 | $260.25 over | $48.07 under |
     | against the credit of $1,900.00 | $24.75 under | $333.07 under |
     | for information, without the row marked cut 1: total | $1,798.18 | $1,489.85 |
     | the same against the 85% line | $183.18 over | $125.15 under |

     Three figures the tool does not print, by Claude's arithmetic from its rows:
     - If the three 1.5B C3 runs take C1's 8.68 H100-hours and not 16, their rows are
       $125.72 and not $231.23, and the total is $1,461.42: $153.58 under the line.
     - With the billed-cost formula fitted again (item 5) every remaining row is about 1%
       higher, $12.93 in all: $1,579.86, $35.14 under the line.
     - The ledger holds this project's launches only. Modal's report for the account also
       has $75.33 for apps named `homog` on 2026-12-21 and $2.81 for `vscode-gpu-jupyter`
       on 2026-11-26 (O-070). If those $78.14 come out of the same $1,900, the total at
       measured hours is $1,645.07: $30.07 over the line ($75.44 under it with C3 at
       C1's hours). Whether they count is Q50.
  4. **Recommendation: keep the plan.** No cut of the 1.5B C3 seed and no shorter 7B
     runs now. Run it in this order, so that the two things not yet measured are
     measured before their money is committed:
     - the eight remaining 1.5B C1, C2 and C4 runs ($335.24 at measured hours);
     - a 20-step smoke test of 1.5B C3 on H100:2 before the three C3 runs, to replace
       their 16 H100-hours with a measured figure;
     - a 20-step smoke test at 7B on H100:4 before either 7B run, then a new projection.
       At the plan as it stands the line is reached if a 7B run takes more than 65.0
       H100-hours (76.0 with 1.5B C3 at C1's hours); the playbook has 60.
     If that projection is over the line, the playbook's order applies and the user
     decides: first the 1.5B C3 seed 2, then shorter 7B runs. The 1.5B C1, C2 and C4
     comparison stays at three seeds in every case.
  5. **Proposed, not applied: fit the billed-cost formula again.** It is under two of
     P6's three bills, by $0.09 and $0.16 (O-070). Fixed $0.30 and multiplier 1.13 are at
     or above all eight H100 bills. A guard parameter: changed only with the user's
     approval.
- **Why:** the playbook's rule is to cut only "if over budget", and at measured hours the
  plan is under the 85% line with every seed and both 7B runs at full length. The
  1.5B runs, which the playbook put at about $760, come to $566.47 for the eleven still
  to run even with C3 at 16 H100-hours, and the twelfth has cost $41.69. What is left
  of the uncertainty sits in two
  rows that have no measurement: 7B ($576.98, 37% of the total) and 1.5B C3 ($231.23).
  A cut made now would be made on the playbook's guesses for exactly those rows, and a
  smoke test of each costs a few dollars of an allowance that is already in the total.
- **Alternatives considered:**
  - *Cut 1.5B C3 to two seeds now.* Buys $77.08 at the playbook's hours (about $41.91
    if C3 runs at C1's speed) and is not needed to be under the line. It can still be
    made after the C3 smoke test, before seed 2 is launched.
  - *Shorten the 7B runs now.* There is no 7B speed to size the cut with; the 7B smoke
    test gives one for a few dollars.
  - *Put C1's 8.68 H100-hours on the C3 rows too.* It would show $153.58 of room on a
    figure nobody measured. The table keeps the playbook's hours there and the other
    figure is given beside it.
  - *Use launch 1's faster steps (30.1 s median) for the measured hours.* The two
    launches ran on different machines and the slower one did 375 of the 400 steps; the
    whole run's 36.8 s is what was paid for.
- **What the measurement does not cover:** one run of one condition and one seed. C2 and
  C4 have not run at 1.5B (at 0.5B C1, C2 and C4 took 19 to 25 s a step on the same GPU
  type, with as much difference between machines as between conditions). Step time
  differed by a sixth between two Modal machines within this run. A run that is stopped
  and resumed pays a second start (about 0.1 h on two GPUs).
- **Revisit if:** the 1.5B C3 or the 7B smoke test gives hours above the playbook's; the
  user says the other apps' spend counts against the $1,900 (Q50); the first 1.5B grid
  runs bill more than $46 each (10% over the $41.91 used here); Modal's H100 price
  changes from $4.29 an hour.
- **Not in this decision:** the main line's cap. It is $130 with $77.91 left, enough for
  one more 1.5B run. `modal/budget.yaml` says the cap for the 1.5B grid is set when its
  smoke test gives a speed; that is the user's to set when the grid is started (Q51).

## D-076 — P7 runs in two batches, each capped at its estimate plus 10%; batch 7a's runs, prices, hour limits, smoke test and stop rule

- **Date:** 2026-12-21
- **Phase:** P7
- **Decision (the user's, 2026-12-21, in two pasted instructions; the items marked
  "Claude's" are choices made inside it, shown to the user in 7a's launch table before
  anything is launched):**
  1. **What P7 runs** (the user: "Run the approved 1.5B grid: C1-C4 x seeds {0,1,2}, plus
     0.5B C3 x 3 seeds", and in the second instruction also "0.5B C1-H100 × 3"). That is
     the whole plan D-075 recommended keeping: no seed is cut. The 7B runs are not part
     of P7 and are not changed. `q15b__c1__s0` exists from P6 and is not run again.
  2. **Two batches** (the user): "7a: 0.5B C3 × 3, 0.5B C1-H100 × 3, 1.5B C1 seeds 1–2,
     1.5B C2 × 3. 7b: 1.5B C4 × 3 and 1.5B C3 × 3." 7a is launched after the user
     approves its launch table. When every 7a run has finished: Modal's bill for each in
     the ledger, a health check per run, `build_summary.py`, an OBSERVATIONS.md entry,
     then stop; the user commits and pushes. After that a re-projection with 7a's
     measured costs and 7b's launch table, and the user is asked before 7b starts.
  3. **Run files.** `scripts/make_grid.py --grid p7` writes the 17 run files from
     `src/mismatch_rl/grid.py` (`p7_runs`): `q05b__c3__s{0,1,2}` and
     `q05b__c1h100__s{0,1,2}` (300 steps, one H100) and `q15b__{c2,c4,c3}__s{0,1,2}`,
     `q15b__c1__s{1,2}` (400 steps, two H100s), all `purpose: grid`, `phase: P7`,
     `allow_gpu: H100`. A C1-H100 run has the config hash of the 0.5B grid's C1 run of
     the same seed: the hash does not include the hardware (D-019).
  4. **Prices** (the user: "Price the 1.5B runs at P6's measured billed cost"): a 1.5B
     run is $41.69, what Modal billed for `q15b__c1__s0` (D-075). Claude's, for the 0.5B
     runs, the plan rows of `modal/budget.yaml` as they stand: C3 $11.49 (2.35
     H100-hours, from its smoke test's 25.2 s a step, O-058) and C1-H100 $20.48 (the
     playbook's 4.22 H100-hours: C1 has not run on an H100; on an A100-80GB the three
     0.5B C1 runs took 1.82 to 2.08 hours).
  5. **Cap** (the user: "cap each batch at its estimate plus 10%"). 7a's estimate is
     3 x $11.49 + 3 x $20.48 + 5 x $41.69 = $304.35; its cap is $334.78. Claude's, how it
     is enforced: the main line's `total_cap_usd` is what the line had committed when the
     batch was priced ($52.09) plus the batch's cap plus the worst case of the batch's
     smoke test ($5.01): $391.88, in place of the $130 of D-061, whose 0.5B H100 runs are
     now in 7a. Each launch also carries `--max-usd`. The cap is set again from the
     ledger before 7b. This answers Q51.
  6. **Hour limits (Claude's).** The guard counts a launch at its worst case, the bill at
     `--max-hours`, until it is settled, so the limits of the eleven launches must add up
     inside the cap. 1.5B runs: 5.1 hours (worst case $49.21; the estimate from 36.8 s a
     step is 4.34 hours, so 17% of room). 0.5B runs: 3.0 hours (worst case $14.61; C3's
     estimate is 2.35 hours). Together $333.71. The 10% is not spread evenly: the C1-H100
     runs are priced at 4.22 hours and limited to 3.0, and that room goes to the 1.5B
     runs, whose speed varied between Modal's machines in P6 (O-069). A run that reaches
     its limit stops with its last checkpoint on the Volume; it is resumed by a new
     launch only if the batch's cap still has the room, and otherwise the user is asked.
  7. **Smoke test (Claude's, CLAUDE.md: "Smoke test (20 steps) before any full run").**
     C2 has not run at 1.5B. `p7_smoke_c2_qwen15b_math_h100x2_s0` (20 steps, the full
     run's batch and GPUs, as P6's smoke test) runs first, at most 0.5 hours and $5.01,
     counted against the smoke allowance and not against the batch; the three 1.5B C2
     runs start only after it passes `scripts/step_check.py`. The other eight runs do
     not wait for it: 0.5B C3 was smoke-tested on one H100 in P5 (O-058) and 1.5B C1 ran
     in P6. C1-H100 has no smoke test of its own: its configuration is the 0.5B grid's
     C1, smoke-tested and run three times, and the one-H100 path was tested with C3; a
     C1 smoke test on an H100 is not among the runs CLAUDE.md allows on Modal. The user
     is told so with the launch table.
  8. **Stop rule** (the user: "if any run's mismatch metric or reward goes NaN, or reward
     collapses below 50% of its peak for 50 straight steps, stop it, save everything,
     and report. Collapse is a result, not a bug, so keep the data."). Claude's reading,
     in `src/mismatch_rl/stoprule.py` and `scripts/stop_rule.py`: reward is the step's
     mean training reward (`critic/score/mean`); NaN means that it, or one of the five
     required mismatch metrics over all tokens, is missing or not finite at a training
     step; the peak is the highest reward of any step so far, and a step is low when its
     reward is under half of that. Fifty low steps in a row stop the run
     (`scripts/modal_stop.py --app`), its logs are fetched and kept, and it is reported.
  9. **Launch order** (the user's for 1.5B: C2, then C1 seeds 1 and 2, then C4, then C3):
     in 7a the 0.5B C3 runs, the C1-H100 runs, the C2 smoke test and the two 1.5B C1
     runs are launched together, and the three 1.5B C2 runs when the smoke test has
     passed. Every launch goes through `scripts/modal_launch.py` (preflight, then
     `modal_budget.py`).
- **Why:** the user's instructions, quoted above. Two batches put a measured bill for
  five more 1.5B runs and for both kinds of 0.5B H100 run in front of the user before
  the six runs of 7b, three of which (1.5B C3) have no measured speed. A cap ten percent
  above the estimate, checked by the guard at every launch, bounds what a batch can cost
  whatever a run does.
- **Alternatives considered:** a per-batch cap inside `modal_budget.py` (new code in the
  guard the day before it approves $300; the line cap does the same while one batch is
  in flight at a time); the same 10% on every launch (1.5B runs would stop at 4.75
  hours, 9% over an estimate that has moved by 5% between two launches already);
  pricing C1-H100 at C3's 2.35 hours (a guess in the other direction: the batch estimate
  would be $277.39 and the cap $305.13); a smoke test for each of the three untested
  combinations (C1 on one H100 would need a new exception to CLAUDE.md's Modal rule);
  launching one run at a time (about 30 hours of wall clock for 7a instead of about 6).
- **Revisit if:** the C2 smoke test fails or is much slower than C1 (the C2 runs are
  then not launched and the user is asked); a run reaches its hour limit; Modal cannot
  supply sixteen H100s at once (the launches then go in waves, in the same order); the
  user wants a smoke test for C1-H100; a bill of 7a is more than 10% from its estimate
  (7b is priced from 7a's bills in any case).

## D-077 — An H100 is asked for as `H100!`, so that Modal does not run an H100 launch on an H200

- **Date:** 2026-12-21
- **Phase:** P7
- **Decision (Claude's, a fix inside the launch of batch 7a that the user approved):**
  `modal/app.py` asks Modal for `H100!` (and `H100!:2`, `H100!:4`) wherever a launch is
  approved on the H100 (`gpu_request`). Other GPU types are asked for as before. The
  ledger, the budget and the run files still say `H100`.
- **Why:** two of the nine launches of 20:28 to 20:32 UTC were given an H200 and
  refused to start, as `allow_gpu: H100` makes them (O-071). The refusal is right: C3
  and its baseline are compared on the same hardware (D-019), the 1.5B grid's speeds
  and costs are measured on H100s, and CLAUDE.md names the H100. Without the pin each
  such start costs about $0.20 on one GPU, a relaunch and the time to notice. Modal's
  documentation gives `H100!` as the way to avoid the upgrade; the pinned client
  (modal 1.6.4) reads `H100!:2` as the type `H100!` and the count 2, and Modal accepted
  `H100!` for the two relaunches.
- **Alternatives considered:** allowing an H200 for these runs (C3's condition file
  does, `requires_gpu: [H100, H200]`, but a batch would then mix two GPU types within
  one comparison, and the rule that C3 is compared only with a baseline on its own
  hardware would rest on a check nobody makes); relaunching until an H100 comes (no
  bound on the starts paid for).
- **Revisit if:** `H100!` launches wait long for a GPU; Modal changes the price of a
  pinned H100; a run is meant for the H200.

## D-078 — A set with runs that ended before their last step gets a quicklook with one line per run

- **Date:** 2026-12-21
- **Phase:** P7
- **Decision (Claude's, inside batch 7a):** `scripts/quicklook.py` has a `--per-seed`
  mode: one line per run in its condition's colour, named by its seed at its end, and
  every run of the set that has logged a training step is drawn, up to the last step it
  logged. The file is `quicklook_<date>[_<set>]_per-seed.png`. The default figure is
  unchanged (the mean over the finished seeds of a condition with a band from the
  lowest to the highest seed; only finished runs). For the set `q05b-h100` the per-seed
  figure is the one that is kept for 2026-12-21. In `plotting.py` the labels at line
  ends are now spaced apart only among lines that end at the same step.
- **Why:** the stop rule (D-076) ended `q05b__c3__s0` at step 142 and `q05b__c3__s1` at
  step 275 of 300 (O-072, O-073). The default figure draws finished runs only, so for
  this set it showed C3 as one seed, the one that reached step 300, and left out the
  two collapses, which the user's rule keeps as results ("Collapse is a result, not a
  bug, so keep the data"). A mean over all three would end at step 142 and would hide
  that the seeds fell at different steps.
- **Alternatives considered:** drawing stopped runs into the mean (it ends at the
  shortest run); keeping the default figure with a note that two runs are missing (the
  figure would still show one seed as the condition); padding a stopped run with zeros
  to its last planned step (made-up data).
- **Revisit if:** the figures of the paper are designed (this is the quicklook, not the
  analysis); a set has so many runs that one line each cannot be read.

## D-079 — After 7a the plan projects to $1,485.48, 78.2% of the credit; batch 7b's prices, cap, hour limits and smoke tests, for the user to approve; runs stopped by the stop rule leave the remaining plan

- **Date:** 2026-12-22
- **Phase:** P7
- **Decision (the user's instruction of D-076: "After I confirm the push, re-project the
  plan with 7a's measured costs, show me 7b's launch table, and ask me before starting
  7b"; the user confirmed the push of `bf0b272` with "Pushed, go on". The items marked
  "Claude's" are choices made inside it and are shown to the user with the launch table.
  Nothing of 7b is launched until the user approves it):**
  1. **The re-projection.** The row "1.5B C1, C2, C4 x 3 seeds" of `modal/budget.yaml`
     now has the mean of the six finished runs as its measured hours, 7.52 H100-hours a
     run (8.61, 8.29, 5.93, 8.05, 6.00, 8.26; billed $28.89 to $41.69, mean $36.45), in
     place of the 8.68 that came from `q15b__c1__s0` alone (D-075). The two 1.5B C3 rows
     keep the playbook's 16 H100-hours: C3 has no measured speed at 1.5B. The 7B rows
     and the cut marks are unchanged (the user, D-068: "Don't apply cuts or change the 7B
     runs without asking me"). `python scripts/modal_budget.py --projection`:

     | | playbook hours | measured hours |
     |---|---|---|
     | spend to date (the ledger, both lines) | $510.31 | $510.31 |
     | remaining plan (8 of 20 launches, and the smoke allowance of $57.96) | $1,097.40 | $975.17 |
     | total | $1,607.71 | $1,485.48 |
     | share of the $1,900 | 84.6% | 78.2% |
     | against the 85% line of $1,615 | $7.29 under | $129.52 under |

     Remaining at measured hours: 1.5B C4 x 3 $108.99, 1.5B C3 x 3 $231.23, 7B C1 and C2
     $576.98, smoke tests $57.96. If the other apps' $78.14 count against the credit
     (Q50, open), the total is $1,563.62, $51.38 under the line. The plan is under the
     85% line on every one of these readings, so no cut is proposed.
  2. **Runs that ended early leave the remaining plan (Claude's).** The projection
     counted a run as done only when the ledger has it as `finished`, so it still held
     `q05b__c3__s0` and `q05b__c3__s1` as two runs to do ($22.98). They were stopped by
     the stop rule, their data is the result ("Collapse is a result, not a bug, so keep
     the data"), and they are not run again: told on 2026-12-21 that they stay stopped
     unless the user asks, the user answered "okay makes sense". A plan row may now list
     such runs under `ended_run_ids`; `projection` takes them out of what is left of the
     row, as it does finished runs, and refuses an id that is not among the row's
     `run_ids`. Their bills are in the spend to date like any other.
  3. **7b's runs and prices.** The user's batch (D-076): `q15b__c4__s{0,1,2}` and
     `q15b__c3__s{0,1,2}`, 400 steps each on two H100s. The user's price rule stands
     ("Price the 1.5B runs at P6's measured billed cost"): $41.69 a run, six runs,
     estimate $250.14. Against it, 7a's five 1.5B bills are $28.89, $29.18, $38.97,
     $39.92 and $40.07: the price covers the slowest host seen. Neither C4 nor C3 has
     run at 1.5B.
  4. **Cap** (the user: "cap each batch at its estimate plus 10%"): $275.15 for 7b. The
     main line's `total_cap_usd` goes from $391.88 to $581.76: the $296.59 the line has
     committed (every launch so far, at Modal's bill), plus $275.15, plus $10.02 for the
     batch's two smoke tests ($5.01 each as in D-076; the guard's worst case is $5.00).
  5. **Hour limits (Claude's).** 4.75 hours for each of the six launches: worst case
     $45.85 each, $275.10 together, inside the cap. 7a's 1.5B launches had 5.1 hours;
     that room came from the C1-H100 runs, and 7b has only 1.5B runs. The slowest
     finished 1.5B run took 4.15 hours in one container. A run that reaches its limit
     stops with its last checkpoint on the Volume and is resumed only if the cap has the
     room; otherwise the user is asked (as D-076, item 6).
  6. **Smoke tests (Claude's; CLAUDE.md: "Smoke test (20 steps) before any full run").**
     `p7_smoke_c4_qwen15b_math_h100x2_s0` and `p7_smoke_c3_qwen15b_math_h100x2_s0`: 20
     steps of the full run's configuration on two H100s, at most 0.5 hours and $5.00
     each, against the smoke allowance. The three runs of a condition start only after
     its smoke test passes `scripts/step_check.py`. C3's also gives its speed at 1.5B:
     if 400 steps at that speed do not fit in 4.75 hours, the C3 runs are not launched
     and the user is asked.
  7. **What a collapse would cost at 1.5B (Claude's reading of O-075).** A collapsed
     0.5B C3 run took 66 to 74 s a step against about 20 s before, because nearly every
     response ran to the token limit; at 1.5B the limit is 2,048 tokens against a mean
     response of about 650. A 1.5B C3 run that collapses is ended by the stop rule
     after 50 low steps or by its hour limit, whichever comes first, so it costs at
     most its worst case, $45.85.
  8. **Order and stop rule.** The user's order: C4, then C3. Both smoke tests are
     launched together, then the C4 runs, then the C3 runs, every launch through
     `scripts/modal_launch.py`. The account runs ten H100s at once, so five 1.5B runs
     train together and the sixth waits. The stop rule of D-076 item 8 applies
     unchanged, checked every ten minutes from the laptop, which is kept awake for the
     length of the batch (a gap in the checks is logged, as in O-074).
  9. **Local preflight.** `scripts/modal_launch.py --preflight-only` passes for all
     eight launches on 2026-12-22 (files, ledger, config, Modal CLI, the container's
     tests in a copy, budget); the guard's estimate of a 1.5B run at 36.8 s a step is
     $41.90 and its worst case $45.85. Nothing was recorded or launched.
  10. **Open for the user: whether the three 1.5B C3 runs go as planned (Q52).** All
     three 0.5B C3 seeds lost their reward (O-072 to O-075), and it is not known
     whether that is FP8 rollouts as such or how verl's FP8 path quantises synced
     weights. Claude's recommendation is to launch the C4 half now and to check the FP8
     path on a 0.5B checkpoint before the C3 half; the cap above is for the whole batch
     and is lowered to what the user approves.
- **Why:** the user's instructions, quoted above. The mean of six runs on four kinds of
  host is a better guess of the next run's bill than one run; the batch is still priced
  at the user's $41.69, which is at the top of what 7a billed, so the cap holds on a
  slow host. Runs that will not be run again are not future spend, and a projection
  that counts them overstates what is left.
- **Alternatives considered:** pricing 7b at 7a's mean of $36.45 (estimate $218.70, cap
  $240.57: a run on a slow host at $40 would then take its whole share of the cap, and
  the limit of each launch would be 4.15 hours, no more than the slowest run took);
  projecting the remaining 1.5B runs at $41.69 as well (total $1,501.56, still $113.44
  under the line); giving C3 the room and C4 less (5.0 and 4.5 hours: C4 has no measured
  speed at 1.5B either, and at 0.5B its median step was 22 to 25 s against C1's 19 to
  23 s); measured hours for 1.5B C3 from C1 (a guess; the smoke test gives a number);
  marking the two stopped runs as finished in the ledger (the ledger records what
  happened: they were interrupted).
- **Revisit if:** a smoke test fails or gives a speed that does not fit the hour limit;
  the user wants the stopped 0.5B C3 runs resumed or repeated (take them out of
  `ended_run_ids`); the user decides the other apps' spend counts (Q50); a 7b bill is
  more than 10% above $41.69; Modal's price or the formula changes.

## D-080 — Batch 7b is approved: the three 1.5B C4 runs now; `q15b__c3__s0` alone is the FP8 check in place of a smoke test, with pass marks at step 25 that decide whether seeds 1 and 2 follow

- **Date:** 2026-12-22
- **Phase:** P7
- **Decision (the user's, on 7b's launch table of D-079: "C4 now: launch the three 1.5B
  C4 runs under the 7b cap. For FP8, don't run a separate smoke test. Launch C3 seed 0
  alone as the check. At step 25, confirm that FP8 rollouts are active in vLLM, the
  mismatch metrics are logged and higher than C1 at 1.5B, there are no NaNs, and seconds
  per step and the projected cost are in line with the estimate. If all of that passes,
  launch C3 seeds 1–2 without asking me. If anything fails, stop seed 0 and report." The
  items marked "Claude's" are how the instruction is carried out):**
  1. **C4.** `p7_smoke_c4_qwen15b_math_h100x2_s0` first (20 steps, at most 0.5 hours and
     $5.00, D-079 item 6): the user dropped the smoke test for FP8 only, and CLAUDE.md
     asks for one before any full run. After it passes `step_check.py`,
     `q15b__c4__s0`, `s1`, `s2` are launched as in D-079: `--gpu H100 --max-hours 4.75
     --max-usd 45.85`.
  2. **C3: no smoke test; seed 0 is the check.** `q15b__c3__s0` is launched at once, with
     the same limits. This sets aside, for C3 at 1.5B and by the user's instruction,
     CLAUDE.md's "Smoke test (20 steps) before any full run": the first 25 steps of the
     full run do the smoke test's job, and their data is kept as the start of seed 0.
     `p7_smoke_c3_qwen15b_math_h100x2_s0` is not run; its file stays.
  3. **The pass marks at step 25 (Claude's wording of the user's four checks, fixed here
     before the run has logged a step).** Read after `modal_fetch.py q15b__c3__s0`, once
     step 25 and its validation are on the Volume:
     - **FP8 is active in vLLM:** `run_meta.json` has
       `actor_rollout_ref.rollout.quantization: fp8`, and `train.log` shows the vLLM
       server's arguments with `--quantization fp8` and the quantisation config
       (`"quant_method": "fp8"`, `"fmt": "e4m3"`), as the 0.5B C3 runs do.
     - **The mismatch metrics are logged:** `step_check.py q15b__c3__s0 --through 25
       --gpu H100` exits 0 (every required metric at each of the 25 steps, the
       validations of steps 0 and 25 saved in full).
     - **They are higher than C1 at 1.5B:** the mean over steps 1 to 25 of each of
       `mismatch/abs_log_ratio_mean`, `mismatch/k3_kl` and
       `mismatch/frac_abs_log_ratio_gt_0p1` is above the largest value any of
       `q15b__c1__s0`, `s1`, `s2` logged at any of its steps 1 to 25: 0.01032, 0.00046 and
       0.02094 (their means over those steps: 0.0095 to 0.0096, 0.00038 to 0.00039,
       0.0187 to 0.0189). For scale, the 0.5B C3 runs had 0.082 to 0.083, 0.016 and 0.23
       against the 0.5B H100 baseline's 0.015, 0.0006 and 0.037.
     - **No NaNs:** `stop_rule.py q15b__c3__s0` exits 0 (reward and the five mismatch
       metrics finite at every step, and no collapse), and `mismatch/n_nonfinite` is 0 at
       every step.
     - **Speed and cost in line with the estimate:** `step_check.py`'s bill for a whole
       run of 400 steps at the measured seconds per step is at most $45.85, the run's
       price of $41.69 plus 10%, which is also what the hour limit of 4.75 hours allows.
     All five pass: `q15b__c3__s1` and `s2` are launched without asking, with the measured
     seconds per step as `--sec-per-step`. Any one fails: `modal_stop.py --app` on seed
     0, its data is fetched and kept, and the user gets the report. Nothing else is
     tried.
  4. **Q52 is answered** by this instruction: neither (a), (b) nor (c) as written. The
     check of the FP8 path on a saved 0.5B checkpoint (option b) is not run. The step-25
     check shows that FP8 is on and what the gap is at the start of training; it does
     not say whether a later growth of the gap, if there is one, is FP8's own or the
     weight sync's (O-075). That question stays open.
  5. **The main line's cap goes from $581.76 to $576.75 (Claude's).** D-079 reserved
     $10.02 for two smoke tests; one is not run. $296.59 committed + $275.15 for the six
     runs + $5.01 for C4's smoke test. The six worst cases and the smoke test's add to
     $280.10, under the $280.16 left.
  6. **Order and the ten H100s.** C4's smoke test and `q15b__c3__s0` start together (4
     H100s), the three C4 runs after the smoke test (6 more, the smoke test's 2 free by
     then), C3 seeds 1 and 2 after the step-25 check: 12 H100s asked for against the
     account's ten, so the last one waits for a GPU, unbilled (O-074).
  7. **The stop rule is unchanged** (D-076 item 6): every ten minutes from the laptop,
     which is kept awake for the session; after any gap it is re-run by hand and the gap
     logged.
- **Why:** the user's decision. A run that is its own check costs nothing extra if it
  passes and at most 25 steps if it fails, where a smoke test costs about $4 and 20
  minutes either way. Fixing the pass marks before the first step keeps the check from
  being fitted to what the run shows.
- **Alternatives considered:** the separate C3 smoke test of D-079 (dropped by the
  user); checking the FP8 path on a 0.5B checkpoint before any 1.5B C3 run (Q52 option
  b, Claude's recommendation, not taken); skipping C4's smoke test as well (the user
  dropped FP8's only); "higher than C1" read as any amount above C1's mean (a run
  between C1's mean and its largest step would pass on noise; the 0.5B gap was more
  than five times the baseline's, so the stricter mark costs nothing if FP8 is on).
- **What would make us revisit it:** a pass mark that fails by a hair for a reason that
  is not the run's (a slow host, say): the user decides, the run is stopped first as
  instructed. The gap growing during the run as at 0.5B: then the 0.5B checkpoint check
  is the way to tell the two explanations apart.

## D-081 — P8: how saved checkpoints are evaluated. One engine for every condition (the pinned vLLM, BF16, one GPU); which checkpoints, which test sets, how they are asked, sampled and scored; checkpoints are pulled from the Modal Volume one at a time on Colab

- **Date:** 2026-12-25
- **Phase:** P8
- **Decision (the user's P8 instruction: "Evaluate saved checkpoints independently of
  training, with vLLM on one GPU. 1. scripts/eval_ckpt.py: load a checkpoint, evaluate
  MATH-500, GSM8K (500 subset) and AIME 2024 with greedy decoding and with 4 samples at
  temperature 0.6 (pass@1 averaged). Use math-verify for grading. 2. Evaluate every 100th
  checkpoint of every run plus the final one; skip checkpoints already in
  results/evals.parquet. 3. Always evaluate in BF16 with the same vLLM version, so
  evaluation itself doesn't add a condition-dependent difference. Document this choice.
  4. Pull Modal checkpoints with modal_sync.py; run evals on Colab only." Everything
  marked "Claude's" below is how the instruction is carried out and is the user's to
  change):**
  1. **The engine is the same for every checkpoint (the user's; D-066).** vLLM at the
     runs' pinned version (0.24.0, `requirements.txt`), weights in BF16, no quantisation,
     one GPU, on Colab. A C2 checkpoint is not evaluated in FP16, a C3 checkpoint not
     with FP8 sampling, a C0 checkpoint not with HF sampling. So the engine, its
     precision and its sampler are identical across conditions, and two conditions'
     evaluation scores can differ only through their weights. What this gives up: a
     score under each condition's own rollout engine (that is the in-training validation,
     already in `results/summary.parquet`). `scripts/eval_ckpt.py` refuses to run with
     any other vLLM version, on more than one GPU, off Colab or in a Modal container;
     `mismatch_rl.evalrun.VllmEngine` refuses a spec that is not vLLM, BF16, unquantised.
     The engine and every setting below are in `configs/eval.yaml`, whose hash
     (`spec_hash`) is in every record and every row; a change to the file makes every
     earlier evaluation "not done" and its rows are dropped from the table.
  2. **From trainer files to the model vLLM loads (Claude's).** A checkpoint on the
     Volume is the FSDP trainer's state: `actor/model_world_size_<W>_rank_<r>.pt` (fp32
     master weights; 2.52 GB at 0.5B, 2 x 3.55 GB at 1.5B), the optimizer state, the RNG
     state, `fsdp_config.json` and `huggingface/` (config and tokenizer, no weights).
     The evaluation pulls the model shards, `fsdp_config.json` and `huggingface/` only
     (`scripts/modal_sync.py --checkpoints`, which `eval_ckpt.py` calls), merges them
     with verl 0.9.1's own merger (`python -m verl.model_merger merge --backend fsdp`),
     which casts every tensor to BF16 and saves a Hugging Face model, and gives that
     folder to vLLM with `dtype="bfloat16"`. The fp32 master weights are therefore
     rounded to BF16 once, the same way for every condition, C2's and C0's included.
     The sha256 and size of each shard are in the record. Weights are deleted after the
     checkpoint's record is written.
  3. **Which checkpoints (Claude's reading of "every 100th checkpoint of every run plus
     the final one").** The runs are the 30 files in `configs/runs/` with `purpose:
     grid`: 18 at 0.5B (`q05b__{c0,c1,c2,c4,c3,c1h100}__s{0,1,2}`) and 12 at 1.5B
     (`q15b__{c1,c2,c4,c3}__s{0,1,2}`); smoke tests, the hyperparameter checks and the
     reliability run are not evaluated. Of each run: every kept checkpoint whose step is
     a multiple of 100, and the run's latest complete checkpoint (verl's
     `latest_checkpointed_iteration.txt`). For the two 0.5B C3 runs the stop rule ended,
     "final" is their last checkpoint: step 125 (`q05b__c3__s0`, stopped at 142) and
     step 275 (`q05b__c3__s1`). That is 101 checkpoints (53 at 0.5B, 48 at 1.5B),
     printed by `eval_ckpt.py --plan` from the live Volume.
  4. **Test sets (the user's three; the sources are Claude's).** MATH-500 and the GSM8K
     500 are the validation sets the runs used, at the same pinned revisions
     (`HuggingFaceH4/MATH-500` at `6e4ed1a2`; `openai/gsm8k` `main` at `740312ad` with
     the 500 ids of `configs/gsm8k_val_ids.json`); a test checks the pins equal the
     runs'. AIME 2024 is `HuggingFaceH4/aime_2024` at revision `2fe88a2f` (30 problems,
     answers whole numbers 0 to 999), new to the project.
  5. **Prompts (Claude's).** Every model is asked every set, whatever it trained on.
     Each set is asked in its own format: GSM8K with the runs' "#### " instruction,
     MATH-500 and AIME with the runs' `\boxed{}` instruction (`mismatch_rl.data`), put
     through the checkpoint's own chat template with the generation prompt and sent to
     vLLM as token ids, which is how verl builds a rollout prompt. So a 0.5B model
     (trained on GSM8K) sees MATH's format for the first time, and the 1.5B model's
     template adds its "put your final answer within \boxed{}" system line to GSM8K
     problems too. Response limit: the model's own `data.max_response_length` (1,024
     tokens at 0.5B, 2,048 at 1.5B), as in training.
  6. **Decoding (the user's modes; the details are Claude's).** `greedy`: temperature 0,
     one response. `sample`: four responses at temperature 0.6, each its own request
     with its own seed (`seed + 100000 * k + row`, base seed 0), top_p 1.0, top_k off,
     repetition penalty 1.0, as the rollouts. vLLM is started with
     `generation_config="vllm"`, so the sampling defaults in the checkpoint's
     `generation_config.json` (Qwen's top_k 20, top_p 0.8, repetition penalty 1.1) are
     not applied; its stop tokens still are (read in vLLM 0.24.0's source).
  7. **Scores (Claude's).** Graded by `mismatch_rl.reward.grade`, math-verify 0.9.0, the
     function behind the in-training validation: `acc_strict`, `acc_flex` (version 4)
     and `acc_flex_v1`. A response that ends at the token limit is graded as truncated
     (D-057, D-058). Per test set and mode: the mean over problems of the problem's mean
     over its responses; for `sample` that is pass@1 averaged over the four samples.
     The headline is `acc_flex`, the study's primary metric (D-023). Also kept: the
     share of responses at the token limit and the mean response length.
  8. **Records and the table (Claude's).** One checkpoint, one folder:
     `results/raw/<run_id>/evals/step_<N>/eval.json` (settings, provenance, the six
     results; written last, so its presence means the evaluation finished) and
     `responses.jsonl.gz` (every response with its scores). Each record has the git
     commit, run config hash, condition, model, seed, GPU, platform, library versions,
     spec and spec hash. `scripts/build_evals.py` is the only writer of
     `results/evals.parquet` (one row per run, step, test set and mode) and of
     `results/tables/evals_final.md` (per scale and condition, mean and standard
     deviation with n - 1 over seeds of `acc_flex` at each run's last checkpoint, with
     the steps read). The table's groups come from the run id, so `c1h100` (C1 on
     H100:1, C3's matched baseline) is its own line beside `c1`. A checkpoint is skipped
     if it has a record or rows in `results/evals.parquet` under the present spec.
     `--limit` is a smoke test: written to `step_<N>_smoke`, never counted.
  9. **Where it runs (the user's; the notebook is Claude's).**
     `notebooks/colab_eval.ipynb`: Drive for the records and the HF cache, the local
     disk for weights, one GPU (A100, or L4, which CLAUDE.md allows for evaluation), the
     pinned install, the plan, a smoke cell (one checkpoint, 8 problems a set), then
     `eval_ckpt.py --all`, one process a checkpoint, stopping at the first failure,
     then `build_evals.py`. Reading the Volume from Colab needs a Modal token as the
     Colab secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, which only the user can
     create (Q53). Nothing is launched on Modal and nothing goes through
     `modal_budget.py`: a Volume download starts no app.
- **Why:** items 1, 3, 4, 6 and 9 are the instruction. Item 2: the checkpoints hold no
  Hugging Face weights, verl's merger is the tool written for exactly these files, and
  its BF16 cast is the rounding vLLM's BF16 load would apply to an fp32 file anyway, so
  doing it once keeps the download-and-load path identical for every condition.
  Checkpoints go straight from the Volume to Colab because the model shards alone are
  about 475 GB (53 x 2.52 GB + 48 x 7.1 GB): too much to route through the laptop or
  Drive, and one at a time needs under 15 GB of disk. Item 5: asking each set in the
  format its references are graded in avoids scoring a format mismatch as a wrong
  answer; the cross-task numbers (0.5B on MATH and AIME, 1.5B on GSM8K) are out of
  distribution either way and are recorded as such. Item 7: one grader for training's
  validation and for P8 keeps the two comparable. Item 8 follows `summary.parquet`'s
  rule of a single writer.
- **Alternatives considered:** evaluating each condition in its own rollout precision
  (ruled out by the user, D-066); loading the fp32 shards into a Hugging Face model
  with our own code (a second merger to keep right); copying all checkpoints to Drive
  first (475 GB); pulling to the laptop and uploading (the same, twice); evaluating
  with vLLM's server as in training instead of its offline engine (more moving parts
  for no difference in sampling); `n=4` in one request instead of four seeded requests
  (the four samples would share one seed stream and could not be re-run one at a
  time); asking every set in the model's training format (GSM8K references are plain
  numbers and MATH's are LaTeX, so one format mis-grades the other); the
  `Maxwell-Jia/AIME_2024` copy of AIME 2024 (same 30 problems; the H4 copy sits beside
  the MATH-500 already used); a step-0 row for the two base models (not in the
  instruction; Q54).
- **Not verified here:** vLLM 0.24.0's offline engine was read in source but not run:
  the laptop has no GPU. The notebook's smoke cell is its first run, and is to be read
  before the full evaluation. How long a checkpoint takes and whether Modal bills a
  Volume download are not measured. What was run locally is in O-078.
- **What would make us revisit it:** the smoke cell failing or showing a dtype other
  than BF16; verl's merger failing on Colab (it needs flash-attn importable, because
  the checkpoints' config names `flash_attention_2`; the pinned install has it); a
  truncation share that differs much between conditions, since the token limit would
  then act on conditions differently; the user wanting a per-engine evaluation, a
  step-0 row, or other test sets; any change to `configs/eval.yaml`, which restarts
  the evaluation from nothing by design.

## D-082 — The P8 evaluations run on Modal, not Colab: evaluation jobs on one A100-80GB, on the fallback line, through the budget guard; the engine and everything else of D-081 are unchanged

- **Date:** 2026-12-25
- **Phase:** P8
- **Decision (the user's, after seeing D-081's Colab plan: "use modal directly leave
  colab". The items marked "Claude's" are how it is carried out):**
  1. **Where.** The evaluations run in Modal containers. Nothing of P8 runs on Colab;
     `notebooks/colab_eval.ipynb` (written for D-081, never run, never committed) is
     removed. This replaces item 9 of D-081, the Colab part of D-065 and D-066 ("they
     stay on Colab") and item 4 of the P8 instruction ("run evals on Colab only"). Q53
     (a Modal token on Colab) falls away.
  2. **What does not change.** One engine for every checkpoint of every condition: the
     pinned vLLM 0.24.0, BF16, no quantisation, one GPU (D-066; items 1 to 8 of D-081:
     checkpoints, test sets, prompts, decoding, scores, records, the table). Every
     evaluation uses the same GPU type, so hardware is not a difference between
     conditions either; `scripts/build_evals.py` warns if the rows show more than one
     GPU type or vLLM version.
  3. **Which rule lets it onto Modal (Claude's).** An evaluation is single-GPU work,
     which CLAUDE.md sends to Colab, with one fallback: Modal's A100-80GB, in a batch
     the user approves, on the fallback line's $250 cap, logged with its reason in
     OBSERVATIONS.md. The user's instruction is that approval, with the 24-hour
     condition waived as for batches F1 to F6. So the evaluations are fallback batch F7
     (`modal/budget.yaml`), reason `user_waived_24h_rule`, observation O-079, GPU
     A100-80GB. No rule of CLAUDE.md changes. The cap is not raised by this decision: a
     job starts only if its worst case fits in what is left of it ($36.28 on
     2026-12-25), and the credit's 85% line applies as to any launch.
  4. **An evaluation job (Claude's).** `configs/eval_jobs.yaml` names the jobs and the
     grid runs each covers: `p8_eval_smoke` (the last checkpoint of `q05b__c1__s0` and
     `q15b__c1__s0` on 8 problems a set; not a result), `p8_eval_pilot` (the seven
     checkpoints of those two runs in full; results, and the timing that prices the
     rest), `p8_eval_q05b` and `p8_eval_q15b` (every run of each size). One job is one
     launch: `scripts/modal_launch.py --eval-job <job> --gpu A100-80GB --max-hours H
     --max-usd D`, through the same preflight, approval, ledger, container hours and
     stop scripts as a run (`modal_budget.evaluate(job=...)`; the approval record has
     `kind: eval`; `modal/app.py` then runs `scripts/eval_ckpt.py --job <job>` where it
     runs `launch.py` for a run). `eval_ckpt.py` refuses to evaluate anywhere but in a
     Modal container started that way.
  5. **Checkpoints are read on the Volume (Claude's).** The container has the Volume
     mounted, so a checkpoint is merged from where the run wrote it; nothing is
     downloaded and `eval_ckpt.py` never writes or deletes under `checkpoints/`. The
     merged BF16 model is on the container's own disk and deleted after its record is
     written. Records go to `results/raw/<run_id>/evals/step_<N>/` on the Volume;
     `scripts/modal_sync.py --evals` copies them home and runs `build_evals.py`. A job
     skips what is done, so a job that was stopped or ran out of hours is launched
     again. `modal_sync.py --checkpoints` (D-081) stays as a tool for a local check.
  6. **Order (Claude's).** Smoke job first (CLAUDE.md: a smoke test before any full
     run), then the pilot, then the two full jobs priced from the pilot's timing. If
     their worst case does not fit in what is left of the fallback cap, Claude stops
     and asks; the plan in `modal/budget.yaml` gets an evaluation row once it is priced.
- **Why:** the user's instruction. On Modal the checkpoints are next to the GPU: no
  475 GB of downloads, no token on a second service, and the launch, cost and stop
  rules already built for runs apply unchanged. The fallback line is the rule the
  project already has for single-GPU work that leaves Colab, so using it changes no
  rule and keeps the evaluation's spend under a cap the user set.
- **Alternatives considered:** Colab as in D-081 (the user dropped it); a new budget
  line or a main-line exception for evaluations (a new rule, where an existing one
  fits); an L4, which CLAUDE.md allows for evaluation and costs $0.74 an hour against
  $2.69 (the fallback line names the A100-80GB, and an L4 would be several times
  slower; the user may prefer it if the cap is short); an H100 (the fallback line
  forbids it); one container per checkpoint in parallel (101 container starts and test
  runs for the same GPU-hours); a separate Modal app file for evaluations (a second
  copy of the approval and container-hours logic).
- **What would make us revisit it:** the smoke job failing; the full jobs not fitting
  the fallback cap (the user decides: raise the cap, an L4, or fewer checkpoints);
  Modal giving two jobs different GPU types under the name A100-80GB; the user moving
  evaluation back to Colab.

## D-083 — The two full evaluation jobs are priced from the pilot and launched: 94 checkpoints, estimate $17.52, worst case $22.16 against $34.68 left on the fallback line; the plan gets an evaluation row

- **Date:** 2026-12-25
- **Phase:** P8
- **Decision (Claude's, carrying out D-082 item 6 under the user's "use modal directly
  leave colab"; the cap and every rule are as they were):**
  1. **Price.** The pilot (`p8_eval_pilot`, O-080) took 156 s from one 0.5B checkpoint
     to the next and 250 s for a 1.5B one, on one A100-80GB. The 50 checkpoints left at
     0.5B are then 2.25 h with the container's start and the 44 at 1.5B 3.1 h: by the
     billed-cost formula ($0.20 + 1.189 x hours x $2.69) $7.40 and $10.12, $17.52.
  2. **Limits.** `p8_eval_q05b`: `--gpu A100-80GB --max-hours 2.9 --max-usd 9.6`
     (worst case $9.48). `p8_eval_q15b`: `--max-hours 3.9 --max-usd 12.8` (worst case
     $12.68). About a quarter above the estimate in hours; a job that ran out of hours
     would be launched again and skip what is done.
  3. **They fit, so they are launched without asking.** The fallback line had $34.68
     left after the smoke and pilot jobs; the two worst cases are $22.16. The credit
     stands at $769.33 committed against the $1,615 line. D-082 item 6 said Claude
     stops and asks only if the worst case does not fit the cap.
  4. **The plan has an evaluation row** (`modal/budget.yaml`): two launches on
     A100-80GB, `run_ids: [p8_eval_q05b, p8_eval_q15b]`, 3.4 GPU-hours each approved
     and 2.68 measured. With it the projection was $1,417.97 (74.6% of the credit)
     before the launches. `tests/test_modal_budget.py` now expects the row where it
     expected none (D-065).
  5. **GPU naming.** Modal gives an A100-80GB as one of two cards, "A100-SXM4-80GB" or
     "A100 80GB PCIe" (O-080). `scripts/build_evals.py` prints the GPU models of the
     rows and warns only if a row is not on an A100 80GB.
- **Why:** the user asked for the evaluations on Modal; the jobs are inside the cap the
  user set and far inside the credit line, and the earlier fallback batches were
  launched the same way once the user had said "on Modal" (D-047, D-050).
- **Alternatives considered:** stopping to show the price first (the P7 protocol, which
  the user set for P7's batches; here the cost is under $25 and inside an existing
  cap); one job for all 94 checkpoints (5.4 hours in a row where two jobs take 3.2);
  asking the user to commit first so that the records carry a clean commit (the
  records carry commit `dc82ac1`, the dirty flag and the diff's hash, as the P7 runs
  did; a clean re-run costs about $18 if the user wants one).
- **What would make us revisit it:** a job failing or running out of hours; the bills
  leaving the estimate by more than a tenth; the user wanting every checkpoint of a
  model size on one card, which Modal does not let a launch choose.

## D-084 — The stop rule runs inside each run's Modal container, once a minute; the laptop's watcher is no longer the guard

- **Date:** 2026-12-25
- **Phase:** P10 (before the 7B launch; closes the watcher gaps of P7)
- **Decision (Claude's, on the user's "Watcher: confirm the fix for the 42-minute watcher
  gap is in place and tested"):**
  1. **What was in place: no fix.** The stop rule of D-076 (a NaN in the reward or a
     mismatch metric, or reward under half its peak for 50 steps in a row) was applied
     only by a loop on the launching laptop that ran `scripts/stop_rule.py --fetch` every
     ten minutes. It stopped twice: for about 73 minutes in batch 7a (O-074) and for 42
     minutes in batch 7b, 18:14 to 18:56 UTC on 2026-12-22, during which
     `q15b__c3__s2` ended (O-077). Both times the rule was run again by hand on the full
     logs and nothing had been missed. What followed was a note to do exactly that after
     any gap, and to ask for the laptop to be kept awake; no code changed. That is a
     procedure, not a fix, and it could not be confirmed as one.
  2. **The fix.** `modal/app.py` no longer waits for the run with a plain wait. It calls
     `stoprule.wait` (`src/mismatch_rl/stoprule.py`), which applies `stoprule.check` to
     the run's own `metrics.jsonl` every 60 seconds while the run trains. When the rule
     is met the container stops the run and everything it started, writes the end of the
     attempt to `modal_attempts.jsonl` with the reason `stop_rule`, the rule's own
     sentences (`stop_reasons`) and exit code 5, commits the Volume and returns. It
     returns and does not raise, so Modal does not start the call again. Everything the
     run wrote is kept, as D-076 requires.
  3. **`stop_rule` is a final ending** (`modal_budget.ATTEMPT_FINAL`): `modal_sync.py`
     settles and bills such a launch like any ended one.
  4. **Every attempt records how many checks it made** (`stop_rule_checks` in its end
     record), so a run's log shows that it was watched. The container prints one line
     of the rule's state every 25 steps and whenever the rule is met.
  5. **An evaluation job has no rule** (it logs no training steps). A smoke test has it
     like any run.
  6. **`scripts/stop_rule.py` stays** as the second look from the launching machine and
     as the way to apply the rule to fetched logs. A gap in running it no longer leaves a
     run unwatched.
- **Tested:** five new tests in `tests/test_stoprule.py`, four of them beside a real
  process with a metrics file written as a run writes it: the exit code of a run that
  ends by itself is returned; 49 low steps do not end the wait and the 50th does, within
  a few intervals, with the process left for the caller to stop; a NaN written as null
  ends it and names the metric; a missing file, a line still being written and "no rule"
  never end it. The fifth reads `modal/app.py` and `modal_budget.py`: the container
  waits with the rule on the run's own log, a stopped run ends with `stop_rule` without
  raising, and that ending is final. The rule itself (`stoprule.check`) is unchanged and
  keeps its six tests. In a real container: the 7B smoke test of D-087 ran with it
  (O-082 has the number of checks). The rule being met in a real container has not been
  seen: no run has met it since, and making one meet it would cost a run.
- **Why:** the container is the one machine that is certainly awake while a run trains.
  A watcher anywhere else adds a second thing that has to stay up, and the laptop has
  now failed at that three times (O-074, O-077, O-080) with keep-awake asked for.
- **Alternatives considered:** keeping the laptop awake (a closed lid sleeps whatever is
  asked; it is what failed); a second Modal function on a schedule that reads the Volume
  and stops apps (another deployed thing to pay for and to watch, and it needs the
  right to stop apps from inside Modal); the rule inside the trainer's own process (a
  process judging and killing itself; the container's wait is outside it and already
  owns stopping it); the rule in `scripts/launch.py` (it would also run on Colab, where
  nothing asked for it; the Modal wrapper is where a Modal run is stopped today).
- **What it does not cover:** runs on Colab. A run the rule stopped stops again at once
  if it is launched again, because its log still meets the rule: that is intended, and
  launching it again would need the rule changed by a decision. The rule is applied up
  to a minute after a step is logged.
- **Revisit if:** a run is stopped by the rule in a container (check that it ended once,
  kept its files and was settled); the rule changes; a check is seen to stop a run on a
  half-written log.

---

## D-085 — The pre-registered fit is run on the six 1.5B C1 and C2 runs only, per run, with no interval and no comparison; "still rising" is the change over the last three validations with a sign test

- **Date:** 2026-12-25
- **Phase:** P9 (one part of it, run before P10 at the user's request)
- **Decision (the user's: "1.5B saturation: for 1.5B C1 and C2, tell me whether
  validation accuracy was still rising over the last 50 steps. Run the pre-registered
  fit on those six runs only and report any unsaturated flags. Don't run the rest of
  P9."; how it is carried out is Claude's):**
  1. **`scripts/fit_runs.py <run_id> ...`** fits the runs it is given by name and no
     others. It reads `results/validation_problems.parquet` (the per-problem grades
     `build_summary.py` writes, so its accuracies are those of `summary.parquet`), and
     for each run calls `fit.fit_curve` unchanged: R(t) = A - (A - R0) exp(-t / tau), R0
     the step-0 accuracy, A in [0, 1], the "unsaturated" flag when A is more than 0.05
     above the run's highest accuracy (D-021). Primary metric `acc_flex`, secondary
     `acc_strict` (D-023).
  2. **Run on:** `q15b__c1__s0`, `s1`, `s2` and `q15b__c2__s0`, `s1`, `s2`. The table is
     `results/tables/fit_q15b_c1_c2.md`, written by the script. The numbers are in O-081.
  3. **"Still rising over the last 50 steps"** (Claude's definition; D-021 has none): the
     validations at steps 350, 375 and 400; the change from 350 to 400; how many of the
     500 problems went from wrong to right and from right to wrong between those two;
     the exact two-sided sign test on those two counts.
  4. **Not run:** the bootstrap, any interval, any comparison between conditions, the
     Holm correction, the power-law fit and its AIC, the fit on training reward, and any
     run but these six. A and t90 are recorded per run and not compared (the user:
     "Do not report reward comparisons between conditions as conclusions yet").
- **How it stands with earlier entries:** D-021 holds the fit back "until the grid is
  complete"; the 0.5B grid and the twelve 1.5B runs are complete. D-055 and D-056 say
  "no fit of A or t90 yet"; the user lifts that for these six runs. None of the four
  open details of Q13 is used by a per-run fit. The sensitivity fit D-055 owes concerns
  0.5B runs whose validation text was re-graded from a later launch; none of these six
  is one of them (all 17 validations of each have `text_source` original, checked in
  `validation_problems.parquet`; 8,500 rows a run, flex version 4).
- **Tested:** `tests/test_fit_runs.py`, three tests on made-up runs: the sign test's
  values, the curve and the counts of changed problems, and the flag set for a run far
  from its plateau and not for one at it.
- **Alternatives considered:** running the whole of P9's analysis now (the user said
  not to); a slope fitted to the last three points (three points, each with a standard
  error near 0.02, give a slope no better than the difference of the ends); a longer
  window (the user named 50 steps).
- **Revisit if:** P9 defines "saturated" otherwise; the fit module changes before P9
  (then these six are fitted again there).

---

## D-086 — The plan gets a $40 reserve for running the two stopped 0.5B C3 runs again; with it the projection is $1,458.20, 76.7% of the credit, $156.80 under the $1,615 line

- **Date:** 2026-12-25
- **Phase:** P10 (budget, before the 7B launch)
- **Decision (the user's: "Budget: re-project the plan including P8's actual cost and a
  $40 reserve for re-running the two stopped 0.5B C3 runs. Show spend to date, the
  remaining plan, and the total against the $1,615 line."):**
  1. **The reserve** is a row of `modal/budget.yaml` `plan`: "reserve, 0.5B C3 s0 and s1
     again", an allowance of $40.00. It approves nothing and raises no cap. The two runs
     (`q05b__c3__s0`, `q05b__c3__s1`) stay under `ended_run_ids`: whether they are run
     again is the user's to decide, and no run file, cap or launch follows from this row.
  2. **P8's actual cost** is in the ledger and so in the spend to date: $19.37 on the
     fallback line, four evaluation jobs, each at Modal's bill (O-080). Re-read on
     2026-12-26 UTC with `modal_sync.py`: no bill had changed.
  3. **The projection** (`scripts/modal_budget.py --projection`, 02:57 UTC on
     2026-12-26, before the 7B smoke test):

     | | |
     |---|---|
     | spend to date, every row of the ledger, both lines | $787.10 |
     | remaining plan: 7B C1 and C2 at the playbook's 60 H100-hours each | $576.98 |
     | remaining plan: the reserve | $40.00 |
     | remaining plan: smoke tests still to run | $54.12 |
     | remaining plan, all | $671.10 |
     | total | $1,458.20 |
     | as a share of the $1,900.00 credit | 76.7% |
     | against the 85% line of $1,615.00 | $156.80 under |
     | against the credit | $441.80 under |

     The same with the 7B smoke test billed and the 7B rows at its measured speed is in
     D-088.
- **Why:** the user wants the 7B launch sized knowing what is held back for C3.
- **Alternatives considered:** taking the two runs out of `ended_run_ids` (the row
  would then price them at their measured $11.49 each and read as a decision to run
  them); keeping the reserve inside the smoke allowance (two different things in one
  figure).
- **Revisit if:** the user decides on the C3 reruns (the row becomes runs with a cap, or
  goes); a rerun is priced above $20.

## D-087 — P10: the 7B model file changes only the model and the number of GPUs; the smoke test is five steps of C1 on four H100s with a checkpoint and a resume; a model download is tried again when the connection drops

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Phase:** P10
- **The user's instructions, as given.** The P10 prompt: "Confirm the main 1.5B finding
  at 7B with Qwen2.5-Math-7B: C1 vs C2, seed 0. 1. configs/models/qwen7b_math.yaml: same
  data, rollouts and response length as 1.5B; adjust batch size and FSDP sharding to fit
  H100:4. Smoke test 5 steps first. 2. Step count from the P6 recommendation, and the
  budget guard must approve both runs together before either starts. 3. Evaluate with P8
  and add to the P9 figures as a separate panel. Acceptance: both runs complete; the 7B
  result agrees or disagrees with 1.5B, and the paper text says which, either way." And
  with it: "Before launching P10: 1. 1.5B saturation: for 1.5B C1 and C2, tell me
  whether validation accuracy was still rising over the last 50 steps. Run the
  pre-registered fit on those six runs only and report any unsaturated flags. Don't run
  the rest of P9. 2. Budget: re-project the plan including P8's actual cost and a $40
  reserve for re-running the two stopped 0.5B C3 runs. Show spend to date, the remaining
  plan, and the total against the $1,615 line. 3. Watcher: confirm the fix for the
  42-minute watcher gap is in place and tested. 4. 7B smoke test: run a few steps on
  H100:4 with a checkpoint and a resume, within the smoke allowance. Report the billed
  cost and seconds per step. 5. Launch table: show me 7B C1 and C2 with the estimated
  cost from the smoke test's measured speed, a cap of the estimate plus 10%, and the
  step-25 check on both runs." Items 1 to 3 are D-085, D-086 and D-084; this entry is
  item 4's design and O-082 its result; item 5 is D-088.
- **Decision (Claude's, within those instructions):**
  1. **`configs/models/qwen7b_math.yaml`.** `Qwen/Qwen2.5-Math-7B` at revision
     `b101308fe89651ea5ce025f25317fea6fc07e96e`. A 7B run differs from a 1.5B run in two
     things only: the model, and `trainer.n_gpus_per_node` 4 in place of 2. The task
     block is the 1.5B file's, value for value (MATH train levels 3 to 5, MATH-500
     validation, 2,048 response tokens, 1,024 prompt tokens), as are gradient
     checkpointing (off) and vLLM's share of each GPU (0.4).
     `tests/test_runconfig.py` holds this for C1 and for C2.
  2. **The batch size is not changed.** The prompt allows adjusting it "to fit H100:4";
     it fits as it is (O-082: 69.2 GiB at the peak on an 80 GB H100), so 64 prompts a
     step, 8 rollouts each and one update per rollout batch stay as at 1.5B, and the
     micro-batch sizes stay the conditions' (4,096 tokens in the update, 8,192 in
     scoring; D-041, D-074). The sharding is FSDP over the four GPUs, which follows
     from the GPU count: no other setting.
  3. **The smoke test** is `configs/runs/p10_smoke_c1_qwen7b_math_h100x4_s0.yaml`
     (config hash `3640242b86d1`): C1, seed 0, 5 steps, the full batch, a checkpoint
     every 3 steps, a stop of its own after step 3 and a resume from that checkpoint,
     a validation every 3 steps so that the resume has one to be checked against (D-052,
     D-072). Launched with `--gpu H100 --max-hours 1.1 --max-usd 21.5`: worst case
     $21.34, inside the $22.74 then left on the main line and the $54.12 smoke
     allowance. It is a reduced run (`smoke_overrides`), so nothing is projected from it
     by `step_check.py`.
  4. **What a full run's speed is taken from.** Five steps with two checkpoints and
     three validations are not a run's mix. So: the median time of a step without its
     checkpoint, plus one checkpoint and one validation per 25 steps, plus 0.25 h per
     run outside the steps (start, model load, the last save; `q15b__c1__s0` used
     0.23 h over its two launches).
  5. **Only C1 is smoke-tested at 7B.** C2 changes the precision of vLLM and of the
     trainer and nothing about size; at 1.5B it had its own smoke test (O-074) and ran
     at C1's speed (4.02, 3.00 and 4.13 h of container time for the three C2 runs; 4.30,
     4.15 and 2.97 h for C1). At 7B its first check is step 25 of the run itself (D-088).
  6. **A download that fails is tried again.** The first launch of the smoke test ended
     in the model download (O-082). `modelfiles.fetch` now wraps the hub's download in
     `modelfiles.patient`: up to 5 tries, 20 s apart, each failure printed; after the
     fifth the launch stops with a `ModelFilesError`. Tested in
     `tests/test_modelfiles.py` with a download that fails twice and one that never
     works. The second launch needed no retry, so the retry has not yet been seen to
     save a real launch.
  7. **The full runs' files are not written yet.** Proposed ids: `q7b__c1__s0` and
     `q7b__c2__s0`. They are grid runs: once they exist the P8 job list must cover them
     (`tests/test_evals.py`), and their step count is the user's to approve (D-088). They
     are written when the launch table is approved.
- **Why:** the prompt asks for the same task at a larger model; every setting kept is
  one fewer difference between the 1.5B and the 7B comparison of C1 and C2.
- **Alternatives considered:**
  - *A smaller batch or gradient checkpointing at 7B.* Not needed: the smoke test fits
    with about 10 GiB to spare on each GPU. Gradient checkpointing is the fallback if a
    full run runs out of memory, and would be a difference from 1.5B to record.
  - *A 20-step smoke test, as the rule for a full run says.* It would have cost about $3
    more and given a steadier speed. The prompt says 5, and the step-25 check of each
    run gives the better figure.
  - *A smoke test of C2 as well.* About $5. Not asked for; the step-25 check covers it
    for about $8 of a run that then goes on.
  - *Retrying the launch by hand only.* The same dropped connection at the start of a
    400-step run would cost a launch and a wait each time.
- **Revisit if:** a full 7B run runs out of GPU memory (peak memory depends on the
  longest sequences of a step, and five steps saw few); C2's step 25 differs from C1's
  in speed or memory; the download fails five times in a row.

## D-088 — After the 7B smoke test: the plan projects to $1,073.00 at measured speeds ($542.00 under the $1,615 line); the 7B launch table, for the user's approval: C1 and C2, 400 steps each, $96.19 a run, a batch cap of $211.62, a check at step 25 of both

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Phase:** P10
- **Decision (Claude's: the record and the measured hours in `modal/budget.yaml`. The
  launch table is a proposal: no 7B run file is written, no cap is raised and nothing is
  launched until the user approves it; D-068 stands: no cut and no change to the 7B runs
  without asking):**
  1. **The projection** (`scripts/modal_budget.py --projection`, 03:24 UTC on
     2026-12-26, after the smoke test; D-086 has the one before it):

     | | at the playbook's hours for 7B | at the smoke test's speed for 7B |
     |---|---|---|
     | spend to date, every row of the ledger, both lines | $792.32 | $792.32 |
     | remaining plan: 7B C1 and C2 | $576.98 | $192.40 |
     | remaining plan: the reserve, 0.5B C3 s0 and s1 again | $40.00 | $40.00 |
     | remaining plan: smoke tests still to run | $48.28 | $48.28 |
     | remaining plan, all | $665.26 | $280.68 |
     | total | $1,457.58 | $1,073.00 |
     | as a share of the $1,900.00 credit | 76.7% | 56.5% |
     | against the 85% line of $1,615.00 | $157.42 under | $542.00 under |
     | against the credit | $442.42 under | $827.00 under |

     Spend to date includes P8's $19.37 (O-080) and the two smoke launches at $0.14
     (Modal's bill so far for the first) and $5.08 (the formula's estimate for the
     second; Modal's bill for that hour was not out). The smoke allowance is $54.12 less
     the two launches at the formula's estimate ($0.76 + $5.08). The 7B row keeps its
     playbook figure (60 H100-hours a run) and gets `measured_gpu_hours_each: 19.98`
     ($192.40 for the two; $192.38 in item 3, where the hours are not rounded).
     Not in the plan: the P8 evaluation of the 7B checkpoints (eight evaluations; the
     101 of P8 cost $19.37 in all), and Volume storage (item 8).
  2. **The speed and the price of a run.** From O-082: 40.1 s a step (median of five),
     44.6 s a checkpoint and 21.3 s a validation, each once in 25 steps: 42.7 s a step
     all in. 400 steps are 4.74 h; with 0.25 h outside the steps, 4.99 h on four H100s,
     19.98 H100-hours, $96.19 by the billed-cost formula ($0.20 + 1.12 x GPU-hours x
     $4.29). The playbook's figure was 60 H100-hours and $288.49 a run.
  3. **The launch table, for approval:**

     | | 7B C1 | 7B C2 |
     |---|---|---|
     | run id (proposed) | `q7b__c1__s0` | `q7b__c2__s0` |
     | condition | C1: vLLM BF16 + FSDP BF16 | C2: vLLM FP16 + FSDP FP16 |
     | model, seed | Qwen2.5-Math-7B, seed 0 | Qwen2.5-Math-7B, seed 0 |
     | GPUs | 4 x H100 (`H100!:4`) | 4 x H100 (`H100!:4`) |
     | steps | 400 | 400 |
     | seconds per step | 42.7 (the smoke test) | 42.7 (C1's; C2 is not measured at 7B) |
     | hours, H100-hours | 4.99, 19.98 | 4.99, 19.98 |
     | estimate | $96.19 | $96.19 |
     | cap, estimate + 10% | $105.81 | $105.81 |
     | `--max-hours` (its worst case) | 5.49 ($105.71) | 5.49 ($105.71) |

     The batch: estimate $192.38, cap $211.62. The main line is at $559.23 of its
     $576.75; for the guard to approve both runs it has to be raised to what is
     committed at launch plus $211.62 ($770.85 as the ledger stands). That is the
     user's to set.
  4. **400 steps** is "the step count from the P6 recommendation": D-075 recommended
     keeping the plan and left any shortening of the 7B runs to the 7B smoke test. The
     smoke test gives no reason to shorten: both runs at 400 steps cost a third of the
     plan's figure. The 1.5B runs had flattened by about step 200 (O-081), so fewer
     steps might do (300 steps: $73.39 a run; 200: $50.60), but equal length keeps the
     fit and the comparison with 1.5B like for like. Recommendation: 400. The user's
     call.
  5. **Both approved before either starts.** The guard is run on both run files without
     recording; only if both worst cases together fit under the main line's cap and the
     total stays under $1,615 are the two launched, one after the other. If the second
     launch is refused or fails to start, the first is stopped
     (`scripts/modal_stop.py --app`).
  6. **The check at step 25, on both runs, while they run** (`scripts/modal_fetch.py`
     then `scripts/step_check.py <run_id> --through 25 --gpu H100 --cap-left ...`, about
     25 minutes and $8 into each run). Pass marks: (a) the precision is the condition's
     in vLLM and in the trainer (BF16 for C1, FP16 for C2), read from the run's log;
     (b) every required metric is logged at every step, none NaN; (c) the validations
     at steps 0 and 25 are saved in full and the checkpoint at step 25 is complete on
     the Volume; (d) no out-of-memory error, peak GPU memory under the H100's 79.6 GiB;
     (e) the speed and the projected bill fit the run's cap. Proposed rule: if (a) to
     (d) fail on a run, that run is stopped and reported, and the other goes on only if
     its own check passes; if only (e) fails, nothing is stopped and the user is told at
     once (item 7). The stop rule of D-084 runs in each container throughout.
  7. **What the 10% margin does not cover.** The speed is five steps on one host. At
     1.5B the same 400 steps took 2.97 to 4.30 h of container time (C1) and 3.00 to
     4.13 h (C2), and `q15b__c1__s0`'s second container ran about 15% slower a step
     than its first (30.1 s, then 34.6 s at the median; D-075). A 7B run 15% slower than
     the smoke test (49.1 s a step) would use its 5.49 h at about step 384: it then ends
     at its hour limit with its checkpoint of step 375 and needs a second approval of a
     few dollars to finish. A cap of the estimate plus 25% ($120.24 a run, $240.48 the
     batch) would cover that case. The table above is the 10% the user asked for; the
     wider cap is offered, not applied.
  8. **Storage.** A 7B checkpoint is 91.4 GB (O-082). A finished run keeps five
     (steps 100, 200, 300, 375 and 400; D-024): 457 GB a run, 914 GB for the two, on top
     of the smoke test's two (183 GB, still on the Volume). What Modal bills for Volume
     storage beyond its free allowance is not verified (D-060 used $0.09 a GiB-month as
     a guess). Q55.
- **Why:** the user asked for the table before any 7B launch, priced from a measured
  speed.
- **Alternatives considered:** pricing the runs with a margin for a slower host inside
  the estimate (the user asked for the smoke test's speed and a 10% cap, so the margin
  is shown beside it instead); stopping each run at step 25 for the check and resuming
  it (a restart of four H100s with a 91 GB checkpoint to load costs about 4 minutes,
  and the check reads the logs just as well while the run goes on); launching C1 alone
  first and C2 after its step 25 (safer for C2, but the prompt has both approved
  together, and C2 would start half an hour later on another host either way).
- **Revisit if:** step 25 of either run shows a speed more than 10% from 42.7 s; Modal's
  bills for the smoke launches differ from the formula's estimates by more than a
  dollar; the user changes the step count or the cap.

## D-089 — The 7B runs are approved and launched: C1 and C2 together, 400 steps, a cap of the estimate plus 25% a run; the main line's cap is $799.71; C2's step-25 check also covers FP16 on both sides, the loss scaler, non-finite values and gradient norms; both runs are re-projected at step 200

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Phase:** P10
- **Decision (the user's, answering Q55 (a) and (b)):** "Approved with a 25% cap per run
  (about $120.24 each). Launch C1 and C2 together. For C2's step-25 check, besides the
  usual checks, confirm FP16 is active on both the vLLM and trainer sides, the loss
  scaler is working (report its scale and any skipped steps), there are no inf or NaN in
  loss, gradients or log-probs, and gradient norms are in line with 1.5B C2. If anything
  fails, stop C2 only and report. Re-project both runs at step 200 as well."
- **What was done (Claude's, within that):**
  1. **Run files:** `configs/runs/q7b__c1__s0.yaml` and `q7b__c2__s0.yaml`, the runs of
     D-088's table (config hashes `145ec4589b4b` and `0b661368f551`, the ones O-083
     checked). `tests/test_runconfig.py` holds the files to that definition.
  2. **Cap.** `modal/budget.yaml` `total_cap_usd` goes from $576.75 to $799.71: the
     $559.23 the main line had committed, plus $240.48 (two runs at $96.19, plus 25%).
     The 7B plan row names the two run ids.
  3. **Approved together, then launched.** The guard was run on both files without
     recording (both passed; the two worst cases, $240.26, fit in the $240.48 left and
     the total stays under $1,615), then each was launched with `--gpu H100 --max-hours
     6.24 --max-usd 120.24 --sec-per-step 42.7`: approval `4fe7cd6b2c79`, app
     `ap-zpAPqYOHmzpVfiXlHrN1YK` (C1, 03:51 UTC) and approval `49cdd13b9799`, app
     `ap-yfFtbXCWSJM89rJFCZ7IO2` (C2, 03:52 UTC). Worst case $120.13 each. Committed
     after both: $799.49 on the main line, $1,032.58 of the credit.
  4. **Git state of the launches:** commit `cd37b86`, with the run files, the cap and
     the tests of this entry not yet committed (every grid run so far has recorded an
     uncommitted tree; the config hash is what pins a run's settings).
  5. **An evaluation job for the 7B runs is listed, not priced:** `p10_eval_q7b` in
     `configs/eval_jobs.yaml`, so that every grid run has a job (`tests/test_evals.py`).
     It is not approved and gets its own table (Q55 (d)).
  6. **The step-25 check, pass marks written before either run reached step 25.**
     Both runs: D-088 item 6, (a) to (e); (e) against the 25% cap. For C2 also:
     - (f) **FP16 on both sides.** vLLM: `dtype=torch.float16` in the log of each of the
       four engines. Trainer: `mixed_precision.param_dtype: fp16` over `model_dtype:
       fp32` in the config verl composed. And as a check that does not rest on a log
       line: C2's mean |log ratio| over steps 1 to 25 is at most a fifth of C1's at 7B
       (at 1.5B it was a tenth: 0.00097 against 0.0095); one side in another precision
       would put it at C1's level or above.
     - (g) **The loss scaler.** With `param_dtype: fp16` verl 0.9.1 creates a
       `ShardedGradScaler(growth_interval=400)` (D-033). verl logs neither its scale nor
       a skipped step, and does not save it in a checkpoint. What the logs do give: a
       step is skipped exactly when a gradient is non-finite, and the gradient norm verl
       logs is taken over those same gradients after unscaling, one optimizer step per
       training step; so the number of skipped steps is the number of steps with a
       non-finite `actor/grad_norm`. The scale is then known but not read: it starts at
       65,536 (torch's default), halves at each skipped step and doubles only after 400
       unskipped steps in a row, so it is 65,536 x 0.5^(skipped steps) up to step 399.
       Pass mark: no skipped step. Reported as derived, not as a reading (Q56).
     - (h) **No inf or NaN:** `actor/loss`, `actor/pg_loss`, `actor/grad_norm` and every
       `mismatch/*` and `rollout_corr/*` value finite at every step, and
       `mismatch/n_nonfinite` 0 (the log-probs of both engines, token by token).
     - (i) **Gradient norms in line with 1.5B C2.** At 1.5B, steps 1 to 25: C2's median
       0.084 to 0.086 over the three seeds, C1's 0.086 to 0.089 (C2 at 0.94 to 1.00 of
       C1), no step above 1.3 times its run's median. The norm grows with the model (7B
       C1 in the smoke test: 0.37), so "in line" is the same relation to C1: C2's median
       over steps 1 to 25 within 25% of 7B C1's over the same steps, and no step above 3
       times C2's median. The values are reported beside 1.5B C2's.
     If any of (a) to (i) fails for C2: C2 alone is stopped (`scripts/modal_stop.py
     --app ap-yfFtbXCWSJM89rJFCZ7IO2`) and reported; C1 goes on. If (a) to (d) fail for
     C1, C1 is stopped and reported (D-088 item 6).
  7. **Step 200:** `scripts/step_check.py <run_id> --through 200 --gpu H100 --cap-left
     ...` on both runs: speed, hours and bill so far, the projected bill at step 400
     against the $120.24 cap; and (g) to (i) again for C2 over steps 1 to 200.
- **Why:** the user's approval; the 25% covers a host up to a quarter slower than the
  smoke test's (D-088 item 7).
- **Alternatives considered:**
  - *Logging the scaler's scale from inside the trainer's worker before launching.* It
    needs a subclass or a patch of verl's worker, which for C1 to C4 is verl's own
    (D-008, D-009), in code no 7B smoke test has run. Not done without asking; the
    derived figure is exact as long as verl's code is what D-033 read. Q56.
  - *Waiting for a commit before launching.* The user said to launch; the run files are
    in the next commit.
- **Revisit if:** a step is skipped (the scale is then no longer its initial value, and
  a resume would reset it: verl does not checkpoint the scaler); either run projects
  above its cap at step 25 or step 200.

## D-090 — 7B C2 is resumed from its step-25 checkpoint under the same cap; the gradient-norm mark of D-089 was an untested threshold and is replaced for C2 by failure checks on reward, validation and entropy; the gradient norm is still watched and is reported at step 200

- **Date:** 2026-12-26
- **Phase:** P10
- **The user's words:** "Before resuming, compare 7B C2 with 7B C1 over steps 1–31:
  training reward, validation at step 25, entropy, mean response length and truncation
  rate, the share of groups with zero advantage (all 8 rewards equal), and the mismatch
  metrics. Then: if reward, validation and entropy show no collapse, resume C2 from its
  step-25 checkpoint under the same cap and log in DECISIONS.md that the gradient-norm
  mark was an untested threshold, replaced for C2 by those failure checks. Keep
  monitoring C2's gradient norm and report it at step 200. If anything does show
  collapse, keep it stopped and report."
- **Decision:**
  1. **The gradient-norm mark was an untested threshold.** D-089 item 6 (i) stopped C2
     if its median gradient norm over steps 1 to 25 was more than 25% away from C1's.
     Claude set that number from the 1.5B runs without testing it at 7B. It did not
     carry over: at 7B the logged norm is mostly the gradient of one embedding row
     (O-085), and the ratio it compares moves with how far each run has got. The mark is
     withdrawn for C2. Nothing in O-084 or O-085 is changed; the stop at step 31 stands
     as what happened.
  2. **What replaces it for C2:** failure checks on training reward, validation accuracy
     and entropy, read against C1 at the same steps and against C1 at like reward. No new
     number is set as a mark. Collapse means the reward falling, the validation accuracy
     falling below its step-0 value, or the entropy going to zero. If any of the three
     shows collapse, C2 is stopped and reported.
  3. **Still in force for C2:** the in-container stop rule of D-084 (a non-finite value,
     or reward below half its peak for 50 steps running); the cap; the other step-25
     marks of D-089, which C2 passed.
  4. **The comparison over steps 1 to 31 shows no collapse** (O-087): reward 0.46, 0.68,
     0.75 by window against C1's 0.45, 0.55, 0.66; validation 0.668 to 0.740 against
     C1's 0.676 to 0.734; entropy 0.156 over steps 21 to 31 and level there, where C1 is
     at 0.230 and still falling. So C2 is resumed.
  5. **The resume:** the same run file (`configs/runs/q7b__c2__s0.yaml`, not changed), so
     the run starts again from its step-25 checkpoint and runs steps 26 to 400. `--gpu
     H100 --max-hours 5.68 --max-usd 109.51`: the worst case, $109.37, is inside what is
     left of C2's cap ($120.24 less the $10.73 estimated for the stopped launch =
     $109.51). Approval `eca4b0c6c143`, app `ap-y85riDfLnrp3cKBXUS7kWO`, launched 06:43
     UTC from commit `3f1d761` with a clean tree.
  6. **The gradient norm:** watched through the run and reported at step 200 next to
     C1's at the same steps and at like reward and entropy. Reported, not a mark.
  7. **Not available:** the share of groups with zero advantage. No run of the study
     saved its training rollouts or logged rewards by group, so it cannot be read for
     steps 1 to 31 (O-087). Logging it would mean new code or a config field that every
     condition would need; nothing was changed.
- **Why:** the user's instruction. The mark compared two things that are not alike at 7B,
  and stopping a healthy run on it would cost the 7B comparison its second arm.
- **Alternatives considered:** keeping C2 stopped (loses C1 against C2 at 7B, which is
  what P10 is for); a one-batch gradient test in FP32, BF16 and FP16 on a GPU first (a
  few dollars and new code; the user chose the failure checks); adding a zero-advantage
  log before the resume (C2's steps 26 on would then run different code from C1 and from
  C2's first 31 steps).
- **What would make us revisit it:** collapse in C2's reward, validation or entropy; a
  non-finite value; C2's gradient norm at step 200 far outside C1's range at like reward
  and entropy together with a worse outcome; a need for the zero-advantage share in the
  paper (it would have to be logged in a new run).

## D-091 — C2's failure checks get numbers: entropy below 0.02 with reward falling over 25 steps, validation down by more than 0.05 between evals, truncation above 30%, or any NaN or inf; this replaces item 2 of D-090

- **Date:** 2026-12-26
- **Phase:** P10
- **The user's words:** "Resume 7B C2 from its step-25 checkpoint under the same cap. Log
  in DECISIONS.md that the gradient-norm mark was an untested threshold. It's replaced
  for C2 by failure checks: entropy below 0.02 with training reward falling over 25
  steps, validation dropping by more than 0.05 between evals, truncation above 30%, or
  any NaN or inf. Add an OBSERVATIONS.md entry with this table (C2 ahead on reward,
  entropy falling faster, lower gradient norm explained by more groups with zero
  advantage). Include the zero-advantage group share and the step-25 validation for
  both runs, which weren't in this table. Report both runs at step 200."
- **Decision:**
  1. **The gradient-norm mark of D-089 item 6 (i) was an untested threshold** (as in
     D-090 item 1). It is withdrawn for C2.
  2. **It is replaced for C2 by four failure checks.** D-090 item 2 set no number; these
     are the user's numbers and they replace that item:
     - (a) entropy below 0.02 with the training reward falling over 25 steps;
     - (b) validation accuracy dropping by more than 0.05 between evals;
     - (c) truncation above 30%;
     - (d) any NaN or inf.
  3. **How each is read** (Claude's reading where the words leave a choice):
     - (a) a step's `actor/entropy` below 0.02 and the mean `critic/score/mean` of the
       latest 25 steps below the mean of the 25 steps before them;
     - (b) strict validation accuracy at an eval more than 0.05 below the eval before it
       (evals are every 25 steps);
     - (c) a step's `response_length/clip_ratio` above 0.30;
     - (d) a non-finite value in any logged field of a step, or `mismatch/n_nonfinite`
       above 0.
  4. **A failed check stops C2 only and is reported,** as the user set for the step-25
     check in D-089 ("If anything fails, stop C2 only and report"). Claude carries that
     over here; the user's words above do not say it again.
  5. **How they are checked:** a watcher on the laptop fetches C2's logs every three
     minutes and runs the checks (a scratch script, not repo code:
     `/private/tmp/claude-501/s/283051238753/scratchpad/p10/c2_checks.py`). It reads
     only. The stop rule inside the container (D-084) is unchanged and still stops the
     run on a non-finite value or a reward below half its peak for 50 steps, whether or
     not the laptop is awake. If the laptop sleeps, checks (a) to (c) are late, not
     lost.
  6. **The resume was already done** under D-090 (06:43 UTC, approval `eca4b0c6c143`,
     app `ap-y85riDfLnrp3cKBXUS7kWO`, worst case $109.37 inside the $109.51 left of
     C2's cap). It was not launched a second time. It started from the step-25
     checkpoint: the resume validation at step 25 is 0.740, as before the stop, and
     steps 26 to 28 were logged from 06:50 UTC at about 35 s a step. FP16 is on both
     sides in the new launch (`rollout.dtype=float16`, trainer `param_dtype: fp16`,
     `reduce_dtype: fp32`); config hash `0b661368f551`, unchanged.
  7. **The checks pass so far:** C2 steps 1 to 31 and the new steps 26 to 28: lowest
     entropy 0.143, highest truncation 13.3%, validation 0.668 then 0.740, no
     non-finite value. On C1 through step 260, for information only (the checks are
     C2's): lowest entropy 0.105, highest truncation 12.5%, largest validation drop
     between evals 0.008, no non-finite value.
  8. **Both runs are reported at step 200:** C1's step 200 is in O-086; C2's is reported
     next to it when C2 gets there, with the gradient norm (D-090 item 6).
  9. **Not done: the zero-advantage group share.** It was never logged and cannot be
     recovered (O-087, O-088), so the observation records "more groups with zero
     advantage" as the proposed explanation of the lower gradient norm, not as a
     measured one.
- **Why:** the user's instruction. Numbers that mark real failure (no entropy left while
  the reward falls, a validation drop, runaway length, a non-finite value) do not depend
  on how the gradient norm is made up, which is what broke the first mark.
- **Alternatives considered:** the qualitative checks of D-090 item 2 (replaced: they
  left the judgement to Claude); putting the checks into the container's stop rule
  (needs a code change while both runs are going); applying them to C1 as stop marks
  (the user set them for C2; C1 keeps D-084).
- **What would make us revisit it:** a check firing on a run that is healthy by its
  reward and validation; a failure these four do not catch; the user reading (a), (b) or
  (c) differently from item 3.

## Open questions

- **Q1 (2026-11-25, P0) — Where is the git remote?** This directory is not a git
  repository yet and `REPO_URL` in `notebooks/colab_runner.ipynb` is a placeholder
  (`https://github.com/OWNER/mismatch-rl.git`). The notebook stops until it is set.
- **Q2 (2026-11-25, P0) — Does the Colab A100 runtime have NVIDIA driver >= 580?**
  torch 2.11.0's wheels are CUDA 13.0 builds, as are the vllm 0.24.0 and flash-attn wheels
  verl 0.9.1 uses. Colab's driver version could not be confirmed from outside a runtime. The
  notebook checks it before installing. If it is older, the options are: an older verl
  release built on CUDA 12, CUDA 12 builds of torch 2.11.0 and vllm 0.24.0 (flash-attn would
  need a source build), or moving the work off Colab. Each needs a decision entry.
- **Q3 (2026-11-25, P0) — What exactly is "FSDP BF16" in C1?** verl 0.9.1's FSDP engine
  defaults to fp32 master weights (`model_dtype: fp32`) with bf16 mixed precision in the
  forward pass, not bf16 weights. env_check's HF side currently loads bf16 weights. If C1
  means verl's default, the HF side of env_check should run fp32 weights under bf16
  autocast to mirror the trainer. Conditions must not change meaning, so this needs an
  explicit answer before configs/conditions/ is written.
- **Q4 (2026-11-25, P0) — Which verl extras does a GRPO run actually need?** Only
  `verl==0.9.1` and its core dependencies are installed. verl's `verl-core` and `fsdp`
  extras add TransferQueue, liger-kernel, cupy-cuda13x, trl and others. The P1 smoke test
  will show whether any are required; adding one before the first real run is a pin
  addition (new decision entry), not an upgrade.
- **Q3 answered (2026-11-25):** verl's default: fp32 master weights with bf16 mixed
  precision. Recorded as D-005; env_check's HF side was changed to match.
- **Q2 answered (2026-11-25):** yes for the L4 runtime: driver 580.82.07, CUDA 13.0
  (OBSERVATIONS O-003). The A100 runtime could not be allocated to confirm (O-006).
- **Q5 (2026-11-25, P0) — Should the compiler toolchain behind vLLM's sampling kernels be
  pinned or at least recorded?** flashinfer compiles its sampling module on the VM at
  engine start, with the Colab image's nvcc (cuda_13.0.r13.0) and gcc (13.3.0). Neither is
  pinned by `requirements.lock` or written to `env_report.json` (OBSERVATIONS O-004).
  Options: record nvcc/gcc versions in every run's metadata; add verl's prebuilt
  `flashinfer-jit-cache` wheel to the pinned set; or turn vLLM's flashinfer sampler off.
  The last two change the stack and need a decision entry before any real run.
- **Q2 fully answered (2026-11-25):** the A100 runtime has the same image and driver
  (580.82.07, CUDA 13.0); the pinned stack installed and ran there (OBSERVATIONS O-007).
- **Q4 answered (2026-11-25):** TransferQueue is required; nothing else from verl's extras
  has been needed so far. Recorded as D-010.
- **Q6 (2026-11-25, P1) — What are the study's GRPO hyperparameters?** `configs/base.yaml`
  holds provisional values picked for the smoke test (D-011): batch 64 x 8, lr 1e-6, no KL
  term, one update per step, response length 1024, GSM8K with verl's reward. Batch size,
  learning rate, KL term, response length, task(s) and the number of steps for the real
  runs all need a decision before the first full run; changing them later invalidates runs.
- **Q7 (2026-11-25, P1) — Should study runs use `rollout.full_determinism: true`?** Without
  it the same seed does not reproduce a run, and greedy validation of identical weights
  varies by a problem or two (OBSERVATIONS O-011). With it verl seeds every request and
  sets `VLLM_BATCH_INVARIANT=1`, which changes how vLLM computes and may change the
  mismatch itself. It would have to be either a setting shared by all conditions or
  something the study measures on purpose.
- **Q8 (2026-11-25, P1) — Where should wandb runs go?** The smoke test logged to wandb
  offline because the VM had no `WANDB_API_KEY`; the offline run is in
  `results/raw/p1_smoke_c1_qwen05b_gsm8k_s0/wandb/` and can be uploaded with `wandb sync`.
  For real runs the key has to reach the runtime (a Colab secret named `WANDB_API_KEY`
  already works in the notebook), and the entity/project should be confirmed
  (`trainer.project_name` is `mismatch-rl`).
- **Q6 answered (2026-11-25):** the user set the 0.5B hyperparameters; recorded as D-013.
  They are frozen once the 100-step C1 seed-0 check passes and the user approves.
- **Q7 answered (2026-11-25):** `full_determinism` off for all grid runs, 3 seeds per
  condition, noise floor from the seed-to-seed spread. Recorded as D-014.
- **Q8 answered (2026-11-25):** private project `train-inference-mismatch` under the
  user's personal entity; key from `.env` locally and from platform secrets elsewhere.
  Recorded as D-015.
- **Q9 (2026-11-25, P1) — What exactly are the fitted A and tau?** D-014 measures the noise
  floor as the seed-to-seed spread of "the fitted A and tau". Claude's reading, not yet
  confirmed: a saturating fit of the reward curve, reward(t) = A * (1 - exp(-t / tau))
  (plus the starting reward), with A the plateau and tau the time constant. Needed before
  the analysis code is written: the functional form, whether it is fitted to training
  reward or validation accuracy, and whether the 10 warmup steps are part of the fit.
- **Q10 (2026-11-25, P1) — Which GPU type do the grid runs use?** P0 found that the same
  engine gives different numbers on an A100 and an L4, by about as much as the
  vLLM-vs-HF gap (O-007), so mixing GPU types inside the grid would confound conditions
  with hardware. Colab does not always have an A100 (O-006, O-012). Options: one GPU type
  for the whole grid and wait for it; whatever arrives, with GPU type recorded and treated
  as a nuisance factor; or L4 throughout because it is the one that can be had.
- **Q11 (2026-11-25, P1) — Is the trainer's own pass-to-pass gap small enough to ignore?**
  The design goal is that rollout-vs-trainer mismatch is the only off-policy source
  (D-013). The trainer's no-gradient pass and its update pass disagree slightly on the
  same weights, enough for the PPO clip to act on about 4 tokens in 10,000 (D-016, O-013).
  Options: accept it and report `actor/pg_clipfrac` and `actor/ppo_kl` per condition;
  measure it per token like the main mismatch (a second set of metrics from the update
  pass); or remove it by making the two passes batch identically. Not blocking the
  100-step check.
- **Q12 (2026-11-25, P1) — If Colab keeps refusing GPUs, may single-GPU grid runs go to Modal?**
  D-017 allows one run as an exception. The 0.5B grid is single-GPU (Colab by CLAUDE.md).
  If it moves, CLAUDE.md's Modal rule and the $30 cap both need changing, and Q10 (one GPU
  type for the whole grid) has to be settled first, because Modal can supply an A100 on
  demand and Colab often cannot.
- **Hyperparameter freeze (2026-11-26):** the user approved freezing `configs/base.yaml`
  after the 100-step check. Recorded as D-018. This closes the condition left open in
  "Q6 answered".
- **Q10 answered (2026-11-26):** grid runs on A100 (80GB; 40GB only if the 80GB is
  unavailable), L4 for smoke tests and evaluation only, the launcher refuses anything
  else unless the run sets `allow_gpu`, and C3 is compared only with a matched C1
  baseline on H100 (`q05b__c1h100__s{0,1,2}`). Recorded as D-019.
- **Q12 answered (2026-11-26):** yes, as a fallback: after 24 hours without a Colab A100
  or with the Colab quota exhausted, with the user's approval per batch, on Modal
  A100-80GB, under a separate $150 cap. Recorded as D-020.
- **Q9 answered (2026-11-26):** R(t) = A - (A - R0) * exp(-t / tau) fitted per seed to
  greedy validation accuracy, R0 fixed to step 0; report A and t90 = tau * ln(10);
  hierarchical bootstrap; Holm-corrected comparisons. Pre-registered as D-021. Claude's
  earlier reading in Q9 (a fit of the reward curve) is superseded.
- **Q11 (still open), note of 2026-11-26:** D-019 puts the grid on A100s, where the
  trainer's two passes agreed exactly in the one run so far (O-017). The question remains
  for the H100 runs, and for whether the A100 result holds on Colab's platform.
- **Q13 (2026-11-26, P1) — Four details of the pre-registered analysis (D-021) are not
  fixed.** They should be settled before the grid is complete, since they are choices
  that could otherwise be made after seeing the data. What `src/mismatch_rl/fit.py` does
  today, each open to change:
  (a) *Power-law form.* R(t) = A - (A - R0) * (1 + t)^(-b), b > 0: starts at R0, two free
  parameters like the exponential, AIC = n ln(RSS/n) + 2k with k = 2. The alternative
  (1 + t/tau)^(-b) has a third parameter.
  (b) *Comparison statistic.* The difference between two conditions' mean A (and mean
  t90), each condition bootstrapped independently; 95% percentile interval of the
  difference; two-sided p-value = twice the smaller share of the bootstrap differences on
  either side of zero. Alternatives: resample the same validation problems for both
  conditions (paired on problems), or a permutation test over seeds.
  (c) *Holm family.* Not decided in code: `fit.holm` corrects whatever list it is given.
  Either the four comparisons separately for A and for t90, or all eight together.
  (d) *Condition-level estimate.* The mean over seeds of the per-seed fitted A and t90.
- **Q14 (2026-11-26, P1) — Is an A100 40GB the same hardware as an A100 80GB for this
  study, and which one will the Colab grid actually get?** D-019 asks for the 80GB and
  allows the 40GB when the 80GB is unavailable. The only Colab A100 seen so far is an
  A100-SXM4-40GB (`results/env_report.json`, O-007), and Colab does not let a notebook
  choose the memory size, so the Colab grid may be 40GB throughout while D-020's fallback
  runs are 80GB "to keep hardware identical". The two are the same GPU generation and
  should run the same kernels, but that has not been measured here. Options: accept both
  as "A100" and report the type per run (what the launcher does now); require one size
  and treat the other as a refusal; or settle it with a short same-seed C1 run on each.
  This also decides what "A100 80GB" means for P2's first run if Colab hands out a 40GB.
- **Q15 (2026-11-26, P1) — Run ids and phase of the grid runs.** D-019 names the baseline
  runs `q05b__c1h100__s{0,1,2}`. Assumed, not confirmed: grid runs follow the same
  pattern (`q05b__c1__s0` for C1 seed 0, and so on) with `purpose: grid`. A run YAML also
  needs a `phase`; which phase holds C3 and its H100 baseline has not been stated, so
  those three YAMLs are not written yet.
- **Q16 (2026-11-26, P1) — The main Modal line cannot pay for the H100 runs.** The main
  line has $27.65 left of $30 (D-017). An H100 container costs about $4.46 an hour at the
  prices on file. C3 and its baseline are six 300-step runs; the A100 took 26.7 s a step
  (O-015), so each is roughly 1.5 to 2.5 hours and $7 to $11, about $40 to $65 in all, and
  each approval reserves its worst case until settled. The cap needs raising, or a
  separate line for the H100 work, before those runs are launched. Not blocking P2.
- **Q17 (2026-11-27, P2) — Does the P2 spec's math-verify reward replace the frozen GSM8K
  reward?** The P2 spec asks for "math-verify on the final answer; 1 for correct, 0
  otherwise". The frozen setup (D-018) and the 100-step check it rests on (O-015) use
  verl's built-in GSM8K scorer, which needs the literal pattern `#### <number>` and
  compares strings (so `#### 18.00` or `#### $18` score 0). Under it the untrained model
  scored 0.000 at step 0, so much of the check's rise was the model learning to write
  `####`. Changing the scorer changes the training signal, which D-018 says needs the
  user's explicit approval and a new entry. Options: math-verify on the text after the
  last `####` (format still required, only the comparison changes); math-verify on the
  last answer anywhere in the response (format not required; step-0 accuracy would be far
  above 0); keep the frozen scorer. `math-verify==0.9.0` is already pinned, so no package
  changes in any case.
- **Q18 (2026-11-27, P2) — Is the P2 300-step run one of the grid runs?** P2 kills the run
  mid-way and resumes it (spec item 5). If the run is also the grid's C1 seed 0
  (`q05b__c1__s0`), the forced interruption becomes part of a run the analysis uses; if
  it is not, the grid needs one more 300-step run later.
- **Q17 answered (2026-11-27):** math-verify on the text after the last `####` for the
  training reward; validation logs `val_acc_strict` and `val_acc_flex`; the 100-step
  check is re-run before P2. Recorded as D-022; the primary metric of the fit becomes
  `val_acc_flex` (D-023).
- **Q18 answered (2026-11-27):** the P2 300-step run stays outside the grid
  (`p2_c1_qwen05b_gsm8k_s0`).
- **Q19 (2026-11-27, P2) — Does the re-check pass "stable and rising", given that
  val_acc_flex barely moves?** The user asked for the freeze to be re-confirmed only if
  the 100-step re-check is "still stable and rising" (Q17 answer). It is stable, and it
  matches the P1 check (O-015). Training reward rises 0.04 to 0.63 and val_acc_strict
  0.004 to 0.502. But the primary metric (D-023), val_acc_flex, goes 0.470 to 0.504:
  +0.034, McNemar p = 0.17 on the same 500 problems (O-022), so not distinguishable from
  no gain at 100 steps. Options: (a) count it as passing and re-confirm the freeze, then
  look at flex over the 300-step P2 run; (b) do not re-confirm, and treat a flat flex
  metric as a problem for the pre-registered fit to solve before P2 (for example a
  harder task, a larger model, more steps or a higher learning rate, each needing a new
  entry); (c) run P2's 300 steps first as a diagnostic, without re-confirming, and
  decide the freeze from flex at step 300.
- **Q19 answered (2026-12-01):** run the 300-step P2 run first as a diagnostic, without
  re-confirming the freeze; decide it from val_acc_flex at step 300. Recorded as D-028.
- **Q20 (2026-12-01, P2) — How to complete step 300 of p2_c1_qwen05b_gsm8k_s0?** The run
  finished on Modal, but its last Volume commit was lost (O-023). On the Volume:
  checkpoints through step 300, metrics through step 299, validation dumps through step
  275. Step 300's row and its validation exist only in the console log, and copying them
  in would be editing results by hand. Options: (a) move `global_step_300` aside on the
  Volume, set `latest_checkpointed_iteration.txt` back to 275 and relaunch, so steps
  276-300 run again and are logged by the code (about 0.45 h, about $1.40; worst case
  1.0 h, $3.01; a third resume test); (b) accept the run as it is: 299 steps, last
  validation at 275, so it fails the "every metric at every step" rule by one step.
- **Q21 (2026-12-01, P2) — Re-confirm the freeze of configs/base.yaml (D-028)?** D-028
  left the freeze to val_acc_flex at step 300. Flex rose 0.460 to 0.594 by step 275
  (+0.128, McNemar p = 9.5e-8), and to 0.568 at step 300 (console only). Training was
  stable throughout. If confirmed, a new entry re-freezes base.yaml as changed by D-022
  to D-025.
- **Q22 (2026-12-01, P2) — 300 steps do not reach the flex plateau.** The diagnostic fit
  of D-021's model to this one run puts flex's plateau at 0.68 with t90 = 676 steps: at
  step 300 the curve has covered about 64% of its gain and is flagged unsaturated. Then A
  is mostly extrapolated, and t90 lies beyond the data for every condition. Options:
  longer runs (for example 600 to 700 steps: about 6 to 7 A100-hours each, about twice
  the grid's cost); keep 300 steps and pre-register that A is extrapolated (wider
  intervals); or a different learning rate or task, both of which change frozen
  hyperparameters. One seed only, so the plateau estimate itself is uncertain.
- **Q20 answered (2026-12-01):** re-run steps 276-300. `global_step_300` was copied to
  `results/raw/p2_c1_qwen05b_gsm8k_s0/set_aside_lost_commit/` on the Volume (same files
  and sizes), removed from `checkpoints/`, and `latest_checkpointed_iteration.txt` set
  back to 275. Launch 4 resumes from there (O-024).
- **Q21 answered (2026-12-01):** re-confirmed. Recorded as D-030.
- **Q22 deferred (2026-12-01):** the user will decide the grid's run length later,
  before any grid run starts. P2 closes with 300 steps.
- **Q23 (2026-12-01, P3) — Is C2's "FSDP FP16" fp16 in the forward pass over fp32 master
  weights?** D-005 left this to be confirmed when the condition files were written.
  `c2.yaml` uses fp32 masters with fp16 parameters and autocast (D-033), the direct
  counterpart of C1. The other reading, fp16 master weights, would lose most AdamW
  updates at lr 1e-6. Assumed, not confirmed.
- **Q24 (2026-12-01, P3) — Is C4's importance weight per token or per sequence?**
  `c4.yaml` uses per-token weights capped at 2 (D-035), the usual meaning of truncated
  importance sampling for this mismatch. Per-sequence weights are one config value away
  (`rollout_is: sequence`). Assumed, not confirmed.
- **Q25 (2026-12-01, P3) — Is C3's "FP8 rollouts" weights and activations, or weights
  only?** verl 0.9.1's `quantization: fp8` quantises linear-layer weights and, on the fly,
  their input activations (D-034). CLAUDE.md says "vLLM FP8 rollouts"; the P3 spec says
  "FP8 weights for rollouts". Weight-only FP8 is not a switch verl offers and would need
  custom vLLM code. Not blocking: C3 is not run in this phase.
- **Q26 (2026-12-02, P3) — What should C0 be, now that HF sampling in bf16 has the same
  mismatch as C1 (D-036)?** Options:
  (a) **C0 in fp32 on both sides**: the trainer's forward pass and the sampler without
  autocast, fp32 parameters. Measured agreement 2e-6 per token (O-028), about 8,000
  times below C1, so it is a real no-mismatch reference and the order becomes
  C0 < C2 < C1. It needs only fields that are already condition fields
  (`mixed_precision.param_dtype`, `rollout.dtype`). Cost: C0 then differs from C1 in
  trainer precision as well as in engine, so a C0-vs-C1 difference cannot be split
  between "no mismatch" and "fp32 gradients"; and fp32 is slower and uses more memory
  (not measured; C0 in bf16 already takes 202 s per step on an L4 and 19.7 GB).
  (b) **Keep C0 as built (bf16) and change what it is for**: an engine control showing
  that swapping vLLM for the trainer's own model leaves the mismatch unchanged. Then the
  study has no no-mismatch reference, and the expected order is C2 < C0 = C1.
  (c) **Both**: (a) as C0 and the bf16 version as an extra condition. One more condition
  in the grid, which is a change to CLAUDE.md's condition list.
  (d) **Make the bf16 gap zero by definition** with verl's `bypass_mode` (the trainer
  reuses the rollout's log-probs). Rejected in D-032 for a reason that still holds: the
  tokens are still drawn from a distribution 0.015 away from the trainer's; only the
  measurement goes to zero.
  My recommendation is (a), with the confound written into the pre-registration; (c) if
  the budget allows the extra condition. Not decided. Also open with it: whether to
  repeat the four smoke tests on an A100 before the grid (O-017: the trainer's two
  passes agreed exactly on the A100 and not on the L4, so levels may differ there).
- **Q26 answered (2026-12-07):** option (a), C0 in fp32 on both sides. Recorded as D-037.
  The sub-question (repeat the smoke tests on an A100 before the grid) stays open.
- **Q27 (2026-12-07, P3) — fp32 C0 cannot run with verl's default attention; approve
  two more condition fields and a change to the frozen base.yaml?** Asked and answered
  the same day: approved ("Approve both changes"). Recorded as D-038.
- **Q28 (2026-12-07, P3) — fp32 C0 does not fit an A100-40GB at the shared micro-batch
  sizes; shrink them for all conditions, for C0 only, or give up fp32?** Asked and
  answered the same day: lower for all conditions. Recorded as D-039.
- **Q26, sub-question answered (2026-12-07):** the smoke tests were repeated on an A100
  for C0, C1 and C2 (O-030, O-033). Levels are the same as on the L4 (C1 0.0148 to
  0.0150, C2 0.0019). C4 was not repeated; see D-040.
- **Q29 (2026-12-07, P3) — The grid as now configured costs more than the Colab balance;
  what should change?** Measured on an A100-40GB (O-033): C1 and C2 take 55 and 53 s per
  step with the halved micro-batches against 39 and 37 s before (+40%), while using 11
  of 40 GiB; fp32 C0 takes 212 s per step. Estimated from these 20-step runs: about
  4.5 A100-hours per 300-step run of C1, C2 or C4 (3.3 before) and about 18 for C0. For
  three seeds on Colab that is about 41 hours for C1, C2 and C4 plus 54 hours for C0:
  roughly 910 compute units at 9.59 per hour, against a balance of 671. Options:
  (a) keep D-039 as it is and buy compute units;
  (b) make the two micro-batch sizes condition fields, half for C0 and the old sizes
  for C1 to C4 (the option not chosen in Q28): saves about 11 A100-hours, puts a
  memory setting into the condition files, and the loss is unchanged either way (D-039);
  (c) keep one size for all but lower C0's memory another way (verl's chunked entropy
  in the scoring pass), which needs testing and is another shared setting;
  (d) run C0 with fewer seeds or fewer steps, which changes the pre-registered design.
  Also to decide with it: whether C0 grid runs are restricted to 80 GB cards (D-040).
  Not decided; D-029's 3.0 A100-hours per run no longer holds for the current config.
- **Q29, first part answered (2026-12-16):** option (b), the micro-batch sizes as
  condition fields, half for C0 only. Recorded as D-041. Still open: how to pay for C0
  (buy compute units, or fewer seeds or steps), and whether C0 grid runs are restricted
  to 80 GB cards.
- **Q30 (2026-12-16, P4) — C1 and C2 of the grid run on Modal (D-046); where do C4 and
  C0 run?** C4 is compared with C1, so the same platform would keep that comparison
  clean: three C4 runs on Modal are about $20 to $30 more, which the fallback line can
  carry after this batch, but each batch needs the user's approval and CLAUDE.md's
  fallback rule assumes Colab is tried first. C0 on Modal does not fit: about 18
  A100-hours per run on the Colab measurement (O-033), about $160 for three seeds,
  against a $150 cap of which at least $36 goes to this batch; the C0 measurement on
  Modal (D-043) will give the real number. Also still open from Q29: how to pay for C0,
  and whether C0 is restricted to 80 GB cards. Not decided.
- **Q30, first part answered (2026-12-16):** C4 runs on Modal after C1 and C2 ("C4 on
  Modal"). Recorded as D-047. Still open: where C0 runs and how it is paid for (the
  estimates are in O-039), and whether C0 is restricted to 80 GB cards.
- **Q31 (2026-12-17, P4) — At a step a run resumed from, which validation stands?** A
  resumed launch validates again from the checkpoint it loads. For q05b__c2__s0 at step
  250 the two launches gave flex 0.570 and 0.562 (O-043). Today `metrics.jsonl` keeps
  the first launch's numbers and `validation/250.jsonl` the second launch's per-problem
  answers, so the two files disagree at that step. Options: (a) keep the first launch's
  record and stop the resumed launch from overwriting the per-problem file; (b) take the
  resumed launch's values for both; (c) keep both, marked by launch. No file has been
  changed. It matters for any per-problem comparison at that step, and the size of the
  difference (4 of 500 problems) is itself a measure of validation noise. Not decided.
- **Q30, second part answered (2026-12-17):** C0 runs on Modal ("run on modal"), as
  batch F6. Recorded as D-050. On Modal's fallback line the card is the A100-80GB, so the
  80 GB question does not arise there. Still open: how the second and third seeds are
  paid for (Q32).
- **Q32 (2026-12-17, P4) — What is the fallback cap for the C0 batch?** The line has
  $79.23 committed of $150. Seed 0 of C0 is running with $48.11 reserved, which leaves
  $22.66; seeds 1 and 2 need $48.11 each at a 16-hour cap ($38 to $45 each expected,
  O-039). All three fit by reservation under a cap of $225, with $1.44 to spare; $250
  leaves room for one relaunch after a cancellation or a slow host. Other ways out:
  seeds 1 and 2 on Colab (about 144 compute units each of the 670.72 balance, if an A100
  is assigned), or fewer C0 seeds, which changes the pre-registered design. A change of
  cap is also a change to the sentence in CLAUDE.md that names $150. Not decided.
- **Q32, answered (2026-12-17):** the cap is $250 ("Raise to $250"). Recorded as D-051.
- **Q31, answered (2026-12-17):** the first launch's validation stands; the resumed
  launch's goes to `results/resume_checks.parquet`. Recorded as D-052.
- **Q33 (2026-12-17, P4) — Five validation steps have the accuracy of the original launch
  but the per-problem answers of a later one. What should a per-problem analysis do
  there?** Before D-052 a resumed launch overwrote `validation/<step>.jsonl`. This
  happened at p2_c1_qwen05b_gsm8k_s0 steps 50 and 275, q05b__c2__s0 step 250, and step 0
  of q05b__c4__s1 and q05b__c4__s2; the original launches' per-problem answers are gone
  (the Volume held one file per step). The summary keeps the original accuracies under
  D-052, so at those five steps the two differ by 4 to 6 problems. The bootstrap of D-021
  resamples validation problems. Options: (a) leave those steps out of per-problem
  analyses; (b) use the later launch's per-problem answers there and say so; (c) for
  those five steps only, let the later launch's accuracy stand too, so that row and file
  agree. No grid step other than these is affected, and runs launched from now on keep
  both files. Not decided.
- **Q34 (2026-12-17, P4) — Is 0.01 the right size for the flag?** The five checks so far
  differ by 0.008, 0.010, 0.010, 0.012 and 0.012. The two above 0.01 are at step 0, where
  no checkpoint is involved: the same pretrained weights, validated in two launches,
  differed by six problems. So a flag at 0.01 will fire on validation noise about as
  often as not for vLLM conditions. Whether C0's validation (HF `generate`, fp32) repeats
  more closely is not known yet. Nothing changes until the user says so. Not decided.
- **Q35 (2026-12-18, P4) — The flex extractor misreads answers in two grid runs. Does
  val_acc_flex stay the primary metric as it is?** D-023 made `val_acc_flex` (math-verify
  on the last answer anywhere in the response) primary and said to revisit "if the flex
  extractor turns out to misread answers often enough to bias the curve". In
  q05b__c0__s0 the model writes a sentence after its `#### <answer>` line that ends on
  another number from the problem; flex reads that number. Strict is right and flex
  wrong on 107 of 6,000 validation answers (steps 25 to 300), 24 of 500 at step 175,
  where flex is 0.502 and strict 0.550; at step 300 it is 6 of 500 (0.538 against 0.550).
  q05b__c2__s1 has 45 such answers (0.038 at step 100, 0.004 at step 300); the other nine
  finished runs have 4 to 13, and 6 to 35 the other way (O-051). The fit of D-021 uses
  the whole curve, so A and t90 of these two runs would be pulled by it. Options: (a)
  keep flex as defined and report strict alongside, as D-023 already says, noting the
  two runs; (b) change the flex extractor to prefer the `####` line when there is one
  and fall back to the last number otherwise, recomputed for every run from the saved
  responses (a change to a pre-registered metric after seeing data, to be labelled as
  such); (c) make strict primary. Nothing is changed and no comparison is drawn until
  the user decides. Not decided.
- **Q34, more data (2026-12-18):** every repeat under C0 has been exact: step 0 in all
  launches of the three seeds and the three checkpoint resumes so far (steps 25 and 100
  of q05b__c0__s1, step 275 of q05b__c0__s0; O-049 to O-051). The repeats that differ are
  all vLLM conditions. Still not decided.
- **Q33, more steps (2026-12-18):** the C0 runs' preemption restarts ran the code from
  before D-052 and overwrote `validation/<step>.jsonl` at step 0 of q05b__c0__s0 and at
  steps 25 and 100 of q05b__c0__s1 and step 275 of q05b__c0__s0, with identical
  accuracies (O-050, O-051). Whether the per-problem answers are identical too cannot be
  checked, the originals being gone. Still not decided.
- **Q35, answered (2026-12-18):** the user: "Fix the extractor", under six rules: (0)
  first confirm the validation generations (full text) are saved for every validation
  step of all 12 runs, and stop if any are missing; (1) a labeled set built blind to
  condition, 200 responses where flex and strict disagree plus 100 random others from
  all runs, 20 shown to the user; (2) fix flex against D-023's definition (math-verify
  on the last answer anywhere in the response), every real failure pattern as a unit
  test, accuracy on the labeled set before and after; (3) re-grade all 12 runs at every
  validation step, old values kept as `val_acc_flex_v1`, new ones as `val_acc_flex`,
  strict unchanged; (4) log the bug, that it was found after seeing results, why the fix
  is not outcome-driven, and before/after accuracy here, and per-step effects by run and
  condition in OBSERVATIONS.md; (5) the appendix reports v1 against fixed flex for all
  runs, no fit of A or t90 yet, only the summary and the twelve-run figure rebuilt. The
  decision entry is written when the fix is made. Stopped at rule 0: see Q36.
- **Q36 (2026-12-18, P4) — Rule 0 of the extractor fix: the generations behind three
  standing validations are not saved. What should the re-grade use there?** Checked: all
  156 files (12 runs x 13 validation steps) exist, each with 500 responses in full text
  (78,000 responses, 6 to 4,830 characters, none empty, one reference answer each, the
  same 500 problems in every file). But at three (run, step) pairs the file holds a later
  launch's generations, not the ones the standing accuracy was computed from (Q33):
  q05b__c2__s0 step 250 (standing 0.570 flex / 0.572 strict; file 0.562 / 0.564),
  q05b__c4__s1 step 0 (0.472 / 0.004; file 0.484 / 0.002) and q05b__c4__s2 step 0
  (0.462 / 0.002; file 0.474 / 0.004). The original launches' text is gone. At five more
  pairs the file is also a later launch's but scores exactly the standing value, flex
  and strict (q05b__c0__s0 steps 0 and 275, q05b__c0__s1 steps 25 and 100, q05b__c0__s2
  step 0); whether the text is identical cannot be checked. Options for the three pairs:
  (a) the later launch's file stands there for strict, `val_acc_flex_v1` and the fixed
  `val_acc_flex` alike, so that all three numbers of a row come from one set of
  generations (Q33's option c; it changes three standing rows of the summary and
  amends D-052 for them); (b) keep the standing strict and v1, and leave the fixed
  flex empty at those three rows (two of them are step 0, which the fit of D-021 uses
  as R0); (c) keep the standing values and add to them the change the fix makes on the
  later launch's file. Nothing is changed until the user decides. Not decided.
- **Q36, answered (2026-12-18):** later launch stands, conditionally on its strict
  accuracy being within 0.01 of the standing one; all three run-steps pass. Recorded as
  D-055, comparisons in O-053.
- **Q33, answered by D-055 (2026-12-18):** at the grid steps whose per-problem file is a
  later launch's, that file is used for the fixed flex if it passes D-055's strict
  comparison, the rows are marked `val_text_source = resumed`, strict and v1 stay the
  standing values, and the fit is also run without the three differing points. The two
  P2 steps of Q33 (p2_c1_qwen05b_gsm8k_s0, steps 50 and 275) are not grid runs; the same
  rule is applied to them by the same code.
- **Q35, resolved by D-056 (2026-12-18):** the flex extractor is fixed to read the last
  marked answer, checked against labels made blind (216 to 297 of 300; held out, 75 to
  98 of 100), and every run is re-graded from its saved text. `val_acc_flex` is the
  fixed value, `val_acc_flex_v1` the first extractor's, strict is unchanged, and no fit
  has been made. Effects per run and step are in O-054.
- **Spot check of D-056, answered (2026-12-19):** the user: all 20 labels are right; one
  rule made explicit for responses that hit the token limit. Recorded as D-057.
- **Q37 (2026-12-19, P4) — A response that hit the token limit and never marks an answer
  is still handed whole to math-verify. Should it be?** D-057's rule drops the cut-off
  last line and then extracts as before. For a response with a marked answer that is
  what was wanted. For one with none, math-verify reads the last number in what is
  left, and after the cut-off line is dropped that is more often a clean number from the
  middle of an unfinished derivation. In the grid 729 of the 1,132 responses that hit
  the limit mark no answer; flex credits 15 of them with the rule and credited 8
  without it (strict 0, v1 8). Of the 11 that changed, 9 are newly credited, none of
  which states a final answer, and 2 lost a credit they should not have had (O-055).
  The labels have eight such items: four are right and credited (the answer is stated
  as "#### Final Answer: Ahito ran 16 miles.", which is not a marked number, and the
  response then starts over), three are wrong and not credited, one is wrong and
  credited (L107). Options: (a) leave it as D-057 has it; (b) for a response that hit
  the limit and marks no answer, give math-verify the whole text including the cut-off
  line, as D-056 did (8 credited instead of 15; H055 becomes a miss again; this reads
  the rule as applying to marked answers only); (c) score such a response 0 unless a
  `####` or "answer" marker appears anywhere in it (gets L107 and the nine right; needs
  checking against the four that are right). The size of it: at most two responses of
  500 at any run-step, 0.002 to 0.004 of accuracy. Not decided; (a) is in force.
- **Q37, more data (2026-12-19):** option (c) counted on the grid, read one by one and
  not blind. Of the 729 responses that hit the limit and mark no answer, 672 have no
  `####` or "answer" marker anywhere in what is left after the cut-off line; flex
  credits 10 of them and none states a final answer (givens restated, intermediate
  results, an equation's right-hand side; L107 is one). The other 57 have a marker
  followed by words; flex credits 5: four are the right answers of the labels' kind
  ("#### Final Answer: Ahito ran 16 miles.", then the response starts over) and one is
  the list number of "5. **Final answer:**". So (c) would take away 10 credits that are
  not answers and keep the 4 that are, with one wrong credit left. Still not decided.
- **Q37, resolved by D-058 (2026-12-19):** the user: "Score it 0." A response that hit
  the token limit and marks no answer scores 0 under flex; a response marks an answer
  if it contains `####`, `\boxed{`, "answer is" or "answer:", or "Output:". 672 grid
  responses fall under the rule, 10 of which had been credited (O-056).
- **Q38 (2026-12-19, P5) — The playbook is not in the repository.** The P5 message
  refers to "the P5 spec in the playbook" and to the order of cuts in its "Compute
  rules". Neither has been pasted into a session and no file in the repository holds
  them; each earlier phase's spec arrived pasted in the message that started it. The
  audit of D-059 is therefore against the six items the message names. Needed from the
  user: the P5 section, the "Compute rules" section, and what the 1.5B grid and the two
  7B runs are (conditions, seeds, steps, number of GPUs each). Until then no cut is
  proposed: any order would be Claude's, not the playbook's.
- **Q39 (2026-12-19, P5) — How much Modal credit is left?** The CLI reports what was
  used, not what remains: credits applied were $151.95 in September, $84.20 in October,
  $13.51 in November and $211.59 in December so far, $461.25 in all, of which this
  project's apps are $216.08 (O-057). The balance is on the dashboard, which needs the
  user's sign-in.
- **Q40 (2026-12-19, P5) — The main line's cap is $30 and $27.61 of it is left; the six
  0.5B runs on the H100 do not fit.** At $4.80 an hour, C3 x 3 and C1-H100 x 3 are
  expected at $38 to $65 together (1.3 to 2.5 hours a run, a guess until the smoke test
  gives the H100's speed) and reserve $86.40 if each is launched with 3 hours. The
  20-step smoke test alone fits ($4.80 reserved). A new cap needs the user's figure and
  a decision entry, as D-051 was for the fallback line.
- **Q41 (2026-12-19, P5) — A 20-step run has no checkpoint part of the way through, so
  stopping it mid-way shows a restart, not a resume.** `configs/base.yaml` is frozen
  with a checkpoint every 25 steps (CLAUDE.md), and verl also saves at the last step: a
  20-step run saves once, at step 20. Stopped at step 10, the replacement container
  starts again from step 0. That does test that Modal replaces the container and that
  the hours and the ledger come out right, but not that training continues from a
  checkpoint. Options: (a) let a run file with `purpose: smoke` set its own checkpoint
  interval (5 for this run), which is a new run-file key and an exception to "every run
  checkpoints every 25 steps" for smoke tests only; (b) make the test 50 steps and stop
  it after step 25 (about 2.5 times the cost, no rule changed, but not the "20-step"
  test asked for); (c) keep 20 steps as they are and accept that only the restart is
  shown. Claude's recommendation: (a).
- **Q38, answered (2026-12-19):** the user pasted the playbook's "Compute rules" and P5
  spec. Recorded in D-060, with the audit re-read against the spec.
- **Q39, answered (2026-12-19):** $1,900 of Modal credit remains (the user). Recorded in
  D-060.
- **Q40, more data (2026-12-19):** against $1,900 the whole plan is about $1,690 at
  today's price and the playbook's hours (D-060): inside the credit, past the 85% line
  of $1,615. Proposed to the user, not decided: (1) the main line's cap goes from $30
  to $130 for the 0.5B work on the H100 (two smoke tests, six runs reserved at 3 hours
  each, one rerun); the caps for 1.5B and 7B are set when their smoke tests have given
  a measured speed; (2) the guard holds the credit ($1,900 on 2026-12-19) and refuses a
  launch that would take cumulative spend past $1,615, so that the stop is in code;
  (3) cut 1 as a condition: the third seed of 1.5B C3 is launched last, and only if the
  projection from measured speeds stays under $1,615; cut 2 is decided after the 7B
  smoke test.
- **Q42 (2026-12-19, P5) — Three points where what exists differs from the P5 spec
  (D-060).** (a) The ledger is `modal/ledger.jsonl`; the spec names
  `results/modal_ledger.csv`. Proposed: the JSON lines stay the record, and
  `modal_budget.py` writes `results/modal_ledger.csv` from them, one row per launch
  with its budget line. (b) The guard does not estimate from measured seconds per step.
  Proposed: `--sec-per-step`, giving steps x seconds x price as the estimate that
  `--max-usd` is checked against, with the reservation still `--max-hours`. (c) The
  summary has no `platform` column and the app does not attach the HF secret. Proposed:
  add both. None is done yet.
- **Q40, Q41 and Q42, answered (2026-12-19):** the user: "Approve". Main cap $130 for
  the 0.5B work on the H100; the 85% stop in the guard; smoke tests may checkpoint
  every 5 steps; the spec's gaps closed as proposed. Recorded in D-061.
- **Q43 (2026-12-19, P5) — Where should a resumed launch's validation go when the resume
  step is not a validation step?** Seen in the forced-stop smoke test (O-058): resumed
  from step 10, the run validated at step 10 and wrote `validation/10.jsonl`, since
  D-052 sends a repeat to `val_resumed/` only when an original validation stands at
  that step. It can happen only where checkpoints are more frequent than validations:
  smoke tests with `save_freq` (D-061). The grid checkpoints and validates on the same
  steps. The spec says "Resumed-launch validation goes to val_resumed/". Options: (a)
  send every validation a resumed launch makes of its loaded weights to `val_resumed/`,
  with a resume check that has no first value; (b) leave it, as it concerns smoke
  tests only. Not decided; the trainer is unchanged.
- **Q44 (2026-12-19, P5) — Should the 8-hour limit be exercised before a run depends on
  it?** The 1.5B runs are planned at about 8 wall-clock hours each (D-060), so some
  will reach it. A smoke run launched with `--attempt-hours 0.25` would reach its
  limit after about ten minutes and show the retry; about $2 on an H100. Not run:
  the user asked for the forced stop.
- **Q45 (2026-12-19, P5) — Does the user approve the projection made with the billed-cost
  formula (D-062, O-059)?** At the playbook's hours the plan is $1,689.76, and $1,694.89
  with the $5.13 committed since the credit was read: 89% of $1,900 and $79.89 over the
  $1,615 stop. With the measured speed for 0.5B C3 it is $1,667.93, $52.93 over. Without
  the third seed of 1.5B C3 (cut 1): $1,617.81 and $1,590.86, the second $24.14 under
  the stop. Proposed: nothing changes from D-061. Main cap stays $130; caps for 1.5B
  and 7B after their smoke tests; the third 1.5B C3 seed is launched last and only if
  the projection from measured speeds is under $1,615; the 7B cut is decided after the
  7B smoke test. Waiting for the user. Q43 and Q44 are still open.
- **Q45, answered (2026-12-19):** the user: "Approve". The projection stands and the
  rules of D-061 are unchanged. Recorded in D-063.
- **Q46 (2026-12-20, P5) — Do all the P8 evaluations fit the rule that puts them on
  Colab?** D-065 records that they run on Colab and gives them no row in the Modal plan.
  The P8 spec has not been pasted into a session, so this is assumed, not read: each
  evaluation uses one GPU (a 7B model in BF16 is about 15 GB of weights, which fits an
  A100 and, tightly, an L4), and the checkpoints of every condition, C3's included, are
  evaluated with the same BF16 engine. If an evaluation is meant to sample in FP8 (C3's
  own rollout precision), CLAUDE.md sends it to an H100 on Modal, and it needs a row in
  the plan and a decision. Not blocking: nothing of P8 is launched before its spec.
  Q43 and Q44 are still open.
- **Q46, answered (2026-12-20):** the user: "Yes, all BF16". Every P8 evaluation is
  single-GPU and BF16, C3's checkpoints included, and runs on Colab. Recorded in D-066.
- **Q47 (2026-12-20, P5) — Is the 85% line compared with all spend to date, or with the
  spend since the $1,900 was read?** The user gave "remaining credit - $1900" on
  2026-12-19 and now says spend to date was missing the C0 batch. Spend to date is now
  every ledger row, $220.88, of which $216.11 was billed before the credit was read and
  $4.77 since (D-067, O-062). If the $1,900 was read from the dashboard after the C0
  batch was billed (it ended on 2026-12-18), those $216.11 are already out of it, and
  what the line is compared with is $4.77 + the remaining plan = $1,694.53 at the
  playbook's hours ($79.53 over the $1,615 line). If the $1,900 is from before those
  launches, it is $220.88 + the plan = $1,910.64: $295.64 over the line and $10.64 over
  the credit itself. The command and the guard use the first reading until the user
  says otherwise. Not blocking: nothing is launched before P6 starts.
  Q43 and Q44 are still open.
- **Q47, answered (2026-12-20):** the user: "Use $1,900 as total credit and count all
  $220.88 of spend against it." Recorded in D-068; the command and the guard now do so.
- **Q48 (2026-12-20, P5) — What do P6's "$120 cap" and "step-25 check" bound and check?**
  The user: "proceed to P6 with the $120 cap and the step-25 check", and the P6 prompt
  follows. Neither is defined in the repository. The main line's cap is $130 with $7.16
  committed ($122.84 left), and the 0.5B rows of the plan are $122.86 at the playbook's
  hours. Claude's guess, not acted on: $120 is the most P6 may commit on Modal, and the
  step-25 check is a look at each run's first validation and mismatch metrics at step 25
  before it is left to run on. Both are taken from the P6 prompt; if it does not define
  them, Claude asks before the first launch. No cap is changed until then.
  Q43 and Q44 are still open.
- **Q48, status (2026-12-20, P6):** the P6 prompt has arrived and does not define the
  "$120 cap" or the "step-25 check". Nothing on Modal is launched until the user says
  what they are. It does not block P6's steps 1 and 2 (the port, D-069, and the Colab
  smoke test). Q43 and Q44 are still open.
- **Q48, answered (2026-12-20):** the user: "Yes, that's it", to "Is the $120 cap P6's
  Modal limit, with a pause at step 25 to check the run before it continues?". Recorded
  in D-070. Q43 and Q44 are still open.
- **Q49 (2026-12-20, P6) — The Colab A100 has 40 GB; by Claude's estimate one gradient
  update of the 1.5B model does not fit beside vLLM on it. What should the Colab smoke
  test be?** Every A100 Colab has given this project is the 40 GB model (5 launches).
  At 0.5B the trainer's peak is 14.4 GB (`q05b__c1__s0`), of which about 8.9 GB is
  what scales with the parameter count: fp32 weights, their gradients, AdamW's two
  moments and the bf16 copy, 18 bytes a parameter. For 1.54 billion parameters that is
  about 28 GB before any activation, against 5.5 GB or more of activations and logits
  per 4,096-token micro-batch, and vLLM's share of 0.4 is 16 GB: about 50 GB wanted of
  40. An estimate, not a measurement. On two 80 GB H100s the parameters are sharded
  and the same sum is about 55 to 60 GB of 80 per GPU. As written, the Colab smoke test
  (`p6_smoke_c1_qwen15b_math_a100_s0`) would check the install, the data, the model,
  vLLM's start, the step-0 validation on MATH-500 with the new reward, the rollouts and
  the scoring pass, and would then most likely stop with out-of-memory in the first
  update. Options: (a) run it as it is and take what it checks, then check the update
  on Modal with the 20-step H100:2 smoke test (worst case $9.81 for an hour);
  (b) give smoke tests memory settings of their own (vLLM's share, gradient
  checkpointing) so that it might finish, which by the same estimate is still at the
  edge of 40 GB; (c) skip Colab. Claude recommends (a). Blocking for P6's step 2 only
  in that the user runs or approves it; the code must be on GitHub first either way.
  Q43 and Q44 are still open.
- **Q49, answered (2026-12-21):** the user: "Don't run it as is. Make a smoke-only
  config for Colab ...", quoted in full in D-072, with the fallbacks in order: optimizer
  offload, then no Colab and the smoke test as the first minutes of the P6 run on Modal.
  Q43 and Q44 are still open.
- **Q50 (2026-12-21, P6) — Does the spend of the other apps on the Modal account count
  against the $1,900?** Modal's billing report has $75.33 for apps named `homog` on
  2026-12-21 and $2.81 for `vscode-gpu-jupyter` on 2026-11-26, neither of them this
  project's and neither in the ledger (O-070). The guard and the projection count only
  the ledger. If the $78.14 come out of the same credit, the plan at measured hours is
  $1,645.07, $30.07 over the 85% line, and anything `homog` spends from here on moves
  it further. Options: (a) they do not count, nothing changes; (b) they count: Claude
  adds a line for non-project spend to `modal/budget.yaml`, read from Modal's report at
  every projection, so that the credit figures include it. Not blocking for P6; it
  changes what the next projection says. Q43 and Q44 are still open.
- **Q51 (2026-12-21, P6) — What is the main line's cap for the 1.5B grid?** The cap is
  $130 with $77.91 left (D-061). Eleven 1.5B runs remain: eight of C1, C2 and C4 at a
  measured $41.91 each ($335.24) and three of C3 at the playbook's $77.08 each
  ($231.23) until its smoke test gives a speed, $566.47 in all. The guard counts a
  launch at its worst case until it is settled ($57.86 for a C1 run at `--max-hours 6`),
  so runs in flight need room above their expected bill. Not blocking for P6; blocking
  for the first launch of the grid. Q43 and Q44 are still open.
- **Q51, answered (2026-12-21):** the user: "Price the 1.5B runs at P6's measured billed
  cost and cap each batch at its estimate plus 10%." The main line's cap is set batch by
  batch (D-076): $391.88 for batch 7a. Q50, Q43 and Q44 are still open.
- **Q52 (2026-12-22, P7) — Do the three 1.5B C3 runs of batch 7b go as planned?** All
  three 0.5B C3 seeds lost their reward (O-072, O-073, O-074), with the rollout-vs-trainer
  gap growing from k3 0.014 at step 1 to 0.07 to 0.9 by step 90 to 100 (O-075). It is not
  known whether this is FP8 rollouts as such, or how verl's FP8 path quantises weights
  synced during training (D-034 verified the path for 20 steps only). Three 1.5B C3 runs
  are priced at $125.07. Options: (a) run them as planned, after their smoke test; (b)
  launch the three C4 runs now and, before any 1.5B C3 run, quantise a saved 0.5B C3
  checkpoint afresh (as vLLM does at step 0) and compare its gap to the trainer with the
  gap the run logged at that step: about the same means the gap is FP8's own, much
  smaller means the weight sync is at fault and C3 would be measuring a defect (one H100
  for well under an hour; needs a script and a decision entry); (c) run two seeds, the
  playbook's first cut. Claude's recommendation: (b). Blocking for the C3 launches, not
  for C4. Q50, Q43 and Q44 are still open.
- **Q52, answered (2026-12-22):** the user: "C4 now: launch the three 1.5B C4 runs under
  the 7b cap. For FP8, don't run a separate smoke test. Launch C3 seed 0 alone as the
  check. […] If all of that passes, launch C3 seeds 1–2 without asking me. If anything
  fails, stop seed 0 and report." Recorded as D-080; the 0.5B checkpoint check of option
  (b) is not run. Q50, Q43 and Q44 are still open.
- **Q53 (2026-12-25, P8) — A Modal token on Colab, for reading checkpoints.** The P8
  notebook (`notebooks/colab_eval.ipynb`, D-081) pulls each checkpoint from the Modal
  Volume just before evaluating it, so Colab needs `MODAL_TOKEN_ID` and
  `MODAL_TOKEN_SECRET` as Colab secrets. Only the user can create the token (modal.com,
  Settings, API Tokens) and set the secrets; Claude neither creates nor reads them. The
  token can start apps as well as read the Volume; the notebook runs only `modal volume
  ls` and `modal volume get`. Whether Modal bills a Volume download is not verified;
  the first runs will show it in the billing report. If the user would rather not put a
  token on Colab, the alternative is to copy the model shards to Drive first (about
  475 GB), which needs a decision. Blocking for the evaluations, not for the commit.
- **Q54 (2026-12-25, P8) — A step-0 row for the two base models?** The instruction asks
  for every 100th checkpoint and the final one, so the evaluation starts at step 100.
  Evaluating `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-Math-1.5B` once each under
  the same `configs/eval.yaml` would give every curve its starting point (two more
  evaluations, no checkpoint to pull). Not done; the user's call. Not blocking. Q50,
  Q43, Q44, Q34 and Q23 to Q25 are still open.
- **Q53, answered (2026-12-25):** the user: "use modal directly leave colab". The
  evaluations run on Modal and read the Volume there (D-082); no Modal token goes to
  Colab. Q54 (a step-0 row for the base models) is still open, with Q50, Q43, Q44, Q34
  and Q23 to Q25.
- **Q55 (2026-12-25, P10) — The 7B launch table, and what to keep on the Volume.**
  (a) D-088's launch table waits for the user's approval: `q7b__c1__s0` and
  `q7b__c2__s0`, 400 steps each, $96.19 a run from the smoke test's 42.7 s a step, a
  batch cap of $211.62 (estimate + 10%), which needs the main line's cap raised to what
  is committed at launch plus $211.62 ($770.85 as the ledger stands), and the step-25
  rule of D-088 item 6. (b) Should the cap be the 10% asked for or 25% ($240.48 the
  batch), given that 1.5B runs differed by more than 10% in speed from one container to
  the next (D-088 item 7)? Claude's recommendation: 25%, or 10% knowing that a slow run
  ends near step 384 and needs a second approval. (c) The smoke test left two 7B
  checkpoints on the Volume, 183 GB
  (`results/raw/p10_smoke_c1_qwen7b_math_h100x4_s0/checkpoints/`); the two runs will
  keep about 914 GB more. May the smoke test's two be deleted, and does the user know
  what Modal bills for Volume storage? Not deleted without a yes. (d) The P8 evaluation
  of the 7B checkpoints is not in the plan; it gets its own table before it runs.
  Blocking for the 7B launches: (a) and (b). Q54, Q50, Q43, Q44, Q34 and Q23 to Q25 are
  still open.
- **Q55, answered in part (2026-12-25):** the user: "Approved with a 25% cap per run
  (about $120.24 each). Launch C1 and C2 together. […] Re-project both runs at step 200
  as well." (a) and (b) are D-089. (c), the smoke test's two checkpoints and Volume
  storage, and (d), the 7B evaluation, are still open.
- **Q56 (2026-12-25, P10) — Should the loss scaler's scale be logged directly?** The
  user asked for C2's scale and skipped steps. verl 0.9.1 logs neither and does not
  checkpoint the scaler. Skipped steps can be counted exactly from the logged gradient
  norm; the scale follows from that count but is not read (D-089 item 6 (g)). Reading
  it needs a patch of verl's worker (a print of `scaler.get_scale()` after each step),
  which would be new code in the training path of a run already launched, and a restart
  to take effect. Not done. Claude's recommendation: leave it unless a step is skipped.
  Not blocking. Q55 (c) and (d), Q54, Q50, Q43, Q44, Q34 and Q23 to Q25 are still open.
- **Q57 (2026-12-25, P10) — Does 7B C2 resume from its step-25 checkpoint?** C2 was
  stopped at step 31 because its gradient norms failed the mark of D-089 item 6 (i)
  (median 0.70 of C1's; the mark was within 25%); every other mark passed (O-084).
  Options: (a) resume it from step 25 under a new approval: 375 steps at its measured
  47.2 s a step are about $99.40, plus a restart of about $2; the $109.51 left of its
  $120.24 cap covers that, and the main line has $118.13 left ($109.62 once Modal bills
  the stopped launch in full); the loss scaler starts again at 65,536, which changes
  nothing without a skipped step. With (a), a gradient-norm mark for the rest of the
  run is needed: Claude's proposal is no non-finite norm, no skipped step and no step
  above the 1.0 clip, and C2's norm compared with C1's at like entropy rather than at
  like step. (b) Leave it stopped and decide after C1 finishes. (c) Resume and also run
  a second seed of each condition later to see whether C2's faster start is the seed.
  Claude's recommendation: (a). Blocking for C2 only; C1 goes on. Q56, Q55 (c) and (d),
  Q54, Q50, Q43, Q44, Q34 and Q23 to Q25 are still open.
- **Q57, answered in part (2026-12-26):** the user: "Don't resume C2 yet. Two checks, no
  GPU: (1) The ratio of median gradient norm between 1.5B C2 and 1.5B C1 over the same
  steps (1–31), across all 3 seeds, next to 7B's 0.70. (2) Underflow signs for 7B C2's
  first 31 steps: the loss scale over time and any skipped steps, the fraction of
  gradient elements that are exactly zero compared with 7B C1, whether gradients are
  reduced and clipped in FP32, and the share of tokens clipped by the PPO ratio compared
  with C1. Report, then recommend resume or not." C2 was not resumed. The checks are
  O-085: the 1.5B ratio is 0.955 to 0.971 against 7B's 0.585 over steps 1 to 31; no
  skipped step and a scale of 65,536 throughout; 59 exactly-zero elements in C2's
  6.5 billion transformer-layer elements against 0 in C1, and fewer zeros than C1 inside
  the embedding rows in use; reduce, clip and update in FP32; no token clipped by the PPO
  ratio in either run; and the 7B norm is mostly the gradient of the `<|im_start|>`
  embedding row. **Claude's recommendation: resume C2 from its step-25 checkpoint**, as
  option (a) of Q57: 375 steps, about $99 plus about $2 for the restart, inside the
  $109.51 left of its $120.24 cap and the $118.13 left on the main line. Why: nothing
  readable without a GPU shows an FP16 fault, the failed mark compared a quantity that
  is not the same thing at 7B as at 1.5B, and P10 needs both runs complete. Proposed
  marks for the rest of the run, in place of item 6 (i) of D-089: stop C2 on a
  non-finite loss, gradient norm or log-prob, or on a skipped step (the optimizer's step
  counter in each checkpoint equal to the step); the standing stop rule unchanged. A
  step above the 1.0 clip is not a mark: C1 has three in its first 112 steps. Reported
  and not a mark: at step 200, C2's norm against C1's at like reward and entropy, with
  the `<|im_start|>` row taken out of both. Optional and not needed for the resume: one
  batch's gradient from a 7B checkpoint in FP32, BF16 and FP16 on one H100 (a few
  dollars; new code; its own approval), the only direct test of the backward pass.
  Still the user's call; blocking for C2 only. Q56 stands: the scale is still derived,
  now with the optimizer's step counter as a second ground. Q55 (c) and (d), Q54, Q50,
  Q43, Q44, Q34 and Q23 to Q25 are still open.

- **Q57, answered (2026-12-26):** the user: "if reward, validation and entropy show no
  collapse, resume C2 from its step-25 checkpoint under the same cap". They show none
  (O-087), and C2 was resumed at 06:43 UTC (D-090, approval `eca4b0c6c143`, app
  `ap-y85riDfLnrp3cKBXUS7kWO`). The gradient-norm mark is withdrawn for C2 as an untested
  threshold; the gradient norm is reported at step 200. The marks Claude proposed under
  "Q57, answered in part" (a skipped step as a stop mark) were not taken up; the failure
  checks of D-090 are what holds. Q56 (the loss scale is derived, not read) stands.
