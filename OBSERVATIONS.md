# OBSERVATIONS

Append only. Never rewrite or delete an entry.

Entry format: date, run id(s), what was seen (with numbers and the path to the plot or
log), possible explanation, follow-up if any. Surprises, failed runs, collapses and dead
ends belong here too.

---

## O-001 — verl 0.9.1's own flash-attn wheel link is dead; its index now serves a different build

- **Date:** 2026-11-25
- **Run id(s):** none (P0 setup, dependency research)
- **What was seen:** verl 0.9.1's `uv.lock` points flash-attn 2.8.3 at
  `https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl`.
  That URL returns HTTP 404. The wheelhouse index verl 0.9.1 is configured to use
  (`https://verl-project.github.io/verl-wheelhouse/simple/flash-attn/`) lists 8 files, all
  from `flash-attention-v2.8.3-py3.{11,12}-torch2.13.0-cu132` releases: builds against
  torch 2.13.0 and CUDA 13.2, still under the version number `2.8.3`. The torch 2.11.0 build
  still exists as a release asset under a renamed tag,
  `flash-attention-v2.8.3-py3.12-torch2.11.0` (published 2026-09-20, 242 MB,
  sha256 `578253f9...50b4c`, HTTP 200).
- **Possible explanation:** when verl `main` moved to torch 2.13.0 the wheelhouse re-tagged
  its releases per torch version and repointed the index at the newest builds, without
  keeping the old tag alive for the 0.9.1 lockfile.
- **Consequence:** installing verl 0.9.1's `fsdp` extra the documented way today would
  either fail or pull a flash-attn compiled against a different torch and CUDA than the
  torch 2.11.0 / cu130 it pins. Same version string, different binary.
- **Follow-up:** pinned the surviving torch 2.11.0 asset by URL and sha256 (DECISIONS
  D-002). `tests/test_env.py` imports flash_attn on the target machine, which will catch an
  ABI mismatch. Consider mirroring the wheel to Drive in case the asset is removed.

## O-002 — verl's tested numpy (2.4.6) is not installable with plain pip semantics

- **Date:** 2026-11-25
- **Run id(s):** none (P0 setup, dependency research)
- **What was seen:** verl 0.9.1's `uv.lock` has numpy 2.4.6. Resolving our pins with that
  as a constraint fails: vllm 0.24.0 requires `mistral-common[image]==1.11.3`, and
  mistral-common 1.11.3 requires `numpy>=1.25,<2.4` on Python < 3.13. Without the numpy
  constraint the resolver picks numpy 2.3.5, and every other package in
  `requirements.lock` that verl's lock also contains (248 of them) matches verl's version.
- **Possible explanation:** verl's `pyproject.toml` uses uv `override-dependencies`, which
  let its lock ignore a dependency's declared bounds. pip-style resolution cannot.
- **Follow-up:** `requirements.lock` uses numpy 2.3.5, which satisfies every package's
  declared requirements. It is the one place our environment knowingly differs from the
  set verl's CI ran. If numerics ever look suspicious, `uv pip install --override` with
  numpy 2.4.6 is the way to test whether this matters.

## O-003 — Colab runtime today: Python 3.13, driver 580.82.07, CUDA 13.0

- **Date:** 2026-11-25
- **Run id(s):** p0-envcheck-l4-dryrun (Colab L4 session, image
  `release-colab-external-images_20261118-060058_RC00`)
- **What was seen:** Colab's system Python is 3.13.16, with torch 2.14.1+cu130, numpy 2.4.6
  and transformers 5.22.1 preinstalled. `nvidia-smi` reports driver 580.82.07, CUDA 13.0.
  `uv` is preinstalled. `uv venv --python 3.12` gave Python 3.12.3, and
  `uv pip install -r requirements.txt -c requirements.lock` installed the full pinned stack
  in 44 s. `tests/test_env.py`: 29 passed. Recorded in `results/env_report_l4_dryrun.json`
  (`platform`, `gpu`, `cuda`, `library_versions`; `pin_mismatches` is empty).
- **Possible explanation:** n/a (facts about the platform).
- **Consequence:** verl 0.9.1 requires Python < 3.13, so the stack cannot be installed into
  Colab's system Python at all; the 3.12 virtualenv of D-003 is required. The driver
  satisfies the >= 580 requirement of the CUDA 13.0 wheels, which answers Q2 for the L4
  runtime. The A100 runtime is expected to use the same image but this was not confirmed.
- **Follow-up:** none.

## O-004 — Two things leak from the caller's environment and break the stack in a venv

- **Date:** 2026-11-25
- **Run id(s):** p0-envcheck-l4-dryrun (first two attempts)
- **What was seen:**
  1. `import matplotlib` failed in the venv (`tests/test_env.py`: 1 failed, 28 passed) with
     `ValueError: Key backend: 'module://matplotlib_inline.backend_inline' is not a valid
     value`. The Colab kernel exports `MPLBACKEND=module://matplotlib_inline.backend_inline`
     and child processes inherit it; that backend exists only in Colab's own Python.
  2. `scripts/env_check.py` failed after 68 s while vLLM started its engine:
     `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`, raised from
     `flashinfer/jit/cpp_ext.py` via `vllm/v1/sample/ops/topk_topp_sampler.py`. `ninja`
     1.13.0 is installed in the venv (`/content/venv/bin/ninja`), but calling
     `/content/venv/bin/python` directly does not put `/content/venv/bin` on `PATH`.
  With `MPLBACKEND=Agg` and the venv's `bin` first on `PATH`, both pass.
- **Possible explanation:** flashinfer has no prebuilt kernels in this install
  (`flashinfer-jit-cache` is not part of the pinned set), so it compiles its sampling
  module on first use, with the venv's ninja and the VM's own compilers: nvcc
  `cuda_13.0.r13.0` and gcc 13.3.0 on this image.
- **Consequence:** the compiler toolchain behind vLLM's sampling kernels comes from the
  Colab image, is not pinned by `requirements.lock`, and is not recorded in
  `env_report.json`.
- **Follow-up:** callers now activate the venv and set `MPLBACKEND=Agg` (DECISIONS D-007).
  Whether to pin or record the JIT toolchain is Open question Q5.

## O-005 — First vLLM-vs-HF measurement (L4 dry run): gap 6.8e-3 per token, splits at exact ties

- **Date:** 2026-11-25
- **Run id(s):** p0-envcheck-l4-dryrun, commit `ff30362`, NVIDIA L4. Not the acceptance
  run, which must be on an A100.
- **What was seen** (`results/env_report_l4_dryrun.json`; vLLM bf16 vs HF with fp32 master
  weights and bf16 forward, 3 prompts x 64 greedy tokens):
  - Mean |log-prob gap| per token (HF re-scoring vLLM's tokens): **6.83e-3** over 192
    tokens; max 7.82e-2. Per prompt: 5.73e-3, 4.30e-3, 1.05e-2.
  - Mean signed gap (vLLM minus HF): +1.1e-3, +1.3e-3, +2.7e-3. Positive on all three.
  - First divergence of the greedy continuations: token 28, none, token 28.
  - At both divergences vLLM's top-2 margin is exactly 0.0: two tokens with identical
    log-probs. HF's margin there is 0.125 (prompt 0) and 0.0 (prompt 2).
  - Argmax flips: 0 of 192. Given vLLM's exact context, HF's full forward pass always ranks
    vLLM's token first, including at token 28, where HF's own cached decode chose a
    different token.
  - Gap against HF's free-running cached decode on the common prefix: 1.07e-2 over 120
    tokens, larger than the teacher-forced 6.83e-3.
- **Possible explanation:** bf16 logits are coarse enough that the top two tokens can tie
  exactly; the engines then break the tie differently, and the continuations separate for
  good. HF's cached decode and HF's full forward pass also differ from each other, so the
  "trainer side" is not one fixed number either. The consistently positive signed gap may
  be a systematic bias but three prompts cannot show that.
- **Follow-up:** repeat on the A100 for the acceptance report and compare with these L4
  numbers (a difference between GPUs would itself be a finding). In P1, check whether the
  signed gap stays positive over many rollouts.

## O-006 — No A100 capacity on Colab during the P0 session

- **Date:** 2026-11-25
- **Run id(s):** none (session allocation)
- **What was seen:** `colab new --gpu A100` failed 4 times between about 11:45 and 12:15
  UTC with `Service Unavailable` from the assignment endpoint, each after a wait of up to
  3 minutes; once with `--high-mem`. An L4 session was allocated at the first request.
  Compute balance was 786.79 units, so this was not a quota problem.
- **Possible explanation:** no A100 capacity in the pool at that time.
- **Follow-up:** keep retrying; the A100 acceptance run is still owed.

## O-007 — P0 acceptance run on an A100: gap 1.02e-2 per token; a different GPU moves log-probs just as much

- **Date:** 2026-11-25
- **Run id(s):** p0-envcheck-a100 (commit `6846cef`, NVIDIA A100-SXM4-40GB, Colab image
  `release-colab-external-images_20261118-060058_RC00`, driver 580.82.07, CUDA 13.0);
  compared with p0-envcheck-l4-dryrun (O-005).
- **What was seen** (`results/env_report.json`; same settings as O-005):
  - Clean run: 29 of 29 tests passed, no pin mismatches, working tree clean, all three
    prompts produced 64 tokens from each engine.
  - Mean |log-prob gap| per token (HF re-scoring vLLM's tokens): **1.02e-2** over 192
    tokens; max 1.47e-1. Per prompt: 5.33e-3, 6.34e-3, 1.90e-2.
  - Mean signed gap (vLLM minus HF): -5.6e-4, +1.3e-3, +2.8e-3. Not consistently positive,
    so the bias suspected in O-005 is not supported.
  - First divergence of the greedy continuations: token 21, none, none. At token 21
    vLLM's top-2 margin is exactly 0.0 (HF's is 0.125), the same exact-tie pattern as on
    the L4. Argmax flips: 0 of 192.
  - The largest per-token gaps (5.9e-2 to 1.47e-1) all sit at positions where vLLM's top-2
    margin is 0.25, within the first 8 tokens.
  - **A100 vs L4, same engine, same commit, same prompts** (`results/env_report.json` vs
    `results/env_report_l4_dryrun.json`), mean |log-prob difference| on the common prefix:
    vLLM 5.9e-3, 6.0e-3, 1.11e-2; HF 1.10e-2, 5.4e-3, 1.28e-2. vLLM's own greedy output
    for prompt 0 changes at token 21 between the two GPUs, and HF's for prompt 2 changes
    at token 28.
  - The A100 was allocated on the 11th round of retries, at 12:57 UTC, about 70 minutes
    after the first refusal (O-006).
- **Possible explanation:** the same engine on a different GPU uses different kernels and
  reduction orders, and in bf16 that is enough to move per-token log-probs by about 1e-2,
  the same size as the vLLM-vs-HF gap on a single GPU. Exact ties in bf16 logits then turn
  those small differences into different tokens.
- **Consequence:** the hardware is part of the mismatch. A gap measured on one GPU type
  does not transfer to another, and a rollout engine on one GPU type paired with a trainer
  on another would add a hardware term of comparable size. This is three prompts and one
  run per GPU, so it is an indication, not a measurement.
- **Follow-up:** P0 acceptance is met by this run. For the study: keep GPU type fixed
  within every comparison between conditions, and consider measuring the cross-GPU gap
  properly (many prompts, repeated runs, including run-to-run variation on one GPU, which
  has not been measured at all yet).

## O-008 — The gradient update runs out of memory on a 24 GB L4 until micro-batches are 4,096 tokens

- **Date:** 2026-11-25
- **Run id(s):** debug run and first attempt of p1_smoke_c1_qwen05b_gsm8k_s0 (NVIDIA L4,
  23,034 MiB). Both run directories were removed before the restart; the numbers below are
  from the launcher output seen during the session.
- **What was seen:** with `actor.ppo_max_token_len_per_gpu: 16384` the first gradient
  update failed: `torch.OutOfMemoryError ... this process has 21.02 GiB memory in use`.
  With 8,192 the smoke test completed step 1 and failed in step 2 with 21.16 GiB in use
  (20.37 GiB allocated by PyTorch; vLLM, asleep, held 0.8 GiB). With 4,096 (and 8,192 for
  the forward-only log-prob pass) all 20 steps ran, at about 16.5 GiB.
- **Possible explanation:** the model is small but its vocabulary is 151,936 tokens, so
  the logits for 8,192 tokens are 2.5 GB in bf16 and 5 GB in fp32, and the loss, entropy
  and backward pass hold several copies. Memory scales with tokens per micro-batch, not
  with model size.
- **Follow-up:** `configs/models/qwen2.5-0.5b.yaml` now sets 4,096 / 8,192. These only
  change how a batch is split for gradient accumulation. An A100 could use larger values,
  but then the setting would depend on the GPU; kept at the L4-safe value.

## O-009 — P1 smoke test: 20 GRPO steps under C1, mismatch small, nonzero, and steady

- **Date:** 2026-11-25
- **Run id(s):** p1_smoke_c1_qwen05b_gsm8k_s0 (C1, Qwen2.5-0.5B-Instruct, GSM8K, seed 0,
  NVIDIA L4, config hash `b82569e0...`). Code: commit `9f43f2b` plus the uncommitted P1
  changes (diff sha256 `369745b4ec20...`, recorded in `run_meta.json`). wandb offline.
- **What was seen** (`results/summary.parquet`; plot
  `results/smoke/p1_smoke_c1_qwen05b_gsm8k_s0_mismatch_curve.png`; raw logs in
  `results/raw/p1_smoke_c1_qwen05b_gsm8k_s0/`). Every required metric was logged at all 20
  steps; about 150,000 response tokens per step; no non-finite values.

  | per step | min | mean | max |
  |---|---|---|---|
  | mean abs. log ratio | 0.0130 | 0.0151 | 0.0174 |
  | 99th percentile abs. log ratio | 0.130 | 0.144 | 0.157 |
  | k3 KL(rollout ‖ trainer) | 5.4e-4 | 6.6e-4 | 7.7e-4 |
  | importance ratio, 99th percentile | 1.118 | 1.123 | 1.128 |
  | importance ratio, maximum | 1.56 | 2.05 | 2.91 |
  | share of tokens with abs. log ratio > 0.1 | 3.2% | 3.7% | 4.4% |

  - Mean signed log ratio is negative at every step (-5.4e-4 to -9.1e-4, mean -7.0e-4).
  - Our float64 k3 and verl's float32 `rollout_corr/k3_kl` agree to within 5e-6 relative
    at every step.
  - Training works: mean reward 0.02 at step 1 to 0.36 at step 20; validation accuracy 0.0
    before training and 0.389 after step 20. About 58 s per step.
  - The log shows three tracebacks after "Final validation metrics" (a DataLoader worker
    killed, wandb's exit hook). They occur while Ray tears the trainer down; training had
    finished and the launcher exited 0.
- **Possible explanation:** the negative signed mean is what the definition predicts, not
  a bias: tokens are sampled from the rollout distribution, so the expected log ratio is
  minus KL(rollout ‖ trainer). The direct estimate (7.0e-4) and the k3 estimate (6.6e-4)
  agree. The per-token gap (0.015) is of the same order as the P0 env_check gap (0.007 to
  0.010 on greedy tokens); sampled tokens include lower-probability ones.
- **Follow-up:** acceptance for P1 is met by this run, with two caveats: it ran on an L4
  (no A100 could be allocated) and on uncommitted code. Re-running it from the committed
  tree would give a run whose commit is exact.

## O-010 — Within a run the mismatch tracks entropy, and it is larger late in long responses

- **Date:** 2026-11-25
- **Run id(s):** p1_smoke_c1_qwen05b_gsm8k_s0
- **What was seen** (`results/summary.parquet`):
  - Over the 20 steps, mean abs. log ratio correlates with the actor's entropy at
    r = 0.91 (entropy 0.49 to 0.80; gap 0.0130 to 0.0174). Its correlation with the step
    number is 0.43: it rose until about step 14 and fell back as entropy did.
  - By response position, averaged over steps: positions 0-127: gap 0.0147, k3 6.4e-4,
    3.7% above 0.1 (62,000 tokens per step); positions 128-511: 0.0147, 6.5e-4, 3.7%
    (80,000 tokens); positions 512+: 0.0236, 9.0e-4, 4.7% (7,100 tokens).
  - Histograms (`results/raw/.../histograms/step_000010.parquet`, `step_000020.parquet`):
    7.4% and 10.8% of tokens have a log ratio inside ±1e-6; the rest split almost evenly
    between negative (45.7%, 45.6%) and positive (46.9%, 43.7%). One token in 279,000
    has |log ratio| >= 1.
- **Possible explanation:** when the model is certain about a token both engines report a
  log-prob near 0 and agree exactly; where the distribution is flatter, small logit
  differences move the sampled token's log-prob more. That would produce both the
  entropy link and the block of exact agreements. The 512+ tokens come from responses
  that ran long, which in this task are mostly rambling or failed answers with higher
  entropy, so position and entropy are confounded here.
- **Follow-up:** 20 steps of one seed. If it holds, the mismatch is partly a function of
  the policy's entropy, which changes during training and differs between conditions, so
  comparisons of mismatch between conditions should be made at matched entropy, or with
  entropy as a covariate. Per-token entropy next to the log ratio would separate position
  from entropy.

## O-011 — The same weights and seed do not reproduce: validation and step-1 metrics vary between launches

- **Date:** 2026-11-25
- **Run id(s):** four launches on one NVIDIA L4 (two debug runs, two attempts of
  p1_smoke_c1_qwen05b_gsm8k_s0). Only the last run's directory was kept; the other values
  are from launcher output seen during the session.
- **What was seen:**
  - Validation before training (the unmodified pretrained weights, greedy decoding, the
    same 1,319 GSM8K test problems) gave accuracy 0.0, 0.00076, 0.0015 and 0.0: that is
    0, 1, 2 and 0 problems correct.
  - Two launches of the smoke config with seed 0, differing only in the micro-batch token
    limit (which does not touch rollouts), gave at step 1: reward 0.0098 vs 0.0215, mean
    abs. log ratio 0.01343 vs 0.01347, k3 5.61e-4 vs 5.68e-4.
- **Possible explanation:** verl's `rollout.full_determinism` is false by default, so
  requests carry no per-request seed and vLLM batches them in arrival order; with bf16
  near-ties (P0, O-005) batch composition changes which token wins. Training rollouts are
  sampled without a fixed seed for the same reason.
- **Consequence:** the run seed does not make a run reproducible, and validation accuracy
  has a floor of at least ±1 problem (±0.08 points) from decoding alone. The aggregate
  mismatch metrics moved by under 2% between the two launches.
- **Follow-up:** decide whether study runs set `rollout.full_determinism: true` (it also
  sets `VLLM_BATCH_INVARIANT=1`, which changes vLLM's numerics and so may change the very
  mismatch being measured). Logged as Open question Q7. Either way, seeds should be
  treated as labels for independent repeats, not as a way to replay a run.

## O-012 — Colab GPU supply during P1

- **Date:** 2026-11-25
- **Run id(s):** none (session allocation)
- **What was seen:** from 13:24 to 13:50 UTC, requests for A100, L4 and G4 all returned
  `Service Unavailable` (two full rounds); a CPU session and a T4 were allocated at once;
  an L4 arrived at about 13:52. No A100 was obtained during P1. `colab exec` lost its
  connection several times ("Connection was lost") while the VM stayed healthy; runs were
  started detached on the VM so they did not depend on the connection.
- **Possible explanation:** GPU capacity, not account limits (the account lists A100, L4,
  G4 and T4 as eligible).
- **Follow-up:** long runs must not depend on a live client connection; the notebook route
  has the same weakness when the browser tab disconnects, which is why resume-from-
  checkpoint was tested (a run killed after its step-2 checkpoint resumed from it and
  completed with a full log).

## O-013 — The trainer disagrees with itself between its two passes, enough to trigger the PPO clip

- **Date:** 2026-11-25
- **Run id(s):** p1_smoke_c1_qwen05b_gsm8k_s0 (re-read of
  `results/raw/p1_smoke_c1_qwen05b_gsm8k_s0/metrics.jsonl`; no new run)
- **What was seen:** with one gradient update per rollout batch the PPO ratio compares the
  trainer's log-probs in the update pass with its own `old_log_probs` on unchanged
  weights, so it should be 1 everywhere. It is not:
  - `actor/pg_clipfrac` (share of response tokens where the 0.2 clip changed the loss):
    min 0, mean 3.8e-4, max 1.4e-3 over the 20 steps;
  - `actor/ppo_kl` (mean old minus new log-prob): between -1.9e-4 and +1.3e-4, mean -1.1e-5;
  - `actor/pg_clipfrac_lower` (outer bound, `clip_ratio_c` 3.0): 0 at every step.
  For scale, the rollout-vs-trainer gap in the same run had 3.7% of tokens beyond 0.1 in
  |log ratio|.
- **Possible explanation:** the two passes batch the sequences differently (the
  no-gradient pass packs up to 8192 tokens per micro-batch, the update 4096) and run under
  bf16 autocast, so the same token gets slightly different logits; a few tokens with a
  near-zero probability move by more than 20%. Not verified: the per-token values of the
  update pass are not logged, only these aggregates.
- **Follow-up:** D-016 corrects the claim in D-013 that the clip is never active. Whether
  this needs its own per-token measurement is Open question Q11. The three metrics are
  logged at every step of every run, so the 100-step check will show whether the clipped
  share changes over training.

## O-014 — Colab refused every GPU request for the 100-step check; it ran on Modal instead

- **Date:** 2026-11-25
- **Run id(s):** none (session allocation), then p1_check_c1_qwen05b_gsm8k_s0
- **What was seen:** from about 16:50 to 17:15 UTC one A100 request and one L4 request to
  Colab each waited about 10 minutes and returned `Service Unavailable`; a second round
  was under way when the user stopped it and moved the run to Modal (D-017). On Modal an
  A100 40GB was allocated at once. First image build: about 3 minutes (261 packages
  resolved, the same count as `requirements.lock`). 93 of 93 tests passed inside the
  container before training started.
- **Platform as recorded in `run_meta.json`:** NVIDIA A100-SXM4-40GB, driver 620.70.06
  (Modal's documentation said 610.57.04), Python 3.12.1, gVisor kernel, AWS us-east. The
  CUDA compiler is the same build as Colab's (`cuda_13.0.r13.0/compiler.36424714_0`), gcc
  13.3.0, same ninja.
- **Cost:** 100 steps took about 0.9 hours of container time; at $2.61/h that is about
  $2.35 (computed, settled in `modal/ledger.jsonl`; Modal's billing page is the authority).
  Mean step time 26.7 s, against 58 s on the L4. Host RAM in use reached 37.5 GB (26 GB
  on Colab's L4 VM), close to the 40 GiB requested.
- **Possible explanation:** Colab GPU capacity, as in O-006 and O-012.
- **Follow-up:** Q12 (may single-GPU grid runs go to Modal) and Q10 (one GPU type for the
  grid). If more runs go to Modal, raise the memory request above 40 GiB.

## O-015 — 100-step C1 check of the D-013 hyperparameters: reward rises, training is stable

- **Date:** 2026-11-25
- **Run id(s):** p1_check_c1_qwen05b_gsm8k_s0 (C1, seed 0, 100 steps, Modal A100 40GB,
  config hash `372835dd…`, code `97d2a99` plus uncommitted changes, diff sha256
  `4b626ba2…`, wandb offline). Launcher verdict: "OK: 100 steps, every required metric
  logged at every step."
- **Where:** `results/summary.parquet`; plots
  `results/check/p1_check_c1_qwen05b_gsm8k_s0_training_curve.png` and
  `results/check/p1_check_c1_qwen05b_gsm8k_s0_mismatch_curve.png`; raw logs in
  `results/raw/p1_check_c1_qwen05b_gsm8k_s0/`.
- **What was seen (means over the step ranges):**

  | steps | training reward | entropy | grad norm | response length |
  |---|---|---|---|---|
  | 1-10 (warmup) | 0.013 | 0.57 | 0.17 | 323 |
  | 11-25 | 0.123 | 0.69 | 0.48 | 283 |
  | 26-50 | 0.465 | 0.40 | 0.72 | 235 |
  | 51-75 | 0.588 | 0.17 | 0.82 | 212 |
  | 76-100 | 0.645 | 0.14 | 0.90 | 196 |

  - Validation accuracy (greedy, 1,319 problems): 0.000 before training, 0.365 at step
    25, 0.482 at 50, 0.506 at 75, 0.527 at 100.
  - Reward stays near 0.01 for the 10 warmup steps, then climbs; the 10-step mean passes
    0.5 at step 45. It is still rising at step 100, slowly (0.588 to 0.645 over the last
    50 steps; validation +2 points per 25 steps).
  - Stability: no non-finite values; the largest one-step drop in reward is 0.16 (steps 73
    and 79), within the step-to-step scatter of a 64-prompt batch; no reversal of the
    trend. The learning rate was 1e-6 from step 10 on, as configured.
  - Gradient norm rises throughout and exceeded the 1.0 clip at 4 steps (66, 79, 83, 94),
    never above 1.08.
  - Entropy falls from about 0.6 to 0.13 by step 60 and then stays flat. Responses get
    shorter (323 to 196 tokens); under 1% hit the 1024-token limit.
- **Possible explanation:** ordinary GRPO behaviour on an easy task: the policy becomes
  more decided and more concise as it learns the answer format and the arithmetic.
- **Reading against D-013's test:** reward rises and training is stable, so no change is
  proposed. Two things to keep in view in the 300-step runs, neither a reason to change a
  value now: the gradient norm is trending into the clip, so the clip will probably act
  regularly after step 100; and entropy is already low with no entropy bonus.
- **Follow-up:** the user's approval to freeze `configs/base.yaml` as it is.

## O-016 — During training the average mismatch falls with entropy while its tail grows

- **Date:** 2026-11-25
- **Run id(s):** p1_check_c1_qwen05b_gsm8k_s0
  (`results/check/p1_check_c1_qwen05b_gsm8k_s0_mismatch_curve.png`)
- **What was seen:**
  - Mean |log ratio|: 0.0134 in steps 1-10, 0.0160 in steps 11-25 (its peak, 0.0171), then
    down to 0.0095 to 0.0099 from step 51 on. Its correlation with the actor's entropy
    across the 100 steps is r = 0.97 (0.91 in the 20-step smoke run, O-010).
  - The tail moves the other way. The 99th percentile of |log ratio| rises steadily from
    0.131 to 0.189. The k3 KL estimate ends higher than it started (5.6e-4 in steps 1-10,
    7.7e-4 in steps 76-100). The largest importance ratio in a step grows from about 1.8
    to about 3.5 on average, above 3 in 25 of 100 steps, with a maximum of 7.7 at step 78.
    The 99th-percentile importance ratio stays at 1.12 throughout.
  - Share of tokens beyond 0.1: 3.2% at the start, 4.3% at the entropy peak, about 3.0%
    at the end.
  - Our float64 k3 and verl's own `rollout_corr/k3_kl` agree within 5e-6 relative at every
    step.
  - Step 1 on the A100 gave mean |log ratio| 0.01349; the two L4 launches gave 0.01343 and
    0.01347 (O-011). The rollout-vs-trainer gap looks the same on both GPUs at the start.
- **Possible explanation:** as the policy sharpens, most tokens have one near-certain
  choice, where the two engines agree closely, so the average gap shrinks. The tokens that
  remain uncertain, and the rare low-probability tokens that still get sampled, carry
  larger relative errors, so the tail gets heavier. Not tested.
- **Follow-up:** a single summary such as the mean gap would say mismatch halves during
  training while KL and the extreme ratios say it grows. The analysis should report both.
  C4's truncation threshold (2.0 in `c1.yaml`'s shared field) would have acted on the
  largest ratio in most steps after step 25.

## O-017 — On the A100 the trainer's two passes agree exactly; on the L4 they did not

- **Date:** 2026-11-25
- **Run id(s):** p1_check_c1_qwen05b_gsm8k_s0 (Modal A100 40GB) against
  p1_smoke_c1_qwen05b_gsm8k_s0 (Colab L4)
- **What was seen:** `actor/ppo_kl` and `actor/pg_clipfrac` were exactly 0 at all 100
  steps of the A100 run: the log-probs in the update pass equalled `old_log_probs` on
  every one of about 120,000 response tokens per step. In the L4 smoke run `ppo_kl` was
  nonzero and the clip acted in 12 of 20 steps (O-013). The micro-batch token limits were
  the same in both runs (4096 for the update, 8192 for the no-gradient pass).
- **Possible explanation:** on the A100 the result for one sequence does not depend on
  which other sequences share its micro-batch, and on the L4 it does (different GPU
  kernels chosen for the same operation). The two runs also differ in platform (Modal vs
  Colab, driver 620 vs 580) and in shared settings that should not touch a forward pass,
  so the GPU type is the likely cause but not an established one.
- **Follow-up:** this answers part of Q11 (on an A100 there is no trainer-internal gap to
  worry about) and adds weight to Q10: the GPU type changes more than speed, so the grid
  should use one type. A 20-step C1 run on a Modal L4, or on a Colab A100, would separate
  GPU type from platform.


## O-018 — verl's checkpoint rotation leaves empty step folders; one 0.5B checkpoint is 6.5 GB

- **Date:** 2026-11-27
- **Run id(s):** p1_check_c1_qwen05b_gsm8k_s0 (checkpoints on the Modal Volume `mismatch-rl`,
  `results/raw/p1_check_c1_qwen05b_gsm8k_s0/checkpoints/`)
- **What was seen:** the run had `trainer.max_actor_ckpt_to_keep: 2`. After 100 steps the
  folder holds `global_step_25`, `_50`, `_75` and `_100`. The last two are complete; 25 and
  50 hold only `data.pt` (7 KB, the data-loader state): verl deleted their `actor/` folders
  but not the step folders. A complete checkpoint is 6.47 GB: FSDP weights in fp32
  (`model_world_size_1_rank_0.pt`, 2.52 GB), AdamW state (`optim_..._rank_0.pt`, 3.95 GB),
  plus a small `huggingface/` folder with config and tokenizer only (no weights).
- **Possible explanation:** verl 0.9.1's checkpoint manager deletes the paths it saved
  (`<step>/actor`), and keeps that list in memory, so a relaunched run would also forget
  every checkpoint written before it.
- **Follow-up:** retention moved to the trainer hook, which reads the folder (D-024). A
  finished 300-step run keeps 4 checkpoints, about 26 GB on Drive.

## O-019 — Colab refused an A100 twice in P2; the A100 runs moved to Modal by the user's decision

- **Date:** 2026-11-27
- **Run id(s):** p2_recheck_c1_qwen05b_gsm8k_s0, p2_c1_qwen05b_gsm8k_s0 (fallback batch F1)
- **What was seen:** `colab new --gpu A100` was refused twice with `Service Unavailable`:
  14:56:37 to 14:59:49 UTC and 15:11:57 to 15:15:09 UTC. An L4 was assigned at once
  (15:00:11 to 15:01:45 UTC) and runs the P2 smoke test. Colab balance before P2: 783.32
  compute units. Third time Colab has had no A100 when one was needed (O-006, O-012,
  O-014).
- **What was decided:** about 20 minutes after the first refusal the user said "go ahead
  and do it on modal". The 24-hour condition of D-020 was not met; the user waived it for
  this batch (D-027).
- **Also seen:** mounting Google Drive from the Colab CLI needs the user to open Google's
  consent page themselves; the CLI's "opened in your default browser" did not reach the
  user's browser, and a mount attempted while another command ran on the same kernel lost
  its connection. Mounted on the third try after the user approved (Drive: 253 GB, 228 GB
  free). Not used for the A100 runs, which keep their checkpoints on the Modal Volume.
- **Follow-up:** if Colab keeps refusing A100s, the grid needs a standing answer, not
  per-batch waivers (Q12/D-020 revisit condition).

## O-020 — P2 smoke test: at step 0 only 2% of answers use "####"; 20 steps of the strict reward teach the format

- **Date:** 2026-11-27
- **Run id(s):** p2_smoke_c1_qwen05b_gsm8k_s0 (Colab L4, 20 steps, wandb offline)
- **What was seen:** `OK: 20 steps, every required metric logged at every step, 2 validations
  saved per problem`. Logs: `results/raw/p2_smoke_c1_qwen05b_gsm8k_s0/` (metrics.jsonl,
  validation/0.jsonl and 20.jsonl, train.log, console.log).
  - Step 0, greedy, the 500-problem subset: val_acc_strict 0.006, val_acc_flex 0.478, and
    2.0% of responses (val_has_hashes 0.020) contain "####".
  - Step 20: val_acc_strict 0.370, val_acc_flex 0.430, val_has_hashes 0.986.
  - Training reward (strict): mean of steps 1-5 0.042, steps 16-20 0.208.
  - Mismatch is small and steady: abs log-ratio mean 0.0137 at step 1, 0.0161 at step 20;
    k3 KL at most 0.00079; max importance ratio at most 2.53.
  - reward_timeout 0.0 at both validations. Checkpoint `global_step_20` written (6.1 GB,
    18.1 s to save); nothing to prune at one checkpoint.
  - L4 timing: median 59.6 s per step (mean 60.8 s; step 20 took 74.3 s with the checkpoint
    and validation).
  - After the OK line, Ray shut down with `DataLoader worker ... killed by signal: Killed`
    and a `BrokenPipeError`. The VM had 50 GB of RAM free, so it was not memory; the
    metrics and checkpoint were complete before it.
- **Possible explanation:** the base model almost never writes "####" without being taught,
  so the strict reward first teaches the format. Flex fell by 0.048 (0.478 to 0.430) over
  the same 20 steps: about 2 standard errors on 500 problems (SE about 0.022), so it may be
  noise, or the format being learned at a small cost to reasoning early on. This is the
  contamination D-023 expected for a strict-metric t90.
- **Follow-up:** watch val_acc_flex in the 100-step re-check
  (p2_recheck_c1_qwen05b_gsm8k_s0, Modal A100-80GB). If flex is still below its step-0
  value at step 100, stop and report before P2. The L4 shutdown error is harmless, but
  check that it does not appear before the OK line on A100.

## O-021 — The first Modal launch of the re-check failed at container start: the wandb secret was declared only on the launcher

- **Date:** 2026-11-27
- **Run id(s):** p2_recheck_c1_qwen05b_gsm8k_s0 (approval f9b5f340e855, fallback batch F1)
- **What was seen:** the container never reached the run. Modal: `ExecutionError: Function
  has 2 dependencies but container got 3 object ids` (code deps: image and Volume; object
  ids: a secret, the image and the Volume), then `Function ... failed during startup`. The
  app ran 14:32 to 14:34 EST (19:32 to 19:34 UTC) and was stopped by hand. Settled at
  0.04 h, $0.12 on the fallback line.
- **Possible explanation:** the Modal secret `wandb` now exists (it did not at P1).
  `modal/app.py` looks it up only on the launching machine (`if LOCAL:`), so the launcher
  attached 3 objects while the container's copy of the module declared 2. P1's launch
  worked only because there was no secret then.
- **Follow-up:** fixed in `modal/app.py`: the launcher writes `MISMATCH_USES_WANDB_SECRET`
  into the image's environment and the container declares the secret when it is "1".
  Relaunched under a new approval. wandb should now log online for Modal runs.

## O-022 — The 100-step re-check is stable and the strict metric rises, but val_acc_flex gains only 3.4 points (not significant)

- **Date:** 2026-11-27
- **Run id(s):** p2_recheck_c1_qwen05b_gsm8k_s0 (C1, seed 0, 100 steps, Modal A100-80GB,
  approval efbe21e4158a, fallback batch F1; config hash `c301eb97…`). Launcher verdict:
  "OK: 100 steps, every required metric logged at every step, 5 validations saved per
  problem." Raw logs: `results/raw/p2_recheck_c1_qwen05b_gsm8k_s0/`.
- **What was seen:**
  - Validation, greedy, the 500-problem subset (D-025):

    | step | val_acc_strict | val_acc_flex | has "####" |
    |---|---|---|---|
    | 0 | 0.004 | 0.470 | 0.018 |
    | 25 | 0.462 | 0.482 | 0.986 |
    | 50 | 0.458 | 0.468 | 0.966 |
    | 75 | 0.506 | 0.508 | 1.000 |
    | 100 | 0.502 | 0.504 | 0.992 |

  - Paired over the same 500 problems, step 0 against step 100: flex +0.034 (paired SE
    0.023); 76 problems went wrong to right and 59 right to wrong; exact McNemar p = 0.17.
    Strict +0.498 (250 wrong to right, 1 right to wrong).
  - Training (10-step means, steps 1-10 to 91-100): reward 0.043 to 0.630; entropy 0.55,
    up to 0.73, then down to 0.15; response length 322 to 184 tokens; grad norm 0.33 to
    0.90, above the 1.0 clip at steps 88 and 90. The largest one-step reward drop is 0.16.
    No non-finite values. The learning rate is 1e-6 from step 10 on.
  - These match the P1 check under the old scorer (O-015) almost exactly: reward 0.645,
    entropy 0.14, grad norm 0.90 and length 196 in its last 25 steps.
  - Mismatch: mean |log ratio| 0.013 to 0.010; p99 |log ratio| 0.130 to 0.185; k3 KL
    5.5e-4 (steps 1-10) to 6.7e-4 (steps 76-100). The largest importance ratio is 13.1 at
    step 33 (P1's maximum was 7.7); it is above 3 in 10 of 100 steps. reward_timeout is 0
    at every validation.
  - Checkpoint retention: step 75 removed step 25 and step 100 removed step 50, leaving
    75 and 100 as D-024 specifies.
  - Timing: median 22.6 s per step (mean 22.8 s); training steps sum to 0.63 h. Wall
    clock from approval to stop is 0.73 h, settled at $2.19.
  - After the OK checks, Ray shut down with the same `DataLoader worker ... killed` and
    `BrokenPipeError` as on the L4 (O-020). It comes after the last step and checkpoint,
    and launch.py exited 0.
  - The Modal app stayed "ephemeral (detached)" with 1 task after `train` returned, and
    was stopped by hand.
- **Possible explanation:** with "####" required, almost all of the measured gain in
  100 steps is format learning. Answers judged without the format rule move little.
  The 0.5B model already gets about 47% of these problems right when the format is
  ignored, and 100 steps at lr 1e-6 may be too few to raise that. Shorter responses and
  low entropy fit a policy that has settled on a format, not one that reasons better yet.
- **Consequence for the study:** if val_acc_flex stays nearly flat over 300 steps, the
  plateau A of the primary metric sits close to R0. Then t90 is poorly determined, and
  differences between conditions would be small next to the noise.
- **Follow-up:** whether this counts as "stable and rising" for re-confirming the freeze
  is the user's decision (Q19). The P2 300-step run waits for that answer.

## O-023 — P2 300-step run: val_acc_flex rises 0.46 to 0.59 and is still rising; resume works; the last Volume commit was lost

- **Date:** 2026-12-01
- **Run id(s):** p2_c1_qwen05b_gsm8k_s0 (C1, seed 0, Modal A100-80GB, config hash `e7ba76cf…`,
  three launches: approvals fa642a8d27e3, 5071d5dc581c, 64d36c1ce038). Raw logs:
  `results/raw/p2_c1_qwen05b_gsm8k_s0/`. Plots: `results/check/p2_c1_qwen05b_gsm8k_s0_training_curve.png`
  and `..._mismatch_curve.png`.
- **Validation** (greedy, the 500-problem subset):

  | step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | val_acc_flex | 0.460 | 0.462 | 0.476 | 0.496 | 0.554 | 0.552 | 0.546 | 0.552 | 0.572 | 0.578 | 0.590 | 0.594 |
  | val_acc_strict | 0.006 | 0.438 | 0.472 | 0.500 | 0.552 | 0.554 | 0.546 | 0.552 | 0.572 | 0.578 | 0.590 | 0.596 |

  - Paired on the same 500 problems, step 0 against step 275, flex gains +0.128 (SE 0.023):
    104 problems wrong to right, 40 right to wrong, McNemar p = 9.5e-8. Against step 100:
    +0.094, p = 6.4e-5.
  - Step 300 validation, from the console only (not on the Volume; see below): flex
    0.568, strict 0.566.
  - From step 75 on, strict and flex differ by at most 0.004: almost every answer has
    "####" (has_hashes 0.984 to 1.000 after step 0).
  - Diagnostic fit of the pre-registered model (D-021) to steps 0-275 (not the analysis;
    one seed): flex A 0.684, tau 294 steps, t90 676 steps, flagged **unsaturated**; strict
    A 0.561, tau 20, t90 46, not flagged. AIC favours the exponential over the power law
    for flex by 19.
- **Training** (50-step means, steps 1-50 to 251-299): reward 0.28, 0.58, 0.65, 0.67, 0.70,
  0.72; entropy 0.55 to 0.08; grad norm 0.51 to 0.80, above the 1.0 clip at 5 steps;
  response length 312 to 219 tokens; no non-finite values; lr 1e-6 throughout after
  warmup. Mismatch: mean |log ratio| 0.0138 to 0.0076; p99 |log ratio| 0.142 to 0.183;
  k3 KL 6e-4 to 8e-4; largest importance ratio 7.8 (step 196).
- **Kill and resume (spec item 5):**
  - Launch 1 was stopped by `modal app stop` right after step 57 was logged. Launch 2
    resumed from the step-50 checkpoint. Its pre-training validation at step 50 gave
    flex 0.486 and strict 0.482, against launch 1's 0.476 and 0.472: the trained weights
    were restored (untrained strict is 0.006).
  - Steps 51-57 ran twice on the same prompts: mean response length 287.6 and 287.5 at
    step 51. Reward, entropy, grad norm and mismatch agree within the step-to-step
    scatter (step 51: reward 0.482 vs 0.498; entropy 0.283 vs 0.288; |log ratio| 0.0106
    vs 0.0106). The learning rate is 1e-6 on both sides. No jump in any curve.
  - Launch 2 hit its 2.5 h container timeout after step 288 (`FunctionTimeoutError`).
    Launch 3 resumed from step 275 (validation 0.588 / 0.590 against 0.594 / 0.596
    before) and finished. So the run was also resumed after an unplanned interruption.
  - Retention: the Volume holds 100, 200, 275 and 300, plus 250 (next item).
- **Last Volume commit lost:** launch 3 printed `OK: 300 steps, every required metric
  logged at every step, 13 validations saved per problem`. I then stopped the Modal app
  by hand, before `modal/app.py` reached its final `volume.commit()` (the app was still
  shutting Ray down; no "[modal] launch.py exited" line). Modal's background commit had
  saved the step-300 checkpoint and `latest_checkpointed_iteration.txt` = 300. It had
  not saved the step-300 row of metrics.jsonl (it ends at step 299), validation/300.jsonl,
  or the deletion of global_step_250. My error: I stopped the app after the OK line
  instead of waiting for the function to return.
- **Speed differs by host:** the re-check ran on an A100 80GB PCIe at about 20 s per
  step over steps 51-100. This run ran on A100-SXM4-80GB hosts at 36 s per step over
  the same steps (token throughput 5.1k vs 7.9k per second; generation 13.6 s vs 6.6 s,
  actor update 15.5 s vs 8.6 s). Same image, same config. The cause is not known
  (CPU, host load or I/O); the GPU type alone does not explain it.
- **Possible explanation:** the strict reward teaches the format in about 50 steps.
  After that, reasoning improves slowly and steadily: flex gains about 4 points per 100
  steps from step 100 on. The 100-step re-check saw only the start of that.
- **Follow-up:** Q20 (complete step 300), Q21 (re-confirm the freeze, per D-028) and Q22
  (300 steps do not reach the flex plateau) in DECISIONS.md. Stop Modal apps only after
  `[modal] launch.py exited` is printed, never on the OK line.

## O-024 — P2 run completed to step 300; correction to O-023: launch 3's final commit was not lost

- **Date:** 2026-12-01
- **Run id(s):** p2_c1_qwen05b_gsm8k_s0, launch 4 (approval a1998568e1bc), after the
  rollback of Q20.
- **What was seen:**
  - Launch 4 resumed from step 275. Its pre-training validation gave flex 0.584 and strict
    0.586, against 0.594 / 0.596 (launch 2) and 0.588 / 0.590 (launch 3) for the same
    checkpoint. It ran steps 276-300 at a median of 19.6 s per step, then printed
    `OK: 300 steps, every required metric logged at every step, 13 validations saved per
    problem`, `[modal] launch.py exited with code 0`. The app was stopped only after that.
  - Final state on the Volume: checkpoints 100, 200, 275 and 300 (D-024), validation dumps
    for all 13 steps from 0 to 300, 300 unique training steps. 0.23 h, $0.69.
  - Step 300 (launch 4): flex 0.574, strict 0.574. Paired against step 0 on the same 500
    problems: flex +0.114 (SE 0.022); 94 wrong to right, 37 right to wrong; McNemar
    p = 6.7e-7.
  - Steps 276-300 ran in launches 2 (to 288), 3 and 4 on the same prompts. Launches 3
    and 4 agree within the step-to-step scatter, for example step 280: reward 0.742 vs
    0.754, length 226.2 vs 222.3; step 299: reward 0.574 vs 0.580, length 220.4 vs 220.5.
  - Diagnostic fit (D-021's model, this one run, steps 0-300): flex A 0.631, tau 201,
    t90 463, **not** flagged unsaturated; 67% of the gain covered by step 300. On steps
    0-275 the same fit gave A 0.684, tau 294, t90 676, flagged (O-023). One validation
    point (0.594 at 275, 0.574 at 300) moves the plateau by 0.05 and t90 by 210 steps.
- **Correction to O-023:** `metrics.jsonl` now holds **two** step-300 training rows: launch
  3's (reward 0.6523, flex 0.568, as its console printed) and launch 4's. So launch 3's
  step 300 did reach the Volume. The listing I made right after stopping the app, which
  showed metrics only through step 299 and `global_step_250` still present, was an older
  view of the Volume, not its final state. I did not re-check before concluding that the
  commit was lost. The rollback of Q20 was therefore not needed, but it did no harm:
  launch 4 re-ran 25 steps from a complete checkpoint, and `read_metrics` keeps the last
  record per step. The step-300 checkpoint that was moved aside is still on the Volume at
  `results/raw/p2_c1_qwen05b_gsm8k_s0/set_aside_lost_commit/global_step_300` (6.5 GB).
- **Totals for the P2 run** (adds to D-029): four launches, 3.58 A100-80GB hours, $10.76.
  The P2 batch (re-check and P2 run) cost $13.07 on the fallback line ($136.93 left).
- **Possible explanation:** Modal Volume (V1) listings can lag the last commit by some
  time after a container stops.
- **Follow-up:**
  - Before concluding anything from a Volume listing after a stop, wait and list again.
  - Stop Modal apps only after `[modal] launch.py exited`.
  - The set-aside checkpoint can be deleted; that is the user's call. The diagnostic fit
    moves a lot with one point, so Q22 needs more than one seed.

## O-025 — Colab refused an A100 twice and an L4 once before assigning an L4; the P3 smoke tests ran on that L4, which then sat idle for 11.8 hours

- **Date:** 2026-12-02
- **Run id(s):** p3_smoke_{c0,c1,c2,c4}_qwen05b_gsm8k_s0 (Colab session `p3l4`)
- **What was seen:**
  - Requests (UTC, 2026-12-02): A100 00:38:44-00:41:56 refused ("Service Unavailable");
    L4 00:42:02-00:45:14 refused; A100 00:45:25-00:48:38 refused; L4 00:48:38-00:49:48
    assigned. The four smoke tests therefore ran on an NVIDIA L4 (23 GB), which CLAUDE.md
    allows for smoke tests. All four ran on the same VM, one after another.
  - `run_meta.json` of each run records the L4, commit 0088ba0 (dirty: the P3 files were
    not committed yet), and the pinned versions (verl 0.9.1, vllm 0.24.0, torch 2.11.0,
    transformers 5.9.0). The dirty-tree hash (`diff_sha256`) covers tracked files only, so
    it is the same before and after the C0 fix of O-026, which touched untracked files.
  - wandb logged offline in all four runs: the Colab secret is not reachable from a
    session started with the Colab CLI. `scripts/wandb_sync.py <run_id>` uploads them, but
    the offline segments were on the VM and were downloaded with the results
    (`results/raw/<run_id>/wandb/`).
  - Compute units: 972.98 before, 939.25 after, so 33.73 for the session (2.33 per hour).
    The last run ended at 03:27:09; the session was stopped at 15:19:59. About 27 of the
    33.7 units paid for an idle VM: the watcher's report on the queue reached me only at
    15:13.
  - Checkpoints (6.5 GB per run) were left on the VM and are gone with it. Everything else
    was downloaded: `results/raw/p3_smoke_*/` and `results/raw/p3_smoke_queue.log`.
- **Possible explanation:** Colab GPU availability, as in O-014 and O-019. The idle time
  is mine: the queue had no step that stopped the VM when its last run ended.
- **Follow-up:** a queue on Colab should end by packing the results; the session should
  be stopped by whoever reads the queue's last line, not left for a later check-in. A100
  smoke tests of C0 and C2 have not been done.

## O-026 — The first C0 launch failed in 2 minutes: verl wraps the worker in a WorkerDict actor, so the sampler's method was not reachable

- **Date:** 2026-12-02
- **Run id(s):** p3_smoke_c0_qwen05b_gsm8k_s0, launch 1 (00:55:46-00:57:46 UTC, exit 1)
- **What was seen:** verl accepted `rollout.name: hf`, started `HFSamplingServer` and sent
  it the 500 step-0 validation requests. The first batch failed with
  `AttributeError: 'ActorHandle' object has no attribute 'hf_sample'`, then the trainer
  stopped with `ValueError: Received an empty list as keys.` No step was logged. Console:
  `results/raw/p3_smoke_c0_qwen05b_gsm8k_s0/console.log`, lines 1008-1280 (both launches
  are in the one file).
- **Explanation (confirmed in verl 0.9.1's source):** the trainer does not start the
  worker class as a Ray actor. `create_colocated_worker_cls` wraps it in a `WorkerDict`
  actor that exposes only verl's registered methods.
- **Fix:** the server now awaits a `sample` callable; `hf_rollout.WorkerSampler` calls
  `__ray_call__` on the trainer's actor with `sample_in_worker`, which finds the
  `HFSamplingActorWorker` inside the `WorkerDict` and calls `hf_sample` there. verl's own
  vLLM replica reaches its workers the same way. Launch 2 (01:22:38) ran to the end
  (O-027). The local sampler tests did not catch this: they use a fake worker, and the
  verl wiring runs only on a machine with verl and a GPU.
- **Follow-up:** none for the fix. The wiring has no test that runs without a GPU.

## O-027 — P3 smoke tests: all four conditions complete 20 steps; mismatch is C2 < C0 = C1, not the expected C0 < C2 < C1

- **Date:** 2026-12-02
- **Run id(s):** p3_smoke_c0_qwen05b_gsm8k_s0 (launch 2), p3_smoke_c1_qwen05b_gsm8k_s0,
  p3_smoke_c2_qwen05b_gsm8k_s0, p3_smoke_c4_qwen05b_gsm8k_s0. Qwen2.5-0.5B, GSM8K, seed
  0, one NVIDIA L4 (O-025).
- **What was seen:**
  - Each run ended with `OK: 20 steps, every required metric logged at every step, 2
    validations saved per problem`, exit 0. No non-finite log-ratio in any run
    (`mismatch/n_nonfinite` 0 at all 80 steps); gradient norm finite at every step.
  - **Mismatch, rollout vs trainer, mean over the 20 steps** (about 120,000 to 170,000
    response tokens per step; `results/raw/<run_id>/metrics.jsonl`, plots in
    `results/smoke/<run_id>_mismatch_curve.png`):

    | measure | C0 (HF, bf16) | C2 (vLLM, fp16) | C1 (vLLM, bf16) | C4 (C1 + TIS) |
    |---|---|---|---|---|
    | mean \|log ratio\| | 0.01503 | 0.001931 | 0.01504 | 0.01477 |
    | k3 KL | 6.41e-4 | 1.09e-5 | 6.41e-4 | 6.30e-4 |
    | p99 \|log ratio\| | 0.1413 | 0.0188 | 0.1412 | 0.1404 |
    | frac \|log ratio\| > 0.1 | 0.0369 | 7.6e-6 | 0.0367 | 0.0363 |
    | p99 importance ratio | 1.123 | 1.015 | 1.123 | 1.122 |
    | max importance ratio (largest of 20 steps) | 3.04 | 1.19 | 2.67 | 3.67 |
    | mean \|log ratio\|, positions 0-128 | 0.01486 | 0.001885 | 0.01479 | 0.01460 |
    | positions 128-512 | 0.01443 | 0.001870 | 0.01445 | 0.01416 |
    | positions 512+ | 0.02347 | 0.003001 | 0.02331 | 0.02304 |
    | step 1 only: mean \|log ratio\| | 0.01416 | 0.001652 | 0.01358 | 0.01362 |
    | step 1 only: k3 KL | 5.92e-4 | 8.55e-6 | 5.71e-4 | 5.66e-4 |
    | range over steps, mean \|log ratio\| | 0.0128-0.0180 | 0.0016-0.0024 | 0.0125-0.0183 | 0.0130-0.0171 |

  - **The expected order C0 < C2 < C1 does not hold.** C2 < C1 holds, by a factor of 7.8
    in mean |log ratio| and 59 in k3. C0 < C2 fails: C0 is 7.8 times **above** C2 and
    equal to C1 to three digits in every measure of the table, at every position bucket.
    The step-20 histograms agree: 70.7% of C0's tokens and 71.2% of C1's have
    |log ratio| < 0.01; C2 has 94.7%.
  - **C0:** the sampler printed `autocast torch.bfloat16, module
    FullyShardedDataParallel, end tokens [151643, 151645], pad 151643, device cuda:0`.
    Step-0 greedy validation: flex 0.458 (C1 0.464, C2 0.466, C4 0.470), so it generates
    what vLLM generates. Mean response length 298.7 tokens (C1 305.3). Speed: 202 s per
    step, of which 163 s is sampling (C1: 61 s per step, 21 s sampling), 76 minutes for
    the run against 24. Peak GPU memory 19.7 GB of the L4's 23 (C1: 14.2 GB). At this
    speed a 300-step C0 run on an L4 would take about 17 hours; A100 speed is not measured.
  - **C2:** stable for 20 steps in fp16. `actor/pg_clipfrac` is exactly 0 at all 20 steps
    (C1 mean 1.6e-4). verl does not log whether its gradient scaler skipped a step; a
    finite gradient norm at every step is the only evidence that none was skipped.
  - **C4:** verl's truncated weights are applied: mean weight 0.99995, largest weight
    reaches the cap of 2.0 (untruncated maximum 3.67), 1.7e-6 of tokens truncated,
    effective sample size 0.9987 of the batch.
  - **Learning in 20 steps (one seed, not a comparison):** mean training reward at step 20
    was 0.227 (C0), 0.277 (C1), 0.260 (C4) and 0.467 (C2); validation at step 20, flex /
    strict: C0 0.356 / 0.280, C1 0.388 / 0.326, C4 0.386 / 0.326, C2 0.476 / 0.438. The
    drop in flex from 0.46 at step 0 in C0, C1 and C4 is the format-learning dip of O-020.
  - At shutdown every run printed `DataLoader worker ... is killed by signal: Killed`
    twice, after the last step and its validation were saved. All four, C1 included.
- **Possible explanation:** the mismatch is set by the precision, not by the engine.
  bf16 keeps 8 significant bits and fp16 keeps 11; the ratio of C1 to C2 is 7.8, close to
  2^3. C0 computes in bf16 like C1, by a different route from the trainer's scoring pass
  (cached one-token steps on a padded batch against one packed pass), and two different
  bf16 routes disagree by the same amount whether the second one is vLLM or the trainer's
  own model. O-028 tests this directly. C2's faster reward is one seed over 20 steps; it
  could be the lower mismatch, fp16's more exact gradients, or sampling noise.
- **Follow-up:** the P3 spec says to stop and report if the order does not hold. Stopped:
  D-036 and Q26. C2 learning faster than C1 is worth a look once there are seeds.

## O-028 — Diagnostic: the C0 sampler is exact in fp32; in bf16 any two forward passes disagree by about 0.009 per token, the size of C1's mismatch

- **Date:** 2026-12-02
- **Run id(s):** none: a diagnostic script, not a training run. Same L4 VM as O-027.
  Script, console and output: `results/raw/p3_diag_c0_precision/` (`diag_c0.py`,
  `console.log`, `diag_c0.json`).
- **What was done:** Qwen2.5-0.5B-Instruct (pinned revision) loaded with fp32 weights
  through plain transformers (no verl, no FSDP, sdpa attention). For each precision
  (autocast bf16, autocast fp16, fp32), 48 chat-formatted arithmetic prompts were sampled
  with `mismatch_rl.hf_sampler.sample_batch` at temperature 1, up to 300 new tokens
  (about 13,750 tokens per precision). The same tokens were then scored again by plain
  forward passes without a cache: one sequence at a time ("single"), in right-padded
  batches of 16 ("batch"), and one sequence at a time in fp32.
- **What was seen** (mean |difference in log-prob| per token; k3 in brackets):

  | compared | bf16 | fp16 | fp32 |
  |---|---|---|---|
  | sampler vs forward, single | 0.00982 (4.0e-4) | 0.00116 (5.5e-6) | 1.9e-6 (1.2e-11) |
  | sampler vs forward, batch | 0.00910 (3.6e-4) | 0.00115 (5.5e-6) | 1.7e-6 |
  | forward single vs forward batch | 0.00909 (3.6e-4) | 0.00114 (5.6e-6) | 1.9e-6 |
  | sampler vs fp32 forward | 0.00879 | 0.00110 | 1.9e-6 |
  | forward single vs fp32 forward | 0.00837 | 0.00114 | 0 |

  Fraction of tokens with |difference| > 0.1: 2.1% to 2.3% between any two bf16 passes,
  0 in fp16 and fp32.
- **What it shows:**
  - The sampler has no logic error on a GPU: in fp32 it agrees with a plain forward pass
    to 2e-6.
  - In bf16, two plain forward passes that differ only in how the sequences are batched
    disagree by 0.0091, as much as the sampler disagrees with either. Each bf16 pass is
    about 0.0084 from the fp32 answer. So in bf16 there is no "the trainer's log-prob" to
    match more closely than this: C0's mismatch is the bf16 rounding floor, and so,
    within what these runs can resolve, is C1's.
  - fp16 is 8 times closer on every row (2^3, three more significant bits), which is
    C2's level in O-027.
- **Limits:** plain transformers with sdpa attention, not verl's FSDP module with its
  flash-attention path; 48 synthetic prompts, one seed; the absolute numbers (0.009) are
  for these prompts and are lower than the training runs' 0.015, whose responses and
  batches differ. It was run after the ordering check had already failed, to tell a
  sampler bug from a precision effect; it changes no code.
- **Follow-up:** Q26 (what C0 should be). In fp32, sampler and trainer would agree to
  about 2e-6, about 8,000 times below C1.

## O-029 — The first fp32 C0 launch failed at its first batch: flash-attention has no fp32 mode

- **Date:** 2026-12-07
- **Run id(s):** p3_smoke_c0fp32_qwen05b_gsm8k_s0, launch 1 on Colab session `p3a`
  (NVIDIA A100-SXM4-40GB), started 18:13:37 UTC, exit 1 at 18:15:39. Config hash at the
  time: C0 as first redefined by D-037 (fp32, eight condition fields).
- **What was seen:** the model loaded and the 500 step-0 validation requests reached the
  sampler. Every one failed with `RuntimeError: FlashAttention only support fp16 and bf16
  data type` (66 lines of it in the console), then the trainer stopped with
  `ValueError: Received an empty list as keys.` No step was logged. Console and run_meta:
  `results/raw/p3_diag_c0_precision/failed_fp32_flash_attention_launch/`.
- **Explanation (confirmed in verl 0.9.1's source):** `verl/workers/config/model.py`
  builds the model config with `attn_implementation = override_config.get(
  "attn_implementation", "flash_attention_2")`. The trainer therefore runs flash-attention
  unless told otherwise, and flash-attention's kernels exist only for fp16 and bf16.
  D-037's statement that the model loads with transformers' default attention was wrong:
  I had read a truncated search result (corrected in D-038). The O-028 diagnostic did not
  catch it because it loaded the model with plain transformers, whose default is sdpa.
- **Cost:** 2 minutes of A100 time; the same session then ran O-030's two runs.
- **Follow-up:** D-038 (two more condition fields; approved). When a claim about verl
  rests on a source search, the search must not be cut short.

## O-030 — C2 and C1 smoke tests on an A100: the same mismatch as on the L4; C2 again learns faster

- **Date:** 2026-12-07
- **Run id(s):** p3_smoke_c2a100_qwen05b_gsm8k_s0, p3_smoke_c1a100_qwen05b_gsm8k_s0
  (Colab session `p3a`, NVIDIA A100-SXM4-40GB; same configs and hashes as the L4 runs of
  O-027: C2 64a75589..., C1 ef6c57da...). Compared with p3_smoke_c2_... and
  p3_smoke_c1_... (L4).
- **What was seen:**
  - Colab: an A100 was refused three times and an L4 three times between 17:45 and 18:08
    UTC, then an A100 (40 GB) was assigned at 18:10:52. Both runs ended with `OK: 20
    steps, every required metric logged at every step, 2 validations saved per problem`.
    The watcher downloaded the results and stopped the session when the queue ended
    (18:48:47); no idle time this time. wandb offline, as in O-025.
  - Mean over the 20 steps (`results/raw/<run_id>/metrics.jsonl`):

    | measure | C2 L4 | C2 A100 | C1 L4 | C1 A100 |
    |---|---|---|---|---|
    | mean \|log ratio\| | 0.001931 | 0.001943 | 0.01504 | 0.01480 |
    | k3 KL | 1.09e-5 | 1.13e-5 | 6.41e-4 | 6.24e-4 |
    | p99 \|log ratio\| | 0.0188 | 0.0193 | 0.1412 | 0.1386 |
    | frac \|log ratio\| > 0.1 | 7.6e-6 | 1.3e-5 | 0.0367 | 0.0359 |
    | max importance ratio (largest of 20 steps) | 1.19 | 1.25 | 2.67 | 2.55 |
    | seconds per step (of which sampling) | 61.5 (21.0) | 36.7 (14.5) | 61.1 (21.2) | 39.1 (15.6) |
    | peak GPU memory, GB | 14.2 | 14.2 | 14.2 | 14.2 |

  - **The mismatch does not depend on the GPU type** in these runs: C2 and C1 are each
    within 2% of their L4 values, and C1 is 7.6 times C2 on the A100 (7.8 on the L4).
  - **The trainer's two passes:** on the A100, C1's `actor/pg_clipfrac` and
    `actor/ppo_kl` are exactly 0 at all 20 steps (on the L4: non-zero at 9 and 10 of 20
    steps), as O-017 found. C2 on the A100: clipfrac 0 at all steps, `ppo_kl` non-zero at
    all 20 (mean 1.3e-6).
  - **Learning in 20 steps, same seed, second GPU:** training reward at step 20 was
    0.588 (C2) against 0.217 (C1) on the A100; on the L4 it was 0.467 against 0.277.
    Validation at step 20, flex / strict: C2 0.482 / 0.486, C1 0.350 / 0.308 (L4: C2
    0.476 / 0.438, C1 0.388 / 0.326).
- **Possible explanation:** the mismatch level is set by the precision of the two
  passes (O-028), which is the same on both GPUs. C2 ahead of C1 on both GPUs, with seed
  0 both times, is now two runs each; it is consistent with lower mismatch or with fp16's
  more exact gradients helping, and still far from a result (20 steps, one seed, the
  format-learning phase of O-020).
- **Follow-up:** the fp32 C0 run for the ordering check (next entry). C2 vs C1 early
  learning is the first thing to look at when the grid has seeds.

## O-031 — fp32 C0 on an L4: the sampler works, the trainer's fp32 scoring pass runs out of memory at step 1

- **Date:** 2026-12-07
- **Run id(s):** p3_smoke_c0fp32_qwen05b_gsm8k_s0, launch on Colab session `p3l4`
  (NVIDIA L4, 22 GiB), config hash 20e7f158... (C0 as of D-038: fp32, sdpa, padded
  batches). Started 19:40:57 UTC, exit 1 at 19:50:28. Files:
  `results/raw/p3_diag_c0_precision/failed_fp32_l4_out_of_memory_launch/`.
- **What was seen:**
  - Colab refused an A100 four times and an L4 three times between 19:09 and 19:37 UTC,
    then assigned an L4. The 208 tests passed on it.
  - The sampler ran in fp32: `[mismatch] hf sampler: batch of 256 in passes of 128,
    temperature 0.0, autocast torch.float32, module FullyShardedDataParallel`. Step-0
    greedy validation gave flex 0.468, strict 0.002 (C1 0.464, C2 0.466 on the L4), so
    the fp32 sdpa model generates what the others generate. Step 1's rollouts were sampled.
  - The trainer's scoring pass for step 1 then failed: `torch.OutOfMemoryError: CUDA out
    of memory. Tried to allocate 8.31 GiB ... 18.48 GiB is allocated by PyTorch`, in
    `verl_F.entropy_from_logits`, called from `compute_log_prob`. No training step was
    logged, so there is no mismatch number from this launch.
  - The session was stopped two minutes after the failure (0.46 compute units).
- **Explanation:** the logits of one micro-batch are (positions x 151,936 vocabulary
  entries). In fp32 that is 608 KB per position, twice bf16. 8.31 GiB is 14,680
  positions: the scoring micro-batch holds up to 8,192 real tokens
  (`log_prob_max_token_len_per_gpu`, set in `configs/models/qwen2.5-0.5b.yaml`), and with
  padded batches every sequence is padded to the longest in its micro-batch. verl groups
  sequences so that micro-batches have equal token counts, not similar lengths, so the
  padding is large (here 44%). The entropy step holds three tensors of that size at
  once (logits, probabilities, their product): about 27 GiB with the model, on a 22 GiB
  card.
- **What it implies beyond the L4 (an estimate, not measured):** a micro-batch that
  contains one response cut at 1,024 tokens (about 3 of 512 per step, O-027) pads some 17
  sequences to about 1,170 positions: 20,000 positions, 11 GiB per tensor, about 36 GiB
  at the peak. That is at the edge of an A100-40GB and fits an A100-80GB. The token
  budgets per micro-batch are shared settings in the model file, not condition fields;
  verl normalises the loss by the whole batch's token count, so they are memory and speed
  settings and do not change what is computed.
- **Follow-up:** run the fp32 smoke test on an A100 as configured. If it does not fit
  there either, C0 needs smaller micro-batches than the 16-bit conditions, which is a
  question for the user. fp32 C0 cannot be smoke-tested on an L4 with the shared settings.

## O-032 — fp32 C0 on an A100-40GB: out of memory at step 1 in the same place as on the L4

- **Date:** 2026-12-07
- **Run id(s):** p3_smoke_c0fp32_qwen05b_gsm8k_s0, launch on Colab session `p3a` (NVIDIA
  A100-SXM4-40GB), config hash 20e7f158... (micro-batches 4096 update / 8192 scoring).
  Started 20:21:31 UTC, exit 1 at 20:27:29. Files:
  `results/raw/p3_diag_c0_precision/failed_fp32_a100_40gb_out_of_memory_launch/`.
- **What was seen:** Colab refused an A100 five times between 19:52 and 20:16 UTC, then
  assigned one. Step-0 validation ran (one metrics row). The scoring pass of step 1
  failed: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 12.26 GiB. GPU 0
  has a total capacity of 39.49 GiB of which 12.10 GiB is free ... 26.38 GiB is allocated
  by PyTorch`, again in `verl_F.entropy_from_logits` under `compute_log_prob`. No
  training step was logged.
- **Explanation:** as estimated in O-031. 12.26 GiB of fp32 logits is 21,660 positions
  in one padded micro-batch (at most 8,192 real tokens); the entropy step needs three
  tensors of that size plus the model, 38.8 GiB, on a card with 39.5.
- **Cost:** the session ran about 29 minutes (4.6 compute units): 6 minutes of run, the
  rest held while the question of D-039 was put to the user; it ended before the answer.
- **Follow-up:** D-039 (micro-batches halved for every condition).

## O-033 — Smoke tests of the final P3 config on an A100: fp32 C0 runs, and its mismatch is 2.7e-6 per token

- **Date:** 2026-12-07 (the runs ran 00:30 to 02:30 UTC on 2026-12-08)
- **Run id(s):** p3_smoke_c0fp32_qwen05b_gsm8k_s0 (C0, config hash 191e4819...),
  p3_smoke_c1half_qwen05b_gsm8k_s0 (C1, f118eae7...), p3_smoke_c2half_qwen05b_gsm8k_s0
  (C2, 90a26a52...). All: Colab session `p3a`, NVIDIA A100-SXM4-40GB, seed 0, 20 steps,
  code 17caa80 plus the uncommitted P3 changes (D-037 to D-039). Files:
  `results/raw/<run id>/`, queue log `results/raw/p3_smoke_final_queue.log`, plots
  `results/smoke/<run id>_mismatch_curve.png`. Compared with p3_smoke_c1a100 and
  p3_smoke_c2a100 (same GPU type, old micro-batch sizes, O-030).
- **What was seen:**
  - All three runs exited 0 with `OK: 20 steps, every required metric logged at every
    step, 2 validations saved per problem`. The 208 tests passed on the VM first. No
    non-finite log ratios in any run.
  - Mismatch, mean over the 20 steps (step-1 value in brackets):

    | run | mean abs log ratio | 99th pct abs log ratio | k3 KL | share > 0.1 | max importance ratio |
    |---|---|---|---|---|---|
    | C0 fp32 | 2.68e-6 (2.49e-6) | 2.41e-5 | 1.61e-11 (1.33e-11) | 0 | 1.00014 |
    | C2 | 1.91e-3 (1.71e-3) | 0.0187 | 1.08e-5 (9.05e-6) | 1.1e-5 | 1.204 |
    | C1 | 1.49e-2 (1.30e-2) | 0.140 | 6.29e-4 (5.36e-4) | 0.0362 | 3.75 |

    C2 is 712 times C0 and C1 is 7.8 times C2 in mean abs log ratio. The order holds at
    every step, not only on average: C0's largest step (3.18e-6) is below C2's smallest
    (1.60e-3), and C2's largest (2.50e-3) is below C1's smallest (1.27e-2).
  - C0's 2.7e-6 is the fp32 agreement measured offline in O-028 (2e-6). By position in
    the response: 2.7e-6 (tokens 0-128), 2.6e-6 (128-512), 4.0e-6 (512 and later).
  - C1 and C2 at the halved micro-batch sizes have the mismatch they had at the old
    sizes on the same GPU type: C1 0.0149 against 0.0148, C2 0.00191 against 0.00194
    (k3: 6.29e-4 against 6.24e-4; 1.08e-5 against 1.13e-5).
  - fp32 C0 speed: 212 s per step on average (177 to 233), of which sampling 110 s, the
    scoring pass 30 s and the update 71 s. The whole 20-step run took 76 minutes. C1
    takes 55 s per step on the same card, so fp32 C0 is 3.9 times slower.
  - fp32 C0 memory: peak 34.0 GiB allocated and 38.4 GiB reserved by PyTorch, on a card
    with 39.5 GiB. The sampler ran the batch in passes of 256 (no halving on this card).
    No out-of-memory error in 20 steps.
  - Cost of halving the micro-batches for C1 and C2 (D-039), same GPU type: C1 54.6 s
    per step against 39.1 (+40%); C2 52.6 against 36.7 (+43%). The update went from 16 s
    to 29 s and the scoring pass from 5 s to 8 s; sampling is unchanged (15 s). Peak
    memory fell from 14.4 to 11.1 GiB.
  - Validation at step 0 (greedy, 500 problems): flex 0.468 (C0), 0.480 (C1), 0.462
    (C2), as in every earlier run.
  - Each console log ends with `DataLoader worker ... is killed by signal: Killed` after
    the final validation. It is printed while Ray shuts down, after all metrics are
    written, and appears in the earlier runs too (p3_smoke_c1, p3_smoke_c1a100).
- **Colab:** an A100 was refused seven times between 23:51 and 00:25 UTC and assigned
  at 00:28. The session ran 2 h 3 min and used 19.2 compute units (balance 689.9 to
  670.7). The watcher stopped it within two minutes of the last run.
- **Possible explanation:** fp32 has 24 significant bits against 11 (fp16) and 8 (bf16),
  so two fp32 forward passes that group the same sequences differently (the sampler's
  KV-cached, padded passes against the trainer's full-sequence pass) agree to about
  1e-6. The slowdown of C1 and C2 comes from twice as many forward and backward passes
  per step over batches that use under a third of the card.
- **Follow-up:** D-040 records the ordering check. The 40% slowdown and C0's cost are
  put to the user as Q29. C4 has not been run at its final config hash (4c360341...);
  its only smoke test is the L4 run of 2026-12-02 at the old micro-batch sizes.

## O-034 — In all nine P3 smoke runs the reward after 20 steps follows the precision: fp32 and fp16 about 0.5, bf16 about 0.25

- **Date:** 2026-12-07
- **Run id(s):** p3_smoke_c0fp32, p3_smoke_c2, p3_smoke_c2a100, p3_smoke_c2half,
  p3_smoke_c0 (bf16), p3_smoke_c1, p3_smoke_c1a100, p3_smoke_c1half, p3_smoke_c4 (all
  `_qwen05b_gsm8k_s0`). Numbers from `results/summary.parquet`.
- **What was seen** (training reward at step 20; mean reward of steps 16-20 where
  computed; strict validation accuracy at step 20):
  - fp32: C0 fp32 0.600 (0.488), validation 0.472.
  - fp16: C2 0.467 (L4), 0.588 (0.443, A100), 0.535 (0.412, A100 half sizes);
    validation 0.438, 0.486, 0.468.
  - bf16: C1 0.277 (L4), 0.217 (0.195, A100), 0.250 (0.209, A100 half sizes); C4 0.260;
    C0 in bf16 0.227; validation 0.326, 0.308, 0.330, 0.326, 0.280.
  - The lowest fp16 or fp32 value (0.467) is above the highest bf16 value (0.277). Flex
    validation accuracy at step 20 is 0.46 to 0.48 for fp16 and fp32 and 0.35 to 0.39
    for bf16, which starts at 0.46 to 0.48 at step 0.
- **What this does not show:** every run uses seed 0, so these are not independent
  samples: the nine runs differ only by numerical noise, GPU and micro-batch size
  within a precision. Twenty steps say nothing about the plateau. And precision changes
  two things at once: the mismatch, and the precision of the trainer's own forward and
  backward pass. C0 in bf16 (trainer's own model as sampler, mismatch still 0.015) and
  C4 (C1 with importance weights) both learned like C1, so over 20 steps neither
  changing the engine nor reweighting moved the bf16 runs.
- **Possible explanation:** not known. Candidates: the mismatch slows early learning;
  bf16 gradients at lr 1e-6 are noisier in a way that slows it; or seed 0 happens to
  favour the higher-precision runs.
- **Follow-up:** this is the study's question and the grid (three seeds, 300 steps)
  answers it. The comparison that separates mismatch from gradient precision is not in
  the current condition list: fp32 C0 differs from C1 in both.

## O-035 — Colab refused an A100 for the D-041 smoke runs; they moved to Modal by the user's decision

- **Date:** 2026-12-16
- **Run id(s):** p3_smoke_c1full_qwen05b_gsm8k_s0, p3_smoke_c2full_qwen05b_gsm8k_s0,
  p3_smoke_c4full_qwen05b_gsm8k_s0 (fallback batch F2)
- **What was seen:** `colab new --gpu A100` was refused with `Service Unavailable`
  (23:30:58 to 23:34:11 UTC). A second request was under way when it was cancelled at
  23:37 UTC; no session was assigned and the balance is unchanged at 670.72 compute
  units. Log: one line, kept in the session's scratch files only.
- **What was decided:** while the first request was out the user wrote "if colab
  doesn't workout feel free to use modal", and a few minutes later "just use modal now,
  don't wait for colab". Condition (a) of D-020 (24 hours without an A100, or the quota
  exhausted) was not met: one refusal in about seven minutes. The user waived it for
  this batch (D-042). Reason recorded for each of the three runs: the user's waiver,
  `user_waived_24h_rule`.
- **Possible explanation:** Colab's A100 supply; every A100 request in this project has
  been refused at least once before an assignment (O-006, O-012, O-014, O-019, O-033).
- **Follow-up:** the runs' results go in the next observation. O-019's follow-up still
  stands: if the grid is to run on Colab, A100 refusals need a standing answer, not a
  waiver per batch.

## O-036 — Smoke tests of C1, C2 and C4 at the config of D-041 (Modal, A100-80GB): all pass; mismatch as before, memory back to 14.4 GiB

- **Date:** 2026-12-16
- **Run id(s):** p3_smoke_c1full_qwen05b_gsm8k_s0 (C1, config hash 9a2d09bf..., NVIDIA
  A100 80GB PCIe), p3_smoke_c2full_qwen05b_gsm8k_s0 (C2, 7de6a1d8..., NVIDIA
  A100-SXM4-80GB), p3_smoke_c4full_qwen05b_gsm8k_s0 (C4, 2a8eb9d0..., NVIDIA A100 80GB
  PCIe). Modal fallback batch F2 (D-042, O-035), seed 0, 20 steps, code 6841924 plus the
  uncommitted changes of D-041. Files: `results/raw/<run id>/` (with
  `modal_console.log`), plots `results/smoke/<run id>_mismatch_curve.png`.
- **What was seen:**
  - All three exited 0 with `OK: 20 steps, every required metric logged at every step,
    2 validations saved per problem`. The 215 tests passed in each container first. No
    non-finite log ratios.
  - Mismatch, mean over the 20 steps (earlier A100 runs of the same condition in
    brackets):

    | run | mean abs log ratio | k3 KL | share > 0.1 | max importance ratio |
    |---|---|---|---|---|
    | C1 | 0.01448 (0.0148, 0.0149) | 6.14e-4 | 0.0353 | 2.62 |
    | C2 | 0.001946 (0.00194, 0.00191) | 1.10e-5 | 4.8e-6 | 1.15 |
    | C4 | 0.01506 (L4: 0.0148) | 6.37e-4 | 0.0367 | 2.60 |

    With C0's 2.68e-6 (O-033, hash unchanged by D-041) the order C0 < C2 < C1 holds at
    the current config of every condition.
  - C4's importance weights were applied: per-token weight mean 1.000, standard
    deviation 0.036, largest 2.0 (the cap, reached in at least one step), effective
    sample size 0.9987 of the batch.
  - Peak memory 14.36 GiB allocated in each run, the value of the old sizes (O-030),
    against 11.1 GiB at half sizes.
  - Seconds per step: C1 26.8 (sampling 9.6, scoring 4.4, update 11.5), C2 30.3, C4
    26.5. The half-size runs took 54.6 (C1) and 52.6 (C2) and the old-size runs 39.1
    and 36.7, but those were on a Colab A100-SXM4-40GB; these hosts are different
    machines, so only the direction is comparable. Sampling alone, which the
    micro-batch size does not touch, was 9.6 s here against 15 s there.
  - Reward at step 20: C1 0.254, C4 0.264, C2 0.467; strict validation accuracy at step
    20: 0.312, 0.350, 0.446. In line with O-034 (bf16 about 0.25, fp16 about 0.5); same
    seed, so not independent evidence.
- **Cost:** containers ran 14.3, 16.0 and 13.4 minutes; settled at $0.72, $0.81 and
  $0.69, $2.22 in all. Fallback line: $15.29 committed, $134.71 left of $150.
- **Possible explanation:** nothing unexpected; the restored sizes are the ones P1 and
  P2 ran with.
- **Follow-up:** every runnable condition (C0, C1, C2, C4) now has a passing 20-step
  smoke test at its current config hash. C3 is not run in this phase (D-034). The speed
  of C1 to C4 at the restored sizes on the Colab A100 was not re-measured; the 39 and
  37 s per step of O-030 are the last numbers for that host.

## O-037 — A C0 smoke run goes to Modal to measure its cost there, by the user's decision

- **Date:** 2026-12-16
- **Run id(s):** p3_smoke_c0modal_qwen05b_gsm8k_s0 (fallback batch F3)
- **What was seen:** nothing new on Colab; no A100 was requested for this run. The
  last request, earlier the same day, was refused (O-035). The grid's cost is the open
  part of Q29: C0 is about 54 of the grid's 84 A100-hours, and its only measurement
  (212 s per step, 34 GiB of a 40 GB card, O-033) is from a Colab A100-40GB.
- **What was decided:** asked "Run a 20-step C0 smoke test on Modal (about $4) to
  measure its real cost there?", the user answered "Yes, measure C0". The run is meant
  for Modal's hardware, so condition (a) of D-020 (24 hours without a Colab A100, or the
  quota exhausted) does not apply in the usual sense and was not met; the user's answer
  is recorded as a waiver for this batch (D-043). Reason recorded for the run:
  `user_waived_24h_rule`.
- **Follow-up:** the run's results go in the next observation.

## O-038 — Colab refused an A100 six times in 30 minutes for the grid's C1 and C2 runs; they move to Modal by the user's decision

- **Date:** 2026-12-16
- **Run id(s):** q05b__c1__s0, q05b__c2__s0, q05b__c1__s1, q05b__c2__s1, q05b__c1__s2,
  q05b__c2__s2 (fallback batch F4)
- **What was seen:** `colab new --gpu A100` was refused six times in a row with
  `Service Unavailable`, each request taking about 3 minutes: 03:31:07 to 03:34:19,
  03:36:19 to 03:39:32, 03:41:32 to 03:44:45, 03:46:45 to 03:49:58, 03:51:58 to
  03:55:10 and 03:57:10 to 04:00:23 UTC on 2026-12-17 (the evening of 2026-12-16 local
  time). The request before those, 23:30:58 to 23:34:11 UTC, was refused too (O-035).
  No session was assigned at any point; the balance stayed at 670.72 compute units. The
  request loop was stopped after the sixth refusal. No L4 was requested: a grid run may
  not use one.
- **What was decided:** asked to start the six runs on Colab, the user answered "Start
  C1 and C2", and during the refusals added "if colab keeps refusing, use modal for C1
  and C2". Six refusals over 30 minutes is my reading of "keeps refusing". Condition
  (a) of D-020 (24 hours without a Colab A100, or the quota exhausted) was not met; the
  user waived it for this batch (D-046). Reason recorded for each run:
  `user_waived_24h_rule`.
- **Possible explanation:** not known. Colab has refused an A100 at every attempt in
  this project since 2026-11-25 except one (the A100-40GB of O-033): O-006, O-012,
  O-014, O-019, O-025, O-035 and this entry.
- **Follow-up:** the runs' results go in later observations, one per batch of finished
  runs (D-044). Where C4 and C0 run is Q30 in DECISIONS.md.

## O-039 — C0 smoke run on Modal's A100-80GB: 180 s per step, 15% faster than on the Colab A100-40GB; same memory, same mismatch

- **Date:** 2026-12-16
- **Run id(s):** p3_smoke_c0modal_qwen05b_gsm8k_s0 (C0, seed 0, 20 steps, Modal, NVIDIA
  A100 80GB PCIe, config hash `191e48196507`, the same as p3_smoke_c0fp32 of O-033;
  fallback batch F3, approval 384e4455a7ad). Raw logs:
  `results/raw/p3_smoke_c0modal_qwen05b_gsm8k_s0/` (with `modal_console.log`). Plots:
  `results/smoke/p3_smoke_c0modal_qwen05b_gsm8k_s0_mismatch_curve.png` and
  `..._training_curve.png`.
- **What was seen:** `OK: 20 steps, every required metric logged at every step, 2
  validations saved per problem`, `[modal] launch.py exited with code 0`; 215 tests
  passed in the container first.
  - **Speed:** 180.1 s per step on average (sampling 80.5, the trainer's scoring pass
    28.8, the update 69.6), against 211.8 s on the Colab A100-40GB (sampling 109.6,
    O-033). The difference is almost all in sampling; scoring and the update are within
    2 s of the Colab run.
  - **Speed follows response length:** steps 1 to 14 took 179 to 204 s at 276 to 341
    tokens per response; steps 17 to 20 took 131 to 158 s at 213 to 246 tokens. A
    straight-line fit over the 20 steps gives 35 s + 0.49 s per token of mean response
    length: about 143 s per step at 220 tokens, the length C1 settled at in P2 (O-023).
  - **Memory:** peak 34.0 GiB allocated, 39.3 GiB reserved, on an 81.9 GiB card; the
    same 34.0 GiB as on the 40 GB card (O-033), where it left under 1 GiB spare.
  - **Mismatch:** mean |log ratio| 2.3e-6 to 3.2e-6 per token (mean 2.7e-6), k3 KL
    1.2e-11 to 2.0e-11, largest importance ratio 1 + 1.5e-4, no token with |log ratio|
    above 0.1. The same as on Colab.
  - **Training:** reward 0.043 at step 1 to 0.572 at step 20 (0.600 in the Colab run);
    validation flex 0.468 at step 0 and 0.456 at step 20, strict 0.002 to 0.452.
  - **Shutdown noise:** after the OK line the console shows `DataLoader worker ... is
    killed by signal: Killed` and a wandb teardown traceback from the Ray worker. The
    C1 smoke run of O-036 printed the same kind of tracebacks at shutdown and also
    exited with code 0.
  - **Cost:** 1.14 hours from launch to exit, $3.43 (settled).
- **What a 300-step C0 run would cost on Modal (estimate, not measured):** about 20
  steps at 180 s and 280 at about 145 s is 12.4 hours; with 13 validations and start-up
  about 12.7 hours, $38 per run and $115 for three seeds. If responses stay long, 15
  hours and $45 per run, $135 for three. This is for the PCIe host; Modal also assigns
  A100-SXM4 hosts, where C1 ran up to 1.8 times slower in P2 (O-023), and C0 has not
  been measured on one. The fallback line has $59 uncommitted while batch F4's
  worst-case reservations stand, and an estimated $71 to $95 once that batch settles:
  three C0 seeds do not fit under the $150 cap.
- **The same estimate for Colab:** 212 s per step measured, about 15 hours per run with
  the same shortening, about 144 compute units per run and 430 for three seeds, against
  a balance of 670.72 that the C1 and C2 runs are no longer using.
- **Possible explanation:** sampling in C0 is HF `generate` in fp32, limited by the
  host's CPU as well as the GPU; the two machines differ in both. The 80 GB card does
  not speed C0 up by itself, because the micro-batch sizes are fixed by the condition
  (D-041).
- **Follow-up:** where C0's grid runs go is Q30 (with the rest of Q29) in DECISIONS.md.

## O-040 — The grid's C4 runs go to Modal after C1 and C2, by the user's decision

- **Date:** 2026-12-16
- **Run id(s):** q05b__c4__s0, q05b__c4__s1, q05b__c4__s2 (fallback batch F5)
- **What was seen:** nothing new on Colab; no A100 was requested for these runs. The
  last seven requests, the same day, were refused (O-035, O-038), and the six C1 and C2
  grid runs are training on Modal's A100-80GB (batch F4).
- **What was decided:** asked "Run the three C4 grid runs on Modal as well, once C1 and
  C2 finish?", with "Try Colab first" as the other answer, the user answered "C4 on
  Modal". Condition (a) of D-020 (24 hours without a Colab A100, or the quota
  exhausted) was not met; the user waived it for this batch (D-047). Reason recorded for
  each run: `user_waived_24h_rule`.
- **Possible explanation:** not applicable.
- **Follow-up:** the three runs start when the six C1 and C2 runs have finished. Their
  results go in a later observation (D-044).

## O-041 — q05b__c2__s0 was cancelled on Modal at step 252 of 300, 3.0 hours into a 4.0 hour launch; the step-250 checkpoint is intact

- **Date:** 2026-12-17
- **Run id(s):** q05b__c2__s0 (fallback batch F4, approval 2a418c63aa14, Modal app
  ap-5kIeT5BPDycO7hRnvyTT8M)
- **What was seen:**
  - Launched 04:02:18 UTC, training from 04:03:43 on an NVIDIA A100-SXM4-80GB host. At
    07:03:24 UTC the container logged "Received a cancellation signal while processing
    input" and "Runner terminated."; the local client then failed with "RemoteError:
    Function call was cancelled by user or a failure" (exit code 1). That is 3 h 01 min
    after launch; the launch's cap was 4.0 hours, so this is not the time cap.
  - Nothing in this session stopped the app: the last Modal command before it was a
    fetch of another run at 06:15 UTC. Whether it was stopped from the Modal dashboard
    or by Modal itself cannot be told from the console.
  - State left on the Volume: `metrics.jsonl` runs to step 252, validations 0 to 250
    are saved, checkpoints 100, 200, 225 and 250 are there, and
    `latest_checkpointed_iteration.txt` reads 250 (checkpoint saved 07:02:01 UTC).
    Validation accuracy (flex) at step 250: 0.570.
  - It was the slowest of the six runs throughout: 39.2, 38.7, 40.7, 40.2 and 43.8 s per
    step over steps 1-50, 51-100, 101-150, 151-200 and 201-250 (mean 40.5), against
    19.5 to 23.4 s for the other five. Its responses were also the longest: mean
    response length 306 tokens (333 over the last 50 steps), against 203 to 285 for the
    other five. Another run on the same host type, q05b__c1__s0, ran at 20.4 s per step.
  - Cost: settled at 3.03 hours, $9.11. Console:
    `results/raw/q05b__c2__s0/modal_console_launch1.log`.
- **Possible explanation:** not known. The host type alone does not explain the speed
  (q05b__c1__s0 and q05b__c2__s1 were on A100-SXM4 hosts too, at 20.4 and 23.0 s per
  step), and longer responses explain only part of it (O-039's fit for C0 was about
  0.5 s per token of mean length; here 306 against 285 tokens goes with 40.5 against
  23.0 s). A degraded host that Modal then withdrew would fit both the slowness and the
  cancellation, but nothing in the console confirms it.
- **Follow-up:** relaunch to resume from step 250 (D-048). The resumed launch re-executes
  steps 251 and 252; `runlog.read_metrics` keeps the later record of each step. Its host
  and speed go in the batch observation.

## O-042 — The three C4 launches were cancelled five minutes in; the cancellations follow this laptop going to sleep, and so did q05b__c2__s0's (corrects O-041)

- **Date:** 2026-12-17
- **Run id(s):** q05b__c4__s0, q05b__c4__s1, q05b__c4__s2 (batch F5, approvals f8f99bf75a17,
  ada32d891950, 4643fc30128b; Modal apps ap-umlT6ffDrGppQ13lvswp7U,
  ap-Pf9ODr26oN2Z4q5GUyYyWs, ap-BCDlhK89FDSkp03QWEqwEW); q05b__c2__s0, first launch
- **What was seen:**
  - The three C4 runs were launched at 07:53:52, 07:54:07 and 07:54:22 UTC, once
    q05b__c2__s0 had finished (D-047). Each passed its tests in the container (222
    passed, 1 skipped), all on A100-SXM4-80GB hosts. At 07:59:19, 07:59:21 and 07:59:22
    UTC all three logged "Received a cancellation signal while processing input" and
    the local clients failed with "RemoteError: Function call was cancelled by user or a
    failure". q05b__c4__s1 had logged steps 1 and 2; the other two had not finished
    step 1. No checkpoints. Settled at 0.10 hours each, $0.90 together. Consoles:
    `results/raw/q05b__c4__s{0,1,2}/modal_console_launch1.log`.
  - `pmset -g log` on the laptop that launched them: the lid was closed at 06:59:02 UTC
    ("Clamshell Sleep"), with short wakes until 07:01:18 UTC. q05b__c2__s0 was
    cancelled at 07:03:24 UTC, 2 min 6 s later. The laptop was then awake in the
    background on mains power from 07:26:29 to 07:55:17 UTC, which is when the resumed
    q05b__c2__s0 launch ran to its end (07:27 to 07:51) and the C4 runs were launched;
    it went back to sleep at 07:57:12 UTC, and the three C4 runs were cancelled 2 min 7
    to 10 s after that. The laptop has been asleep since, with wakes of a few seconds
    every 5 to 17 minutes.
  - The five C1 and C2 runs that finished in one launch did so by 06:15 UTC, before the
    lid was closed. `caffeinate -i`, which every launch ran under, prevents sleep from
    idleness but not from closing the lid.
- **Possible explanation:** `modal/app.py` started the container with `train.remote(...)`,
  a call that the local client waits on. Four containers in two events were cancelled
  just over two minutes after that client fell silent, and none while it was awake, so
  Modal appears to cancel a waited-on call when its client stops responding, also
  under `modal run --detach`. This is inferred from the timing; Modal's own message
  does not name a cause. It replaces O-041's guess of a failing host, for which there
  was no evidence. What O-041 recorded about that host's speed stands and is still
  unexplained: the same run did 26 to 27 s per step on the PCIe host after resuming,
  with responses of the same length, against 42 s before.
- **Follow-up:** start the container with a spawned call that no client waits on, and
  try it on q05b__c4__s0 before launching the other two (D-049). The second launches
  start from step 0 (there is no checkpoint); `run_meta.json` will list both launches,
  and q05b__c4__s1's two logged steps are superseded by the new ones.

## O-043 — Grid, first batch: the six C1 and C2 runs finished 300 steps; numbers recorded, no conclusions drawn

- **Date:** 2026-12-17
- **Run id(s):** q05b__c1__s0, q05b__c1__s1, q05b__c1__s2, q05b__c2__s0, q05b__c2__s1,
  q05b__c2__s2 (fallback batch F4, D-046)
- **Figure:** `results/figures/quicklook_2026-12-17.png` (validation accuracy and k3 KL
  against step; mean and lowest-to-highest band over the three seeds of each condition),
  from `results/summary.parquet`. All numbers below are from that file unless a console
  is named.
- **Completion:** each run's own check passed ("OK: 300 steps, every required metric
  logged at every step, 13 validations saved per problem"), exit code 0. No non-finite
  log ratio in any run. q05b__c2__s0 took two launches (O-041, O-042, D-048); the other
  five took one.
- **Validation accuracy (flex extractor, greedy, 500 test problems), by step:**

  | step | c1 s0 | c1 s1 | c1 s2 | c2 s0 | c2 s1 | c2 s2 | C1 mean | C2 mean |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 0.460 | 0.470 | 0.482 | 0.474 | 0.474 | 0.470 | 0.471 | 0.473 |
  | 25 | 0.474 | 0.470 | 0.466 | 0.482 | 0.460 | 0.482 | 0.470 | 0.475 |
  | 50 | 0.484 | 0.490 | 0.466 | 0.478 | 0.504 | 0.508 | 0.480 | 0.497 |
  | 75 | 0.514 | 0.480 | 0.498 | 0.502 | 0.508 | 0.530 | 0.497 | 0.513 |
  | 100 | 0.518 | 0.512 | 0.490 | 0.536 | 0.470 | 0.534 | 0.507 | 0.513 |
  | 125 | 0.546 | 0.538 | 0.498 | 0.524 | 0.520 | 0.554 | 0.527 | 0.533 |
  | 150 | 0.532 | 0.564 | 0.520 | 0.534 | 0.556 | 0.560 | 0.539 | 0.550 |
  | 175 | 0.550 | 0.556 | 0.534 | 0.552 | 0.556 | 0.550 | 0.547 | 0.553 |
  | 200 | 0.522 | 0.556 | 0.516 | 0.550 | 0.548 | 0.556 | 0.531 | 0.551 |
  | 225 | 0.550 | 0.554 | 0.534 | 0.568 | 0.540 | 0.552 | 0.546 | 0.553 |
  | 250 | 0.540 | 0.564 | 0.534 | 0.570 | 0.538 | 0.544 | 0.546 | 0.551 |
  | 275 | 0.538 | 0.562 | 0.536 | 0.556 | 0.550 | 0.550 | 0.545 | 0.552 |
  | 300 | 0.578 | 0.564 | 0.568 | 0.564 | 0.570 | 0.558 | 0.570 | 0.564 |

  Strict accuracy is 0.002 to 0.006 at step 0; at step 25 it is 0.424 to 0.448 in C1
  and 0.470 to 0.472 in C2. From step 50 on, strict and flex are within 0.010 of each
  other at every validation but one (q05b__c2__s1 at step 100: strict 0.508, flex
  0.470).
- **Mismatch (training steps 1 to 300):**
  - k3 KL, mean over steps: C1 7.1e-4, 6.7e-4, 7.5e-4 (seeds 0, 1, 2); C2 1.17e-5,
    1.15e-5, 1.24e-5. Per-step range: C1 4.8e-4 to 1.65e-3; C2 7.2e-6 to 2.0e-5. Neither
    drifts: steps 1-25 against steps 276-300 are 6.4e-4 to 6.5e-4 against 6.2e-4 to
    8.5e-4 in C1, and 1.07e-5 against 1.10e-5 to 1.26e-5 in C2.
  - Mean |log ratio| per token: C1 0.0090 to 0.0096; C2 0.0011 to 0.0012.
  - Largest importance ratio in a run: C1 17.1, 25.1, 11.3; C2 1.71, 1.59, 1.43. Mean
    p99 ratio: C1 1.11 to 1.12; C2 1.014 to 1.015.
  - Fraction of tokens with |log ratio| > 0.1: C1 2.6% to 2.8%; C2 0.009% to 0.011%.
- **Training reward and entropy:**
  - Reward, mean of steps 276-300: C1 0.724, 0.710, 0.713; C2 0.724, 0.722, 0.730.
  - Early steps differ between the conditions in all three seeds. Reward at step 10:
    C1 0.04, 0.07, 0.06; C2 0.20, 0.22, 0.22. At step 25: C1 0.26, 0.25, 0.27; C2 0.45,
    0.44, 0.53. Mean over steps 1-25: C1 0.127 to 0.140; C2 0.238 to 0.267. By step 100
    both are at 0.63 to 0.69.
  - Entropy rises and then falls in both, earlier in C2: at step 25 C1 is at 0.71 to
    0.76 and C2 at 0.30 to 0.35; at step 50 C1 0.24 to 0.27, C2 0.11 to 0.14; from
    step 100 every run stays between 0.06 and 0.16.
  - Gradient norm, mean (largest): C1 0.70 to 0.77 (1.16 to 1.67); C2 0.64 to 0.83
    (0.98 to 1.11).
  - Mean response length: C1 235, 258, 247 tokens; C2 306, 285, 203. Share of responses
    cut at the length limit: 0.3% in five runs, 1.4% in q05b__c2__s1 (its mean length
    was 452 at step 100).
- **Hosts, speed and cost:** Modal assigned A100-SXM4-80GB to c1 s0, c2 s0 (first
  launch) and c2 s1, and A100 80GB PCIe to c1 s1, c1 s2, c2 s2 and c2 s0's second
  launch. Seconds per step, mean: 20.4, 23.4, 22.8 (C1 seeds 0-2); 38.1, 23.0, 19.5 (C2;
  seed 0 was at 40.5 on its first host and 26 to 27 on its second). Container hours and
  cost: c1 s0 1.82 h $5.47; c1 s1 2.08 h $6.25; c1 s2 2.03 h $6.10; c2 s0 3.03 + 0.45 h,
  $10.46; c2 s1 2.05 h $6.16; c2 s2 1.75 h $5.26. Batch F4: 13.21 hours, $39.70
  (`scripts/status.py` counts 13.04 A100-hours from launch start to last metric).
- **Things that were not expected:**
  1. *The same checkpoint validated twice gives two numbers.* q05b__c2__s0 was validated
     at step 250 by its first launch (A100-SXM4: flex 0.570, strict 0.572) and again
     from the saved step-250 checkpoint by its second (A100 PCIe: flex 0.562, strict
     0.564; `results/raw/q05b__c2__s0/modal_console.log`). `metrics.jsonl`, and so the
     summary and the figure, hold the first value; `validation/250.jsonl` was
     overwritten and holds the second launch's answers. Q31.
  2. *Step-0 validation is not one number either.* The untrained model, decoded
     greedily, scores 0.460, 0.470 and 0.482 in the three C1 runs and 0.474, 0.474 and
     0.470 in the C2 runs. Two of the C1 values are from the same host type.
  3. *C2's reward rises sooner than C1's* (above). The same was seen in the smoke runs
     (O-030; in the summary, step 20 reward is 0.47 and 0.59 in the two C2 smoke runs
     against 0.22 to 0.29 in the three C1 runs).
  4. *Strict accuracy above flex.* The flex extractor is not a superset of the strict
     one: strict is the higher of the two in 19 of the 78 validations (flex in 23),
     mostly by one problem, but by 19 problems in q05b__c2__s1 at step 100 (0.508
     against 0.470).
  5. *q05b__c2__s1 had stretches of long responses.* In 28 steps between 13 and 106 more
     than 2% of its responses were cut at the length limit (no other run has more than
     3 such steps, all before step 26): up to 28% at step 69 (mean length 551 tokens)
     and 21% at step 98 (506 tokens). Training reward stayed at 0.57 to 0.71 through
     steps 94 to 104. Its step-100 validation, taken inside the second stretch, is its
     lowest after step 25 and the one with the large strict-flex gap. By step 108 the
     cut share was back to 0.2%.
  6. *Errors printed during shutdown.* After step 300 and the last validation, five of
     the six finished launches printed "RuntimeError: DataLoader worker (pid ...) is
     killed by signal: Killed." and all six a wandb "BrokenPipeError" from an exit
     hook. The run's check line and exit code 0 come after them.
  7. *The resumed run joins up.* q05b__c2__s0 at steps 249 to 253: reward 0.79, 0.73,
     0.73, 0.76, 0.69; k3 1.14e-5, 1.07e-5, 1.21e-5, 1.25e-5, 1.22e-5; entropy 0.071 to
     0.076. No jump at step 251 (D-048's revisit condition).
- **Possible explanation:**
  - For 1 and 2: greedy decoding in 16-bit precision is not bit-reproducible across
    hosts or batch layouts, and a near-tie early in an answer changes the answer.
    Taken at face value, one validation point carries about 0.01 of noise that has
    nothing to do with training; the differences between C1 and C2 in the table are of
    that size or smaller at most steps. Not tested.
  - For 3: C2 differs from C1 on the trainer side as well as in mismatch: fp16 forward
    and backward passes with loss scaling (ShardedGradScaler), against bf16 in C1. This
    batch cannot tell those apart. C4 has C1's trainer and C0 has neither engine's
    precision, so they are the runs that can.
  - For 5: not known; nothing else in that run's metrics moves with it (entropy 0.12
    to 0.15, gradient norm 0.50 to 0.98, k3 9.4e-6 to 1.4e-5 over steps 84 to 112).
  - For 6: worker processes being torn down while the container exits; not looked into.
- **Recorded, not concluded (D-044):** the condition differences above are observations
  from three seeds and one quick look. The pre-registered analysis has not been run.
- **Follow-up:** Q31 (which validation value stands at a resumed step). The three C4
  runs were relaunched at 11:49:42, 11:54:55 and 11:55:08 UTC with the spawning launcher
  (D-049; approvals 50cbe1cac19b, f9e194f91413, f262f19a5984). q05b__c4__s0 was still
  training five minutes after its launching client had exited. Their results go in the
  next batch observation. C0's place is still open (Q30).

## O-044 — Grid, second batch: the three C4 runs finished 300 steps; numbers recorded, no conclusions drawn

- **Date:** 2026-12-17
- **Run id(s):** q05b__c4__s0, q05b__c4__s1, q05b__c4__s2 (fallback batch F5, D-047);
  C1 and C2 numbers from O-043 are repeated where they are set beside C4's.
- **Figure:** `results/figures/quicklook_2026-12-17.png`, from `results/summary.parquet`.
  The file has the same name as the one O-043 points to (one file per date) and replaces
  it: it now draws nine finished runs. The C1 and C2 lines are drawn from the same rows
  as before.
- **Completion:** each run's own check passed ("OK: 300 steps, every required metric
  logged at every step, 13 validations saved per problem"), exit code 0, no non-finite
  log ratio. Each run took two launches: the first was cancelled five minutes in (O-042)
  and the second started again from step 0, there being no checkpoint, and ran to the
  end with no client attached (D-049). Nine of the grid's twelve runs are now done; the
  three C0 runs have not started (Q30).
- **Validation accuracy (flex extractor, greedy, 500 test problems), by step:**

  | step | c4 s0 | c4 s1 | c4 s2 | C4 mean | C1 mean | C2 mean |
  |---|---|---|---|---|---|---|
  | 0 | 0.474 | 0.484 | 0.474 | 0.477 | 0.471 | 0.473 |
  | 25 | 0.466 | 0.448 | 0.470 | 0.461 | 0.470 | 0.475 |
  | 50 | 0.488 | 0.502 | 0.468 | 0.486 | 0.480 | 0.497 |
  | 75 | 0.510 | 0.488 | 0.488 | 0.495 | 0.497 | 0.513 |
  | 100 | 0.522 | 0.522 | 0.504 | 0.516 | 0.507 | 0.513 |
  | 125 | 0.534 | 0.562 | 0.534 | 0.543 | 0.527 | 0.533 |
  | 150 | 0.546 | 0.538 | 0.558 | 0.547 | 0.539 | 0.550 |
  | 175 | 0.558 | 0.500 | 0.554 | 0.537 | 0.547 | 0.553 |
  | 200 | 0.532 | 0.552 | 0.564 | 0.549 | 0.531 | 0.551 |
  | 225 | 0.560 | 0.560 | 0.552 | 0.557 | 0.546 | 0.553 |
  | 250 | 0.540 | 0.566 | 0.596 | 0.567 | 0.546 | 0.551 |
  | 275 | 0.568 | 0.552 | 0.578 | 0.566 | 0.545 | 0.552 |
  | 300 | 0.572 | 0.562 | 0.584 | 0.573 | 0.570 | 0.564 |

  Step 300 by seed: C4 0.572, 0.562, 0.584; C1 0.578, 0.564, 0.568; C2 0.564, 0.570,
  0.558. The three conditions' ranges overlap. Strict accuracy at step 25 is 0.438,
  0.404, 0.456 (C1 0.424 to 0.448); from step 50 on strict and flex are within 0.008 of
  each other in all three runs.
- **Mismatch (training steps 1 to 300):** C4 measures as C1 does, as it should: its
  engines and precisions are C1's.
  - k3 KL, mean over steps: 7.2e-4, 7.5e-4, 6.6e-4 (C1 7.1e-4, 6.7e-4, 7.5e-4). Per-step
    range 5.1e-4 to 1.1e-3. Steps 1-25 against steps 276-300: 6.5e-4 to 6.7e-4 against
    6.7e-4 to 8.8e-4.
  - Mean |log ratio| per token 0.0093 to 0.0099 (C1 0.0090 to 0.0096). Fraction of
    tokens with |log ratio| > 0.1: 2.7% to 2.9% (C1 2.6% to 2.8%). Mean p99 importance
    ratio 1.11 to 1.12 (C1 the same).
  - Largest importance ratio in a run, before the cap: 10.1, 7.3, 12.3 (C1 17.1, 25.1,
    11.3).
- **What the correction did (C4 only, `rollout_corr/rollout_is_*`):** the weight is
  min(ratio, 2) per token (D-035).
  - Share of tokens whose ratio was above the cap: 5.0e-5, 5.0e-5, 3.5e-5 on average
    (about 1 token in 20,000 to 29,000); the largest share in any step is 2.1e-4.
  - Share of tokens with a ratio below 0.5 (not changed by the cap, only counted):
    1.2e-4, 1.2e-4, 8.2e-5. The smallest weight in a run: 0.003, 0.021, 0.015.
  - The weights over a batch: mean 1.000 (0.9996 to 1.0000 over the steps), standard
    deviation 0.036 to 0.038, effective sample size 0.9985 to 0.9987 of the batch.
  - Per sequence (the mean of a response's token weights): 0.988 and 1.015 on average
    for the lowest and the highest sequence of a step; the extremes over a run are 0.82
    and 1.18. No sequence's mean ratio, before the cap, was outside 0.5 to 2.
  - Definitions read from verl 0.9.1, `verl/trainer/ppo/rollout_corr_helper.py`
    (`compute_is_metrics`): the two shares are counted on the ratios before the cap;
    mean, standard deviation, smallest weight and effective sample size are of the
    weights as applied.
- **Training reward and entropy:**
  - Reward, mean of steps 276-300: 0.721, 0.712, 0.720 (C1 0.724, 0.710, 0.713; C2
    0.724, 0.722, 0.730).
  - Early steps follow C1, not C2. Reward at step 10: 0.04, 0.04, 0.05 (C1 0.04 to
    0.07; C2 0.20 to 0.22). At step 25: 0.26, 0.24, 0.30 (C1 0.25 to 0.27; C2 0.44 to
    0.53). Mean over steps 1-25: 0.116 to 0.150 (C1 0.127 to 0.140; C2 0.238 to 0.267).
    Mean over steps 76-100: 0.629 to 0.633 (C1 0.609 to 0.631; C2 0.633 to 0.660).
  - Entropy at step 25: 0.78, 0.79, 0.73 (C1 0.71 to 0.76); at step 50: 0.28, 0.27,
    0.27 (C1 0.24 to 0.27). From step 100 it is between 0.07 and 0.16 in seeds 1 and 2;
    seed 0 has one rise, to 0.15 to 0.22 at steps 116 to 119 (reward 0.61 to 0.67 at
    those steps, response length unchanged), and is otherwise in the same range.
  - Gradient norm, mean (largest): 0.76 (1.09), 0.78 (1.15), 0.72 (1.01).
  - Mean response length 234, 237, 236 tokens. Share of responses cut at the length
    limit 0.3% to 0.4%; no stretch of long responses (at most two steps above 2%, all
    before step 27).
- **Hosts, speed and cost:** second launches ran on A100-SXM4-80GB (seeds 0 and 1) and
  A100 80GB PCIe (seed 2). Seconds per step, mean: 25.9, 25.8, 22.4 (C1: 20.4 on SXM4,
  23.4 and 22.8 on PCIe). Container hours and cost of the second launches: s0 2.32 h
  $6.98; s1 2.30 h $6.92; s2 2.00 h $6.01. With the cancelled first launches (0.10 h,
  $0.30 each): batch F5 6.92 hours, $20.81. Fallback line after settling: $79.23
  committed of $150 (`scripts/modal_budget.py --status`). `scripts/status.py` counts
  19.73 A100-hours for the nine finished runs.
- **Things that were not expected:**
  1. *The same seed does not give the same run.* q05b__c4__s1 was started twice from
     step 0 with the same config and seed, both times on an A100-SXM4-80GB host. The
     first launch's four steps and the second's first four are both in
     `results/raw/q05b__c4__s1/metrics.jsonl`: reward 0.035, 0.035, 0.033, 0.051
     against 0.035, 0.037, 0.035, 0.033; entropy at step 1 0.624 against 0.539; mean
     response length at step 1 330.1 against 324.5. The summary keeps the second
     launch's records (the later record of a step replaces the earlier).
  2. *Step-0 validation moved by six problems between launches, twice.* The untrained
     model scored 0.472 in q05b__c4__s1's first launch and 0.484 in its second (same
     host type), and 0.462 then 0.474 in q05b__c4__s2 (SXM4, then PCIe). Over all step-0
     validations of the grid so far (nine finished runs and these two cancelled
     launches) the range is 0.460 to 0.484. This adds to items 1 and 2 of O-043 and to
     Q31.
  3. *q05b__c4__s1 dips at step 175* (0.500, between 0.538 at step 150 and 0.552 at
     step 200; strict 0.502). Training reward (0.57 to 0.76 over steps 168 to 182),
     entropy, response length and the share of cut responses show nothing at those
     steps. It is 19 problems below the step before; validations of the same weights
     have differed by 4 to 6 problems between two launches of a run and by up to 12
     across runs (item 2).
  4. *q05b__c4__s2 peaks at step 250* (0.596, the highest validation in the grid so
     far) and is at 0.584 at step 300.
  5. The same shutdown tracebacks as in O-043 item 6 (three per run), after step 300
     and before the run check.
- **Possible explanation:** none offered for items 1 and 2 beyond the obvious
  candidates, not tested: the rollout engine's sampling is not fixed by the seed across
  launches, and greedy decoding in bf16 can break near-ties differently from one launch
  to the next. That the cap touched about 1 token in 20,000 means C4's update differs
  from C1's mainly through the weights below the cap (standard deviation 0.037), which
  is small beside the difference between two launches of the same seed in item 1.
- **Recorded, not concluded (D-044):** C4's step-300 mean is 0.573 against C1's 0.570
  and C2's 0.564, each over three seeds, with validation noise of the size in item 2.
  The pre-registered analysis, not this entry, decides what these numbers mean.
- **Follow-up:** C0 (three runs) is the last of the grid; where it runs is open (Q30).
  Q31 (which validation stands at a resumed step) is open. A measurement of validation
  repeatability (the same checkpoint validated several times on one host) has not been
  planned; it would need a decision.

## O-045 — The grid's C0 runs go to Modal, by the user's decision; the cap lets only seed 0 start

- **Date:** 2026-12-17
- **Run id(s):** q05b__c0__s0, q05b__c0__s1, q05b__c0__s2 (fallback batch F6)
- **What was seen:** nothing new on Colab; no A100 was requested for these runs. Every
  request on 2026-12-16 was refused (O-035, O-038). The nine C1, C2 and C4 grid runs
  finished on Modal's A100-80GB (O-043, O-044). The fallback line stands at $79.23
  committed of $150, $70.77 uncommitted (`scripts/modal_budget.py --status`).
- **What was decided:** asked "Where should the three C0 grid runs go?", with "Try
  Colab" and "Raise Modal cap" as the answers offered, the user answered "run on modal".
  Condition (a) of D-020 (24 hours without a Colab A100, or the quota exhausted) was not
  met; the user waived it for this batch (D-050). Reason recorded for each run:
  `user_waived_24h_rule`. The answer names no new cap, so the cap is unchanged: one C0
  run reserves $48.11 at a 16-hour limit, so q05b__c0__s0 starts and the other two wait
  for the user's answer to Q32.
- **Possible explanation:** not applicable.
- **Follow-up:** q05b__c0__s0's launch, host and first steps go in the next entry; the
  batch's results in a later one (D-044).

## O-046 — q05b__c0__s0 started on Modal on an A100-SXM4 host: 226 to 230 s per step at first, about 20% slower than the C0 smoke run; the 16-hour limit will be close

- **Date:** 2026-12-17
- **Run id(s):** q05b__c0__s0 (C0, seed 0, 300 steps; fallback batch F6, approval
  52117d0db0e3, app ap-E2YtNjeZAcunRlU5uW7Udj, function call
  fc-01MA2MK8SRN8PYBV0A4Q22PXG3). Launched 18:35:23 UTC from commit e1caa99 with
  DECISIONS.md, OBSERVATIONS.md and modal/budget.yaml modified (D-050, O-045, Q32, batch
  F6). Console read with `modal app logs`; it will be saved with the run's files when
  the run ends.
- **What was seen:**
  - 222 tests passed in the container (1 skipped). GPU: NVIDIA A100-SXM4-80GB. The
    launching client exited at 18:35:35 UTC and the run went on (D-049).
  - Step-0 validation logged at 18:41:50 UTC. Step 1: 225.5 s (sampling 116.5 s), mean
    response length 302 tokens, reward 0.037. Step 2: 229.8 s (sampling 122.5 s), 318
    tokens, reward 0.047.
  - Mismatch at steps 1 and 2: mean |log ratio| 2.5e-6, k3 KL 1.3e-11: the level of the
    C0 smoke runs (O-033, O-039).
  - The C0 smoke run on an A100 80GB PCIe host took 179 to 204 s per step at 276 to 341
    tokens, with sampling at 80.5 s on average (O-039). At these lengths its fit (35 s +
    0.49 s per token) gives 183 to 191 s, so this host is about 20% slower, and the
    difference is in sampling (HF `generate`), as between Colab and Modal in O-039.
  - A second C0 launch is refused by the budget check, as expected: "worst case $48.11
    (16.0 h x $3.01/h) exceeds what is left of the $150.00 fallback cap: $22.66".
- **Projection (estimate, not measured):** if the 20% holds once responses shorten to
  220 to 235 tokens, steps will take about 175 to 180 s: 300 steps in about 15.3 hours,
  and with 13 validations and start-up about 15.8 to 16 hours. The limit is 16.0 hours,
  so the run may be cut by Modal in its last 25 steps.
- **Possible explanation:** C0 samples with HF `generate` in fp32, which is bound by the
  host's CPU as well as its GPU (O-039); the SXM4 hosts were also the slower ones for
  some C1, C2 and C4 runs (O-043, O-044).
- **Follow-up:** the run is left on this host. If Modal cuts it at 16 hours, it resumes
  from its last checkpoint (every 25 steps) in a second launch, which needs at most
  about 2 hours ($6) and fits in the $22.66 left; that would be a new approval and a
  new entry. Stopping it now to try for a PCIe host was considered and not done: a
  second draw may give the same host type, and the cut costs at most 25 steps.

## O-047 — q05b__c0__s1 and q05b__c0__s2 started on Modal after the cap was raised; the three C0 runs' first steps take 187 to 252 s, and host type does not order them

- **Date:** 2026-12-17
- **Run id(s):** q05b__c0__s1 (approval d3cb9a50ddf8, app ap-6ShZqvzVUbS11MvoNTTZoE,
  function call fc-01MA2NRN9GZJ7YTG614J9JC3K7, launched 18:55:48 UTC), q05b__c0__s2
  (approval 74720e351507, app ap-DyLoeoLbfGM05tMCNM6D1X, function call
  fc-01MA2NS1RAGHWH3QJKETR0VN4W, launched 18:56:01 UTC), and q05b__c0__s0 (O-046).
  Fallback batch F6, reason `user_waived_24h_rule` (O-045); cap $250 (D-051). Seeds 1
  and 2 have an 18.0-hour limit, worst case $54.12 each; seed 0 keeps its 16.0 hours.
  Launched from commit e1caa99 with CLAUDE.md, DECISIONS.md, OBSERVATIONS.md, README.md,
  modal/budget.yaml, modal/ledger.jsonl and tests/test_modal_budget.py modified.
- **What was seen (consoles read with `modal app logs` at 19:06 UTC):**
  - 222 tests passed (1 skipped) in each container. Hosts: seed 1 NVIDIA A100-SXM4-80GB,
    seed 2 NVIDIA A100 80GB PCIe (seed 0: A100-SXM4-80GB).
  - Seed 1, step 1: 186.7 s (sampling 80.2 s) at 328 tokens per response; reward 0.033;
    k3 KL 1.3e-11.
  - Seed 2, step 1: 207.5 s (sampling 100.4 s) at 312 tokens; reward 0.035; k3 KL
    1.3e-11.
  - Seed 0, steps 4 to 6: 234.2, 251.7, 233.6 s (sampling 124 to 139 s) at 310 to 326
    tokens; reward 0.07, 0.12, 0.18; k3 KL 1.4e-11 to 1.6e-11.
  - So the two SXM4 hosts are the fastest and the slowest of the three (sampling 80 s
    and 117 to 139 s), with the PCIe host between them. The step time outside sampling
    is 105 to 113 s on all three.
  - The fallback line after the three reservations: $235.58 committed of $250.
- **Possible explanation:** not tested. Sampling in C0 is HF `generate`, which depends on
  the host's CPU; Modal's GPU label does not say which CPU a container gets, or how
  loaded the machine is. O-046's "this host type is slower" does not hold as a rule.
- **Follow-up:** seed 0, at 234 s or more per step while responses are long, is likely
  to reach its 16-hour limit before step 300 (O-046); it would then resume from its
  last checkpoint under a new approval, for which $14.42 is uncommitted. Seeds 1 and 2
  are inside their 18 hours at these speeds. Results go in the batch's observation when
  the runs end (D-044).

## O-048 — Resume checks under D-052: five past repeats, 0.008 to 0.012 apart; the two flagged ones are at step 0, where nothing is restored

- **Date:** 2026-12-17
- **Run id(s):** p2_c1_qwen05b_gsm8k_s0, q05b__c2__s0, q05b__c4__s1, q05b__c4__s2 (and
  q05b__c4__s0, which has no check).
- **Table:** `results/resume_checks.parquet`, written by `scripts/build_resume_checks.py`
  from `results/raw/`. First value: the original launch's validation, which stands.
  Second: the later launch's repeat of the same weights.

  | run | step | reason for the new launch | flex, first | flex, repeat | strict, first | strict, repeat | difference in flex | flag |
  |---|---|---|---|---|---|---|---|---|
  | p2_c1_qwen05b_gsm8k_s0 | 50 | stopped on purpose after step 57, to test resuming (O-023) | 0.476 | 0.486 | 0.472 | 0.482 | 0.010 | no |
  | p2_c1_qwen05b_gsm8k_s0 | 275 | 2.5-hour container limit after step 288, then a relaunch after the Volume question of O-023 (O-024) | 0.594 | 0.584 | 0.596 | 0.586 | 0.010 | no |
  | q05b__c2__s0 | 250 | cancelled when the launching laptop slept, at step 252 (O-041, O-042) | 0.570 | 0.562 | 0.572 | 0.564 | 0.008 | no |
  | q05b__c4__s1 | 0 | cancelled when the laptop slept, at step 4; no checkpoint, started again (O-042) | 0.472 | 0.484 | 0.004 | 0.002 | 0.012 | **yes** |
  | q05b__c4__s2 | 0 | the same, before step 1 (O-042) | 0.462 | 0.474 | 0.002 | 0.004 | 0.012 | **yes** |

  Step 275 of the P2 run was repeated twice. The row is launch 4's, read from the
  per-problem file it left; launch 3's repeat (0.588 / 0.590, O-023) is only in that
  entry. q05b__c4__s0's first launch was cancelled before its step-0 validation was
  logged, so there is nothing to compare.
- **What changed in the results:** two rows of `results/summary.parquet`. Step 0 of
  q05b__c4__s1 is now 0.472 (flex) and 0.004 (strict), not 0.484 and 0.002; step 0 of
  q05b__c4__s2 is 0.462 and 0.002, not 0.474 and 0.004. The old and new summaries were
  compared row by row: nothing else differs, and no (run, step) has two validation rows.
  C4's step-0 mean in O-044's table (0.477) becomes 0.469.
  `results/figures/quicklook_2026-12-17.png` was redrawn from the new summary. The
  step-0 range over all validations in the grid is unchanged (0.460 to 0.484, O-044);
  over the standing rows of the nine finished runs it is 0.460 to 0.482.
- **The two flags, checked as D-052 asks:** both are launches that started again from
  step 0. There was no checkpoint (the first launches were cancelled at step 4 and before
  step 1; the first checkpoint is written at step 25), and the second launches' consoles
  have no `Resuming from` or `Loaded ...` line. Optimizer, LR scheduler and dataloader
  start fresh in such a launch, as they should, and the model is the pretrained one in
  both. So there is no restore to fault: the same weights, validated greedily in two
  launches, scored six problems apart, on the same host type for q05b__c4__s1 (O-044).
  The runs had already finished when this rule was made.
- **The resume from a checkpoint, checked the same way though not flagged:** the console
  of q05b__c2__s0's second launch shows `Resuming from .../global_step_250`, then `Loaded
  model`, `Loaded optimizer`, `Loaded rng` and `Loaded lr_scheduler` from that folder, and
  no `No dataloader state found` warning (verl loads `data.pt` whenever it exists). Steps
  251 on joined without a jump (O-043).
- **Not restored by any resume, by design:** the rollout engine's sampling seed count
  starts again in each launch (D-014, D-052).
- **Possible explanation:** validation repeatability, not the resume. All five repeats
  are 4 to 6 problems of 500 from the original, in both directions, with or without a
  checkpoint in between.
- **Follow-up:** Q33 (the five steps whose per-problem file is the later launch's) and
  Q34 (the size of the flag). q05b__c0__s0 is likely to reach its 16-hour limit (O-047);
  its relaunch will be the first resume under the new code, and its check goes in an
  entry of its own with the step, the reason and both values.

## O-049 — Modal preempted all three C0 runs in their first three hours; two started again from step 0, one resumed from step 25 with an identical validation

- **Date:** 2026-12-17
- **Phase:** P4
- **Run id(s):** q05b__c0__s0, q05b__c0__s1, q05b__c0__s2 (all still training when this
  was written, 22:50 UTC; nothing fetched, nothing settled)
- **What was seen:** five times a console printed `Container terminated due to
  preemption. Your Function will be restarted with the same input.`, and Modal started
  the same function call again in a new container within 10 to 20 s (tests run again,
  222 passed each time, then `scripts/launch.py`). Read from the consoles
  (`modal app logs <app> --since 2026-12-17T18:30:00Z --timestamps`; copies go to
  `results/raw/<run>/modal_console.log` when the runs are fetched):

  | Run | Preempted (UTC) | Last step printed | Checkpoint then | Started again from |
  |---|---|---|---|---|
  | q05b__c0__s0 | 20:06:50 | 22 | none | step 0 |
  | q05b__c0__s1 | 20:38:13 | 39 | step 25 | step 25 (`Resuming from .../global_step_25`, `Loaded model`, `Loaded optimizer`) |
  | q05b__c0__s2 | 19:55:39 | 15 | none | step 0 |
  | q05b__c0__s2 | 20:06:05 | none (step-0 validation done) | none | step 0 |
  | q05b__c0__s2 | 21:04:36 | 18 | none | step 0 |

  Work lost: about 1.5 h for seed 0, 0.55 h for seed 1 (steps 26 to 39 and a restart),
  2.15 h for seed 2; about 4.2 A100-hours, $12.7 at $3.007/h, if Modal bills the
  preempted time (its preemption page does not say).
- **Where they stand at 22:50 UTC:**

  | Run | Step | s/step now | Host now | Val acc (flex) so far |
  |---|---|---|---|---|
  | q05b__c0__s0 | 67 | 124 to 131 | A100-SXM4-80GB | 0.468 (0), 0.496 (25), 0.514 (50) |
  | q05b__c0__s1 | 91 | 123 to 125 | A100-SXM4-80GB | 0.468 (0), 0.480 (25), 0.494 (50), 0.542 (75) |
  | q05b__c0__s2 | 35 | 144 to 147 | A100-SXM4-80GB (first launch was on A100 80GB PCIe) | 0.468 (0), 0.470 (25) |

  k3 KL at the validation steps: 1.3e-11 to 2.4e-11. At these speeds, and with no
  further preemption, the runs end near 07:10, 06:10 and 09:40 UTC on 2026-12-18: 12.6,
  11.3 and 14.7 hours after their launches, against approvals of 16, 18 and 18 hours.
- **The resume of q05b__c0__s1, as D-052 asks:** step 25; reason: Modal preemption at
  20:38:13 UTC. First validation at step 25 (20:09:18 UTC): val_acc_flex 0.480,
  val_acc_strict 0.496. Resumed launch's validation of the same checkpoint (20:41:58
  UTC): 0.480 and 0.496. Difference 0.000; not flagged. This container ran the code as
  it was at launch, before D-052: the repeat overwrote `validation/25.jsonl` and wrote
  no `resume_checks.jsonl`. `scripts/build_resume_checks.py` finds an overwritten file
  only when its accuracy differs from the standing record, so as it is it will write no
  row for this resume; the two values above are from the console.
- **Step 0 repeats:** every launch of every seed scored 0.468 (flex) and 0.002 (strict)
  at step 0: seven launches, three seeds. The two step-0 repeats in the C4 runs differed
  by 0.012 (O-048).
- **Speed:** q05b__c0__s0's first launch took 223 s/step over steps 1 to 22; its second,
  on another SXM4 host, took 164 s/step over steps 1 to 23, then 131 (steps 26 to 51)
  and 124 (steps 51 to 67) as responses shortened (217 tokens at step 25, 180 at step
  50). O-046's projection of 15.8 to 16.2 hours came from the first launch's first
  steps and did not allow for either effect.
- **Possible explanation:** Modal runs GPU functions on preemptible capacity and its
  docs say `nonpreemptible` is not supported for GPU functions. The nine C1, C2 and C4
  runs lasted about 2 hours each and none was preempted; the C0 runs last 11 to 15
  hours. A run that is preempted before step 25 has no checkpoint and loses everything.
  The identical validations are consistent with C0's validation being reproducible
  where the vLLM conditions' is not (Q34), but one checkpoint resume is one case.
- **Not known:** whether the function's time limit starts again after a preemption.
  Modal's timeout page says the limit is "per execution attempt" for retries and says
  nothing about preemption. If it starts again, the limit no longer holds a run to its
  approved hours: q05b__c0__s2's fourth container started at 21:04:44 UTC, so its own
  18 hours would end at 15:05 UTC on 2026-12-18, two hours after the approval's.
- **Follow-up:** the actual hours settled for each run count from the first launch, lost
  time included. If any run is still going when its approved hours end (10:35, 12:55
  and 12:56 UTC on 2026-12-18), that is a question for the user before more is spent. A
  restart inside the same function call runs the old code; only a new launch runs
  D-052's. The missing resume-check row for q05b__c0__s1 is to be settled when the run
  is fetched.

## O-050 — q05b__c0__s1 finished 300 steps on Modal after two preemptions; both resumes repeated their validation exactly

- **Date:** 2026-12-18
- **Phase:** P4
- **Run id(s):** q05b__c0__s1 (fallback batch F6, approval d3cb9a50ddf8)
- **What was seen:** the run's own check passed (`OK: 300 steps, every required metric
  logged at every step, 13 validations saved per problem`, then `[modal] launch.py
  exited with code 0` at 06:13:43 UTC on 2026-12-18). Three launches in
  `run_meta.json`, all on NVIDIA A100-SXM4-80GB. Fetched to `results/raw/q05b__c0__s1/`
  with its console (`modal_console.log`, from the launch on). The console's last lines
  before the check are the wandb teardown traceback that ends in `DataLoader worker ...
  is killed by signal: Killed`; eight of the nine finished C1, C2 and C4 consoles have
  the same traceback.
- **The two resumes, as D-052 asks:**

  | Resumed from step | Reason | Last step before | First validation (flex / strict) | Resumed launch's | Difference | Flag |
  |---|---|---|---|---|---|---|
  | 25 | Modal preemption, 20:38:13 UTC 2026-12-17 | 39 | 0.480 / 0.496 | 0.480 / 0.496 | 0.000 | no |
  | 100 | Modal preemption, 23:22:18 UTC 2026-12-17 | 106 | 0.556 / 0.556 | 0.556 / 0.556 | 0.000 | no |

  Both launches ran the code from before D-052, so both rows of
  `results/resume_checks.parquet` come from the console (D-053); the table now has seven
  rows. Each resume's console shows `Loaded model`, `Loaded optimizer`, `Loaded rng` and
  `Loaded lr_scheduler` from the checkpoint. `validation/25.jsonl` and
  `validation/100.jsonl` are the resumed launches' files (Q33).
- **Key numbers** (`results/summary.parquet`, 301 rows for this run, one per step, no
  step twice; the other 3,527 rows are unchanged):
  - val_acc_flex at steps 0 to 300 by 25: 0.468, 0.480, 0.494, 0.542, 0.556, 0.556,
    0.536, 0.544, 0.536, 0.560, 0.564, 0.572, 0.556. Highest 0.572 at step 275; 0.556 at
    step 300.
  - k3 KL: 1.3e-11 to 3.7e-11 over the 300 steps (mean 1.9e-11). Mean |log ratio|
    1.5e-6 to 3.2e-6; p99 of |log ratio| at most 4.0e-5; max importance ratio at most
    1.001; no token with |log ratio| above 0.1 at any step.
  - Train reward: 0.140 over the first 10 steps, 0.720 over the last 25. Entropy 0.66 to
    0.082 (same windows). Grad norm 0.26 to 2.0. Mean response length 310 tokens over
    the first 10 steps, 187 over the last 25.
- **Recorded, not concluded:** step 300 of the nine vLLM runs is 0.564 to 0.578 (C1),
  0.558 to 0.570 (C2) and 0.562 to 0.584 (C4); this run's is 0.556. One C0 seed.
- **Time and cost:** 18:55:48 UTC to 06:13:43 UTC, 11.30 hours against 18 approved;
  settled at $33.98 (reserved $54.12). `status.py` counts 11.19 A100-hours for the run.
  Steps took 115 to 130 s outside the two restarts. The second preemption lost steps 101
  to 106 and about 20 minutes.
- **Possible explanation:** none needed for the run. On the identical repeats: every
  repeat under C0 has been exact so far (the two checkpoint resumes here, and step 0 in
  all seven launches of the three seeds, O-049), where the five repeats under vLLM
  differed by 0.008 to 0.012 (O-048). That bears on Q34.
- **Other two C0 runs at 06:17 UTC:** q05b__c0__s0 at step 248 (about 150 to 160 s/step
  now), q05b__c0__s2 at step 223 (141 s/step); no preemption since O-049. At these
  speeds they end near 08:30 and 09:20 UTC, before their approved hours end (10:35 and
  12:56 UTC).
- **Follow-up:** the batch entry and the twelve-run quicklook figure when the other two
  finish.

## O-051 — q05b__c0__s0 finished 300 steps on Modal after two preemptions; its flex accuracy runs below its strict accuracy from step 100 on

- **Date:** 2026-12-18
- **Phase:** P4
- **Run id(s):** q05b__c0__s0 (fallback batch F6, approval 52117d0db0e3)
- **What was seen:** the run's own check passed (`OK: 300 steps, every required metric
  logged at every step, 13 validations saved per problem`, then `[modal] launch.py
  exited with code 0` at 09:12:17 UTC). Three launches in `run_meta.json`, all on
  NVIDIA A100-SXM4-80GB. Fetched to `results/raw/q05b__c0__s0/` with its console
  (`modal_console.log`, from the launch on). The tracebacks at the end of the console
  are the wandb teardown one of O-050.
- **The restart and the resume, as D-052 asks:**

  | From step | Reason | Last step before | First validation (flex / strict) | Later launch's | Difference | Flag |
  |---|---|---|---|---|---|---|
  | 0 (no checkpoint yet) | Modal preemption, 20:06:50 UTC 2026-12-17 | 22 | 0.468 / 0.002 | 0.468 / 0.002 | 0.000 | no |
  | 275 | Modal preemption, 08:01:15 UTC 2026-12-18 | 289 | 0.576 / 0.578 | 0.576 / 0.578 | 0.000 | no |

  Both launches ran the code from before D-052. The step-0 row of
  `results/resume_checks.parquet` comes from the second step-0 record in
  `metrics.jsonl`, the step-275 row from the console (D-053); the table now has nine
  rows. The step-275 resume's console shows `Loaded model`, `Loaded optimizer`, `Loaded
  rng` and `Loaded lr_scheduler`. `validation/0.jsonl` and `validation/275.jsonl` are the
  later launches' files (Q33).
- **Key numbers** (`results/summary.parquet`, 301 rows for this run, no step twice; the
  other 3,828 rows are unchanged):

  | Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | val_acc_flex | 0.468 | 0.496 | 0.514 | 0.538 | 0.556 | 0.548 | 0.516 | 0.502 | 0.522 | 0.512 | 0.584 | 0.576 | 0.538 |
  | val_acc_strict | 0.002 | 0.488 | 0.514 | 0.534 | 0.560 | 0.572 | 0.556 | 0.550 | 0.564 | 0.542 | 0.586 | 0.578 | 0.550 |

  - k3 KL: 1.2e-11 to 2.8e-11 over the 300 steps (mean 1.7e-11). Mean |log ratio|
    1.6e-6 to 3.2e-6; p99 at most 3.6e-5; max importance ratio at most 1.001; no token
    with |log ratio| above 0.1 at any step.
  - Train reward: 0.148 over the first 10 steps, 0.721 over the last 25. Entropy 0.65 to
    0.110 (same windows). Grad norm 0.31 to 1.24. Mean response length 301 tokens over
    the first 10 steps, 251 over the last 25 (q05b__c0__s1: 310 and 187).
- **Surprising:** flex accuracy is below strict accuracy at every validation from step
  100 to step 300, by up to 0.048 (step 175: 0.502 against 0.550; step 200: 0.522 against
  0.564), and it falls from 0.556 at step 100 to 0.502 at step 175 while strict stays at
  0.55 to 0.57. In q05b__c0__s1 the two differ by at most 0.016 (step 25) and by 0.004
  or less from step 50 on. The last value, 0.538 flex at step 300, is 0.046 below the
  run's step-250 value.
- **Explanation, checked in the per-problem files**
  (`results/raw/q05b__c0__s0/validation/<step>.jsonl`): in this run the model took to
  writing one more sentence after its `#### <answer>` line, and that sentence often ends
  on another number from the problem ("#### 1400 / So, the zookeeper needs to order 1400
  bananas to last for 2 months."; "#### 3 / So, Jon needs 3 tune-ups in that 30-day
  month."). Strict reads the `####` line and is right; flex reads the last number in the
  response and is wrong. Problems that strict marks right and flex marks wrong: 3 of 500
  at step 100, 24 at step 175, 1 at step 250, 6 at step 300; none goes the other way at
  steps 175, 250 and 300. So the fall of flex from step 100 to step 225, and part of the low
  step-300 value, is the extractor and not the answers.
- **The same count in every grid run so far** (12 validations of 500 problems, steps 25
  to 300; strict right and flex wrong / flex right and strict wrong):

  | Run | strict only | flex only | Largest strict minus flex |
  |---|---|---|---|
  | q05b__c0__s0 | 107 | 11 | +0.048 (step 175) |
  | q05b__c0__s1 | 12 | 6 | +0.016 (step 25) |
  | q05b__c1__s0 | 7 | 22 | +0.000 |
  | q05b__c1__s1 | 13 | 30 | +0.010 (step 50) |
  | q05b__c1__s2 | 10 | 32 | +0.002 |
  | q05b__c2__s0 | 4 | 9 | +0.002 |
  | q05b__c2__s1 | 45 | 9 | +0.038 (step 100) |
  | q05b__c2__s2 | 6 | 8 | +0.002 |
  | q05b__c4__s0 | 9 | 20 | +0.002 |
  | q05b__c4__s1 | 11 | 35 | +0.004 |
  | q05b__c4__s2 | 10 | 12 | +0.004 |

  Two runs of eleven have it to a visible degree (this one and q05b__c2__s1); it follows
  the run, not obviously the condition. At step 300 the two accuracies differ by 0.012
  here, 0.004 in q05b__c2__s1 and 0.000 in the other nine.
- **Recorded, not concluded:** step 300 flex of the nine vLLM runs is 0.558 to 0.584;
  the two C0 runs so far are 0.538 and 0.556.
- **Time and cost:** 18:35:23 UTC to 09:12:17 UTC, 14.62 hours against 16 approved;
  settled at $43.96 (reserved $48.11). `status.py` counts 14.48 A100-hours. The second
  preemption lost steps 276 to 289, about 0.65 hours with the restart; the third
  container took about 158 s/step.
- **Follow-up:** Q35: D-023 makes val_acc_flex the primary metric and names this as its
  reason to revisit. Until the user answers, both accuracies are reported side by side
  and nothing is changed. q05b__c0__s2 was at step 295 at 09:12 UTC.

## O-052 — Grid, third batch: the three C0 runs finished 300 steps; all twelve grid runs are done; numbers recorded, no conclusions drawn

- **Date:** 2026-12-18
- **Phase:** P4
- **Run id(s):** q05b__c0__s0, q05b__c0__s1, q05b__c0__s2 (fallback batch F6); figure and
  tables cover all twelve grid runs
- **Figure:** `results/figures/quicklook_2026-12-18.png` (twelve runs: validation
  accuracy by the flex extractor and k3 KL against step, mean and lowest-to-highest band
  per condition; drawn from `results/summary.parquet`, 4,430 rows). It plots
  val_acc_flex, which Q35 puts in question; strict is in the tables below.
- **q05b__c0__s2, the run not yet logged:** its own check passed (`OK: 300 steps, every
  required metric logged at every step, 13 validations saved per problem`, exit code 0
  at 09:25:47 UTC). Four launches: the first on NVIDIA A100 80GB PCIe, the other three
  on A100-SXM4-80GB. The three preemptions of O-049 were all before its first
  checkpoint, so each later launch started again from step 0; all four step-0
  validations are 0.468 flex and 0.002 strict (three rows in
  `results/resume_checks.parquet`, none flagged, from the step-0 records in
  `metrics.jsonl`). No preemption after 21:04 UTC on 2026-12-17. k3 KL 1.2e-11 to
  2.4e-11; mean |log ratio| 1.4e-6 to 3.1e-6; max importance ratio at most 1.001. Train
  reward 0.144 over the first 10 steps, 0.729 over the last 25; entropy 0.61 to 0.085;
  grad norm 0.25 to 1.03; mean response length 298 to 229 tokens. Strict right and flex
  wrong on 7 of 6,000 validation answers, 5 the other way (O-051's count). 14.50 hours
  against 18 approved, settled at $43.60. `results/raw/q05b__c0__s2/modal_console.log`.
- **Validation accuracy, flex / strict, C0 runs:**

  | Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | s0 flex | 0.468 | 0.496 | 0.514 | 0.538 | 0.556 | 0.548 | 0.516 | 0.502 | 0.522 | 0.512 | 0.584 | 0.576 | 0.538 |
  | s0 strict | 0.002 | 0.488 | 0.514 | 0.534 | 0.560 | 0.572 | 0.556 | 0.550 | 0.564 | 0.542 | 0.586 | 0.578 | 0.550 |
  | s1 flex | 0.468 | 0.480 | 0.494 | 0.542 | 0.556 | 0.556 | 0.536 | 0.544 | 0.536 | 0.560 | 0.564 | 0.572 | 0.556 |
  | s1 strict | 0.002 | 0.496 | 0.494 | 0.538 | 0.556 | 0.556 | 0.534 | 0.546 | 0.534 | 0.560 | 0.564 | 0.574 | 0.556 |
  | s2 flex | 0.468 | 0.470 | 0.538 | 0.536 | 0.532 | 0.558 | 0.566 | 0.546 | 0.558 | 0.578 | 0.574 | 0.566 | 0.560 |
  | s2 strict | 0.002 | 0.464 | 0.538 | 0.538 | 0.532 | 0.556 | 0.566 | 0.546 | 0.560 | 0.580 | 0.576 | 0.568 | 0.562 |

- **Condition means over three seeds (recorded, not concluded):**

  | Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | C0 flex | 0.468 | 0.482 | 0.515 | 0.539 | 0.548 | 0.554 | 0.539 | 0.531 | 0.539 | 0.550 | 0.574 | 0.571 | 0.551 |
  | C1 flex | 0.471 | 0.470 | 0.480 | 0.497 | 0.507 | 0.527 | 0.539 | 0.547 | 0.531 | 0.546 | 0.546 | 0.545 | 0.570 |
  | C2 flex | 0.473 | 0.475 | 0.497 | 0.513 | 0.513 | 0.533 | 0.550 | 0.553 | 0.551 | 0.553 | 0.551 | 0.552 | 0.564 |
  | C4 flex | 0.469 | 0.461 | 0.486 | 0.495 | 0.516 | 0.543 | 0.547 | 0.537 | 0.549 | 0.557 | 0.567 | 0.566 | 0.573 |
  | C0 strict | 0.002 | 0.483 | 0.515 | 0.537 | 0.549 | 0.561 | 0.552 | 0.547 | 0.553 | 0.561 | 0.575 | 0.573 | 0.556 |
  | C1 strict | 0.004 | 0.436 | 0.482 | 0.499 | 0.507 | 0.525 | 0.537 | 0.546 | 0.531 | 0.545 | 0.545 | 0.546 | 0.570 |
  | C2 strict | 0.002 | 0.471 | 0.496 | 0.515 | 0.525 | 0.534 | 0.550 | 0.554 | 0.553 | 0.553 | 0.553 | 0.555 | 0.565 |
  | C4 strict | 0.003 | 0.433 | 0.484 | 0.493 | 0.517 | 0.545 | 0.549 | 0.538 | 0.551 | 0.559 | 0.568 | 0.565 | 0.573 |

  Step 300, lowest to highest seed: C0 0.538 to 0.560 flex (0.550 to 0.562 strict), C1
  0.564 to 0.578, C2 0.558 to 0.570 (0.558 to 0.574), C4 0.562 to 0.584. Highest value
  of each run: C0 0.584, 0.572, 0.578 flex; C1 0.578, 0.564, 0.568; C2 0.570, 0.570,
  0.560; C4 0.572, 0.566, 0.596. Every C0 run's highest value is at step 225 to 275 and
  its step-300 value is 0.012 to 0.046 below it (flex; 0.018 to 0.036 strict); every C1
  run's highest value is at step 300.
- **Mismatch over steps 1 to 300, all seeds:**

  | Condition | k3 KL, min / mean / max | Mean abs log ratio, mean | Max importance ratio, max | Tokens with abs log ratio above 0.1, mean |
  |---|---|---|---|---|
  | C0 | 1.2e-11 / 1.7e-11 / 3.7e-11 | 1.8e-6 | 1.0008 | 0 |
  | C2 | 7.2e-6 / 1.2e-5 / 2.0e-5 | 0.0012 | 1.71 | 0.0001 |
  | C1 | 4.8e-4 / 7.1e-4 / 1.7e-3 | 0.0094 | 25.1 | 0.027 |
  | C4 | 5.1e-4 / 7.1e-4 / 1.1e-3 | 0.0096 | 12.3 | 0.028 |

- **Train reward (recorded, not concluded):** mean over steps 1 to 10, per seed: C0
  0.148, 0.140, 0.144; C2 0.081, 0.083, 0.085; C1 0.034, 0.040, 0.039; C4 0.046, 0.040,
  0.049. Over steps 1 to 25: C0 0.309 to 0.344; C2 0.238 to 0.267; C1 0.127 to 0.140; C4
  0.116 to 0.150. Over steps 276 to 300: 0.710 to 0.729 in all twelve runs. The early
  order is the order of the mismatch table, but the conditions also differ in sampler
  (C0), trainer precision (C2) and micro-batch size (C0), so this entry draws nothing
  from it.
- **Resume checks, whole grid:** twelve rows in `results/resume_checks.parquet`. The
  seven from C0 runs differ by 0.000; the five from vLLM runs by 0.008 to 0.012 (two
  flagged, both at step 0, O-048).
- **Hosts, time and cost, batch F6:** 14.62, 11.30 and 14.50 hours (40.42 in all)
  against 16, 18 and 18 approved; settled at $43.96, $33.98 and $43.60, $121.54 against
  $156.35 reserved. Seven preemptions in all (two, two and three), about 5.2 hours of
  lost work with restarts. `status.py`: 12 done of 12, 59.78 A100-hours for the grid.
  Fallback line after settling: $200.77 of $250 committed, $49.23 left; main line $2.35
  of $30.
- **Surprising:** the preemptions (O-049); the flex extractor's misses in q05b__c0__s0
  and q05b__c2__s1 (O-051, Q35); C0's validation repeating exactly where the vLLM
  conditions' does not; every C0 run ending below its own best by more than any C1 run.
- **Possible explanation:** none offered for the comparisons; they wait for the
  pre-registered analysis and for Q35.
- **Follow-up:** Q33, Q34 and Q35 are open. P4's acceptance is recorded in D-054.

## O-053 — The three run-steps whose original validation text is gone: the later launch's text scores within 0.01 of the standing strict accuracy at all three

- **Date:** 2026-12-18
- **Phase:** P4
- **Run id(s):** q05b__c2__s0 (step 250), q05b__c4__s1 (step 0), q05b__c4__s2 (step 0)
- **What was seen:** first, the check of rule 0 of the extractor fix: all 156 validation
  files of the grid exist (12 runs x 13 steps), 500 responses each in full text (78,000;
  6 to 4,830 characters, none empty, one reference answer each, the same 500 problems in
  every file). At three run-steps the file is a later launch's and scores differently
  from the standing validation (Q36). The later launch's saved text, re-graded with the
  strict scorer of `src/mismatch_rl/reward.py` as D-055 asks:

  | Run | Step | Strict on the saved text | Standing strict (first launch) | Difference | Used for the fixed flex |
  |---|---|---|---|---|---|
  | q05b__c2__s0 | 250 | 0.564 (282 of 500) | 0.572 | 0.008 | yes |
  | q05b__c4__s1 | 0 | 0.002 (1 of 500) | 0.004 | 0.002 | yes |
  | q05b__c4__s2 | 0 | 0.004 (2 of 500) | 0.002 | 0.002 | yes |

  The re-grade reproduces the file's own `acc_strict` and `acc_flex` on 500 of 500 rows
  at each, so the scorer run today is the one that ran in the containers.
- **Also seen, not part of the rule:** the old flex extractor on the same text gives
  0.562, 0.484 and 0.474, against standing values of 0.570, 0.472 and 0.462: differences
  of 0.008, 0.012 and 0.012 (the resume checks of O-048). At step 0 strict is 0.002 to
  0.004 in every run because the pretrained model does not write `####`, so a strict
  comparison at step 0 can hardly fail; the two step-0 texts differ from the first
  launch's by six problems under flex.
- **Five more run-steps have a later launch's text** with exactly the standing strict and
  flex accuracies: q05b__c0__s0 steps 0 and 275, q05b__c0__s1 steps 25 and 100,
  q05b__c0__s2 step 0 (O-049 to O-052). They pass the same comparison at 0.000 and are
  marked `val_text_source = resumed` as well (D-055).
- **Possible explanation:** as O-048: validation under vLLM is not repeatable to better
  than about six problems of 500 between launches; under HF sampling it has repeated
  exactly every time.
- **Follow-up:** the fit is also run without the three run-steps (D-055). A resumed
  launch now writes to `val_resumed/step_<n>.jsonl`, so no further validation text can be
  lost this way.

## O-054 — Fixed flex against the first extractor, all twelve grid runs at every validation step: 267 of 78,000 responses change score, 107 of them in q05b__c0__s0

- **Date:** 2026-12-18
- **Phase:** P4
- **Run id(s):** q05b__c0__s0, s1, s2; q05b__c1__s0, s1, s2; q05b__c2__s0, s1, s2;
  q05b__c4__s0, s1, s2 (and, re-graded by the same script, the 16 earlier runs with
  saved validation text)
- **What was seen:** the re-grade of D-056, from `results/validation_problems.parquet`
  and `results/summary.parquet`. Numbers are recorded here, not compared between
  conditions as conclusions. Strict is unchanged in every row.

  **Responses of 500 whose flex score changed, on the same saved text** (+ wrong under
  v1 and right under the fixed extractor, − the reverse; 0 none):

  | Run | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | All steps |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | q05b__c0__s0 | 0 | +3 | 0 | 0 | +3 | +13 | +20 | +24 | +21 | +15 | +1 | +1 | +6 −1 | +107 −1 |
  | q05b__c0__s1 | 0 | +10 | 0 | +0 −1 | +0 −1 | 0 | +0 −2 | +1 | 0 | 0 | 0 | +1 | 0 | +12 −4 |
  | q05b__c0__s2 | 0 | 0 | 0 | +1 | 0 | 0 | 0 | +1 | +1 | +1 | +1 −1 | +1 | +1 | +7 −1 |
  | q05b__c1__s0 | 0 | +3 −1 | +3 −1 | 0 | 0 | +2 | 0 | +1 | 0 | 0 | 0 | 0 | 0 | +9 −2 |
  | q05b__c1__s1 | 0 | +1 | +9 −2 | +4 | +1 | 0 | +1 | 0 | 0 | 0 | 0 | 0 | 0 | +16 −2 |
  | q05b__c1__s2 | 0 | +5 | +3 −1 | 0 | 0 | +1 | 0 | +1 | 0 | 0 | 0 | +1 | +1 | +12 −1 |
  | q05b__c2__s0 | 0 | 0 | 0 | +0 −1 | +1 | 0 | +1 | +1 | 0 | 0 | +1 | +1 | 0 | +5 −1 |
  | q05b__c2__s1 | 0 | +8 | +2 −1 | +3 | +20 −1 | +1 | 0 | 0 | +1 | +1 | 0 | 0 | +2 | +38 −2 |
  | q05b__c2__s2 | 0 | +1 | 0 | 0 | 0 | +1 | 0 | +1 | +1 | +1 | +1 | 0 | 0 | +6 −0 |
  | q05b__c4__s0 | 0 | +4 −3 | +2 | +1 | 0 | +1 −1 | 0 | 0 | +1 | +1 | 0 | 0 | 0 | +10 −4 |
  | q05b__c4__s1 | 0 | +7 | +1 | +0 −1 | +1 | +1 | +2 | +1 | 0 | +1 | 0 | 0 | +1 | +15 −1 |
  | q05b__c4__s2 | 0 | +4 −1 | +0 −1 | 0 | +1 | +1 | +1 | +1 | 0 | 0 | +1 | 0 | 0 | +9 −2 |

  Totals: 246 up and 21 down of 78,000. By condition (three runs, 19,500 responses
  each): C0 +126 −6, C1 +37 −5, C2 +49 −3, C4 +34 −7. No response changes at step 0 in
  any run.

  **`val_acc_flex` minus `val_acc_flex_v1` in the summary** (0 where equal):

  | Run | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | q05b__c0__s0 | 0 | +0.006 | 0 | 0 | +0.006 | +0.026 | +0.040 | +0.048 | +0.042 | +0.030 | +0.002 | +0.002 | +0.010 |
  | q05b__c0__s1 | 0 | +0.020 | 0 | -0.002 | -0.002 | 0 | -0.004 | +0.002 | 0 | 0 | 0 | +0.002 | 0 |
  | q05b__c0__s2 | 0 | 0 | 0 | +0.002 | 0 | 0 | 0 | +0.002 | +0.002 | +0.002 | 0 | +0.002 | +0.002 |
  | q05b__c1__s0 | 0 | +0.004 | +0.004 | 0 | 0 | +0.004 | 0 | +0.002 | 0 | 0 | 0 | 0 | 0 |
  | q05b__c1__s1 | 0 | +0.002 | +0.014 | +0.008 | +0.002 | 0 | +0.002 | 0 | 0 | 0 | 0 | 0 | 0 |
  | q05b__c1__s2 | 0 | +0.010 | +0.004 | 0 | 0 | +0.002 | 0 | +0.002 | 0 | 0 | 0 | +0.002 | +0.002 |
  | q05b__c2__s0 | 0 | 0 | 0 | -0.002 | +0.002 | 0 | +0.002 | +0.002 | 0 | 0 | -0.006 | +0.002 | 0 |
  | q05b__c2__s1 | 0 | +0.016 | +0.002 | +0.006 | +0.038 | +0.002 | 0 | 0 | +0.002 | +0.002 | 0 | 0 | +0.004 |
  | q05b__c2__s2 | 0 | +0.002 | 0 | 0 | 0 | +0.002 | 0 | +0.002 | +0.002 | +0.002 | +0.002 | 0 | 0 |
  | q05b__c4__s0 | 0 | +0.002 | +0.004 | +0.002 | 0 | 0 | 0 | 0 | +0.002 | +0.002 | 0 | 0 | 0 |
  | q05b__c4__s1 | +0.012 | +0.014 | +0.002 | -0.002 | +0.002 | +0.002 | +0.004 | +0.002 | 0 | +0.002 | 0 | 0 | +0.002 |
  | q05b__c4__s2 | +0.012 | +0.006 | -0.002 | 0 | +0.002 | +0.002 | +0.002 | +0.002 | 0 | 0 | +0.002 | 0 | 0 |

  80 of the 156 run-steps change, between −0.006 and +0.048. The largest are
  q05b__c0__s0 at steps 125 to 225 (+0.026, +0.040, +0.048, +0.042, +0.030) and
  q05b__c2__s1 at step 100 (+0.038); then q05b__c0__s1 at step 25 (+0.020),
  q05b__c2__s1 at step 25 (+0.016), q05b__c1__s1 at step 50 and q05b__c4__s1 at step 25
  (+0.014). On the same text, averaged over a run's 13 steps, the net change is 1.63
  points of accuracy in q05b__c0__s0, 0.55 in q05b__c2__s1 and 0.06 to 0.22 in each of
  the other ten.
  At step 300 the changes are +0.010 (q05b__c0__s0), +0.004 (q05b__c2__s1), +0.002
  (q05b__c0__s2, q05b__c1__s2, q05b__c4__s1) and 0 in the other seven.

  This table differs from the first at three run-steps, where the fixed value comes
  from a later launch's text and the v1 value is the first launch's logged one (D-055):
  q05b__c2__s0 step 250 (−0.006 here; on the saved text, +1 response, 0.562 to 0.564),
  q05b__c4__s1 step 0 and q05b__c4__s2 step 0 (+0.012 each here; on the saved text, no
  response changes). Those three differences are between launches, not between
  extractors.

  **`val_acc_flex` (fixed) per run and step:**

  | Run | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | q05b__c0__s0 | 0.468 | 0.502 | 0.514 | 0.538 | 0.562 | 0.574 | 0.556 | 0.550 | 0.564 | 0.542 | 0.586 | 0.578 | 0.548 |
  | q05b__c0__s1 | 0.468 | 0.500 | 0.494 | 0.540 | 0.554 | 0.556 | 0.532 | 0.546 | 0.536 | 0.560 | 0.564 | 0.574 | 0.556 |
  | q05b__c0__s2 | 0.468 | 0.470 | 0.538 | 0.538 | 0.532 | 0.558 | 0.566 | 0.548 | 0.560 | 0.580 | 0.574 | 0.568 | 0.562 |
  | q05b__c1__s0 | 0.460 | 0.478 | 0.488 | 0.514 | 0.518 | 0.550 | 0.532 | 0.552 | 0.522 | 0.550 | 0.540 | 0.538 | 0.578 |
  | q05b__c1__s1 | 0.470 | 0.472 | 0.504 | 0.488 | 0.514 | 0.538 | 0.566 | 0.556 | 0.556 | 0.554 | 0.564 | 0.562 | 0.564 |
  | q05b__c1__s2 | 0.482 | 0.476 | 0.470 | 0.498 | 0.490 | 0.500 | 0.520 | 0.536 | 0.516 | 0.534 | 0.534 | 0.538 | 0.570 |
  | q05b__c2__s0 | 0.474 | 0.482 | 0.478 | 0.500 | 0.538 | 0.524 | 0.536 | 0.554 | 0.550 | 0.568 | 0.564 | 0.558 | 0.564 |
  | q05b__c2__s1 | 0.474 | 0.476 | 0.506 | 0.514 | 0.508 | 0.522 | 0.556 | 0.556 | 0.550 | 0.542 | 0.538 | 0.550 | 0.574 |
  | q05b__c2__s2 | 0.470 | 0.484 | 0.508 | 0.530 | 0.534 | 0.556 | 0.560 | 0.552 | 0.558 | 0.554 | 0.546 | 0.550 | 0.558 |
  | q05b__c4__s0 | 0.474 | 0.468 | 0.492 | 0.512 | 0.522 | 0.534 | 0.546 | 0.558 | 0.534 | 0.562 | 0.540 | 0.568 | 0.572 |
  | q05b__c4__s1 | 0.484 | 0.462 | 0.504 | 0.486 | 0.524 | 0.564 | 0.542 | 0.502 | 0.552 | 0.562 | 0.566 | 0.552 | 0.564 |
  | q05b__c4__s2 | 0.474 | 0.476 | 0.466 | 0.488 | 0.506 | 0.536 | 0.560 | 0.556 | 0.564 | 0.552 | 0.598 | 0.578 | 0.584 |

  **Mean of the three seeds, by condition** (recorded, not a comparison). First
  extractor:

  | Condition | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | C0 | 0.468 | 0.482 | 0.515 | 0.539 | 0.548 | 0.554 | 0.539 | 0.531 | 0.539 | 0.550 | 0.574 | 0.571 | 0.551 |
  | C1 | 0.471 | 0.470 | 0.480 | 0.497 | 0.507 | 0.527 | 0.539 | 0.547 | 0.531 | 0.546 | 0.546 | 0.545 | 0.570 |
  | C2 | 0.473 | 0.475 | 0.497 | 0.513 | 0.513 | 0.533 | 0.550 | 0.553 | 0.551 | 0.553 | 0.551 | 0.552 | 0.564 |
  | C4 | 0.469 | 0.461 | 0.486 | 0.495 | 0.516 | 0.543 | 0.547 | 0.537 | 0.549 | 0.557 | 0.567 | 0.566 | 0.573 |

  Fixed:

  | Condition | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | C0 | 0.468 | 0.491 | 0.515 | 0.539 | 0.549 | 0.563 | 0.551 | 0.548 | 0.553 | 0.561 | 0.575 | 0.573 | 0.555 |
  | C1 | 0.471 | 0.475 | 0.487 | 0.500 | 0.507 | 0.529 | 0.539 | 0.548 | 0.531 | 0.546 | 0.546 | 0.546 | 0.571 |
  | C2 | 0.473 | 0.481 | 0.497 | 0.515 | 0.527 | 0.534 | 0.551 | 0.554 | 0.553 | 0.555 | 0.549 | 0.553 | 0.565 |
  | C4 | 0.477 | 0.469 | 0.487 | 0.495 | 0.517 | 0.545 | 0.549 | 0.539 | 0.550 | 0.559 | 0.568 | 0.566 | 0.573 |

  Fixed minus first:

  | Condition | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | C0 | 0 | +0.0087 | 0 | 0 | +0.0013 | +0.0087 | +0.0120 | +0.0173 | +0.0147 | +0.0107 | +0.0007 | +0.0020 | +0.0040 |
  | C1 | 0 | +0.0053 | +0.0073 | +0.0027 | +0.0007 | +0.0020 | +0.0007 | +0.0013 | 0 | 0 | 0 | +0.0007 | +0.0007 |
  | C2 | 0 | +0.0060 | +0.0007 | +0.0013 | +0.0133 | +0.0013 | +0.0007 | +0.0013 | +0.0013 | +0.0013 | -0.0013 | +0.0007 | +0.0013 |
  | C4 | +0.0080 | +0.0073 | +0.0013 | 0 | +0.0013 | +0.0013 | +0.0020 | +0.0013 | +0.0007 | +0.0013 | +0.0007 | 0 | +0.0007 |

  At step 300 the three-seed means are, first extractor / fixed / strict: C0 0.551 /
  0.555 / 0.556, C1 0.570 / 0.571 / 0.570, C2 0.564 / 0.565 / 0.565, C4 0.573 / 0.573 /
  0.573. C4's +0.008 at step 0 is the two between-launch differences above.

  **Text source.** `val_text_source` is "resumed" at eight grid run-steps and "original"
  at 148. Strict on the later launch's text against the standing strict:
  q05b__c2__s0 step 250, 0.564 against 0.572 (0.008); q05b__c4__s1 step 0, 0.002
  against 0.004 (0.002); q05b__c4__s2 step 0, 0.004 against 0.002 (0.002);
  q05b__c0__s0 steps 0 and 275, q05b__c0__s1 steps 25 and 100, q05b__c0__s2 step 0, all
  0.000. All eight are within 0.01, so the fixed flex is filled at every one of the 156
  run-steps; none is empty. At the 148 "original" run-steps the saved text reproduces
  the standing strict and v1 accuracies exactly.

  **Fixed flex against strict.** After step 0 the fixed flex is within 0.058 of strict
  at every run-step (v1: within 0.048); the larger gaps are at step 25, where some
  answers are still given without `####` (q05b__c4__s1: 0.462 against 0.404). From
  step 50 on the two differ by at most 0.008 in any run. On the same text, steps 25 to
  300, the fixed flex is right and strict wrong on 207 responses and the reverse on 24.

  **Runs outside the grid.** The same script re-graded 16 earlier runs (46 validation
  steps, 23,000 responses): 21 run-steps change, between −0.012 and +0.012. The largest
  are p2_c1_qwen05b_gsm8k_s0 step 50 (+0.012), p3_smoke_c2half step 20 (+0.012) and
  p3_smoke_c1half step 20 (−0.012). Two steps of p2_c1_qwen05b_gsm8k_s0 (50 and 275)
  have a later launch's text, each exactly 0.010 from the standing strict, and are used.
  Over all 28 runs 385 of 101,000 responses change, 310 up and 75 down.

  **Figures.** `results/figures/quicklook_2026-12-18.png` is redrawn from the rebuilt
  summary and now shows the fixed flex. The drawing O-052 described under that name,
  with the first extractor's values, is `results/figures/quicklook_2026-12-18_flex_v1.png`
  (`python scripts/quicklook.py --val-column val_acc_flex_v1 --tag flex_v1`); the two
  differ only in the left panel. Neither is the pre-registered analysis.
- **Possible explanation:** the changes follow how a run ends its responses, not its
  condition as such. q05b__c0__s0 took up, between steps 100 and 225, the habit of
  closing with a sentence after the `####` line that ends on another number from the
  problem, and largely dropped it by step 250; q05b__c2__s1 did the same around step
  100. The first extractor read that last number. The scattered +1 to +10 in the other
  runs are mostly at steps 25 and 50, where answers appear in more forms (boxed with
  units, "The answer is", a `####` line followed by a restatement).
- **The 21 downward changes, read one by one (not blind):** 13 are answers strict
  credits too: nine clock times off the hour for one problem ("#### 2:20 pm", "2:10 pm",
  "2:11 pm" against a reference of 2, which math-verify reads as 2), three symbolic
  answers ("2M + 17" against 17, "230v1" and "230/2v1" against 230) and one
  "#### -$3 / #### $3 / the final answer is -$3" against 3. By the labeling rules of
  D-056 these are wrong answers, so here the fixed flex is stricter than strict. Of the
  other eight, four are wrong answers the first extractor credited by picking the
  reference's number from elsewhere in the text ("-$6.00" against 106, "-$70.00"
  against 20, "2400000x" against 240000, a cut-off "Output: 1." against 1), and four are
  misses of the fixed extractor of the kinds D-056 lists (twice a final "8 screws left
  over" stated unmarked after an earlier marked number, "#### 9" followed by the
  unmarked final answer 3, and `#### 74.00000000000001` against 74).
- **Follow-up:** the user spot-checks 20 labels (`results/flex_labelset/spot_check_20.md`).
  The appendix reports v1 against fixed flex for all runs, from the two summary
  columns. When A and t90 are fitted, they are also fitted without the three
  between-launch run-steps (D-055); nothing has been fitted yet. A 20-step smoke test
  is due before the next full run, as always, and will be the first run to log both
  flex values itself.

## O-055 — Truncation in validation: 1,132 of 78,000 grid responses hit the 1,024-token limit (1.45%), 294 of them in q05b__c2__s1 at step 100; the truncation rule changes 14 grid scores

- **Date:** 2026-12-19
- **Phase:** P4
- **Run id(s):** q05b__c0__s0, s1, s2; q05b__c1__s0, s1, s2; q05b__c2__s0, s1, s2;
  q05b__c4__s0, s1, s2 (and the 16 earlier runs with saved validation text)
- **What was seen:** from `results/validation_problems.parquet` (`truncated`,
  `response_tokens`) and `results/summary.parquet` (`val_truncated_frac`), after the
  re-grade of D-057. A response is counted as truncated when its saved text is 1,024
  tokens long. Recorded, not compared between conditions as conclusions.

  **Responses of 500 that hit the limit, per run and validation step:**

  | Run | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | All steps |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | q05b__c0__s0 | 6 | 8 | 2 | 7 | 10 | 9 | 9 | 3 | 6 | 7 | 6 | 9 | 6 | 88 of 6500 (1.35%) |
  | q05b__c0__s1 | 6 | 4 | 4 | 4 | 7 | 2 | 0 | 4 | 9 | 6 | 6 | 5 | 4 | 61 of 6500 (0.94%) |
  | q05b__c0__s2 | 6 | 5 | 5 | 7 | 6 | 5 | 3 | 4 | 2 | 4 | 4 | 3 | 4 | 58 of 6500 (0.89%) |
  | q05b__c1__s0 | 7 | 18 | 5 | 2 | 4 | 5 | 2 | 6 | 3 | 3 | 3 | 3 | 3 | 64 of 6500 (0.98%) |
  | q05b__c1__s1 | 9 | 12 | 7 | 8 | 3 | 5 | 1 | 1 | 3 | 6 | 1 | 4 | 6 | 66 of 6500 (1.02%) |
  | q05b__c1__s2 | 4 | 22 | 9 | 5 | 5 | 4 | 4 | 3 | 6 | 1 | 1 | 4 | 5 | 73 of 6500 (1.12%) |
  | q05b__c2__s0 | 7 | 4 | 2 | 9 | 0 | 5 | 0 | 4 | 3 | 2 | 3 | 1 | 6 | 46 of 6500 (0.71%) |
  | q05b__c2__s1 | 6 | 9 | 1 | 33 | 294 | 8 | 3 | 3 | 3 | 7 | 3 | 4 | 5 | 379 of 6500 (5.83%) |
  | q05b__c2__s2 | 6 | 12 | 6 | 6 | 6 | 2 | 3 | 3 | 6 | 4 | 2 | 2 | 1 | 59 of 6500 (0.91%) |
  | q05b__c4__s0 | 8 | 17 | 6 | 6 | 3 | 17 | 4 | 2 | 2 | 7 | 6 | 2 | 4 | 84 of 6500 (1.29%) |
  | q05b__c4__s1 | 6 | 17 | 9 | 2 | 5 | 5 | 3 | 4 | 4 | 8 | 5 | 6 | 5 | 79 of 6500 (1.22%) |
  | q05b__c4__s2 | 10 | 11 | 16 | 4 | 2 | 1 | 3 | 8 | 4 | 5 | 4 | 3 | 4 | 75 of 6500 (1.15%) |

  **Per condition, percent of the 1,500 responses of a step** (three seeds):

  | Condition | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | All steps |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | C0 | 1.2 | 1.1 | 0.7 | 1.2 | 1.5 | 1.1 | 0.8 | 0.7 | 1.1 | 1.1 | 1.1 | 1.1 | 0.9 | 207 of 19500 (1.06%) |
  | C1 | 1.3 | 3.5 | 1.4 | 1.0 | 0.8 | 0.9 | 0.5 | 0.7 | 0.8 | 0.7 | 0.3 | 0.7 | 0.9 | 203 of 19500 (1.04%) |
  | C2 | 1.3 | 1.7 | 0.6 | 3.2 | 20.0 | 1.0 | 0.4 | 0.7 | 0.8 | 0.9 | 0.5 | 0.5 | 0.8 | 484 of 19500 (2.48%) |
  | C4 | 1.6 | 3.0 | 2.1 | 0.8 | 0.7 | 1.5 | 0.7 | 0.9 | 0.7 | 1.3 | 1.0 | 0.7 | 0.9 | 238 of 19500 (1.22%) |

  In all 1,132 of 78,000 (1.45%). Eleven runs lie between 0.71% (q05b__c2__s0) and 1.35%
  (q05b__c0__s0). The twelfth, q05b__c2__s1, is at 5.83% because of one step: 294 of 500
  at step 100 (58.8%), after 33 at step 75 and before 8 at step 125. Without step 100
  the conditions are at C0 1.02%, C1 1.06%, C2 1.02%, C4 1.27% (18,000 responses each).
  At step 0 the pretrained model hits the limit on 4 to 10 of 500. C1 and C4 are higher
  at step 25 (3.5% and 3.0%) than C0 and C2 (1.1% and 1.7%).

  **q05b__c2__s1 at step 100.** 291 of the 294 end by repeating "Output: <answer>" until
  the limit cuts them, L194's pattern (L194 is one of them). They are not wrong more
  often than the rest: flex and strict are right on 153 of the 294 and on 101 of the
  206 that did not hit the limit; v1 was right on 134 of the 294, the cut-off number
  being what it read, which is the +0.038 of O-054. The run's training rollouts show
  the same episode: verl's `response_length/clip_ratio` rises from 0.07 at step 95 to
  0.21 at step 98 and is back at 0.05 by step 105. By step 125 the habit is gone and
  validation accuracy continues (0.514, 0.508, 0.522 at steps 75, 100, 125).

  **What the truncated responses are.** Of the grid's 1,132, 403 mark an answer before
  the cut-off line and 729 mark none. Flex is right on 188 of the 403 (strict on 182)
  and credits 15 of the 729 (strict 0). 98 of the 1,132 end on a line break and lose
  nothing to the rule. Flex accuracy is 0.179 on responses that hit the limit and 0.537
  on the others.

  **Effect of D-057's rule on the grid: 14 responses, 12 up and 2 down.**

  | Run | Step | Reference | Score | What changed |
  |---|---|---|---|---|
  | q05b__c1__s0 | 25 | 21 | 0 to 1 | "#### 6 + 15 = 21 roses in total", then cut at "#### 2" |
  | q05b__c4__s0 | 125 | 140000 | 0 to 1 | "#### $140000" repeated, cut at "#### $14" |
  | q05b__c4__s1 | 50 | 52 | 0 to 1 | "#### 52" repeated, cut at "#### 5" |
  | q05b__c0__s0 | 150 | 5 | 0 to 1 | no marked answer; the last full line of a case-by-case search ends "= 5 \). This is a valid integer." |
  | q05b__c0__s0 | 225 | 4 | 0 to 1 | no marked answer; last full line restates a given, "3 were orange and 4 were white." |
  | q05b__c0__s1 | 175 | 300 | 0 to 1 | no marked answer; last full line ends on the result just computed, "= 300." |
  | q05b__c0__s1 | 200 | 4 | 0 to 1 | no marked answer; a given restated, "3 orange fish and 4 white fish." |
  | q05b__c0__s1 | 200 | 300 | 1 to 0 | no marked answer; was credited through the cut-off "300 / 0 = 300 / " |
  | q05b__c1__s1 | 0 | 3 | 0 to 1 | no marked answer; cut inside a formula, the text before it is read as 3 |
  | q05b__c1__s1 | 200 | 5 | 0 to 1 | no marked answer; last full line is "5. **Final answer:**", read as 5 |
  | q05b__c1__s2 | 300 | 4 | 0 to 1 | no marked answer; a given restated, "3 were orange and 4 were white." |
  | q05b__c2__s0 | 175 | 4 | 0 to 1 | no marked answer; a given restated, "Initial number of white fish: 4" |
  | q05b__c2__s2 | 50 | 4 | 1 to 0 | no marked answer; was credited through the cut-off "... is \( 4 -" (H055) |
  | q05b__c4__s1 | 275 | 250 | 0 to 1 | no marked answer; last full line ends "= 250 - x." |

  The first three are what the rule is for. Of the other eleven, the two that lose
  their credit never stated an answer, and the nine that gain one did not either; in
  one of the nine (q05b__c0__s1 step 175) the credited number is at least the result
  the response had just worked out. By condition: C0 4 up and 1 down, C1 4 up, C2 1 up
  and 1 down, C4 3 up.

  **In the summary** `val_acc_flex` moves at 12 of the 156 grid run-steps, by +0.002 at
  eleven (q05b__c0__s0 steps 150 and 225, q05b__c0__s1 step 175, q05b__c1__s0 step 25,
  q05b__c1__s1 steps 0 and 200, q05b__c1__s2 step 300, q05b__c2__s0 step 175,
  q05b__c4__s0 step 125, q05b__c4__s1 steps 50 and 275) and by -0.002 at one
  (q05b__c2__s2 step 50); q05b__c0__s1 step 200 has one each way and does not move. The
  tables of O-054 are those of the extractor of D-056 and differ from the summary by
  these twelve values. Strict, `val_acc_flex_v1` and every other column are unchanged.
  One of the twelve is a step-0 value, q05b__c1__s1 (0.470 to 0.472), from a credit that
  is not an answer.

  **Runs outside the grid.** 370 of 23,000 responses hit the limit (1.61%). The rule
  changes 10 scores, 8 up and 2 down: three marked answers cut mid-number
  (p3_smoke_c0 and p3_smoke_c0fp32 at step 20, "#### 105" cut at "#### 10" and
  "#### 1"; p3_smoke_c2full at step 20), and seven responses with no marked answer.
  In one of those seven (p3_smoke_c2full step 20, reference 2640) the cut-off line was
  "#### Final answer: Madeline spends $2" and the line before it had just computed 2640.

  **Just under the limit.** 24 responses in the 28 runs are 990 to 1,023 tokens long
  when tokenized again, 19 of them in the grid: one each at 990, 994, 1,001, 1,016 and
  1,020, four at 1,022 and ten at 1,023. The grid's fifteen at 1,020 and above read as
  cut off (D-057); they are counted as not truncated, and counting all 24 as truncated
  would change no score.

  **Figures.** `results/figures/quicklook_2026-12-18.png` is redrawn from the rebuilt
  summary (fixed flex with the rule); `results/figures/quicklook_2026-12-18_flex_v1.png`
  is unchanged in content. Neither is the pre-registered analysis.
- **Possible explanation:** two things hit the limit. One is a habit of repeating a line
  after the answer ("Output: 600" over and over), which comes and goes during training
  and in q05b__c2__s1 took over most of validation for one checkpoint; the answer is
  already stated, so accuracy on these is ordinary. The other is a derivation that goes
  round in circles and never reaches an answer, which is most of the 729 unmarked ones
  and is almost never right. Why C1 and C4 hit the limit more at step 25 is not known.
- **Follow-up:** Q37 (how flex should read a response that hit the limit and marks no
  answer). The training-rollout counterpart of this rate is already in the summary as
  `response_length/clip_ratio`, per step. For each new model the first observation
  should give the truncation rate and the count of responses just under the limit.

## O-056 — Responses that hit the token limit without marking an answer: 672 of 78,000 in the grid, 10 of them credited before D-058; all now score 0

- **Date:** 2026-12-19
- **Phase:** P4
- **Run id(s):** q05b__c0__s0, s1, s2; q05b__c1__s0, s1, s2; q05b__c2__s0, s1, s2;
  q05b__c4__s0, s1, s2 (and the 16 earlier runs with saved validation text)
- **What was seen:** from `results/validation_problems.parquet` after the re-grade of
  D-058 (`truncated` true and `marks_answer` false), compared with the table as it stood
  under D-057. Recorded, not compared between conditions as conclusions.

  **Responses of 500 the rule concerns, per run and step; in brackets, how many of them
  flex credited under D-057:**

  | Run | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 | All steps | Credited before |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | q05b__c0__s0 | 6 | 3 | 2 | 7 | 10 | 8 | 9 (1) | 3 | 5 | 7 (1) | 6 | 9 | 5 | 80 | 2 |
  | q05b__c0__s1 | 6 | 3 | 4 | 4 | 7 | 2 | 0 | 4 (1) | 9 (1) | 6 | 6 | 4 | 4 | 59 | 2 |
  | q05b__c0__s2 | 6 | 5 | 5 | 7 | 6 | 5 | 3 | 4 | 2 | 4 | 4 | 3 | 4 | 58 | 0 |
  | q05b__c1__s0 | 7 | 11 | 4 | 2 | 4 | 5 (1) | 2 | 6 | 2 | 3 | 3 | 3 | 3 | 55 | 1 |
  | q05b__c1__s1 | 9 (1) | 6 | 2 | 7 | 3 | 5 | 1 | 1 | 2 | 6 | 1 | 4 | 6 | 53 | 1 |
  | q05b__c1__s2 | 4 | 7 | 6 | 4 | 5 | 4 | 4 | 3 | 6 | 1 | 1 | 4 | 5 (1) | 54 | 1 |
  | q05b__c2__s0 | 7 | 0 | 0 | 0 | 0 | 4 | 0 | 3 (1) | 2 | 2 | 3 | 1 | 6 | 28 | 1 |
  | q05b__c2__s1 | 6 | 7 | 1 | 4 | 2 | 8 | 3 | 3 | 3 | 6 | 3 | 3 | 5 | 54 | 0 |
  | q05b__c2__s2 | 6 | 7 | 6 | 6 | 6 | 2 | 3 | 3 | 6 | 4 | 2 | 2 | 1 | 54 | 0 |
  | q05b__c4__s0 | 8 | 7 | 6 | 6 | 3 | 2 | 4 | 2 | 2 | 6 | 6 | 2 | 3 | 57 | 0 |
  | q05b__c4__s1 | 6 | 7 | 6 | 2 | 4 | 4 | 3 | 4 | 3 | 8 | 5 | 6 (1) | 5 | 63 | 1 |
  | q05b__c4__s2 | 10 | 6 | 7 | 4 | 1 | 1 | 3 | 6 (1) | 4 | 5 | 4 | 3 | 3 | 57 | 1 |

  **Per condition** (three runs, 19,500 responses each):

  | Condition | Hit the limit | Of those, mark no answer | Credited under D-057 | Credited under D-056 | Credited by v1 | Share of all responses |
  |---|---|---|---|---|---|---|
  | C0 | 207 | 197 | 4 | 1 | 1 | 1.01% |
  | C1 | 203 | 162 | 3 | 1 | 1 | 0.83% |
  | C2 | 484 | 136 | 1 | 1 | 1 | 0.70% |
  | C4 | 238 | 177 | 2 | 1 | 1 | 0.91% |

  In all 672 of 78,000 grid responses (0.86%) hit the limit without marking an answer,
  59% of the 1,132 that hit the limit. Per run it is 53 to 80, except q05b__c2__s0 with
  28 (it has none at steps 25 to 100 and 150). Strict credits none of the 672. The 460
  that hit the limit and do mark an answer are untouched; flex is right on 193 of them.

  **Correct by luck under the old rule: 10 of the 672** (D-057's rule), 4 under the
  extractor of D-056, 4 under v1. Each was read; none states a final answer:

  | Run | Step | Reference | What the credited number was | Also credited by D-056 and v1 |
  |---|---|---|---|---|
  | q05b__c0__s0 | 150 | 5 | a case in a search over cases, "A = 10/2 = 5. This is a valid integer." | no |
  | q05b__c0__s0 | 225 | 4 | a given restated, "3 were orange and 4 were white." | no |
  | q05b__c0__s1 | 175 | 300 | the result the response had just worked out, "= 300.", before going on | no |
  | q05b__c0__s1 | 200 | 4 | a given restated, "3 orange fish and 4 white fish." | no |
  | q05b__c1__s0 | 125 | 5 | the right-hand side of an equation written twice, "120 + (20/3)x = 5" (L107) | yes |
  | q05b__c1__s1 | 0 | 3 | read out of an unfinished formula | no |
  | q05b__c1__s2 | 300 | 4 | a given restated, "3 were orange and 4 were white." | no |
  | q05b__c2__s0 | 175 | 4 | a given restated, "Initial number of white fish: 4" | no |
  | q05b__c4__s1 | 275 | 250 | "500 - 250 - x = 250 - x." | no |
  | q05b__c4__s2 | 175 | 90 | an intermediate step, "4x = 90" | yes |

  By condition: C0 4, C1 3, C2 1, C4 2. The other two that D-056 and v1 had credited
  (q05b__c0__s1 step 200 and q05b__c2__s2 step 50, both through a cut-off line) had
  already lost their credit under D-057 (O-055).

  **In the summary** `val_acc_flex` falls by 0.002 at ten grid run-steps: the ten rows
  of the table above. Against the tables of O-054 (the extractor of D-056) the summary
  now differs at eight run-steps: +0.002 at q05b__c1__s0 step 25, q05b__c4__s0 step 125
  and q05b__c4__s1 step 50 (marked answers cut mid-number, D-057) and at q05b__c1__s1
  step 200 (the list number of "5. **Final answer:**", a wrong credit that D-058 leaves
  because the line contains a marker); -0.002 at q05b__c0__s1 step 200, q05b__c1__s0
  step 125, q05b__c2__s2 step 50 and q05b__c4__s2 step 175 (credits that were not
  answers). Every step-0 value is again what O-054 gave. The three-seed means at step
  300 are, first extractor / fixed / strict: C0 0.551 / 0.555 / 0.556, C1 0.570 / 0.571
  / 0.570, C2 0.564 / 0.565 / 0.565, C4 0.573 / 0.573 / 0.573, as in O-054 to three
  decimals. Strict, `val_acc_flex_v1` and every other column are unchanged.

  **Responses that did not hit the limit** are read as before. 2,707 of the grid's
  76,868 such responses contain none of the four markers, 2,690 of them at step 0,
  where the pretrained model does not write `####`; flex reads them whole and is right
  on 1,139.

  **Runs outside the grid.** 219 of 23,000 responses fall under the rule; 6 had been
  credited under D-057 (3 under D-056 and v1): one each at step 0 of
  p2_recheck_c1_qwen05b_gsm8k_s0, p3_smoke_c0 and p3_smoke_c1, two at step 0 of
  p3_smoke_c1full, one at step 20 of p3_smoke_c2a100.

  **Labeled sets.** Flex agrees with the label on 298 of 300, 45 of 45 and 99 of 100
  (D-058). Four labeled items fall under the rule and all four are labeled as stating
  no answer.

  **Figures.** `results/figures/quicklook_2026-12-18.png` is redrawn from the rebuilt
  summary; `results/figures/quicklook_2026-12-18_flex_v1.png` is byte for byte what it
  was. Neither is the pre-registered analysis.
- **Possible explanation:** these are derivations that go round in circles until the
  tokens run out. Whether the last full line ends on the reference's number is chance:
  GSM8K answers are small integers that also occur as givens (four of the ten are the
  same problem, where "4 white fish" is both a given and the answer).
- **Follow-up:** none for the grid. For a new model, the first observation gives the
  truncation rate, how many of those mark no answer, and how many of them the
  whole-response reading would have credited.

## O-057 — Modal's bill against the ledger: $216.08 billed for this project against $203.12 recorded; the A100 and H100 prices rose between 2026-12-01 and 2026-12-16

- **Date:** 2026-12-19
- **Phase:** P5
- **Run id(s):** all 27 Modal launches so far (p1_check, p2_recheck, p2_c1, the P3 smoke
  runs on Modal, q05b__c0/c1/c2/c4__s0 to s2)
- **What was seen:** `modal billing report --start 2026-11-01 --end 2026-12-01
  --show-resources --json` and the same from 2026-12-01, read 2026-12-19, summed over
  the 27 apps named `mismatch-rl`; `modal billing summary` per month; `modal billing
  rates`. Hours are read from the memory charge (40 GiB at $0.008 a GiB-hour).

  | Day | Apps' GPU | Billed hours | GPU, $ an hour | GPU $ | CPU $ | Memory $ | Total $ |
  |---|---|---|---|---|---|---|---|
  | 2026-11-25 | A100-40GB | 0.90 | 2.10 | 1.89 | 0.21 | 0.29 | 2.39 |
  | 2026-11-27 | A100-80GB | 0.73 | 2.50 | 1.82 | 0.16 | 0.23 | 2.22 |
  | 2026-12-01 | A100-80GB | 3.58 | 2.50 | 8.95 | 0.78 | 1.15 | 10.87 |
  | 2026-12-16 | A100-80GB | 0.80 | 2.69 | 2.16 | 0.18 | 0.26 | 2.59 |
  | 2026-12-17 | A100-80GB | 36.77 | 2.69 | 98.92 | 7.72 | 11.77 | 118.40 |
  | 2026-12-18 | A100-80GB | 24.87 | 2.69 | 66.90 | 4.75 | 7.96 | 79.61 |
  | All | | 67.65 | | 180.63 | 13.80 | 21.65 | 216.08 |

  - **Against the ledger.** The ledger held $203.12 for the same 27 launches (main
    $2.35, fallback $200.77), 66.78 + 0.9 hours entered by hand. Modal billed $12.96
    more, 6.4%: main $2.39, fallback $213.69.
  - **Prices.** `modal/budget.yaml` had the prices read from modal.com/pricing on
    2026-11-25: A100-80GB $2.50 an hour, H100 $3.95. The bill shows $2.50 on 2026-12-01
    and $2.69 from 2026-12-16. `modal billing rates` today: A100-80GB $2.69, A100-40GB
    $2.19, H100 $4.29, L4 $0.74, CPU $0.0473 a core, memory $0.008 a GiB. Every grid
    run was approved and settled at the old A100 price: $3.01 an hour for the container
    where Modal charged $3.20.
  - **After reconciling** (D-059): main $2.39 of $30, $27.61 left; fallback $213.69 of
    $250, $36.31 left.
  - **The workspace beyond this project.** Credits applied by Modal: $151.95 in
    September, $84.20 in October, $13.51 in November, $211.59 in December so far. In
    November and December other apps in the workspace account for $8.92 (two L4
    benchmarks on 2026-11-01, one H100 notebook on 2026-11-26, two small ones). Volume
    storage is metered at $29.50 for November and $23.02 for December so far, for the
    whole workspace, and is wholly offset by Modal's free storage; nothing has been
    billed in money. The balance of credit is not in the CLI (Q39).
  - **What a run keeps on the Volume.** `q05b__c1__s0` holds four checkpoints (steps
    100, 200, 275, 300; D-024) and its logs.
- **Possible explanation:** most of the difference is the price (7.6% on the A100-80GB,
  on about $168 of GPU time since 2026-12-16, is about $12); the rest is hours rounded
  by hand to two decimals and the time a container spends before and after the run.
- **Follow-up:** D-059: prices updated, each launch tied to its Modal app, Modal's bill
  recorded per launch from now on. Storage: a 7B run's checkpoints would be far larger
  than these; to be measured before such a run is planned.

## O-058 — P5 smoke test: C3 runs on the pinned stack on one H100; a stopped container is replaced and the run resumes from its checkpoint; three launches, $4.45 billed

- **Date:** 2026-12-19
- **Phase:** P5
- **Run id(s):** p5_smoke_c3_qwen05b_gsm8k_s0, p5_smoke_c3stop_qwen05b_gsm8k_s0 (the same
  configuration, hash 388390af5e27; 20 steps of C3, seed 0, a checkpoint every 5 steps,
  D-061). Main line, Modal H100:1, `--max-hours 1.0 --max-usd 5`.
- **What was seen** (logs in `results/raw/<run_id>/`; `modal_attempts.jsonl` there;
  `modal/ledger.jsonl`; `modal billing report --start 2026-12-19 -r h`):

  | Launch | Run | Containers | What happened | Hours | Hours x rate | Billed by Modal |
  |---|---|---|---|---|---|---|
  | 97415b3fd019 | p5_smoke_c3 | 1 | the test suite failed in the container after 41 seconds; the run was not started | 0.011 | $0.05 | $0.15 |
  | 8a7a402e7f96 | p5_smoke_c3 | 1 | 20 steps, finished; not stopped (see below) | 0.308 | $1.48 | $1.68 |
  | 2df99aaab4ef | p5_smoke_c3stop | 2 | stopped after the step-10 checkpoint; resumed by itself; finished | 0.530 | $2.54 | $2.62 |

  - **The first launch** failed one test, `test_the_repo_table_is_the_repo_ledger`
    (new today): it read `results/modal_ledger.csv`, which is not part of the image.
    320 other tests passed there. The test now skips where the ledger is absent. The
    run was not started, as the app is written to do.
  - **The second launch was meant to be stopped and was not.** `modal container stop`
    asks for confirmation and aborted without a terminal ("Rerun with --yes"). The run
    went through all 20 steps in one container: the first complete run of C3.
  - **The third launch is the forced stop.** A second run file with the same
    configuration (the first run was finished, so launching it again would have had
    nothing to resume). The step-10 checkpoint was saved at 09:43:33 UTC; `modal
    container stop --yes ta-01MA6T007VFZHNPJ9ESQ2WRQ5R` at 09:44:18; the container
    recorded `interrupted` at 09:44:25; Modal started the same call in a new container
    (ta-01MA6V0M3GDC5RZMM07NPW2BJR, another region) at 09:44:44, with 2,522 of the
    3,600 approved seconds left by its own count; `launch.py` found `global_step_10`
    and verl loaded model, optimizer and RNG state from it at 09:52:55; steps 11 to 20
    ran; finished 09:58:34, exit code 0. `metrics.jsonl` has steps 1 to 20 once each and
    `run_meta.json` two launches. Nobody relaunched anything.
  - **C3 itself (recorded, no comparison drawn).** vLLM started with `--quantization
    fp8` (E4M3, dynamic activations, 128 x 128 weight blocks) and took the trainer's
    weights at every step. Unstopped run, mean over the 20 steps: |log ratio| 0.0816,
    k3 KL 0.0158, share of tokens with |log ratio| > 0.1 0.231, largest importance ratio
    14.0 on average (37.6 at most); reward 0.041 to 0.264; validation strict 0.012 at
    step 0 and 0.320 at step 20 (flex 0.412 and 0.386). The stopped run: |log ratio|
    0.0762 over steps 1 to 10 and 0.0850 over 11 to 20 (unstopped: 0.0770 and 0.0863);
    strict 0.018 and 0.302 (flex 0.448 and 0.358). For scale, the 20-step C1 smoke run
    on an A100 (p3_smoke_c1full) had |log ratio| 0.0145, k3 KL 0.0006 and a share of
    0.035. Every required metric was logged at every step in both runs.
  - **The two runs are not step-for-step identical** though seed and configuration
    are: rewards differ by up to 0.029 over steps 1 to 10, and the step-0 validation,
    greedy on the same pretrained weights, gives strict 0.012 and 0.018, flex 0.412
    and 0.448.
  - **Speed.** Unstopped run: 25.2 seconds a step over the 20 steps, 22.6 without the
    four steps that saved a checkpoint (33.8 to 38.6 seconds each). The stopped run's
    first container was slower, 35.3 seconds a step over steps 1 to 10; its second,
    26.2 over 11 to 20. A container spent about 8 to 12 minutes before its first
    training step (start, tests in the first one, model load, vLLM, the validation).
    The C1 smoke run on an A100 took 26.8 seconds a step; the first 20 steps are the
    slowest of a run (the C1 grid runs averaged 22.2 over 300).
  - **Cost.** Modal billed $4.45 for the three launches against $4.07 by hours x the
    rate in `budget.yaml`, 9% more. Main line: $6.84 of $130. Since the credit was read:
    $4.45 of the $1,615 at which to stop and ask.
  - **The guard.** `modal_budget.py` refused the same launch with `--max-usd 4`
    ("worst case $4.80 (1.0 h x $4.80/h) is above --max-usd $4.00") and, estimated
    from the measured 25.2 seconds a step, with `--max-usd 1` ("estimated $1.87 ... is
    above --max-usd $1.00"); it approved the estimate under `--max-usd 2`. These were
    checks without `--record`: nothing was written or launched.
  - **A validation with no home.** The resumed container validated the weights it
    loaded, at step 10, as verl does on a resume. Step 10 is not a validation step, so
    there was no original to compare with and the trainer treated it as an ordinary
    validation: its text is in `validation/10.jsonl` (strict 0.040), no resume check was
    written, and no row of `metrics.jsonl` or of the summary carries it. Nothing was
    overwritten. `validation_problems.parquet` holds its 500 rows (Q43).
- **Possible explanation:** the difference between the two runs: FP8 with on-the-fly
  activation quantisation in vLLM on two different H100 hosts (three regions across
  the three containers), and sampling in vLLM is not bit-reproducible across hosts
  in the other conditions either (the grid's step-0 values differ between launches,
  D-055); not looked into further. The bill above hours x rate: a container is
  billed from before the app's first record to after its last.
- **Not shown:** the 8-hour limit itself. No container reached a time limit, so the
  path where the run is stopped from inside and the call retried has not run on Modal;
  only the stopped-container path has. The 85% stop is unit-tested only.
- **Follow-up:** the six 0.5B runs on the H100 can be estimated from 23 to 25 seconds a
  step: about 2.2 to 2.4 hours and $10.50 to $11.50 a run, $63 to $69 for six, inside
  the $123.16 left on the main line. C1 on the H100 has not been run; CLAUDE.md asks
  for its own smoke test first. Q43.

## O-059 — Modal's bill for the three P5 launches is $4.45 and fits $0.13 + 1.114 x GPU-hours x $4.29; two stop-test launches (about $0.68): the first failed a test in its container, the second was stopped by both new scripts

- **Date:** 2026-12-19
- **Phase:** P5
- **Run id(s):** p5_smoke_c3_qwen05b_gsm8k_s0, p5_smoke_c3stop_qwen05b_gsm8k_s0,
  p5_stoptest_c3_qwen05b_gsm8k_s0 (the same configuration, made only to be stopped;
  not a result). All main line, one H100.
- **What was seen** (`modal billing report --start 2026-12-19 -r h --show-resources`,
  read at 19:29 UTC, unchanged since 10:02; `modal/ledger.jsonl`;
  `python scripts/modal_budget.py --fit-billed H100`, `--status`, `--projection`):
  - **The three launches of this morning, final bills.**

    | Launch | Run | Containers | Hours recorded | H100 | CPU | Memory | Billed | Hours x rate | Formula (D-062) |
    |---|---|---|---|---|---|---|---|---|---|
    | 97415b3fd019 | p5_smoke_c3 (tests failed) | 1 | 0.011 | $0.136 | $0.006 | $0.010 | $0.15 | $0.05 | $0.25 |
    | 8a7a402e7f96 | p5_smoke_c3 (20 steps) | 1 | 0.308 | $1.491 | $0.073 | $0.111 | $1.68 | $1.48 | $1.68 |
    | 2df99aaab4ef | p5_smoke_c3stop (stopped, resumed) | 2 | 0.530 | $2.335 | $0.114 | $0.174 | $2.62 | $2.54 | $2.75 |
    | Total | | 4 | 0.849 | $3.96 | $0.19 | $0.30 | **$4.45** | $4.07 | $4.68 |

  - **The fit.** Billed against GPU-hours x $4.29: fixed $0.1304, multiplier 1.1144
    (least squares, three points; residuals -$0.03, +$0.07, -$0.04). The multiplier is
    what 4 cores and 40 GiB add to an H100's price (1.119), so the hourly rate in
    `budget.yaml` was right. The 9% of O-058 is the fixed part. Modal billed the H100
    for 114, 1,251 and 1,960 seconds where the containers' own records span 40, 1,109
    and 1,889: 74, 142 and 71 seconds more. Rounded up for the guard: $0.20 and 1.12.
  - **Stop-test launch 1, d419e45afbe9: failed in its container.** Container start
    19:42:03 UTC; the test suite there ended 19:42:51 with 3 failed, 342 passed, 4
    deselected; the run was not started. The three were tests of the new preflight,
    written an hour earlier, which read `modal/app.py`: not in the image
    (`FileNotFoundError: /repo/modal/app.py`). The local preflight of that moment
    passed, because it did not yet run the container's tests. The container was still
    listed at 19:43:33, 42 seconds after the function had returned; `modal_stop.py
    --container` then exited 0 and the app shows stopped at 19:43:39. No replacement
    came, as the call had already ended. 0.013 h recorded; estimated bill $0.26.
  - **The fix, and what it shows.** The preflight now copies exactly the paths `app.py`
    sends into a temporary folder and runs the container's `pytest -m "not repo_files"`
    there. With the faulty tests it fails in 5 seconds; with them fixed it passes, one
    test file left to the container for want of torch.
  - **Stop-test launch 2, 1e10d09eac66: both scripts on a live run.** Preflight passed
    (six checks). Container start 19:48:25; the container's tests passed and the run
    was started at 19:49:25. `modal_stop_all.py --dry-run` listed the app and stopped
    nothing (exit 0). `modal_stop.py --container ta-01MA7XJ8F6KW1DCCCEZVJHY2SR` at
    19:49:55: the container recorded `interrupted` at 19:50:03, the script saw it gone
    and exited 0 at 19:50:09, and a new container (ta-01MA7XNGDPQ5M21MQQA1N5P1HR)
    recorded its start at 19:50:12 and started the run again at 19:50:14.
    `modal_stop_all.py` at 19:50:50: "stopped ap-bbIoupK4CLqE2ZPSjLooVe", "all 1 app(s)
    stopped; nothing of mismatch-rl is running", exit 0 at 19:51:09; Modal lists the app
    as stopped at 19:51:06 with no containers. Run again: "nothing to stop", exit 0. No
    training step ran. `modal_sync.py` without `--settle-unfinished` did not settle it
    ("ended (interrupted) and resumes"); with it, 0.045 h in 2 containers, estimated
    bill $0.42. The rebuilt summary is identical (4,472 rows).
  - **Refusals of the stop scripts, without Modal cost:** `modal_stop.py --container
    ta-01DOESNOTEXIST`: "STOP FAILED: no running container ...", exit 1. The cases of a
    refused stop, a stop accepted and not carried out, and a listing that cannot be
    read are unit tests (`tests/test_modal_stop.py`), not seen on Modal.
  - **Total.** Five launches today: $4.45 billed for the first three, $0.68 estimated
    for the two stop tests, whose bill Modal had not reported by 19:53. $5.13 committed
    since the credit was read at $1,900; main line $7.52 of $130.
  - **The guard refusing** (through `modal_launch.py`; nothing recorded, ledger 109
    lines before and after): 1 h on an H100 with `--max-usd 4`: "worst-case bill $5.00
    ($0.20 + 1.12 x 1 x 1.0 h x $4.29/H100-hour) is above --max-usd $4.00; $4.00 buys
    0.79 h"; from 25.2 s a step with `--max-usd 1.50`: "estimated bill $2.07 ... is
    above --max-usd $1.50".
  - **Projection with the formula** ($0.20 + 1.12 x GPU-hours x $4.29; D-060's table
    used $4.80 an H100-hour and came to $1,619 before smoke tests):

    | Workload | GPU | Launches | GPU-hours | Billed, playbook hours | Billed, measured hours |
    |---|---|---|---|---|---|
    | 0.5B C3 x 3 seeds | H100 | 3 | 12.66 | $61.43 | $34.47 |
    | 0.5B C1-H100 x 3 seeds | H100 | 3 | 12.66 | $61.43 | not measured |
    | 1.5B C1, C2, C4 x 3 seeds | H100:2 | 9 | 144 | $693.69 | not measured |
    | 1.5B C3, seeds 0 and 1 | H100:2 | 2 | 32 | $154.15 | not measured |
    | 1.5B C3, seed 2 (cut 1) | H100:2 | 1 | 16 | $77.08 | not measured |
    | 7B C1 and C2 | H100:4 | 2 | 120 | $576.98 | not measured |
    | Smoke tests still to run (a guess) | | | | $65.00 | |
    | Plan | | 20 | 337.3 | $1,689.76 | $1,662.80 |
    | Plan and the $5.13 committed | | | | $1,694.89 | $1,667.93 |
    | Against the $1,615 stop | | | | $79.89 over | $52.93 over |
    | Without cut 1's row, and the $5.13 | | | | $1,617.81, $2.81 over | $1,590.86, $24.14 under |

    The formula moves the plan by about $6: the fixed part is 20 x $0.20 and the
    multiplier is the old rate. The plan is 89% of the $1,900 at the playbook's hours.
- **Possible explanation:** the fixed part: a container is billed from before its first
  record (start, image, Volume) and stays up for a while after its function returns.
  The second is seen directly here: launch d419e45afbe9's container was listed 42
  seconds after its call had ended. A container that is stopped has no such tail, which
  would be why the third launch of the morning, with two containers, was billed less
  extra than the second, with one. Not checked against Modal's documentation.
- **Not shown:** a bill for a launch longer than 32 minutes or on more than one GPU; a
  stop that Modal refuses (unit-tested only); the 8-hour limit (Q44).
- **Follow-up:** `python scripts/modal_sync.py --no-summary` once Modal reports the
  19:00 hour, for the two stop tests' bills; fit again when the 0.5B runs are billed;
  Q45 (the user's approval of the projection).

## O-060 — The two stop-test launches were billed $0.32, not the $0.68 estimated; five launches today cost $4.77; a container that is stopped is billed no extra time

- **Date:** 2026-12-19
- **Phase:** P5
- **Run id(s):** p5_stoptest_c3_qwen05b_gsm8k_s0 (launches d419e45afbe9 and
  1e10d09eac66); with p5_smoke_c3_qwen05b_gsm8k_s0 and p5_smoke_c3stop_qwen05b_gsm8k_s0
  for the totals.
- **What was seen** (`python scripts/modal_sync.py --no-summary --no-fetch` at 00:44 UTC
  on 2026-12-20; `modal billing report --start 2026-12-19 -r h --show-resources`;
  `python scripts/modal_budget.py --status`, `--fit-billed H100`, `--projection`):

  | Launch | How it ended | Hours recorded | Billed | Formula | H100 seconds billed | Seconds in the containers' records |
  |---|---|---|---|---|---|---|
  | d419e45afbe9 | tests failed; its idle container was then stopped | 0.013 | $0.12 | $0.26 | 92 | 48 |
  | 1e10d09eac66 | container stopped, replaced, app stopped | 0.045 | $0.20 | $0.42 | 147 | 149 |

  - **Totals.** Five launches on 2026-12-19: $0.15, $1.68, $2.62, $0.12, $0.20 =
    **$4.77** billed, against $5.36 by the formula and $4.35 by hours x rate. Main line
    $7.16 of $130; $4.77 committed since the credit was read at $1,900.
  - **The formula in force covers all five bills** ($0.20 + 1.12 x GPU-hours x $4.29):
    it is above four of them by $0.10 to $0.22 and equal to the second ($1.68).
  - **Fitted again over the five:** fixed $0.0596, multiplier 1.1494. Rounded up the
    same way ($0.10, 1.15) it would be $0.06 under the second bill, so it does not
    replace what is in force. The two new points are launches of under three minutes
    that were stopped.
  - **Where the fixed part comes from.** The launch whose containers were both stopped
    was billed for 147 seconds of H100 where its records span 149: nothing extra, and
    nothing before the first record either. The launch whose function returned by
    itself was billed 44 seconds more than its records, and its container was seen
    listed 42 seconds after the return (O-059) until it was stopped. This morning's
    launches that ended by themselves were billed 74 and 142 seconds more.
  - **Projection with the final figure:** $1,694.53 at the playbook's hours ($79.53
    over the $1,615 stop), $1,667.57 with the measured 0.5B C3 speed ($52.57 over);
    without cut 1's row $1,617.45 ($2.45 over) and $1,590.50 ($24.50 under).
  - Nothing of this project is running (`modal_stop_all.py --dry-run`: "nothing to stop").
  - **A test that depended on the day, caught by the preflight.** After 00:00 UTC
    `test_a_line_is_reconciled_with_modals_bill_for_launches_without_an_app_id` failed:
    it approved a launch "now" and reconciled through the fixed day 2026-12-19. The
    preflight's local run of the container's tests reported it ("tests FAILED") with
    nothing launched; in a container it would have ended the launch as this morning's
    did. The test's clock is now fixed. Both suites pass (314 and 321).
- **Possible explanation:** the fixed part is the time a container stays up after its
  function returns, before Modal scales it down: about a minute, at $4.80 an hour about
  $0.08 to $0.19 a launch. A stopped container has no such time. What made the second
  launch of the morning 142 seconds rather than about 75 is not known.
- **Follow-up:** the idle time could be shortened in `modal/app.py` (Modal's scale-down
  setting); not done and not looked up, as it is worth cents a launch. Fit again when
  the 0.5B runs are billed: a multiplier of 1.15 rather than 1.12 would add about $43
  to the plan (D-063).

## O-061 — P5's final numbers: the three smoke-test launches billed $4.45, five launches $4.77; plan $1,689.76; total $1,694.53 against the $1,615 line

- **Date:** 2026-12-20
- **Phase:** P5
- **Run id(s):** p5_smoke_c3_qwen05b_gsm8k_s0 (launches 97415b3fd019 and 8a7a402e7f96),
  p5_smoke_c3stop_qwen05b_gsm8k_s0 (2df99aaab4ef); with p5_stoptest_c3_qwen05b_gsm8k_s0
  (d419e45afbe9, 1e10d09eac66) in the totals.
- **What was seen** (`results/modal_ledger.csv`; `modal billing report --start 2026-12-19
  -r h --show-resources --json` read at 03:44 UTC on 2026-12-21; `python
  scripts/modal_budget.py --status` and `--projection`):
  - **The three smoke-test launches are in `results/modal_ledger.csv`** (lines 29 to 31
    of the file), each with Modal's bill as its cost (`cost_source` = `billed`):

    | Launch | Run | Ended | Hours | Hours x rate | Estimated bill | Billed (`billed_usd`) | Modal's report now |
    |---|---|---|---|---|---|---|---|
    | 97415b3fd019 | p5_smoke_c3_qwen05b_gsm8k_s0 | tests_failed | 0.011 | $0.05 | $0.25 | $0.15 | $0.1520 |
    | 8a7a402e7f96 | p5_smoke_c3_qwen05b_gsm8k_s0 | finished | 0.308 | $1.48 | $1.68 | $1.68 | $1.6754 |
    | 2df99aaab4ef | p5_smoke_c3stop_qwen05b_gsm8k_s0 | finished (2 containers) | 0.530 | $2.54 | $2.75 | $2.62 | $2.6236 |
    | The three | | | 0.849 | $4.07 | $4.68 | **$4.45** | $4.4511 |

    The report, read again about 42 hours after the launches, gives the same amounts as
    the ledger: the bills are final. The two stop-test launches are lines 32 and 33,
    $0.12 and $0.20 (O-060). **Five launches in P5: $4.77** ($4.7706 in the report).
  - **Budget lines.** Main: $7.16 committed of the $130 cap, $122.84 left. Fallback:
    $213.69 of $250, $36.31 left. This project on Modal to date: $220.85.
  - **Credit.** $1,900 on 2026-12-19; stop and ask at $1,615 (85%); $4.77 committed
    since; $1,610.23 to go before the stop.
  - **Projection** (billed cost = $0.20 a launch + 1.12 x GPU-hours x $4.29; D-062):

    | Workload | GPU | Launches | GPU-hours | Playbook hours | Measured hours |
    |---|---|---|---|---|---|
    | 0.5B C3 x 3 seeds | H100 | 3 | 12.66 | $61.43 | $34.47 |
    | 0.5B C1-H100 x 3 seeds | H100 | 3 | 12.66 | $61.43 | same |
    | 1.5B C1, C2, C4 x 3 seeds | H100:2 | 9 | 144 | $693.69 | same |
    | 1.5B C3, seeds 0 and 1 | H100:2 | 2 | 32 | $154.15 | same |
    | 1.5B C3, seed 2 (cut 1) | H100:2 | 1 | 16 | $77.08 | same |
    | 7B C1 and C2, 1 seed | H100:4 | 2 | 120 | $576.98 | same |
    | Smoke tests still to run (a guess) | | | | $65.00 | same |
    | Plan | | 20 | 337.3 | $1,689.76 | $1,662.80 |

    | Against the $1,900 of credit | Playbook hours | Measured hours |
    |---|---|---|
    | Spend to date (every launch since the credit was read) | $4.77 | $4.77 |
    | Remaining plan (20 of 20 launches left, and the allowance) | $1,689.76 | $1,662.80 |
    | Total | $1,694.53 | $1,667.57 |
    | Total as a share of the credit | 89.2% | 87.8% |
    | Total against the 85% line of $1,615 | $79.53 over | $52.57 over |
    | Without cut 1: remaining plan (19 launches) | $1,612.68 | $1,585.73 |
    | Without cut 1: total | $1,617.45 | $1,590.50 |
    | Without cut 1: share of the credit | 85.1% | 83.7% |
    | Without cut 1: against the 85% line | $2.45 over | $24.50 under |

    "Measured hours" differs from the playbook's in one row only, 0.5B C3 (25.2 s a
    step on the H100, O-058). No run of the plan has been launched; no plan row has a
    finished run.
  - **State at the end of P5.** No app of this project is running on Modal. Tests: 319
    passed, 34 skipped; with verl 326 passed, 32 skipped. The preflight passes for the
    C3 smoke configuration.
- **Possible explanation:** none needed for the bills; they did not move. The plan is
  over the line at the playbook's hours because the playbook priced an H100-hour at
  $3.95 and Modal bills $4.80 with the container's cores and memory (D-060).
- **Follow-up:** D-063's rules stand: the third seed of 1.5B C3 goes last and only if the
  projection from measured speeds is under $1,615. The first speeds that can move these
  numbers are C1 on the H100 and the 1.5B smoke test. Q43, Q44 and Q46 are open.

## O-062 — The C0 batch was billed $129.18, not $121.54; all 32 launches now have their own bill in the ledger table; spend to date is $220.88

- **Date:** 2026-12-20
- **Phase:** P5
- **Run id(s):** q05b__c0__s0, q05b__c0__s1, q05b__c0__s2 (launches 52117d0db0e3,
  d3cb9a50ddf8, 74720e351507); and the 24 other launches from before 2026-12-19.
- **What was seen** (`results/modal_ledger.csv`; `modal billing report -r h
  --show-resources --json` for 2026-11-25 to 2026-12-18 and `-r d` for 2026-11-01 to
  now, read at about 03:50 UTC on 2026-12-21; `python scripts/modal_budget.py --status`,
  `--projection`, `--fit-billed A100-80GB`):
  - **Before:** the three C0 launches were in the table at hours x rate, $43.96, $33.98
    and $43.60 = $121.54, with no app id and no bill of their own. Modal's bill for
    the fallback line was one row for all 26 launches ($213.69 against $200.77,
    +$12.92). `--projection` counted as spend only the launches since the credit was
    read: $4.77.
  - **The C0 batch, from Modal's report** (each launch is one app; A100-80GB):

    | Launch | Run | Hours | Hours x rate | App | Billed |
    |---|---|---|---|---|---|
    | 52117d0db0e3 | q05b__c0__s0 | 14.62 | $43.96 | ap-E2YtNjeZAcunRlU5uW7Udj | $46.81 |
    | d3cb9a50ddf8 | q05b__c0__s1 | 11.30 | $33.98 | ap-6ShZqvzVUbS11MvoNTTZoE | $36.06 |
    | 74720e351507 | q05b__c0__s2 | 14.50 | $43.60 | ap-DyLoeoLbfGM05tMCNM6D1X | $46.31 |
    | The batch | | 40.42 | $121.54 | | **$129.18** |

    $7.64 more, 6.3%. $121.54 is the hours at $3.0067 an hour, the price read on
    2026-11-25 (A100-80GB $2.50 with 4 cores and 40 GiB). Modal billed $3.20 an hour:
    the A100-80GB at $2.69, the price in `modal billing rates` since (D-060).
  - **How the apps were found.** The report has 27 apps named mismatch-rl from before
    2026-12-19 ($216.0817) and the ledger 27 launches without an app id. 14 launches
    name their app in their saved console log (`results/raw/<run>/modal_console*.log`
    holds the approval id and the app id). The other 13, the three C0 launches among
    them, were paired by the hourly report: the app that starts billing in the launch's
    hour and bills the launch's length. The C0 apps start at about 18:35, 18:55 and
    18:56 UTC and end at about 09:13, 06:14 and 09:26, as the launches do (14.62, 11.3
    and 14.5 hours). Every pairing was then checked: same GPU type, first billed hour
    the launch's, billed GPU-hours within 0.92 to 1.12 of the recorded hours for the 23
    launches of 0.2 hours or more. The 14 pairings from logs pass the
    same check, which is the check on the method.
  - **After.** All 32 launches in `results/modal_ledger.csv` have an app id and
    `billed_usd`, and their cost is the bill (`cost_source` = `billed`). The two
    reconciliation rows are followed by two rows that withdraw them (-$0.04, -$12.92).
    Main line $7.16 of $130 (unchanged). Fallback line $213.72 of $250, $36.28 left: 3
    cents more than before, because 26 bills are each rounded to the cent (the report's
    total for them is $213.6966). `modal_sync.py`: "every launch in the ledger is
    settled and billed".
  - **Spend to date: $220.88.** $216.11 for the 27 launches before the credit was read
    ($203.12 at hours x rate), $4.77 for the five of P5.
  - **Projection, the lines under the table** (the table itself is as in O-061):

    | Against the $1,900 of credit read on 2026-12-19 | Playbook hours | Measured hours |
    |---|---|---|
    | Spend to date (every row of the ledger, both lines) | $220.88 | $220.88 |
    | of it billed before the credit was read | $216.11 | $216.11 |
    | of it since the credit was read | $4.77 | $4.77 |
    | Remaining plan (20 of 20 launches left, and the allowance) | $1,689.76 | $1,662.80 |
    | Project total, spend to date + remaining plan | $1,910.64 | $1,883.68 |
    | Out of the credit: spend since it was read + remaining plan | $1,694.53 | $1,667.57 |
    | as a share of the credit | 89.2% | 87.8% |
    | against the 85% line of $1,615 | $79.53 over | $52.57 over |

    For information, not applied (D-067): without the third 1.5B C3 seed the last four
    lines are $1,833.56 / $1,806.61, $1,617.45 / $1,590.50, 85.1% / 83.7%, $2.45 over /
    $24.50 under.
  - **What "measured hours" is.** One row differs from the playbook's hours: 0.5B C3,
    2.35 GPU-hours a run where the playbook allows 4.22. It is 300 steps x 25.2 s, the
    mean step of the 20-step C3 smoke test on one H100 (p5_smoke_c3_qwen05b_gsm8k_s0,
    launch 8a7a402e7f96, O-058), plus 0.25 h outside the steps. Every other row has no
    measurement and uses the playbook's hours in both columns.
  - **A100-80GB fit.** With 26 bills the fit is fixed $0.009, multiplier 1.188 on
    $2.69 an hour; the guard already uses 1.189 for this GPU (cores and memory).
  - Tests: 321 passed, 34 skipped; with verl 328 passed, 32 skipped. Preflight passes.
- **Possible explanation:** the prices rose between the reading of 2026-11-25 and the
  runs of 2026-12-17 (A100-80GB $2.50 to $2.69). For the GPU alone, the launches of 27
  November to 1 December were billed $2.47 to $2.51 a recorded hour and those of 17 and
  18 December $2.57 to $2.75 (the three 15-minute smoke tests of 16 December $2.84 to
  $3.00: their idle time weighs more). At the price of the day the recorded hours are
  within a few percent of Modal's.
- **Follow-up:** Q47, whether the line is compared with all spend to date. The 20-step
  basis of "measured hours" is thin: the first full 0.5B C3 run replaces it. After P6
  the plan is projected again and Claude stops if it is still above the line (D-067).

## O-063 — Against a total credit of $1,900 with all spend counted, the plan is $1,910.64: $295.64 over the 85% line and $10.64 over the credit

- **Date:** 2026-12-20
- **Phase:** P5
- **Run id(s):** none (budget); the ledger's 32 launches.
- **What was seen** (`python scripts/modal_budget.py --projection` and `--status`, after
  D-068; the plan table is unchanged from O-061):

  | Against the $1,900 of Modal credit | Playbook hours | Measured hours |
  |---|---|---|
  | Spend to date (every row of the ledger, both lines) | $220.88 | $220.88 |
  | Remaining plan (20 of 20 launches left, and the allowance) | $1,689.76 | $1,662.80 |
  | Total, spend to date + remaining plan | $1,910.64 | $1,883.68 |
  | as a share of the credit | 100.6% | 99.1% |
  | against the 85% line of $1,615 | $295.64 over | $268.68 over |
  | against the credit of $1,900 | $10.64 over | $16.32 under |

  For information, not applied: without the third 1.5B C3 seed the total is $1,833.56 /
  $1,806.61 (96.5% / 95.1%), $218.56 / $191.61 over the line and $66.44 / $93.39 under
  the credit.
  - **Spend to date** is $7.16 on the main line and $213.72 on the fallback line: the 27
    launches before 2026-12-19 at $216.11 (the C0 batch $129.18 of it) and the five of
    P5 at $4.77.
  - **Status:** "credit $1900.00 in all | committed to date $220.88 | stop and ask at
    $1615.00 | $1394.12 to go". Main line $122.84 left of $130; fallback $36.28 of $250.
  - **The guard.** A launch today starts from $220.88 (`credit_spent_before_usd`). With
    $1,390 more put into a copy of the ledger in memory, a one-hour H100 launch is
    refused: "stop and ask the user: $1610.88 committed to date on both lines plus this
    launch's worst case $5.00 passes $1615.00, 85% of the $1900.00 of Modal credit".
    Nothing was recorded; the ledger has 170 lines before and after.
  - **What fits.** $1,394.12 can still be committed before the stop; the remaining plan
    is $1,689.76. The six 0.5B runs of P6 ($122.86 at the playbook's hours) fit. The
    1.5B grid with all twelve runs ($924.92) fits after them; the two 7B runs ($576.98)
    then do not, by about $296 with the smoke-test allowance.
  - Tests: 321 passed, 34 skipped; with verl 328 passed, 32 skipped. The preflight
    passes all six checks for the C3 smoke configuration.
- **Possible explanation:** not a change in spending. The same plan and the same bills
  are now measured against the $1,900 as a total, where O-061 and O-062 measured the
  plan and $4.77 against it.
- **Follow-up:** P6 next, under its $120 cap and step-25 check (Q48); then the plan is
  projected again with measured speeds and Claude stops for the user's decision (D-068).
  Only one row has a measured speed so far, from 20 steps (O-062).

## O-064 — P6, before any GPU run: the MATH data as prepared, and how the base Qwen2.5-Math-1.5B answers under its chat template

- **Date:** 2026-12-20
- **Phase:** P6
- **Run id(s):** none (no run yet). Local checks on the Mac for D-069.
- **What was seen:**
  - **Training set.** `DigitalLearningGmbH/MATH-lighteval` at `0530c786…`: 7,500 train
    problems; by level 564, 1,348, 1,592, 1,690, 2,304, and two marked "Level ?".
    Levels 3 to 5: 5,586. Two have an empty answer box (rows 5341, 5343) and are left
    out: 5,584 in `data/math/train.parquet`. One problem text occurs twice.
  - **Validation set.** `HuggingFaceH4/MATH-500` at `6e4ed1a2…`: 500 problems, all of
    them in MATH's test split and none in its train split; by level 43, 90, 105, 128,
    134. The `answer` field equals the last box of the solution for all 500.
  - **Prompt length** with the model's chat template (system line + problem +
    instruction): training median 97 tokens, 99th percentile 527, longest 1,697; 59 over
    512 and 6 over 1,024. MATH-500: median 93, longest 834; 3 over 512, none over 1,024.
    Reference solutions of the training problems: median 196 tokens, 99th percentile
    1,037, longest 2,494.
  - **The grader accepts the references.** Each dataset solution graded against its own
    reference answer: MATH-500 500 of 500 under strict; training 5,582 of 5,586, the
    four being the two empty boxes and the two solutions that write `\boxed 2` without
    braces (their references are read as `\boxed{2}` and `\boxed{9}`).
  - **Grading speed.** 2 to 8 ms a response on one core for 150 responses of each of
    four kinds (short, about 1,500 tokens long, code with no box, cut off); the slowest
    single one 1.0 s. At 512 responses a step that is seconds, not a cost.
  - **How the base model answers** (six MATH-500 problems, greedy, fp32 on the Mac, at
    most 700 new tokens, stopping only at `<|endoftext|>`;
    log `/private/tmp/claude-501/s/670948265397/scratchpad/p6/probe_stop.log`, not kept
    in the repository). All six answers were Python programs (sympy or numpy) followed
    by an "output" block the model wrote itself; no code is run. Three ended with
    `<|endoftext|>` after 200, 374 and 575 tokens with a boxed answer: `6 + 9i`
    (correct), `90` for 90 degrees, `126.25` (wrong, the answer is 145 degrees). Three
    were still writing at 700 tokens. None wrote `<|im_end|>`.
- **Possible explanation:** the base model is not trained as a chat model; under the
  chat template it continues in the program-then-answer style of its pre-training data.
  It does stop by itself and does box an answer, so the strict reward has something to
  select on from step 0. Six problems are an impression, not a rate.
- **Follow-up:** the step-0 validation of the Colab smoke test gives the real rates
  (`val_acc_strict`, `val_acc_flex`, `val_has_boxed`, share of responses cut at 2,048
  tokens) on all 500 problems; if few answers are boxed, D-069's revisit clause applies.

## O-065 — The first Colab launch of the 1.5B smoke test failed before training: the weights file it had just downloaded into the Drive cache could not be read

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `p6_smoke_colab_c1_qwen15b_math_s0`, launch 1, on Colab from
  `notebooks/colab_p6_smoke.ipynb` (config hash `ff8a30483480`; the commit is in the run's
  `run_meta.json` on Drive, which was not fetched). SMOKE ONLY.
- **What was seen** (the launcher's output as the user pasted it into the session; the same
  text is in the run's `train.log` on Drive under `results/raw/`):
  - **The GPU was an A100 with 80 GB** ("NVIDIA A100-SXM4-80GB, 81920 MiB"). All five
    earlier Colab A100 launches of this project had the 40 GB model, which Q49 and the
    reduced configuration of D-072 were written for.
  - The launcher resolved the run, printed the SMOKE ONLY block with the eight changed
    fields, prepared the MATH files, and downloaded the model: "Fetching 10 files" ended
    after 15 s.
  - verl composed the configuration as intended (micro-batch 1 in the update and in the
    scoring pass, gradient checkpointing on, `gpu_memory_utilization` 0.4, 8 x 4, 512
    response tokens, 1 GPU, `save_freq` 2, `test_freq` 2, 3 steps).
  - The data loaded: 5,584 training problems, 5,578 after the filter at 1,024 prompt
    tokens (the 6 over 1,024 counted in D-069); 500 of 500 validation problems kept. The
    tokenizer was read from the same snapshot folder for this, so its small files were
    readable.
  - At 06:04 UTC, about a minute after Ray started, the worker failed in
    `actor_rollout_init_model` with "OSError: Error no file named model.safetensors, or
    pytorch_model.bin, found in directory
    /content/drive/MyDrive/mismatch-rl/hf_home/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2".
    The launcher ended with "FAILED: training exited with code 1" and "FAILED: ...
    metrics.jsonl does not exist".
  - No validation, no rollout, no update ran. This is not the out-of-memory failure of
    Q49, and it says nothing about whether the configuration fits in 40 GB.
- **Possible explanation:** not known. In this notebook the Hugging Face cache is on Google
  Drive; a snapshot there is a folder of links into a folder of blobs. The one file that
  could not be found is the one large file (3,087,467,144 bytes). Candidates, none checked:
  the link was written and its blob was not visible to the worker process through the Drive
  mount; the write of the large file to Drive failed after the download had reported
  success; Drive was out of space. The 0.5B model (a 988 MB weights file) was loaded from
  the same Drive cache in every Colab run of this project.
- **A second fault, found reading the code for this and not seen in a run:** a second try
  of this run would not have stopped itself at step 2, because `selfstop.wanted` (D-072)
  let only a run's first launch stop itself; it would then have failed its resume test for
  lack of a record. Claude's error in D-072's code. Fixed in D-073.
- **Follow-up:** D-073. The notebook's report now prints what the Drive cache holds of the
  model (each entry, what it links to, its size) and Drive's free space; the explanation
  is to be completed from that output.

## O-066 — The Colab smoke test of the 1.5B port passed, resume included, on an 80 GB A100; and why the weights file of O-065 could not be read

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `p6_smoke_colab_c1_qwen15b_math_s0`, launches 2 and 3 (launch 1 is O-065),
  commit `1ba5aac`, Colab, one NVIDIA A100-SXM4-80GB (81,920 MiB, driver 580.82.07).
  **SMOKE ONLY: the reduced configuration of D-072. None of these numbers is a result or
  a measurement of a real run, and none goes into a projection.**
- **What was seen** (the report cell of `notebooks/colab_p6_smoke.ipynb` as the user pasted
  it; the run's files without checkpoints are on Drive under
  `results/raw/p6_smoke_colab_c1_qwen15b_math_s0/`):
  - **Passed.** "OK: 3 steps, every required metric logged at every step, 3 validations
    saved per problem." `scripts/step_check.py`: 3 of 3 steps logged, every validation
    with all 500 problems.
  - **Resume test passed.** Launch 2 stopped itself after step 2 was checkpointed; launch 3
    resumed from that checkpoint. The repeated validation of step 2: strict 0.396 then
    0.396, flex 0.442 then 0.438 (difference 0.004, limit 0.01, not flagged). Restored:
    model, optimizer, lr scheduler, rng, dataloader.
  - **Validation, 500 MATH-500 problems, greedy, cut at 512 tokens in this test:**

    | step | strict | flex | flex v1 | boxed |
    |---|---|---|---|---|
    | 0 | 0.390 | 0.440 | 0.440 | 0.548 |
    | 2 | 0.396 | 0.442 | 0.442 | 0.550 |
    | 3 | 0.390 | 0.432 | 0.432 | 0.540 |

  - **Training, 8 prompts x 4 rollouts, cut at 512 tokens:** reward mean 0.125 at step 1
    and at step 3, 0.1875 over the three steps; response length 453 then 488 tokens on
    average, with 62.5% then 87.5% of the rollouts cut at the limit; entropy 0.395 then
    0.564; gradient norm 0.2758 at step 1 and **0.0000 at step 3**.
  - **Mismatch metrics were logged at every step** (recorded, not compared with anything):
    mean |log ratio| 0.0089, k3 KL 0.0003, importance ratio p99 1.096 and max 1.27 to 1.30,
    1.7% of tokens with |log ratio| above 0.1.
  - **Memory:** trainer peak 28.8 GB allocated; the GPU's peak by nvidia-smi, vLLM
    included, 52,499 MiB (51.3 GiB).
  - **Time (for the record only):** 93.4 s a step on the wall clock; medians: generation
    4.1 s, scoring 6.0 s, update 11.6 s, validation 21.4 s, saving a checkpoint 50.8 s.
    GPU utilisation 11% on average.
  - **The report's summary rebuild failed:** "step 0: results/validation_problems.parquet
    is not the re-grade of its saved text; run scripts/regrade_validation.py".
  - **The model in the Drive cache, as launch 1 left it:** nine of the ten files are links
    to blobs that are there. `model.safetensors` links to
    `blobs/f7aa8d665ab4...857b`, which is not there; the folder holds
    `f7aa8d665ab4....incomplete` with 3,087,467,144 bytes, the file's full size. Drive
    had 175.3 GiB free of 235.7.
- **Possible explanation:**
  - **O-065's unreadable weights file:** the download finished (the temporary file has the
    full size), and the rename to its final name at the end of the download did not take
    effect on the Drive mount, without an error from huggingface_hub; the link to the
    final name was then written. Not a lack of space. Why the rename had no effect is not
    known; the 0.5B model's 988 MB file went through the same steps in earlier sessions.
    The launcher's check (D-073) now catches this state on any platform.
  - **Memory:** this test would not have fit on the 40 GB A100 that Colab assigned in the
    five earlier launches: the trainer alone peaked at 28.8 GB (26.8 GiB), and vLLM's 0.4
    share of a 40 GiB card is 16 GiB. That agrees with the estimate in Q49 and D-072 and
    is still an inference: the test has not run on a 40 GB card. On this card vLLM's share
    was 32 GiB, so the 51.3 GiB peak is not what a 40 GB card would have shown.
  - **Gradient norm of exactly 0 at step 3, the first step after the resume:** most likely
    every advantage was 0. With 28 of the 32 rollouts cut off and a mean reward of 0.125
    (4 of 32), the four complete rollouts are plausibly the four of one easy prompt, all
    correct, and the other seven prompts' all wrong; GRPO's advantage is each reward minus
    its prompt's mean, so all are 0 and the loss and its gradient are exactly 0. **Not
    confirmed:** the per-rollout rewards are in the run's files on Drive and were not
    read. A fault in the resume is the other candidate; the restore report and the equal
    strict accuracy before and after say the weights were loaded, which does not rule out
    a fault in the update.
  - **Summary rebuild:** the notebook called `scripts/build_summary.py` without
    `scripts/regrade_validation.py` before it; `scripts/modal_sync.py` runs both. An
    omission in the notebook (Claude's), not a grading result. It means the re-grade has
    not yet run on real MATH validation text; `colab_runner.ipynb` had the same omission
    since D-056.
- **Follow-up:**
  - Both notebooks now run the re-grade before the summary. The first re-grade of real
    MATH text is the sync of the Modal smoke test.
  - After the real run's stop and relaunch at step 25 (D-070), the gradient norm of the
    first steps after the resume must be above 0; at 64 prompts x 8 rollouts an all-zero
    batch of advantages is not a plausible reading.
  - The step-0 accuracy at the real limit of 2,048 tokens (O-064's follow-up) comes from
    the Modal smoke test, not from this one.
  - Before P8 uses `colab_runner.ipynb` again: decide whether its Hugging Face cache stays
    on Drive. The 3 GB `.incomplete` file is still on the user's Drive; nothing was
    deleted.

## O-067 — The 20-step smoke test of the 1.5B setup on Modal H100:2 passed: 37.7 s a step, 51 GiB of 80 on each GPU, strict 0.646 at step 0

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `p6_smoke_c1_qwen15b_math_h100x2_s0` (config hash `70f59f1d6cd6`: the
  configuration of `q15b__c1__s0` but for 20 steps and a checkpoint every 5), approval
  `8f45af320077`, app `ap-2hb36B1US0NJpP5Z7HTByH`, two NVIDIA H100 80GB HBM3, commit
  `1ba5aac` with OBSERVATIONS.md, two notebooks, one test and the ledger files uncommitted
  (no file that runs on Modal). The first run of this project on more than one GPU.
- **What was seen** (`results/raw/p6_smoke_c1_qwen15b_math_h100x2_s0/`;
  `scripts/step_check.py p6_smoke_c1_qwen15b_math_h100x2_s0 --gpu H100`):
  - **Complete:** "OK: 20 steps, every required metric logged at every step, 2 validations
    saved per problem." One container, 06:54:30 to 07:12:55 UTC (0.307 h), ended
    "finished".
  - **Speed:** 37.7 s a step on the wall clock over 19 intervals, validation and
    checkpoints included. Medians: generation 12.2 s, scoring 4.3 s, update 15.7 s, step
    33.7 s; saving a checkpoint 16.2 s (every 5 steps here, every 25 in a real run);
    validation 13.3 s. About five minutes of the container passed before step 1.
  - **Memory:** trainer peak 24.8 GB allocated per GPU; by nvidia-smi 51.4 GiB on GPU 0
    and 50.2 GiB on GPU 1, vLLM included, of 80.
  - **GPU utilisation** (47 samples, 15 s apart): GPU 0 mean 65%, median 77%; GPU 1 mean
    59%, median 74%.
  - **Validation, 500 MATH-500 problems, greedy, 2,048 tokens:** step 0 strict 0.646,
    flex 0.650, flex v1 0.652, boxed 0.954; step 20 strict 0.638, flex 0.640, flex v1
    0.640, boxed 0.950.
  - **Training, 64 prompts x 8 rollouts:** reward mean 0.40 over the 20 steps (0.35 to
    0.46 by step); response length 840 tokens on average; 11.3% of the rollouts cut at
    2,048 tokens (8.6% to 13.1%); entropy 0.55; gradient norm 0.069 to 0.097, never 0.
  - **Mismatch (recorded, not compared):** mean |log ratio| 0.0096 (0.0088 to 0.0106),
    k3 KL 0.0004, importance ratio p99 1.097, 1.9% of tokens with |log ratio| above 0.1.
    The largest importance ratio of a step was between 1.9 and 5.9 in 19 steps and
    **37.1 at step 5**.
  - **Re-grade:** `scripts/regrade_validation.py` graded the two validation files (1,000
    responses) and wrote its table, which it does only if it reproduces the files' own
    strict and first-version flex scores. This is the first re-grade of real MATH text.
    `scripts/build_summary.py` then rebuilt the summary.
  - **Bill:** the ledger's estimate for 0.307 h on two H100s is $3.15. Modal's billing
    report showed $0.89 for the app a few minutes after it ended.
  - **At shutdown** the log has three tracebacks after the last step: one in wandb's
    teardown and two "DataLoader worker (pid 14168) is killed by signal: Killed" from an
    exit handler. The launcher exited with code 0 after them.
- **Possible explanation:**
  - The step-0 accuracy and the share of boxed answers are far above the Colab smoke
    test's (strict 0.390, boxed 0.548; O-066) because that test cut answers at 512
    tokens. With 95% of greedy answers boxed, the strict reward has something to select
    on, so the revisit clause of D-069 on boxing does not apply.
  - $0.89 is less than a third of the estimate; Modal's report lags a finished app, as it
    did in P5. The bill is read again at the next sync.
  - The importance ratio of 37.1 is one token in one step. Whether such tokens are
    regular at this model size is for the 400-step run's per-step maximum and histograms
    to show.
  - The shutdown tracebacks are processes being torn down after training had ended; not
    checked further.
- **Follow-up:** `q15b__c1__s0` launched at 07:17 UTC (approval `7376dca8dcaa`, app
  `ap-YoTZmQSQDXRdsmSV67fLub`, commit `8469b49` with only the ledger and the two results
  tables uncommitted), to be stopped once step 25 has its validation and checkpoint
  (D-070, D-074). At 37.7 s a step a whole run is about 4.2 h of training on two H100s;
  the measured figure for the budget is the real run's, not this one's.

## O-068 — q15b__c1__s0 stopped after step 25: the check of D-070 passes on every point; steps took half as long again from step 21 on

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `q15b__c1__s0` (1.5B, C1, seed 0, 400 steps; config hash `3f02d960b2f9`),
  launch 1: approval `7376dca8dcaa`, app `ap-YoTZmQSQDXRdsmSV67fLub`, two NVIDIA H100
  80GB HBM3, commit `8469b49` with only the ledger and the two results tables
  uncommitted. One container, 07:17:24 to 07:37:38 UTC (0.341 h).
- **What was seen** (`results/raw/q15b__c1__s0/`;
  `scripts/step_check.py q15b__c1__s0 --through 25 --gpu H100 --cap-left 113.37`, exit 0):
  - **The stop:** the watcher saw step 26 in `metrics.jsonl` at 07:37:27 and ran
    `scripts/modal_stop.py --app`, which exited 0 ("nothing of it runs any more"). Steps
    26 and 27 were logged before the stop; the checkpoint is step 25's.
  - **Complete:** 25 of 25 steps with every required metric; no value that is not finite;
    the validations of steps 0 and 25 each saved 500 problems.
  - **Validation (500 problems, greedy, 2,048 tokens):** step 0 strict 0.638, flex 0.640,
    flex v1 0.642, boxed 0.954; step 25 strict 0.646, flex 0.650, flex v1 0.650, boxed
    0.950.
  - **Training:** reward mean 0.406 over steps 1 to 25 (0.386 in the first eight, 0.436 in
    the last eight; 0.33 to 0.57 by step); response length 830 tokens on average; 11.0%
    of the rollouts cut at 2,048 tokens; entropy 0.56 then 0.50; gradient norm 0.078 to
    0.101.
  - **Mismatch (recorded, not compared):** mean |log ratio| 0.0095, k3 KL 0.0004,
    importance ratio p99 1.097, 1.9% of tokens with |log ratio| above 0.1; the largest
    importance ratio of a step between 1.9 and 3.4 in 26 of the 27 steps and 6.8 at
    step 17.
  - **Speed:** 34.4 s a step on the wall clock over steps 1 to 25, the validation and the
    checkpoint of step 25 included (12.4 s and 15.3 s). Memory: 24.8 GB trainer peak per
    GPU; 51.3 and 50.6 GiB by nvidia-smi.
  - **Steps got slower from step 21 on.** A step took 27.7 to 32.6 s in 17 of the first
    19 steps and 37 to 52 s in steps 20 to 27. From step 22, scoring took 11.4 to 12.7 s
    (3.3 to 5.2 s before, but for step 1) and the weight sync to vLLM 7.0 to 9.4 s in six
    of the seven steps from 21 (0.5 to 0.8 s before). Generation (10.1 s) and the update
    (12.3 to 14.0 s) did not change. From the same minute the GPU sampler's interval went
    from 15 s to 22 s, so one `nvidia-smi` call took about 7 s longer, and it read 0%
    utilisation in half its samples. Host memory in use stayed at 45.5 to 46.3 GB of the
    container's 80 GiB.
  - **Projected bill:** 375 remaining steps at 34.4 s are 3.84 h, an estimated $37.08;
    at 45 s a step $50.65 for a whole run by the guard's estimate. P6 has committed $6.63
    so far (the smoke test at its estimate of $3.15, this launch at its estimate of
    $3.48; Modal's report has $0.89 for the first and nothing yet for the second).
- **The check of D-070, point by point:** every metric at each of the 25 steps and both
  validations in full: yes. Mismatch metrics finite and of the smoke test's size: yes.
  No collapse in boxed share, cut-off share, reward or validation accuracy: yes. The
  remaining steps inside the cap: yes, $37 to $51 against $113.37.
- **Possible explanation for the slower steps:** not known. Two phases that mostly wait on
  the host slowed while the two GPU-bound ones did not, and `nvidia-smi` itself slowed
  at the same moment, which points at the machine (CPU time or the driver) and not at
  the training state. The container has 8 CPU cores for two trainer workers, two vLLM
  servers, Ray and the reward and rollout workers. Memory is not it.
- **Follow-up:** relaunched at 07:40 UTC to resume from step 25 (approval `f191ee4223e9`,
  app `ap-IVwXAPJimeag9S9qr9IrNs`, at most 7 h, worst case $67.47, estimate $50.65 at
  45 s a step, `--max-usd 113`). In its first steps: the resume check at step 25, a
  gradient norm above 0 (O-066), and whether a new container is back at 30 s a step.

## O-069 — q15b__c1__s0 finished its 400 steps: the resume at step 25 was clean, validation rose from 0.640 to about 0.71 and levelled off, 36.8 s a step

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `q15b__c1__s0` (1.5B, C1, seed 0, 400 steps; config hash `3f02d960b2f9`),
  launch 2: approval `f191ee4223e9`, app `ap-IVwXAPJimeag9S9qr9IrNs`, two NVIDIA H100
  80GB HBM3 (Modal region `uk`; launch 1 was in `ca`), commit `8469b49` with the two
  logs, the ledger and the two results tables uncommitted. One container, 07:40:10 to
  11:37:55 UTC (3.962 h), ended "finished" with exit code 0. With launch 1 (O-068) the
  run used 4.303 container-hours, 8.61 H100-hours.
- **What was seen** (`results/raw/q15b__c1__s0/`; `scripts/step_check.py q15b__c1__s0
  --gpu H100`, exit 0; figure `results/check/q15b__c1__s0_training_curve.png`, drawn from
  `results/summary.parquet`):
  - **Complete:** 400 of 400 steps with every required metric; no value that is not
    finite; 17 validations (step 0 and every 25 steps) with 500 problems each; a
    checkpoint every 25 steps to step 400.
  - **The resume at step 25:** model, optimizer, learning-rate scheduler, random state and
    data loader all restored. The repeated validation of step 25 gave strict 0.638 against
    0.646 and flex 0.640 against 0.650; the difference in flex is 0.010 (5 problems of
    500), at the limit of 0.01 and not above it, so not flagged
    (`resume_checks.jsonl`). Steps 26 and 27 are in `metrics.jsonl` twice, once from each
    launch, as after any resume.
  - **Gradient norm after the resume:** 0.080 to 0.101 in steps 26 to 33, never 0 in the
    run (0.047 to 0.176). The exact 0 at the first step after the resume in the Colab
    smoke test (O-066) is therefore not something a resume does.
  - **Validation (500 problems, greedy, 2,048 tokens), strict / flex:** step 0 0.638 /
    0.640; 25 0.646 / 0.650; 50 0.666 / 0.668; 75 0.682 / 0.684; 100 0.684 / 0.688;
    125 0.692 / 0.692; 150 0.690 / 0.690; 175 0.710 / 0.714; 200 0.716 / 0.716;
    225 0.706 / 0.708; 250 0.706 / 0.706; 275 0.708 / 0.708; 300 0.722 / 0.722;
    325 0.696 / 0.696; 350 0.702 / 0.702; 375 0.702 / 0.704; 400 0.702 / 0.702. The
    highest is step 300; the nine validations from step 200 on lie between 0.696 and
    0.722. The share of answers with a box stayed between 0.948 and 0.968.
  - **Training, by block of 50 steps** (reward / response length in tokens / share cut at
    2,048 / entropy / gradient norm): 1-50 0.457 / 801 / 9.5% / 0.460 / 0.087; 51-100
    0.579 / 729 / 5.4% / 0.239 / 0.076; 101-150 0.606 / 702 / 4.1% / 0.203 / 0.073;
    151-200 0.624 / 686 / 3.6% / 0.190 / 0.073; 201-250 0.646 / 670 / 3.2% / 0.176 /
    0.070; 251-300 0.645 / 654 / 3.0% / 0.168 / 0.067; 301-350 0.662 / 648 / 2.8% /
    0.159 / 0.066; 351-400 0.666 / 652 / 3.0% / 0.151 / 0.063. Reward 0.406 in the first
    25 steps, 0.658 in the last 25. Entropy fell from 0.56 (first eight steps) to 0.15,
    most of it in the first 60 steps; its lowest value is 0.133.
  - **Mismatch (recorded, not compared), by the same blocks** (mean |log ratio| / k3 KL /
    importance ratio p99 / share of tokens with |log ratio| above 0.1): 0.0088 / 0.00035 /
    1.095 / 1.8%; 0.0066 / 0.00027 / 1.086 / 1.4%; 0.0062 / 0.00025 / 1.085 / 1.4%;
    0.0062 / 0.00027 / 1.085 / 1.4%; 0.0059 / 0.00025 / 1.083 / 1.3%; 0.0058 / 0.00025 /
    1.084 / 1.3%; 0.0050 / 0.00020 / 1.077 / 1.1%; 0.0046 / 0.00018 / 1.074 / 1.0%. All
    four fall through the run. The largest importance ratio of a step has a median of
    2.1 and is above 10 at six steps: 17.3 (step 98), 13.4 (106), 12.2 (166), 110.3
    (187), 13.3 (239), 16.7 (397).
  - **Step 187** has the run's largest single-token ratio (110.3) and also its largest
    gradient norm (0.176, against 0.078 and 0.065 at the steps before and after), and
    k3 KL 0.0006 against 0.0002 to 0.0003 around it. Its p99 (1.089) and mean |log ratio|
    (0.0068) are ordinary.
  - **Speed:** 36.8 s a step on the wall clock over the whole run, validations and
    checkpoints included (35.3 s in launch 1, 37.0 s in launch 2). Medians in launch 2:
    generation 14.3 s, scoring 4.3 s, update 14.6 s, weight sync 1.1 s, a step without
    validation or checkpoint 34.8 s; a validation 14.7 s, a checkpoint 38.0 s (15.3 s
    for the one checkpoint of launch 1). By block of 50 steps the mean step time is
    34.4 to 37.6 s with no trend, although responses got shorter.
  - **The slow steps of launch 1 did not come back.** In launch 2 scoring was above 8 s
    only at its first step and the weight sync never above 2 s; the GPU sampler's
    interval was 15 s again (above 20 s in 15 of 1,008 intervals over both launches).
    27 steps of launch 2 took more than 45 s: its first, the 15 with a validation and a
    checkpoint (61 to 77 s), and 11 in which generation alone took 24 to 42 s instead
    of 14.
  - **Launch 2 was slower than the start of launch 1 in two phases:** generation 14.3 s
    against 10.1 s, the update 14.6 s against 13.4 s (medians).
  - **GPU use** (`gpu_usage.jsonl`, `nvidia-smi` every 15 s, both GPUs alike): mean
    utilisation 50%, median 64% and 66%, at 50% or more in 66% of the samples during
    training, under 5% in 24%, at 90% or more in 2%. Peak memory 52.1 and 52.0 GiB of
    80; trainer peak 24.8 GB allocated per GPU.
  - **After the last step** the log has three tracebacks (two Ray workers in their main
    loop, wandb's teardown with a broken pipe), as in the smoke test (O-067). The
    step-400 validation and checkpoint were written before them.
- **Possible explanation:**
  - *The curve:* the reward and validation rise together for about 200 steps and then
    level off while entropy and response length keep drifting down slowly. One seed of
    one condition; nothing is compared with it yet.
  - *Step 187:* one sampled token to which the trainer gives about 110 times the
    probability vLLM gave it. In C1 the ratio is not used in the loss, so the large
    gradient is not caused by the ratio; a token that is very unlikely under one of the
    two could produce both. Not looked into.
  - *Speed between launches:* the two launches ran in different Modal regions, so on
    different machines. Step time is evidently not a property of "an H100" alone.
  - *GPU use:* in a step the two GPUs take turns between vLLM and the trainer, and each
    waits during the other's phase, the reward computation and the checkpoint; a mean of
    50% with almost no samples at 90% or more says neither phase fills the GPU.
- **Follow-up:** Modal's bill for launch 2 was not complete when the run was synced
  (the last hour was missing); the bills, the H100-hours and the projection are in the
  next entry and in D-075. `scripts/plot_training.py` named the 0.5B response limit
  (1,024) and GSM8K's answer mark on every figure; it now reads the limit from the run's
  config and names the mark by the validation set.

## O-070 — P6 cost $44.93 on Modal: Modal's bills for its three launches, and another app on the account that billed $75.33 the same day

- **Date:** 2026-12-21
- **Phase:** P6
- **Run id(s):** `p6_smoke_c1_qwen15b_math_h100x2_s0` (approval `8f45af320077`, app
  `ap-2hb36B1US0NJpP5Z7HTByH`); `q15b__c1__s0` launch 1 (`7376dca8dcaa`,
  `ap-YoTZmQSQDXRdsmSV67fLub`) and launch 2 (`f191ee4223e9`,
  `ap-IVwXAPJimeag9S9qr9IrNs`). All on two H100s, main budget line.
- **What was seen** (`results/modal_ledger.csv`, `modal/ledger.jsonl`;
  `scripts/modal_budget.py --status` and `--fit-billed H100`; `modal billing report
  --start 2026-12-21 --resolution h`, read at 13:12 and 14:44 UTC):
  - **The bills:**

    | launch | container-hours | H100-hours | hours x rate | guard's estimate | Modal billed |
    |---|---|---|---|---|---|
    | smoke test, 20 steps | 0.307 | 0.614 | $2.95 | $3.15 | $3.24 |
    | `q15b__c1__s0` launch 1, to step 27 | 0.341 | 0.682 | $3.27 | $3.48 | $3.26 |
    | `q15b__c1__s0` launch 2, steps 26 to 400 | 3.962 | 7.924 | $38.03 | $38.27 | $38.43 |
    | P6 | 4.610 | 9.220 | $44.25 | $44.90 | $44.93 |

    The 400-step run alone: 4.303 container-hours, 8.606 H100-hours, $41.69, which is
    $4.84 an H100-hour and $0.104 a step, the stop at step 25 and the second start
    included. P6's cap was $120 (D-070).
  - **By hour, launch 2:** $3.18 (07:00 UTC), $9.62, $9.62, $9.62, $6.37 (11:00). A full
    hour of two H100s with 8 cores and 80 GiB is $9.62; the guard's hourly figure is
    $9.5978.
  - **The estimate is under two of the three bills:** by $0.09 for the smoke test and
    $0.16 for launch 2. The formula in force is $0.20 a launch + 1.12 x GPU-hours x
    $4.29, fitted to three launches on one H100 and rounded up to be at or above each
    (D-062). Fitted again over the eight H100 launches that have bills: fixed $0.0863,
    multiplier 1.1281. With fixed $0.30 and multiplier 1.13 the formula is at or above
    all eight bills.
  - **When a bill is complete:** at 11:42 UTC, four minutes after launch 2 ended, the
    report had $32.06 for it: everything up to 11:00. At 13:12 it had $38.43. The sync
    reads a recorded bill again only three hours after it settled the launch, so the
    ledger held $32.06 until 14:43, and a watcher that called the sync every seven
    minutes from 11:51 to 13:11 saw no change for that reason. The spend to date
    printed in between (`$259.44`) was $6.37 low.
  - **After the sync at 14:43:** credit $1,900.00, committed to date $265.81, $1,349.19
    to the $1,615 line. Main line: cap $130, committed $52.09, left $77.91. Fallback
    line: $213.72 of $250.
  - **Another app on the same Modal account.** The report has apps named `homog`, which
    are not this project's and are in no ledger row: $0.38 at 05:00 UTC, $0.19 at 07:00,
    then one deployed app (`ap-qR3PLIdDCGBz6PKnDwcOno`, created 08:08 UTC) with $32.44,
    $21.67, $9.47, $5.58 and $5.46 in the hours from 08:00 to 12:00 and $0.14 for one
    more app at 08:00: $75.33 on 2026-12-21, nothing after the 12:00 hour by 14:44. The
    app was still listed as deployed at 14:44, with no task and no container. The
    report's last 31 days also have $2.81 for `vscode-gpu-jupyter` on 2026-11-26. This
    project (`mismatch-rl`) is $220.85 through 2026-12-19 and $44.93 on 2026-12-21 in the
    same report, which is the ledger's $265.81 to three cents. Claude did not start
    `homog` and did not stop or change it.
- **Possible explanation:** the smoke test's bill is over its estimate because a launch
  on two GPUs is billed for two GPUs during the time before the first record and after
  the last, which the formula's fixed $0.20 took from one-GPU launches. The multiplier
  of the long launch (1.125 after the fixed part) is a little above the 1.12 in force,
  which had been rounded up from 1.1144.
- **Follow-up:** the cost record, the projection and the recommendation are in D-075.
  Whether the spend of the other apps counts against the $1,900 is Q50. A new fit of
  the billed-cost formula is proposed in D-075 and not applied.

## O-071 — Batch 7a launched: the 1.5B C2 smoke test passed (38.7 s a median step, 11% to 15% slower than C1); Modal gave two H100 requests an H200 and both runs refused to start

- **Date:** 2026-12-21
- **Run id(s):** `p7_smoke_c2_qwen15b_math_h100x2_s0`; `q05b__c3__s{0,1,2}`,
  `q05b__c1h100__s{0,1,2}`, `q15b__c1__s{1,2}`, `q15b__c2__s{0,1,2}` (batch 7a, D-076)
- **What was seen:**
  - **Launches (UTC), each through `scripts/modal_launch.py`:** the smoke test at 20:28
    (approval `0e6a4e6c33fc`, `ap-wSTSnTnJwu0xlQkQe2oZ2H`); between 20:29 and 20:32 the
    three 0.5B C3 runs (`f7e2b25ec298`, `b163bdfc3b10`, `dfb8e430a7f7`), the three
    C1-H100 runs (`617dd3c0e5f5`, `bc6c5c28b44a`, `4248a1297013`) and 1.5B C1 seeds 1 and
    2 (`1bea87196e60`, `3fb9358d99a2`); after the smoke test, at 20:56, the three 1.5B C2
    runs (`f87a2b935748`, `bbfbef78ca6a`, `8ae766fc486c`). Limits as in D-076: 3.0 hours
    for a 0.5B run, 5.1 for a 1.5B run. The checkout had uncommitted changes (the P7 run
    files, D-076's code); each run records commit `7f024ed` with the list of changed
    files, as every earlier Modal run recorded the ledger's change.
  - **The C2 smoke test passed** (`scripts/step_check.py`, exit 0): 20 of 20 steps,
    every required metric, both validations with 500 problems, ended `finished` with
    exit code 0 after 0.349 hours in one container (estimated bill $3.55; no bill yet).
    Validation strict/flex 0.652/0.654 at step 0 and 0.672/0.674 at step 20, boxed 0.960
    and 0.958. Reward 0.405 (first 6 steps) to 0.483 (last 6); entropy 0.563 to 0.408;
    grad norm 0.073 to 0.101; cut share 12.1% to 8.6%; trainer memory 24.8 GB a GPU, peak
    GPU memory 51.1 and 51.0 GiB. The log's three tracebacks are the shutdown ones every
    1.5B run has had (two Ray workers, wandb's teardown), after the last step.
  - **Its speed:** median step 38.65 s (generation 14.27, scoring 4.57, update 16.46,
    weight sync 1.28). C1's smoke test (O-067) had 33.72 (12.15, 4.31, 15.67, 0.71) and
    C1's 400-step run 34.8 in its second launch (O-069): C2 is 15% and 11% above them.
    Wall clock 43.8 s a step, with a checkpoint every 5 steps and two validations in 20
    steps. With the ratio of C1's run between wall clock and median step (36.8 / 34.8) a
    C2 run would be 40.9 s a step: 4.79 hours with the 0.25 hours outside the steps, an
    estimated bill of $46.27, against a limit of 5.1 hours and a price of $41.69. The
    three C2 runs were launched with `--sec-per-step 40.9`.
  - **Mismatch in the smoke test, recorded and not compared further:** mean
    |log ratio| 0.0010, k3 4.7e-06, p99 importance ratio 1.011, largest ratio 2.12 over
    the 20 steps. C1's smoke test: 0.0096, 3.8e-04, largest ratio 37.1.
  - **Two launches were given an H200.** `q05b__c3__s2` (`ap-PpDAy7Fc3kKXmCMtGi4wyJ`)
    and `q05b__c1h100__s1` (`ap-vWrvQdNkQUHgQff07NmkCU`) started at 20:30:13 and
    20:30:51, passed the container's tests (408 passed) and stopped 70 seconds after
    their start with `ERROR: q05b__c3__s2 sets allow_gpu: H100, but this machine has
    'NVIDIA H200'` (launch.py exit code 1, attempt ended `failed`). Nothing was trained
    and nothing is in their run directories but the attempt record. Modal billed $0.20
    and $0.19. The other nine launches of the evening got `NVIDIA H100 80GB HBM3` (two
    of them for a 1.5B run), read from each run's `run_meta.json`.
  - **Relaunched** at 21:00 and 21:01 with the H100 asked for as `H100!` (D-077):
    `q05b__c3__s2` (`34d0606da86c`, `ap-KK4lziR5gDBiFKrHUiaYqL`) and `q05b__c1h100__s1`
    (`08080674f852`, `ap-sB1Mc2ycA7BwEAeW4ZzDLJ`), same limits. Modal accepted both.
  - **Ledger after the relaunches:** main line $389.74 committed of $391.88, counting
    the eleven runs in flight at their worst case; committed to date on both lines
    $603.46 of the $1,615 line.
  - **At 21:01:** steps logged: `q05b__c3__s0` 56, `q05b__c3__s1` 47,
    `q05b__c1h100__s0` 74, `q05b__c1h100__s2` 48, `q15b__c1__s1` 33, `q15b__c1__s2` 51;
    no run met the stop rule (`scripts/stop_rule.py`).
- **Possible explanation:** Modal's documentation says a request for `gpu="H100"` may be
  run on an H200 at the H100's price ("automatic upgrade") and that `H100!` avoids it
  (modal.com/docs/guide/gpu, read 2026-12-21). Every H100 launch before today got an
  H100, so the request had never been pinned. C2's slower step is mostly the update
  (16.5 s against 15.7 and 14.6) and generation; one smoke test on one pair of
  machines, and C1's two launches in P6 differed by 5% between Modal regions.
- **Follow-up:** D-077 (ask for `H100!`). The watcher applies the stop rule to the
  eleven runs every ten minutes and reports a container that ends without finishing. A
  C2 run that is slower than the smoke test by more than 6% reaches its 5.1 hours
  before step 400 and is then resumed inside the batch's cap or the user is asked
  (D-076 item 6). The bills of the smoke test and of all thirteen launches are read
  when 7a has finished.

## O-072 — q05b__c3__s0 collapsed and was stopped at step 142 by the stop rule: reward 0.50 to 0 between steps 89 and 101, with the mismatch growing from the first step; q05b__c3__s1 is on the same path

- **Date:** 2026-12-21
- **Run id(s):** `q05b__c3__s0` (stopped), `q05b__c3__s1` (running at the time of
  writing), `q05b__c1h100__s0` (the baseline, for the same steps)
- **What was seen:**
  - **The stop.** At 22:02 UTC `scripts/stop_rule.py` reported for `q05b__c3__s0`:
    "collapse: reward below 50% of its peak (0.641 at step 85) for 50 steps in a row,
    steps 92 to 141". The app (`ap-Q40nCffXLWNR8UnTYVj4x0`) was stopped at 22:03 with
    `scripts/modal_stop.py --app` (exit code 0). The run ends at step 142 of 300 after
    1.565 hours in one container; Modal's bill so far $7.26 (estimate $7.72). No NaN:
    every step has finite values and `mismatch/n_nonfinite` is 0 throughout.
  - **What is kept:** `results/raw/q05b__c3__s0/` has the metrics of steps 1 to 142, the
    six validations (steps 0 to 125) with their 500 problems each, the histograms, the
    GPU record, the console log and the attempt record. The checkpoints of steps 100
    and 125 are on the Volume (the trainer keeps the last two).
  - **The course of `q05b__c3__s0`, means over 10 steps** (reward; response tokens;
    entropy; grad norm; mean |log ratio|; k3; p99 and largest importance ratio):

    | steps | reward | tokens | entropy | grad norm | \|log ratio\| | k3 | p99 | max |
    |---|---|---|---|---|---|---|---|---|
    | 1-10 | 0.055 | 326 | 0.70 | 0.38 | 0.076 | 0.014 | 1.55 | 10 |
    | 41-50 | 0.511 | 240 | 0.27 | 1.05 | 0.077 | 0.026 | 1.67 | 85 |
    | 61-70 | 0.497 | 228 | 0.14 | 1.80 | 0.109 | 0.058 | 1.87 | 118 |
    | 71-80 | 0.516 | 229 | 0.12 | 2.12 | 0.123 | 0.074 | 1.93 | 212 |
    | 81-90 | 0.497 | 227 | 0.11 | 4.16 | 0.211 | 0.221 | 2.03 | 7,519 |
    | 91-100 | 0.112 | 438 | 0.82 | 6.64 | 0.725 | 0.588 | 3.69 | 3,153 |
    | 101-110 | 0.0004 | 866 | 3.75 | 0.53 | 1.471 | 1.167 | 6.58 | 4,765 |
    | 111-120 | 0 | 971 | 5.21 | 0 | 1.539 | 1.206 | 6.88 | 5,444 |
    | 131-140 | 0 | 987 | 5.29 | 0 | 1.392 | 1.052 | 6.69 | 3,684 |

    Step by step: reward 0.469 at step 89, 0.410 at 90 (k3 0.876, largest ratio 67,853,
    grad norm 6.6), 0.244 at 92, 0.062 at 95, 0.002 at 98, 0.000 from step 101, where
    the grad norm is also exactly 0 (every response scores 0, so no advantage differs).
    From step 111 on 92% to 96% of responses run to the 1,024-token limit.
  - **Validation of `q05b__c3__s0` (strict / flex):** 0.010/0.426 at step 0, 0.362/0.416
    at 25, 0.458/0.468 at 50, 0.412/0.416 at 75, 0.002/0.012 at 100, 0.000/0.006 at 125.
  - **The baseline over the same steps** (`q05b__c1h100__s0`, same seed, same H100
    type): k3 0.0006 in steps 1 to 10 and 0.0006 to 0.0011 throughout, mean |log ratio|
    0.013 falling to 0.008, grad norm 0.33 to 1.12, largest ratio never above 6 in a
    10-step mean; reward 0.66 by steps 81 to 90 and 0.70 by step 240; validation flex
    0.548 at step 250. So C3 starts with a k3 about 25 times the baseline's (0.014
    against 0.0006; the P5 smoke test had 0.016, O-058) and it rises while the
    baseline's stays flat.
  - **`q05b__c3__s1` at step 207:** the same rise, later: k3 0.049 at steps 81 to 90,
    0.110 at 101 to 110, 0.41 at 121 to 130; reward 0.56 at steps 91 to 100, then 0.24
    to 0.43 between steps 111 and 200 with the grad norm at 6 to 12, a partial hold
    that `q05b__c3__s0` did not have; from step 198 the reward falls to 0.14, 0.08,
    0.04, 0.02, the responses grow to 600 to 850 tokens and the entropy to 1.9.
    Validation flex 0.468 at step 100, 0.298 at 125, 0.344 at 150, 0.186 at 175, 0.030
    at 200. It had 8 steps in a row under half its peak (0.625 at step 94) at step 205;
    the stop rule stops it if that reaches 50.
  - `q05b__c3__s2` had not started at 22:03 (waiting for a GPU since 21:00).
- **Possible explanation:** recorded, not concluded (P4's rule on comparisons holds).
  What the numbers show is a loop in one direction: the FP8 rollout policy and the BF16
  trainer disagree from step 1; as entropy falls the disagreement per token grows; the
  gradient norm grows with it; around k3 0.2 the largest importance ratios reach the
  thousands and the policy leaves the region where responses end. C3 has no correction
  (C4's truncated importance sampling is not part of it). Not ruled out: that verl's
  FP8 path quantises the synced weights differently as they move away from the
  initial ones (D-034 left FP8 with weight sync unverified beyond the 20 steps of P5),
  which would make this a property of the quantiser's calibration and not of FP8
  rollouts as such. Two seeds, one model size.
- **Follow-up:** the watcher goes on with the other ten runs, `q05b__c3__s1` and
  `q05b__c3__s2` under the same rule. The entry for the whole of 7a comes when its runs
  have finished, with the bills. For the user to decide after 7a: whether 1.5B C3
  (batch 7b, three runs at about $42 or more each) runs as planned given two collapsed
  0.5B seeds, and whether a C3 run's FP8 weights should be checked against the
  trainer's at a late step before 7b.

## O-073 — q05b__c3__s1 collapsed too and was stopped at step 275 by the stop rule: a slow decline from step 100, a partial recovery at steps 211 to 220, then reward 0 from step 240

- **Date:** 2026-12-21
- **Run id(s):** `q05b__c3__s1` (stopped); `q05b__c1h100__s0`, `q05b__c1h100__s2`
  (finished, the baseline for the same steps); `q05b__c3__s2` (running)
- **What was seen:**
  - **The stop.** At 23:07 UTC `scripts/stop_rule.py` reported for `q05b__c3__s1`:
    "collapse: reward below 50% of its peak (0.625 at step 94) for 50 steps in a row,
    steps 219 to 268". The app (`ap-57sTEuo8pNphaCZ7I5gaZz`) was stopped at 23:08 with
    `scripts/modal_stop.py --app` (exit code 0). The run ends at step 275 of 300 after
    2.642 hours in one container; Modal's bill so far $12.06 (estimate $12.89). No NaN:
    every step has finite values and `mismatch/n_nonfinite` is 0 throughout. The check
    runs every ten minutes, so the run went 7 steps past the 50th low step.
  - **What is kept:** `results/raw/q05b__c3__s1/` has the metrics of steps 1 to 275, the
    twelve validations (steps 0 to 275), the histograms, the GPU record, the console
    log and the attempt record. The last two checkpoints (steps 250 and 275) are on the
    Volume.
  - **The course of `q05b__c3__s1`, means over 10 steps** (reward; response tokens;
    share of responses at the 1,024-token limit; entropy; grad norm; mean |log ratio|;
    k3):

    | steps | reward | tokens | at limit | entropy | grad norm | \|log ratio\| | k3 |
    |---|---|---|---|---|---|---|---|
    | 1-10 | 0.048 | 328 | 0.011 | 0.73 | 0.36 | 0.077 | 0.014 |
    | 41-50 | 0.473 | 261 | 0.003 | 0.31 | 0.74 | 0.066 | 0.017 |
    | 91-100 | 0.564 | 242 | 0.003 | 0.11 | 2.02 | 0.104 | 0.061 |
    | 141-150 | 0.314 | 239 | 0.003 | 0.19 | 7.46 | 0.471 | 0.393 |
    | 181-190 | 0.244 | 192 | 0.003 | 0.28 | 11.96 | 0.750 | 0.657 |
    | 191-200 | 0.221 | 311 | 0.073 | 0.49 | 6.38 | 0.515 | 0.412 |
    | 201-210 | 0.063 | 649 | 0.376 | 1.33 | 1.34 | 0.224 | 0.086 |
    | 211-220 | 0.339 | 261 | 0.007 | 0.19 | 9.21 | 0.472 | 0.406 |
    | 221-230 | 0.107 | 367 | 0.042 | 0.28 | 7.63 | 0.825 | 0.733 |
    | 251-260 | 0.000 | 997 | 0.946 | 3.47 | 0.00 | 0.441 | 0.201 |
    | 266-275 | 0.000 | 1,000 | 0.952 | 3.20 | 0.07 | 0.552 | 0.293 |

  - **Validation of `q05b__c3__s1` (flex):** 0.400 at step 25, 0.478 at 50, 0.458 at 75,
    0.468 at 100, 0.298 at 125, 0.344 at 150, 0.186 at 175, 0.030 at 200, 0.166 at 225,
    0.000 at 250 and at 275.
  - **How it differs from `q05b__c3__s0` (O-072).** Seed 0 went from reward 0.50 to 0 in
    about 12 steps (89 to 101) and never came back. Seed 1 lost reward slowly over 100
    steps (0.56 at steps 91 to 100, 0.22 at 191 to 200) with the grad norm at 6 to 12,
    fell to 0.06 at steps 201 to 210 with 38% of responses at the token limit, came
    back to 0.34 at steps 211 to 220 (validation 0.166 at step 225 after 0.030 at step
    200), and then fell to 0 for good. Both end in the same state: over 94% of
    responses at the 1,024-token limit, every response scored 0, grad norm 0.
  - **The baseline, both finished at step 300** (`q05b__c1h100__s0`, 1.71 hours, billed
    $8.39; `q05b__c1h100__s2`, 2.383 hours, billed $11.60): k3 0.0005 to 0.0009 and
    mean |log ratio| 0.013 falling to 0.007 to 0.009 throughout, grad norm 0.33 to
    0.92, 0.2% to 0.4% of responses at the token limit; reward 0.70 at steps 291 to
    300 in both; validation flex 0.568 and 0.564 at step 300 (highest 0.576 at step
    275 and 0.582 at step 275). No NaN in either.
  - **`q05b__c3__s2` at 23:07** (started about 22:05 after waiting an hour for a GPU):
    step 118, reward 0.51, peak 0.658 at step 62, no low steps yet.
- **Possible explanation:** recorded, not concluded (P4's rule on comparisons holds).
  Two of two finished C3 seeds at 0.5B end in the same collapse, at different speeds,
  while both baseline seeds on the same GPU type train normally; in both C3 runs the
  rollout-vs-trainer gap grows from the first step and the grad norm grows with it
  before the reward falls. The open point of O-072 stands: this entry does not
  separate "FP8 rollouts as such" from "how verl's FP8 path quantises weights that have
  moved away from the initial ones".
- **Follow-up:** `q05b__c3__s2` keeps running under the same stop rule. The decision on
  1.5B C3 (batch 7b) is the user's, after 7a (O-072's follow-up).
- **Correction, same day:** the Volume holds four checkpoints of `q05b__c3__s1`, steps
  100, 200, 250 and 275 (listed with `modal volume ls`), not only the last two; for
  `q05b__c3__s0` it holds steps 100 and 125 as O-072 says. `q05b__c3__s2` got its
  container at 22:03:55 UTC, within a minute of `q05b__c3__s0` being stopped, and
  `q05b__c1h100__s1` at 22:14:46, when `q05b__c1h100__s0` finished: both waited for a
  free H100, which fits a limit of ten H100s at once on the account.

## O-074 — Batch 7a has ended: nine runs finished and two were stopped for collapse; Modal billed $240.70 against an estimate of $304.35; all three 0.5B C3 seeds collapsed, the 1.5B C1 and C2 runs and the H100 baseline trained normally

- **Date:** 2026-12-22 (the runs ran from 2026-12-21 20:29 UTC to 2026-12-22 03:42 UTC;
  the last bills were read at 06:47 UTC)
- **Run id(s):** `q05b__c3__s0`, `q05b__c3__s1` (stopped by the stop rule, O-072, O-073),
  `q05b__c3__s2`, `q05b__c1h100__s0`, `q05b__c1h100__s1`, `q05b__c1h100__s2`,
  `q15b__c1__s1`, `q15b__c1__s2`, `q15b__c2__s0`, `q15b__c2__s1`, `q15b__c2__s2`
  (finished); `p7_smoke_c2_qwen15b_math_h100x2_s0` (the smoke test, O-071);
  `q15b__c1__s0` (P6, for comparison)
- **What was seen:**
  - **How the runs ended.** Nine of eleven ran every planned step (300 at 0.5B, 400 at
    1.5B) and ended with exit code 0. `q05b__c3__s0` was stopped at step 142 and
    `q05b__c3__s1` at step 275, both by the stop rule for collapse; their data and
    checkpoints are kept and neither was resumed. Every run trained in one container on
    `NVIDIA H100 80GB HBM3`: no restart during training. The only extra launches are
    the two that Modal started on an H200 and that refused to run (O-071; $0.20 and
    $0.19). `scripts/step_check.py --gpu H100` passes on all eleven (the two stopped
    runs with `--through 142` and `--through 275`): every step has every required
    metric and every validation saved all its problems. No NaN anywhere: reward and
    all `mismatch/*` values are finite at every step and `mismatch/n_nonfinite` sums to
    0 in every run. No project app is running.
  - **Modal's bills** (`modal billing report`, read at least three hours after each run
    ended; hours are container hours):

    | run | launch | hours | billed | formula for those hours | price used for the batch (D-076) |
    |---|---|---|---|---|---|
    | `q05b__c3__s0` | `f7e2b25ec298` | 1.565 | $7.54 | $7.72 | $11.49 |
    | `q05b__c3__s1` | `b163bdfc3b10` | 2.642 | $12.74 | $12.89 | $11.49 |
    | `q05b__c3__s2` | `dfb8e430a7f7` (H200, refused) | 0.019 | $0.20 | $0.29 | |
    | `q05b__c3__s2` | `34d0606da86c` | 2.456 | $12.00 | $12.00 | $11.49 |
    | `q05b__c1h100__s0` | `617dd3c0e5f5` | 1.710 | $8.39 | $8.42 | $20.48 |
    | `q05b__c1h100__s1` | `bc6c5c28b44a` (H200, refused) | 0.020 | $0.19 | $0.30 | |
    | `q05b__c1h100__s1` | `08080674f852` | 2.252 | $11.01 | $11.02 | $20.48 |
    | `q05b__c1h100__s2` | `4248a1297013` | 2.383 | $11.60 | $11.65 | $20.48 |
    | `q15b__c1__s1` | `1bea87196e60` | 4.147 | $39.92 | $40.05 | $41.69 |
    | `q15b__c1__s2` | `3fb9358d99a2` | 2.966 | $28.89 | $28.70 | $41.69 |
    | `q15b__c2__s0` | `f87a2b935748` | 4.023 | $38.97 | $38.86 | $41.69 |
    | `q15b__c2__s1` | `bbfbef78ca6a` | 3.001 | $29.18 | $29.04 | $41.69 |
    | `q15b__c2__s2` | `8ae766fc486c` | 4.132 | $40.07 | $39.91 | $41.69 |

    Batch 7a: **$240.70** billed, against the estimate of $304.35 (79%) and the cap of
    $334.78. By group: 0.5B C3 $32.48 (priced $34.47), 0.5B C1-H100 $31.19 (priced
    $61.44), 1.5B C1 seeds 1 and 2 $68.81 (priced $83.38), 1.5B C2 $108.22 (priced
    $125.07). The C2 smoke test billed $3.80 (0.349 hours; $5.01 was reserved for it);
    the smoke allowance in `modal/budget.yaml` goes from $61.76 to $57.96. The billed-cost
    formula ($0.20 + 1.12 x GPU-hours x $4.29) gives $240.26 for the eleven full
    launches that Modal billed $240.31: no launch is off by more than $0.19.
  - **The ledger against Modal.** The main line has $296.59 committed of its $391.88
    cap ($52.09 before the batch + $240.70 + $3.80); the fallback line $213.72 of $250;
    the project $510.31 of the $1,615 stop line. Modal's billing report since
    2026-11-25 has 49 apps named `mismatch-rl`, the same 49 the ledger has, and bills
    them $510.27 in all; the ledger's $510.31 differs by rounding each launch to a
    cent (largest difference for one app: half a cent). The account's whole bill is
    $588.41: the other two apps are unchanged since O-070 (`homog` $75.33,
    `vscode-gpu-jupyter` $2.81; whether they count against the $1,900 is Q50). This
    was checked against the billing report from the CLI, not by reading the dashboard
    page.
  - **Health of each run** (from `results/summary.parquet`; reward is the mean score of a
    step's rollouts; validation is the flex accuracy on 500 problems, GSM8K at 0.5B and
    MATH-500 at 1.5B; "at limit" is the share of responses cut at the token limit):

    | run | last step | reward, first 10 → last 10 steps (best 10-step mean) | validation, step 0 → last (best) | k3 KL, first 10 → last 10 (max) | mean abs log ratio | largest importance ratio | at limit, last 10 (whole run) | median step, s |
    |---|---|---|---|---|---|---|---|---|
    | `q05b__c3__s0` | 142 | 0.055 → 0.000 (0.518) | 0.426 → 0.000 at 125 (0.466 at 50) | 0.0142 → 1.04 (1.45) | 0.544 | 67,853 | 94.4% (27.6%) | 21.9 |
    | `q05b__c3__s1` | 275 | 0.048 → 0.000 (0.570) | 0.428 → 0.000 at 275 (0.478 at 50) | 0.0143 → 0.29 (1.46) | 0.328 | 259,944 | 95.2% (16.1%) | 22.0 |
    | `q05b__c3__s2` | 300 | 0.054 → 0.034 (0.651) | 0.426 → 0.180 (0.502 at 150) | 0.0144 → 1.15 (1.50) | 0.253 | 19,048 | 2.0% (1.9%) | 24.6 |
    | `q05b__c1h100__s0` | 300 | 0.042 → 0.701 (0.746) | 0.470 → 0.568 (0.576 at 275) | 0.0006 → 0.0008 (0.0013) | 0.0099 | 22 | 0.3% (0.3%) | 18.2 |
    | `q05b__c1h100__s1` | 300 | 0.041 → 0.705 (0.728) | 0.472 → 0.544 (0.584 at 275) | 0.0006 → 0.0010 (0.0012) | 0.0096 | 31 | 0.3% (0.3%) | 24.0 |
    | `q05b__c1h100__s2` | 300 | 0.047 → 0.702 (0.745) | 0.462 → 0.564 (0.582 at 275) | 0.0006 → 0.0007 (0.0010) | 0.0091 | 9 | 0.3% (0.3%) | 25.5 |
    | `q15b__c1__s0` (P6) | 400 | 0.388 → 0.661 (0.697) | 0.638 → 0.702 (0.722 at 300) | 0.0004 → 0.0002 (0.0006) | 0.0061 | 110 | 2.5% (4.3%) | 34.8 |
    | `q15b__c1__s1` | 400 | 0.413 → 0.673 (0.689) | 0.642 → 0.718 (0.718 at 400) | 0.0004 → 0.0002 (0.0005) | 0.0061 | 12 | 2.8% (4.4%) | 32.8 |
    | `q15b__c1__s2` | 400 | 0.391 → 0.643 (0.681) | 0.630 → 0.718 (0.722 at 275) | 0.0004 → 0.0002 (0.0004) | 0.0062 | 17 | 3.1% (4.3%) | 24.1 |
    | `q15b__c2__s0` | 400 | 0.401 → 0.705 (0.743) | 0.654 → 0.724 (0.736 at 275) | under 0.00001 throughout | 0.0006 | 1.5 | 2.0% (3.3%) | 32.7 |
    | `q15b__c2__s1` | 400 | 0.431 → 0.703 (0.726) | 0.652 → 0.742 (0.742 at 400) | under 0.00001 throughout | 0.0006 | 3.1 | 3.2% (3.2%) | 23.9 |
    | `q15b__c2__s2` | 400 | 0.393 → 0.681 (0.724) | 0.654 → 0.708 (0.732 at 200) | under 0.00001 throughout | 0.0006 | 1.6 | 2.3% (3.2%) | 33.5 |

    Share of tokens with |log ratio| above 0.1, mean over the run: C3 41%, 28% and 22%;
    C1-H100 2.6% to 2.9%; 1.5B C1 1.3%; 1.5B C2 0.0%. Checkpoints on the Volume
    (`modal volume ls`): steps 100, 200, 275 and 300 for each finished 0.5B run; 100,
    200, 300, 375 and 400 for each finished 1.5B run; 100 and 125 for `q05b__c3__s0`;
    100, 200, 250 and 275 for `q05b__c3__s1`.
  - **`q05b__c3__s2`, the third FP8 seed, finished but collapsed twice.** Reward peaked
    at 0.651 (10-step mean), was about 0 at steps 191 to 210 (validation 0.006 at step
    200), came back to about 0.47 (validation 0.398 at step 225), and fell again from
    step 281 to 0.034 over the last ten steps, with k3 at 1.15. Validation at step 300
    is 0.180, against 0.426 at step 0. It never had 50 low steps in a row, so the stop
    rule did not trip (`scripts/stop_rule.py` on the finished run exits 0). Its end
    state is not the one of seeds 0 and 1: over its last ten steps 2% of responses are
    at the token limit (seeds 0 and 1: 94% and 95%), the mean response is 218 tokens
    (987 and 1,000), the entropy is 1.11 (5.29 and 3.20) and the grad norm is 8.8 (0.00
    and 0.07).
  - **C3's step-0 validation is lower than the baseline's.** Before any update, the three
    C3 runs score 0.426 to 0.428 and the three C1-H100 runs 0.462 to 0.472 on the same
    500 problems (validation is sampled by the run's own vLLM engine, FP8 under C3).
  - **Step time depends on the host Modal gives.** Runs on hosts whose
    `MODAL_CLOUD_PROVIDER` is AWS took longer per step than runs on hosts where it is
    unspecified, on the same GPU model, in both generation and update:

    | run | region, provider | median step, s | hours |
    |---|---|---|---|
    | `q05b__c3__s0` | eu-south, unspecified | 21.9 | 1.565 (142 steps) |
    | `q05b__c3__s1` | us-east, unspecified | 22.0 | 2.642 (275 steps) |
    | `q05b__c3__s2` | us-east, AWS | 24.6 | 2.456 |
    | `q05b__c1h100__s0` | us-central, unspecified | 18.2 | 1.710 |
    | `q05b__c1h100__s1` | us-east, AWS | 24.0 | 2.252 |
    | `q05b__c1h100__s2` | us-west, AWS | 25.5 | 2.383 |
    | `q15b__c1__s0` (P6) | uk, AWS | 34.8 | 4.303 in two launches |
    | `q15b__c1__s1` | us-east, AWS | 32.8 | 4.147 |
    | `q15b__c1__s2` | ca, unspecified | 24.1 | 2.966 |
    | `q15b__c2__s0` | ap-northeast, AWS | 32.7 | 4.023 |
    | `q15b__c2__s1` | ca, unspecified | 23.9 | 3.001 |
    | `q15b__c2__s2` | uk, AWS | 33.5 | 4.132 |

    At 1.5B a run costs about $29 on the faster hosts and $39 to $40 on the AWS ones;
    the mean of the five 7a runs is $35.41, and $36.45 with P6's `q15b__c1__s0`
    ($41.69). C2's median step in the batch (23.9 to 33.5 s) is no slower than C1's
    (24.1 to 34.8 s) once the host is the same; the 38.7 s of the C2 smoke test (O-071)
    was 20 steps on one host.
  - **Waiting for GPUs.** Four runs waited for a free H100 because the account runs ten
    at once (O-073): `q05b__c3__s2` 63 minutes and `q05b__c1h100__s1` 74 minutes, `q15b__c2__s1`
    until 23:08 UTC and `q15b__c2__s2` until 23:33 UTC (both approved at 20:56). Waiting
    is not billed.
  - **A gap in the stop-rule checks.** The watcher that ran `scripts/stop_rule.py` every
    ten minutes runs on the laptop, which slept from about 23:40 to 00:53 UTC. No check
    ran in that time. The rule was run by hand on all seven runs then alive or just
    finished (exit code 0), and on every finished run since: no run reached 50 low
    steps in a row or a NaN during the gap, so no stop was missed.
  - **Summary and figures.** `scripts/modal_sync.py` re-graded validation and rebuilt
    `results/summary.parquet` with `build_summary.py` after the last run ended: 8,543
    rows from 46 runs; `results/validation_problems.parquet` has 191,500 rows from 383
    validations. Figures: `results/figures/quicklook_2026-12-21_q05b-h100_per-seed.png`
    (C3 against C1 on the H100, one line a run, the two stopped runs up to their last
    step; D-078) and `results/figures/quicklook_2026-12-21_q15b.png` (1.5B C1 and C2,
    three seeds each).
- **Possible explanation:** recorded, not concluded (P4's rule on comparisons holds).
  All three 0.5B C3 seeds lose their reward while the three baseline seeds on the same
  GPU type, launched the same evening, train to 0.70; in each C3 run the
  rollout-vs-trainer gap is over 20 times the baseline's from the first steps (k3 0.014
  against 0.0006) and grows to above 1. The third seed shows the loss is not always the
  same end state (long, cut-off responses in seeds 0 and 1; short responses with a
  large gap and a large gradient in seed 2) and that a run can come back from it once.
  Still not separated, as in O-072: FP8 rollouts as such, or how verl's FP8 path
  quantises synced weights that have moved from the initial ones. The lower step-0
  validation under C3 is before any training, so it is the FP8 engine's sampling alone.
  At 1.5B, C2's gap is about a tenth of C1's by mean |log ratio| (0.0006 against
  0.0061); the reward and validation of the six runs are in the table and are not
  compared here. The step-time difference follows the host's provider in all twelve
  runs; the cause on Modal's side is not known.
- **Follow-up:** the user commits and pushes 7a. After that: re-project the plan with
  these bills, set the main line's cap for batch 7b from the ledger, and show 7b's
  launch table (1.5B C4 x 3, 1.5B C3 x 3) for approval. For the user to decide with that
  table: whether 1.5B C3 runs as planned given three collapsed 0.5B seeds (it also
  needs its own 20-step smoke test, since C3 has no measured speed at 1.5B), and
  whether to compare a C3 run's FP8 weights with the trainer's at a late step first.
  The price of a 1.5B run for 7b has to allow for the slower hosts ($40), not the mean.

## O-075 — In the 0.5B C3 runs the gap to the trainer grows while the reward is still rising, and a collapsed run takes three times as long a step

- **Date:** 2026-12-22
- **Run id(s):** `q05b__c3__s0`, `q05b__c3__s1`, `q05b__c3__s2`, `q05b__c1h100__s0`; for the
  step times also the 0.5B grid's `q05b__c1__s{0,1,2}`, `q05b__c4__s{0,1,2}` and the six
  finished 1.5B runs
- **What was seen** (from `results/summary.parquet`, read while pricing batch 7b, D-079):
  - **k3 KL at single steps:**

    | run | step 1 | step 50 | step 80 | step 90 | step 100 |
    |---|---|---|---|---|---|
    | `q05b__c3__s0` | 0.0138 | 0.0299 | 0.0845 | 0.8758 | 0.7729 |
    | `q05b__c3__s1` | 0.0137 | 0.0186 | 0.0431 | 0.0549 | 0.0672 |
    | `q05b__c3__s2` | 0.0147 | 0.0230 | 0.0895 | 0.2077 | 0.2713 |
    | `q05b__c1h100__s0` | 0.0005 | 0.0007 | 0.0007 | 0.0009 | 0.0009 |

    Under C3 the gap is flat for about 40 steps (0.014 to 0.023) and then grows in all
    three seeds between steps 50 and 90, while the mean reward of those steps is at its
    highest (0.50 to 0.54 over steps 51 to 90) and the grad norm goes from about 0.6 to
    1.4 to 2.4. The baseline's gap does not move.
  - **Step time in a collapse.** `q05b__c3__s0`: median step 21.6 s over steps 1 to 50,
    18.2 s over steps 51 to 90, 65.8 s over steps 101 to 142 (mean response 955 tokens,
    reward 0). `q05b__c3__s1`: 20 to 25 s up to step 200, 74.2 s over steps 240 to 275
    (mean response 979 tokens). `q05b__c3__s2`, whose responses stayed short, took 20
    to 29 s throughout. The token limit is 1,024 at 0.5B; in the 1.5B runs the longest
    response is 2,048 tokens and the mean about 650.
  - **C4's step time at 0.5B**, for 7b's C4 runs (A100-80GB, the fallback grid): median
    step 25.3, 25.1 and 22.1 s for `q05b__c4__s{0,1,2}` against 19.2, 22.6 and 22.3 s
    for `q05b__c1__s{0,1,2}`. The hosts differ, so this is not a measurement of what
    the correction costs.
- **Possible explanation:** recorded, not concluded. A collapsed run is slow because
  its responses run to the token limit, so generation and the update both handle about
  four times the tokens (955 and 979 against 229 and 218 a response). The gap growing while the reward rises fits either reading
  left open in O-072: the quantisation error mattering more as the policy sharpens, or
  the FP8 engine's weights drifting from the trainer's with every sync.
- **Follow-up:** D-079 sets 7b's hour limit knowing that a collapsing 1.5B C3 run would
  slow down in the same way. Q52 asks the user whether to check the FP8 path on a saved
  0.5B checkpoint before the 1.5B C3 runs.

## O-076 — Batch 7b is launched: C4's smoke test passed, `q15b__c3__s0` passed the step-25 check of D-080 (FP8 on, gap 2.6 to 7 times C1's largest step, no NaNs, a whole run projected at $45.61), and all six runs are on Modal

- **Date:** 2026-12-22
- **Run id(s):** `p7_smoke_c4_qwen15b_math_h100x2_s0`, `q15b__c4__s0`, `q15b__c4__s1`,
  `q15b__c4__s2`, `q15b__c3__s0`, `q15b__c3__s1`, `q15b__c3__s2`; for the comparison
  `q15b__c1__s0`, `q15b__c1__s1`, `q15b__c1__s2`
- **What was seen:**
  - **Launches** (all through `scripts/modal_launch.py`, each approved by the guard;
    commit `1698322`, tree dirty with D-080, the cap change and the ledger; times UTC):

    | time | run | approval | app | limit | worst case |
    |---|---|---|---|---|---|
    | 09:45 | `p7_smoke_c4_qwen15b_math_h100x2_s0` | `317a5458d9de` | `ap-Qn94zvZDKO6CDXEQrzvXfh` | 0.5 h | $5.00 |
    | 09:45 | `q15b__c3__s0` | `818cf94f075f` | `ap-DIWXaD8V31ZKdHe0ZP66wN` | 4.75 h | $45.85 |
    | 10:10 | `q15b__c4__s0` | `45d1b087a3ad` | `ap-Rwr9lcv2iQBzilnbSbccZv` | 4.75 h | $45.85 |
    | 10:11 | `q15b__c4__s1` | `bea892d6d3e9` | `ap-aGnnIlm50J6Yar7MhRYX7F` | 4.75 h | $45.85 |
    | 10:11 | `q15b__c4__s2` | `dba8dc1a459d` | `ap-5fTrQTK4is8eY3GGUNq0jj` | 4.75 h | $45.85 |
    | 10:18 | `q15b__c3__s1` | `51388775ef46` | `ap-vadKv6TKcUP7Q3kkI8aLZo` | 4.75 h | $45.85 |
    | 10:18 | `q15b__c3__s2` | `6f729ad3fdf5` | `ap-NrjvGG28NWH8A7bgpvNeuD` | 4.75 h | $45.85 |

    After the last one the main line stands at $576.69 committed of the $576.75 cap
    (launches in flight counted at their worst case), the credit at $790.41 committed.
  - **C4's smoke test passed** (`step_check.py`, exit 0; container 09:45:39 to 10:08:28,
    exit code 0, an AWS host in us-west): 20 of 20 steps with every required metric,
    validations of steps 0 and 20 with 500 problems each (flex 0.646 and 0.640), reward
    0.400 over the 20 steps, |log ratio| 0.0096, k3 KL 0.0004, share above 0.1 0.019,
    largest importance ratio 3.33 on average; the correction's weights: mean 1.000,
    largest 2.0 (the truncation threshold), share of tokens truncated 0.00001. Median
    step 42.8 s (generation 16.3, scoring 5.2, update 18.1). The three 1.5B runs that
    ran on AWS hosts had 38.2 to 39.6 s over their first 20 steps and 32.7 to 33.5 s
    over all 400 (`q15b__c1__s1`, `q15b__c2__s0`, `q15b__c2__s2`); hosts differ, so this
    is not a measurement of what the correction costs. The C4 runs were launched with
    `--sec-per-step 39.2` (the slow hosts' 36.3 s a step all in, times 42.8 / 39.6):
    estimated bill about $44.5 a run on a slow host, inside the $45.85.
  - **The step-25 check of `q15b__c3__s0`** (D-080 item 3; logs fetched at 10:17 UTC with
    the run at step 28; an AWS host in ca-central):

    | pass mark | seen | result |
    |---|---|---|
    | FP8 active in vLLM | `run_meta.json`: `actor_rollout_ref.rollout.quantization: fp8`; `train.log` lines 1098 to 1102: the vLLM server's arguments `--quantization fp8` with `"quant_method": "fp8"`, `"weight_block_size": [128, 128]`; both vLLM workers logged the `_blockwise_cast_to_fp8_kernel` | pass |
    | mismatch metrics logged | `step_check.py q15b__c3__s0 --through 25 --gpu H100` exit 0: 25 of 25 steps, validations of steps 0 and 25 with 500 problems each | pass |
    | higher than C1 at 1.5B (mean of steps 1 to 25 against C1's largest single step) | |log ratio| 0.0273 against 0.01032 (2.6 times); k3 KL 0.00321 against 0.00046 (7.0 times); share above 0.1 0.0865 against 0.02094 (4.1 times). The lowest single step of C3 (0.0247, 0.0028, 0.0776) is above the mark too | pass |
    | no NaNs | `stop_rule.py` exit 0; `mismatch/n_nonfinite` 0 at every step; no non-finite value in any logged field | pass |
    | speed and cost | 40.3 s a step wall clock with validation and checkpoints (median step 37.5 s: generation 14.3, scoring 4.7, update 16.5); a whole run 4.73 h, $45.61, against the mark of $45.85 | pass, by $0.24 |

    Other numbers at step 25: reward 0.371 at step 1, 0.428 at step 25, 0.488 at step
    28; validation flex 0.642 at step 0 and 0.684 at step 25; k3 KL at steps 1, 5, 10,
    15, 20, 25, 28: 0.0031, 0.0035, 0.0031, 0.0028, 0.0030, 0.0033, 0.0027 (flat);
    p99 importance ratio 1.25 (C1: 1.10), largest 22.9 on average; mean response 824
    tokens, 10% at the 2,048-token limit; entropy 0.57; grad norm 0.093.
    With all five passed, seeds 1 and 2 were launched without asking, as instructed.
  - **The cost mark passed narrowly, and on a slow host.** The $45.61 is
    `step_check.py`'s projection from the first 25 steps (0.25 h of start-up plus 400
    steps at 40.3 s). The C1 and C2 runs on AWS hosts had first-20-step medians of 38.2
    to 39.6 s, sped up as responses shortened (about 830 tokens to 660 to 690), and took
    4.02 to 4.15 h in all, $38.97 to $40.07.
- **Possible explanation:** recorded, not concluded. At 1.5B the FP8 gap in the first 25
  steps is a third of the 0.5B one in |log ratio| (0.027 against 0.082) and a fifth in k3
  (0.0032 against 0.016), and as at 0.5B it is flat over these steps; the 0.5B gap began
  to grow only after step 50 (O-075), so 25 steps say nothing about whether it grows
  here.
- **Follow-up:** the stop rule runs every ten minutes over the six runs from the laptop
  (kept awake for the session). `q15b__c3__s2` is the 11th and 12th H100 asked for and
  may wait for a GPU. When all six have ended: sync, bills (final three hours after a
  run ends), the smoke allowance reduced by the smoke test's bill, a health check per
  run, the summary rebuilt, a quicklook figure and an observation entry.

## O-077 — Batch 7b has ended: all six 1.5B runs (C4 x 3, C3 x 3) finished 400 steps; Modal billed $253.58 against an estimate of $250.14 and a cap of $275.15; the 1.5B C3 runs did not collapse and their gap to the trainer fell during training

- **Date:** 2026-12-22
- **Run id(s):** `q15b__c4__s0`, `q15b__c4__s1`, `q15b__c4__s2`, `q15b__c3__s0`,
  `q15b__c3__s1`, `q15b__c3__s2`, `p7_smoke_c4_qwen15b_math_h100x2_s0`; for the record of
  the other conditions `q15b__c1__s{0,1,2}`, `q15b__c2__s{0,1,2}`
- **What was seen:**
  - **How the runs ended.** Each in one container, exit code 0, `finished`, no restart,
    all on AWS hosts (the slower kind, O-074), commit `1698322` with a dirty tree (the
    decision log, the cap and the ledger):

    | run | container (UTC) | hours | H100-hours | s a step, all in | estimated bill | Modal's bill |
    |---|---|---|---|---|---|---|
    | `q15b__c3__s0` | 09:46:04 to 14:10:55 | 4.414 | 8.83 | 37.8 | $42.62 | $42.78 |
    | `q15b__c4__s0` | 10:10:56 to 14:38:21 | 4.457 | 8.91 | 39.1 | $43.03 | $43.24 |
    | `q15b__c4__s1` | 10:11:15 to 14:26:27 | 4.253 | 8.51 | 37.2 | $41.07 | $41.23 |
    | `q15b__c4__s2` | 10:11:34 to 14:33:41 | 4.369 | 8.74 | 38.3 | $42.18 | $42.35 |
    | `q15b__c3__s1` | 10:18:25 to 14:38:48 | 4.340 | 8.68 | 37.1 | $41.91 | $41.84 |
    | `q15b__c3__s2` | 14:13:11 to 18:34:00 | 4.347 | 8.69 | 37.2 | $41.97 | $42.14 |

    The six bills add to **$253.58**: $3.44 (1.4%) above the batch estimate of $250.14
    (6 x $41.69) and $21.57 under the cap of $275.15. The smoke test billed $3.84
    (0.38 h), so 7b cost $257.42 in all. No run reached the 4.75-hour limit; the
    longest took 4.46 h. `q15b__c3__s2` was launched at 10:18 and waited 3 h 54 min for
    two H100s (the account's ten were in use), unbilled; it started two minutes after
    `q15b__c3__s0` ended.
  - **The bills are Modal's** (`modal billing report --resolution h`, read at 19:02 UTC):
    the hourly rows of the seven apps add to $257.42, the ledger's seven rows to $257.42.
    `q15b__c3__s2`'s bill was read 28 minutes after its container ended; its last hour
    (18:00, $5.76 for 34 minutes) carries the same $0.3 above time x rate as the last
    hour of `q15b__c3__s0` ($2.04 for 11 minutes), so it is taken as complete; the next
    `modal_sync.py` reads it again.
  - **Ledger against Modal, whole project:** the ledger's 60 rows add to **$767.73**;
    Modal's report for the same 56 apps (daily rows through 2026-12-21 plus today's
    hourly rows) **$767.69**, a difference of $0.04 (0.005%), the largest for one app
    half a cent. The account's bill is $845.83: the $78.14 of `homog` and
    `vscode-gpu-jupyter` is unchanged since O-070 (Q50, open).
  - **Budget after 7b.** Main line: $554.01 committed of the $576.75 cap. Credit: $767.73
    committed, $847.27 to the 85% line. The smoke allowance in `modal/budget.yaml` goes
    from $57.96 to $54.12 (the smoke test's $3.84). `modal_budget.py --projection`:
    remaining plan $631.10 (7B C1 and C2 $576.98, smoke tests $54.12), total
    **$1,398.83**, 73.6% of the $1,900, $216.17 under the 85% line. With the other
    apps' $78.14 (Q50) it would be $1,476.97, $138.03 under.
  - **Health, each run** (`step_check.py --gpu H100` exit 0 for all six: 400 of 400
    steps with every required metric, 17 validations of 500 problems each;
    `stop_rule.py` on the full logs exit 0, never more than 0 steps in a row under half
    the peak; `mismatch/n_nonfinite` 0 at every step; checkpoints on the Volume
    `global_step_100`, `200`, `300`, `375`, `400` for each run):

    | run | reward steps 1-10 | reward last 10 | reward last 50 | val flex step 0 | step 400 | last three | k3 steps 1-25 | k3 steps 376-400 | \|log ratio\| 1-25 → 376-400 | share > 0.1, 376-400 | response tokens, 376-400 | at token limit |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|
    | `q15b__c4__s0` | 0.401 | 0.655 | 0.661 | 0.646 | 0.708 | 0.706 | 0.00039 | 0.00023 | 0.0094 → 0.0055 | 0.012 | 683 | 2.7% |
    | `q15b__c4__s1` | 0.415 | 0.671 | 0.672 | 0.638 | 0.716 | 0.711 | 0.00039 | 0.00022 | 0.0096 → 0.0054 | 0.012 | 671 | 3.0% |
    | `q15b__c4__s2` | 0.373 | 0.649 | 0.665 | 0.638 | 0.714 | 0.711 | 0.00039 | 0.00021 | 0.0097 → 0.0051 | 0.011 | 663 | 2.7% |
    | `q15b__c3__s0` | 0.389 | 0.667 | 0.672 | 0.642 | 0.724 | 0.712 | 0.00321 | 0.00184 | 0.0273 → 0.0151 | 0.046 | 656 | 2.8% |
    | `q15b__c3__s1` | 0.410 | 0.672 | 0.674 | 0.646 | 0.712 | 0.706 | 0.00320 | 0.00192 | 0.0274 → 0.0155 | 0.047 | 664 | 3.3% |
    | `q15b__c3__s2` | 0.365 | 0.653 | 0.664 | 0.642 | 0.708 | 0.713 | 0.00318 | 0.00186 | 0.0275 → 0.0154 | 0.047 | 671 | 2.9% |

    Entropy over steps 376 to 400: 0.15 to 0.17 (C4), 0.13 to 0.15 (C3). Grad norm
    0.06 to 0.07 there and never above 0.22 at any step of any run. p99 importance
    ratio 1.08 (C4) and 1.19 (C3).
  - **The same numbers for the six runs of 7a, recorded and not compared as a result**
    (reward last 50 steps; validation flex at step 400; k3 over steps 376 to 400):
    C1 0.666, 0.670, 0.656; 0.702, 0.718, 0.718; 0.00018, 0.00017, 0.00018.
    C2 0.704, 0.705, 0.699; 0.724, 0.742, 0.708; under 0.00001.
    C4 0.661, 0.672, 0.665; 0.708, 0.716, 0.714; 0.00023, 0.00022, 0.00021.
    C3 0.672, 0.674, 0.664; 0.724, 0.712, 0.708; 0.00184, 0.00192, 0.00186.
  - **C3 at 1.5B: the gap fell and stayed flat; no collapse.** k3 as means over 25
    steps starting at steps 1, 51, 101, 151, 201, 251, 301, 351, 376:
    `q15b__c3__s0` 0.0032, 0.0022, 0.0019, 0.0020, 0.0020, 0.0019, 0.0019, 0.0019, 0.0018;
    `q15b__c3__s1` 0.0032, 0.0022, 0.0020, 0.0020, 0.0020, 0.0019, 0.0019, 0.0019, 0.0019;
    `q15b__c3__s2` 0.0032, 0.0022, 0.0020, 0.0019, 0.0020, 0.0019, 0.0019, 0.0019, 0.0019.
    The three seeds agree to the fourth decimal. At 0.5B the same metric went from 0.014
    to between 0.07 and 0.9 by steps 90 to 100 and all three seeds lost their reward
    (O-075). One step stands out: `q15b__c3__s0` at step 206, k3 0.0067 (twice the
    start's level), and the run's largest single importance ratio, 1,748, against 119
    and 160 for the other two seeds over their whole runs; the next steps are back at
    0.002. Over steps 376 to 400 the C3 gap is about ten times C1's in k3 (0.0019
    against 0.00018) and 3.3 times in |log ratio| (0.015 against 0.0046).
  - **C4's correction did almost nothing to the weights:** over all 400 steps the mean
    importance weight was 1.0000 in each run, the share of tokens truncated at the
    threshold of 2.0 was 3 to 4 in a million (at most 2 in 100,000 at any step), and the
    effective sample size 0.9995. C4's k3 follows C1's to about step 300 and ends
    slightly above it (0.00022 against 0.00018).
  - **Step time.** All six ran at 37.1 to 39.1 s a step all in, against 35.1 to 36.8 s
    for the four C1 and C2 runs on AWS hosts and 26.1 and 26.3 s on the faster hosts. No 7b run got a
    faster host, so C4's and C3's cost a step is not separated from the host's.
  - **The stop-rule watch had one gap.** The first watcher ran its 40 checks from 10:19
    to 17:03 UTC at ten-minute intervals. The second, on `q15b__c3__s2` alone, checked
    at 17:13 to 18:14 every ten minutes and then not until 18:56: 42 minutes, during
    which the run ended (18:34). The laptop was asked to stay awake for the session;
    the cause of the gap was not established (a closed lid sleeps regardless). The stop
    rule was re-run by hand on the full logs of all six runs at 19:00: no run meets it
    at any step, so nothing was missed.
  - **Figures:** `results/figures/quicklook_2026-12-22_q15b.png` (the twelve 1.5B runs,
    mean and range by condition) and `results/figures/quicklook_2026-12-22_q15b_per-seed.png`.
    `results/summary.parquet` now has 10,970 rows from 53 runs;
    `results/validation_problems.parquet` 243,500 rows.
- **Possible explanation:** recorded, not concluded. The 1.5B FP8 gap starts at a fifth
  of the 0.5B one in k3 and shrinks as the policy sharpens, as C1's does; the 0.5B gap
  grew instead. The two models differ in size, task (MATH against GSM8K), token limit
  and steps, and the 0.5B runs were on one H100 where these were on two, so the
  difference cannot be assigned to any one of them. Whether the 0.5B growth is FP8's
  own or the weight sync's (O-072, O-075) is still not known; that the same code path
  ran 400 steps at 1.5B with a flat gap in three seeds is evidence against a fault that
  accumulates with every sync regardless of model, and no more than that.
- **Follow-up:** P7's acceptance: all runs complete or explained (the two stopped 0.5B
  C3 runs, O-072 and O-073); `summary.parquet` updated; the ledger within 0.005% of
  Modal's billing report (the CLI's report, not the dashboard page, which only the
  user can open). Not done here: the fit of A and t90 (D-055), any comparison between
  conditions as a result, the P8 evaluations (Colab, D-066), and the 7B runs, which are
  a separate decision of the user's. Open: Q50, Q43, Q44, and what explains the 0.5B
  C3 collapse.

## O-078 — P8's path checked on one real checkpoint without a GPU: pulled from the Volume, merged to BF16, its GSM8K prompts equal training's on all 500 problems, and 9 of 10 greedy answers grade as in training's validation; the plan is 101 checkpoints in 30 runs

- **Date:** 2026-12-25
- **Run id(s):** `q05b__c1__s0` (checkpoint of step 300); the plan covers the 30 grid runs
- **What was seen:** (laptop, no GPU; scratch files outside the repo, nothing written to
  `results/`)
  - **Pull.** `scripts/modal_sync.py --checkpoints q05b__c1__s0 --steps 300 --dest
    <scratch>` copied `model_world_size_1_rank_0.pt` (2,520,808,859 bytes),
    `fsdp_config.json` (`world_size: 1`) and the five `huggingface/` files: 2.53 GB in
    58 s. The optimizer state (3.95 GB) stayed on the Volume.
  - **Merge.** `python -m verl.model_merger merge --backend fsdp` (verl 0.9.1, torch
    2.11.0, transformers 5.9.0) first failed on the laptop: the checkpoint's
    `huggingface/config.json` names `attn_implementation: flash_attention_2` and the
    laptop has no flash-attn. On a copy of the config without that line it took 8 s and
    wrote `model.safetensors` of 988,097,824 bytes: 494,032,768 parameters, loaded back
    as `torch.bfloat16`. (The tied output embedding is stored once, hence 2 bytes a
    parameter.)
  - **Prompts.** The 500 GSM8K prompts `mismatch_rl.evalsets` and `evalrun.chat_encoder`
    build with the merged checkpoint's tokenizer, decoded, equal the `input` field of
    the run's own validation records at step 300
    (`results/raw/q05b__c1__s0/validation/300.jsonl`) on 500 of 500 problems, and the
    references agree on 500 of 500. MATH-500 loaded 500 problems and AIME 2024 30 (ids
    60 to 89), each ending in the `\boxed{}` instruction.
  - **Generation and grading (transformers on CPU in BF16, greedy, cut at 400 new
    tokens; not vLLM).** Ten GSM8K problems: 4 responses identical in text to
    training's greedy validation at step 300, and the flex score equal on 9 of 10 (4
    correct here, 5 in training); the tenth is a response cut at 400 tokens here that
    finished and was correct within training's 1,024. The 3 MATH-500 and 2 AIME
    responses all ran into the 400-token cut and were graded 0 as truncated, so they
    show the path runs, not how those sets grade. 15 responses in 79 s.
  - **The plan.** `scripts/eval_ckpt.py --plan`, from the live Volume in 66 s: 101
    checkpoints in 30 runs, none done. 0.5B: steps 100, 200, 300 for 16 runs; 100, 125
    for `q05b__c3__s0`; 100, 200, 275 for `q05b__c3__s1`. 1.5B: steps 100, 200, 300,
    400 for all 12.
  - **Tests.** Full suite 396 passed, 34 skipped (20 new in `tests/test_evals.py`);
    ruff clean on the changed files.
- **Possible explanation:** the six differing GSM8K texts are what a different engine
  on different hardware gives under greedy decoding (CPU BF16 arithmetic here, vLLM on
  a GPU in training): the first differing token changes the rest. That the scores
  still agree on every problem not cut short says the weights, the prompt and the
  grader are the run's. The merge failure is the laptop's missing package, not the
  checkpoint; the Colab install has flash-attn (`requirements.txt`).
- **Follow-up:** not run anywhere yet: vLLM's offline engine (the notebook's smoke cell
  is the first run, D-081), a 1.5B checkpoint's two-shard merge, and the timing on
  Colab. The evaluations themselves are the user's to run on Colab after Q53. The
  scratch copy of the checkpoint and the merged model are deleted.

## O-079 — The P8 evaluations go to Modal as fallback batch F7, by the user's decision; the fallback line has $36.28 left

- **Date:** 2026-12-25
- **Run id(s):** evaluation jobs `p8_eval_smoke`, `p8_eval_pilot`, `p8_eval_q05b`,
  `p8_eval_q15b` (fallback batch F7; they evaluate the checkpoints of the 30 grid runs)
- **What was seen:** nothing new on Colab; no runtime was requested for the evaluations.
  The Colab path of D-081 was written and handed over (a notebook that pulls each
  checkpoint from the Modal Volume with a Modal token as Colab secrets) but never run.
  `scripts/modal_budget.py --status` on 2026-12-25: fallback line $213.72 committed of
  $250.00, $36.28 left; main line $554.01 of $576.75; credit $767.73 committed of
  $1,900, stop line $1,615. No project app is running on Modal.
- **What was decided:** shown the Colab plan and asked whether to add a Modal token to
  Colab secrets, the user answered "use modal directly leave colab". Condition (a) of
  D-020 (24 hours without a Colab A100, or the quota exhausted) was not met; the user
  waived it for this batch (D-082). Reason recorded for each job:
  `user_waived_24h_rule`. The answer names no new cap, so the cap is unchanged: a job
  starts only if its worst case fits in the $36.28. GPU: A100-80GB, the fallback
  line's.
- **Possible explanation:** not applicable (a decision, recorded here because every
  fallback batch and its reason is logged before its first launch, D-020).
- **Follow-up:** the smoke job, then the pilot job, whose timing prices
  `p8_eval_q05b` and `p8_eval_q15b`. If those do not fit the cap, Claude stops and
  asks.

## O-080 — P8 ran on Modal: smoke, pilot and two full jobs evaluated all 101 checkpoints of the 30 grid runs for $19.37; results/evals.parquet and the table of final accuracy are built; scores recorded, not concluded

- **Date:** 2026-12-25 (the jobs; settled and fetched 2026-12-26 UTC)
- **Run id(s):** evaluation jobs `p8_eval_smoke` (approval `b977df4704c5`, app
  `ap-VtpMcc2C8lmIrnNhohgKAi`), `p8_eval_pilot` (`0462faa5fdb3`,
  `ap-wMdFuKMSJTDCWhbrfDQzc4`), `p8_eval_q15b` (`bd6bace3b67e`,
  `ap-lUNcLeTvkLFc78wAqZKIfl`), `p8_eval_q05b` (`2906e61342b4`,
  `ap-zsbbCPUWKLQxwj8ZWp1b8n`); the checkpoints of all 30 grid runs
- **What was seen:**
  - **Smoke job** (the last checkpoint of `q05b__c1__s0` and `q15b__c1__s0`, 8 problems
    a set): exit code 0 in 0.087 h. vLLM 0.24.0's log: `dtype=torch.bfloat16`,
    `quantization=None`; "Model loading took 0.93 GiB" for the 0.5B checkpoint
    (494 M parameters) and 2.97 GiB for the 1.5B one, the size of BF16 weights. The
    two-shard 1.5B checkpoint merged in 14 s. Six result lines for each. First engine
    start 122 s (cold compile cache), second 45 s. Records in `step_<N>_smoke`, not
    counted.
  - **Pilot job** (the seven checkpoints of the same two runs, in full): 06:39:01 to
    07:05:59 UTC, 0.449 h, exit code 0. Per checkpoint, in seconds: 0.5B read 3, merge
    11, engine start 45 to 47 (128 for the first), generation 77 to 83, grading 6;
    1.5B read 9, merge 13 to 15, engine start 46 to 48, generation 161 to 168, grading
    4 to 6. From one checkpoint's start to the next: 156 s at 0.5B, 250 s at 1.5B.
  - **The pilot's greedy scores against the same run's in-training validation** (same
    500 problems, same grader, `acc_flex`; training's from `results/summary.parquet`):
    `q05b__c1__s0` GSM8K at steps 100, 200, 300: 0.506, 0.546, 0.568 here; 0.518,
    0.522, 0.578 in training. `q15b__c1__s0` MATH-500 at steps 100 to 400: 0.688,
    0.710, 0.718, 0.712 here; 0.686, 0.716, 0.722, 0.702 in training. The largest
    difference is 0.024.
  - **Full jobs.** `p8_eval_q15b`: 16:53:56 to 20:03:41 UTC, 3.163 h, 44 checkpoints
    (259 s each), exit code 0, one container. `p8_eval_q05b`: 17:22:50 to 19:39:03
    UTC, 2.27 h, 50 checkpoints (163 s each), exit code 0, one container.
  - **Cost** (Modal's billing report, read more than six hours after the last job
    ended): smoke $0.32, pilot $1.50, 1.5B job $10.20, 0.5B job $7.35; $19.37 in all.
    The formula's estimates for the hours used were $0.48, $1.64, $10.32 and $7.46;
    D-083 had estimated the two full jobs at $10.12 and $7.40. Fallback line $233.09
    committed of $250, $16.91 left; credit $787.10 committed; the projection is
    $1,418.20, 74.6% of the credit, $196.80 under the 85% line.
  - **Coverage.** `scripts/modal_sync.py --evals` found 103 records (101 and the two
    smoke records) in 30 of 30 runs; `results/evals.parquet` has 606 rows: 101
    checkpoints x 3 test sets x 2 modes. Every row: spec hash `5cbd6d6b8bc8`, vLLM
    0.24.0, BF16, torch 2.11.0, transformers 5.9.0, flex version 4, platform modal,
    commit `dc82ac1` with a dirty tree (the P8 code was not committed yet; each record
    has the hash of the diff of tracked files and the list of changed and new files). Response limit 1,024 tokens at 0.5B (318 rows), 2,048 at
    1.5B (288 rows).
  - **GPU.** Modal's A100-80GB was two cards: "NVIDIA A100 80GB PCIe" for the pilot and
    the whole 0.5B job (all 53 checkpoints at 0.5B, and the 4 of `q15b__c1__s0`), and
    "NVIDIA A100-SXM4-80GB" for the smoke job and the 1.5B job (the other 44
    checkpoints at 1.5B). So at 0.5B every condition is on one card; at 1.5B seed 0 of
    C1 is on the other card from the rest.
  - **The same checkpoint evaluated twice does not give the same text.** The smoke and
    the pilot answered the same first 8 problems of each set from the same checkpoints
    with the same seeds, on different cards and in batches of 120 and 5,150 requests.
    Greedy responses identical in text: 7 of 24 (0.5B) and 7 of 24 (1.5B); the flex
    score the same on 22 of 24 and 24 of 24. Sampled: 34 of 96 and 41 of 96 identical;
    score the same on 90 and 89 of 96.
  - **Final accuracy** (`results/tables/evals_final.md`; `acc_flex`, mean ± standard
    deviation over three seeds at each run's last checkpoint; recorded, not concluded):

    | scale | condition | last checkpoint | MATH-500 greedy | MATH-500 sample | GSM8K greedy | GSM8K sample | AIME greedy | AIME sample |
    |---|---|---|---|---|---|---|---|---|
    | 0.5B | C0 | 300 | 0.342 ± 0.014 | 0.325 ± 0.016 | 0.563 ± 0.017 | 0.544 ± 0.012 | 0.000 ± 0.000 | 0.003 ± 0.005 |
    | 0.5B | C1 | 300 | 0.339 ± 0.022 | 0.324 ± 0.005 | 0.571 ± 0.008 | 0.565 ± 0.004 | 0.000 ± 0.000 | 0.011 ± 0.019 |
    | 0.5B | C1 on H100 | 300 | 0.324 ± 0.026 | 0.321 ± 0.011 | 0.564 ± 0.000 | 0.562 ± 0.009 | 0.000 ± 0.000 | 0.003 ± 0.005 |
    | 0.5B | C2 | 300 | 0.325 ± 0.002 | 0.324 ± 0.006 | 0.554 ± 0.014 | 0.543 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 |
    | 0.5B | C3 | 125, 275, 300 | 0.071 ± 0.079 | 0.061 ± 0.065 | 0.004 ± 0.007 | 0.007 ± 0.012 | 0.000 ± 0.000 | 0.000 ± 0.000 |
    | 0.5B | C4 | 300 | 0.323 ± 0.006 | 0.333 ± 0.013 | 0.556 ± 0.010 | 0.562 ± 0.005 | 0.000 ± 0.000 | 0.006 ± 0.005 |
    | 1.5B | C1 | 400 | 0.712 ± 0.006 | 0.697 ± 0.007 | 0.834 ± 0.009 | 0.808 ± 0.004 | 0.111 ± 0.019 | 0.153 ± 0.013 |
    | 1.5B | C2 | 400 | 0.698 ± 0.006 | 0.682 ± 0.002 | 0.793 ± 0.005 | 0.778 ± 0.005 | 0.111 ± 0.051 | 0.131 ± 0.013 |
    | 1.5B | C3 | 400 | 0.726 ± 0.007 | 0.703 ± 0.003 | 0.829 ± 0.007 | 0.821 ± 0.003 | 0.111 ± 0.038 | 0.158 ± 0.030 |
    | 1.5B | C4 | 400 | 0.709 ± 0.003 | 0.698 ± 0.003 | 0.826 ± 0.010 | 0.811 ± 0.005 | 0.122 ± 0.038 | 0.158 ± 0.017 |

  - **Other things in the rows.** The 0.5B C3 runs, which collapsed in training (O-072
    to O-074), are near zero on GSM8K at their last checkpoints (greedy 0.000, 0.000
    and 0.012 by seed order of steps 125, 275, 300) and had 0.269 at step 100 (mean of
    three seeds). The 1.5B model scores at most 0.001 strict on GSM8K at any checkpoint
    and 0.718 to 0.840 flex: its template asks for `\boxed{}` and it boxes the answer, which
    the strict GSM8K rule (the line after "####") does not accept and flex does (D-081
    item 5). Share of responses at the token limit at the last checkpoints, over all
    sets and modes: 0.14 to 0.16 for the 0.5B conditions other than C3 (0.53 for C3),
    0.064 to 0.076 at 1.5B. AIME 2024 is 30 problems: one problem is 0.033.
  - **The laptop.** It was on battery and slept between tool calls through the day
    (`pmset -g log`: maintenance sleep), although keep-awake was held. Nothing on Modal
    was affected, but every local step stretched: the pilot's local preflight took 20
    minutes, the 1.5B job was launched at 16:53 UTC and the 0.5B job at 17:22, hours
    after the pilot ended at 07:06, and the records were fetched at 02:25 UTC the next
    day.
- **Possible explanation:** recorded, not concluded. That an evaluation's text is not
  reproducible response by response is expected of batched BF16 inference: the batch a
  request lands in changes its arithmetic in the last bits, and one changed token
  changes the rest. The two A100 cards are the same GPU in two form factors; the
  comparison above cannot separate the card from the batch. Its size, 0 to 2 of 24
  scores changed, is the noise floor to hold any difference between conditions
  against, together with the spread over seeds in the table.
- **Follow-up:** P8's acceptance is met: `evals.parquet` covers all runs, and the table
  of final accuracy per condition and scale with mean and standard deviation over
  seeds exists. Not done: any comparison between conditions as a result; a step-0 row
  for the base models (Q54); a second evaluation of some checkpoints to measure the
  run-to-run spread directly (not asked for; about $0.15 a checkpoint at 0.5B and
  $0.23 at 1.5B). The records carry a dirty tree at `dc82ac1`; the code that made them
  is the code of the P8 commit.

## O-081 — The six 1.5B C1 and C2 runs: none is flagged unsaturated by the pre-registered fit, and none was still rising over its last 50 steps beyond what two validations differ by

- **Date:** 2026-12-25
- **Run id(s):** `q15b__c1__s0`, `q15b__c1__s1`, `q15b__c1__s2`, `q15b__c2__s0`,
  `q15b__c2__s1`, `q15b__c2__s2` (Qwen2.5-Math-1.5B on MATH, 400 steps, two H100s;
  validation on MATH-500, greedy, every 25 steps: 17 validations a run)
- **What was seen** (`results/tables/fit_q15b_c1_c2.md`, written by
  `scripts/fit_runs.py` on these six runs, D-085; `acc_flex`, the primary metric; read
  from `results/validation_problems.parquet`, all validation text original):
  - **The fit, R(t) = A - (A - R0) exp(-t / tau), one per run:**

    | run | R0 | highest (step) | at step 400 | A | tau | t90 | A - highest | unsaturated |
    |---|---|---|---|---|---|---|---|---|
    | q15b__c1__s0 | 0.638 | 0.722 (300) | 0.702 | 0.708 | 79.9 | 184 | -0.014 | no |
    | q15b__c1__s1 | 0.642 | 0.718 (400) | 0.718 | 0.709 | 89.7 | 206 | -0.009 | no |
    | q15b__c1__s2 | 0.630 | 0.722 (275) | 0.718 | 0.708 | 63.7 | 147 | -0.014 | no |
    | q15b__c2__s0 | 0.654 | 0.736 (275) | 0.724 | 0.721 | 56.3 | 130 | -0.015 | no |
    | q15b__c2__s1 | 0.652 | 0.742 (400) | 0.742 | 0.726 | 40.7 | 94 | -0.016 | no |
    | q15b__c2__s2 | 0.654 | 0.732 (200) | 0.708 | 0.723 | 75.3 | 173 | -0.009 | no |

    No run is flagged: every fitted A is below the run's own highest accuracy, by 0.009
    to 0.016, where the flag needs A more than 0.05 above it. t90 is 94 to 206 steps,
    all inside the first half of a 400-step run and one of them inside its first
    quarter. With `acc_strict` the same: no flag, A within 0.001 of the flex value, t90
    94 to 224.
  - **The last 50 steps** (validations at steps 350, 375 and 400):

    | run | 350 | 375 | 400 | change, 350 to 400 | wrong to right | right to wrong | sign test p |
    |---|---|---|---|---|---|---|---|
    | q15b__c1__s0 | 0.702 | 0.702 | 0.702 | 0.000 | 99 | 99 | 1.00 |
    | q15b__c1__s1 | 0.700 | 0.712 | 0.718 | +0.018 | 104 | 95 | 0.57 |
    | q15b__c1__s2 | 0.694 | 0.714 | 0.718 | +0.024 | 114 | 102 | 0.45 |
    | q15b__c2__s0 | 0.724 | 0.722 | 0.724 | 0.000 | 93 | 93 | 1.00 |
    | q15b__c2__s1 | 0.734 | 0.730 | 0.742 | +0.008 | 96 | 92 | 0.83 |
    | q15b__c2__s2 | 0.720 | 0.716 | 0.708 | -0.012 | 100 | 106 | 0.73 |

    Three runs are up over the last 50 steps (by 0.008 to 0.024), two are level and one
    is down. In every run about 190 to 215 of the 500 problems changed their grade
    between the two validations, in nearly equal numbers each way; no run's split is
    further from even than chance gives (p 0.45 or more).
  - **Before the last 50 steps:** the mean of the three validations at steps 275 to 325
    against the three at 350 to 400, by run: 0.709 and 0.702; 0.705 and 0.710; 0.708
    and 0.709; 0.726 and 0.723; 0.732 and 0.735; 0.725 and 0.715. The largest move is
    0.010, downward. Two runs have their highest accuracy at step 400
    (`q15b__c1__s1`, `q15b__c2__s1`); the other four at step 200 to 300.
- **Possible explanation:** recorded, not concluded. A validation of 500 problems has a
  standard error of about 0.02, and two validations 50 steps apart disagree on about
  200 problems, so a change of 0.02 between them is one standard error of that
  difference: the +0.018 and +0.024 of two C1 runs are no evidence of a rise. On this
  measure the 1.5B runs had reached their plateau by about step 200 and 400 steps were
  enough; nothing here asks for longer runs at 1.5B. The A and t90 above are per run
  and without intervals; C1 against C2 is not compared here.
- **Follow-up:** the bootstrap, the intervals and the comparisons are the rest of P9,
  not run (D-085). For 7B this gives no reason to run more than the 1.5B runs' 400
  steps; whether fewer would do is for the launch table (D-088).

## O-082 — The 7B smoke test: the first launch died in the model download before any step; the second passed (5 steps of C1 on four H100s, a checkpoint, a resume): 40.1 s a step, 69.2 GiB peak GPU memory, 91.4 GB a checkpoint, about $5.84 for both launches

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Run id(s):** `p10_smoke_c1_qwen7b_math_h100x4_s0` (Qwen2.5-Math-7B on MATH, C1,
  seed 0, 5 steps, Modal, 4 x H100 80GB; config hash `3640242b86d1`; D-087). Two
  launches: approval `fa85b9a6aa92` (app `ap-7RfqMW1FU6gHuppJKm1Fkm`) and approval
  `d83ee3ccfd61` (app `ap-g5BW0AcP9xr02jaLH3M5VL`). Both from commit `f2ffce6` with
  uncommitted changes (this session's).
- **What was seen** (`results/raw/p10_smoke_c1_qwen7b_math_h100x4_s0/`: `metrics.jsonl`,
  `train.log`, `gpu_usage.jsonl`, `resume_checks.jsonl`, `modal_attempts.jsonl`;
  `results/modal_ledger.csv`):
  - **Launch 1 failed before training.** Container from 02:59:38 to 03:01:23 UTC,
    105 s. `scripts/launch.py` exited with code 1 in `modelfiles.fetch`: the hub
    client's `snapshot_download`, asking for a file's metadata, got
    `httpx.RemoteProtocolError: Server disconnected without sending a response.` No
    model was loaded, no step ran, `stop_rule_checks` 0. The app does not start a failed
    run again, so it ended there. 0.029 h; the formula's estimate is $0.76; Modal had
    billed $0.14 when read (the 22 s that fall in the hour before 03:00).
  - **Launch 2 passed.** The download now retries (D-087 item 6); this launch needed
    none. Container from 03:03:59 to 03:19:12 UTC, 0.254 h, exit code 0: "OK: 5 steps,
    every required metric logged at every step, 3 validations saved per problem" and
    "OK: resume test". The formula's estimate is $5.08; Modal's bill for that hour was
    not out when this was written. Both launches: about $5.84 of the $54.12 smoke
    allowance.
  - **Order of events in launch 2.** Tests in the container, `launch.py` at 03:05:09,
    the model's 15.2 GB downloaded and loaded, validation at step 0 logged at 03:09:32
    (4.4 minutes after the start), steps 1 to 3 by 03:12:39, the checkpoint of step 3,
    the stop the run file asks for, a new start at 03:12:44, the resume check at
    03:16:41, steps 4 and 5 by 03:19:07 (about 4 minutes from the new start to the first
    step), the checkpoint of step 5.
  - **Time per step (s):**

    | step | generation | scoring | update | weight sync | checkpoint | validation | step, without its checkpoint | tokens |
    |---|---|---|---|---|---|---|---|---|
    | 1 | 16.2 | 8.7 | 16.0 | 0.8 | | | 43.0 | 445,538 |
    | 2 | 16.2 | 4.5 | 15.5 | 1.2 | | | 37.6 | 454,081 |
    | 3 | 16.2 | 4.5 | 15.6 | 1.5 | 45.8 | 22.2 | 38.1 | 462,341 |
    | 4 | 16.2 | 7.1 | 16.0 | 1.2 | | | 41.7 | 460,591 |
    | 5 | 16.2 | 6.0 | 16.3 | 1.4 | 43.4 | 20.3 | 40.1 | 481,506 |

    Median and mean 40.1 s a step. Steps 1 and 4 are each the first after a start. With
    a checkpoint (44.6 s) and a validation (21.3 s) once in 25 steps: 42.7 s a step all
    in. For comparison `q15b__c1__s0`, two H100s: 34.6 s median, 34.8 s a checkpoint,
    14.7 s a validation, 36.6 s all in.
  - **Memory.** Trainer, per GPU: 57.2 GB allocated and 65.8 GB reserved at the peak
    (42.7 and 51.4 at step 1). `nvidia-smi`, sampled every 15 s: 68.8, 69.0, 69.2 and
    69.0 GiB at the peak on the four GPUs, of an H100's 79.6 GiB, during the update;
    about 59 GiB during generation and 35 GiB during scoring at the median (few
    samples). About 10 GiB to spare. The estimate made before the run was 64 GiB at the
    peak: 5 GiB low. CPU memory used: 60.6 GB of the container's 160 GiB. At 1.5B the
    trainer's reserved memory at steps 2 to 5 (27.2 to 27.7 GB) was within 0.8 GB of
    the whole run's peak (27.98 GB).
  - **Checkpoint.** 91.4 GB: the model in four shards of 7.62 GB (fp32) and the
    optimizer in four of 15.23 GB. Saved in 43 to 46 s. Steps 3 and 5 are on the
    Volume (183 GB).
  - **Resume check.** Validation at step 3: `val_acc_flex` 0.684 in the original
    launch, 0.686 after the resume; `val_acc_strict` 0.682 and 0.684: one problem of
    500, not flagged. Restored from the checkpoint: model, optimizer, lr scheduler, RNG
    and dataloader.
  - **Stop rule in the container (D-084).** 14 checks in launch 2, about one a minute,
    none met; the run ended by itself. Launch 1: none (it ended before the first).
  - **Metrics, steps 1 to 5** (recorded, not compared as a result): reward 0.441,
    0.445, 0.477, 0.451, 0.408; `val_acc_flex` 0.682, 0.684 and 0.686 at steps 0, 3 and
    5 in `results/summary.parquet` (the run's own log has 0.688 at step 5; the summary
    scores the saved text again); mean |log ratio| 0.0106 to 0.0110; k3 KL 0.00052 to
    0.00055; importance ratio p99 1.114 to 1.118, max 2.35 to 5.45; fraction with
    |log ratio| > 0.1: 2.8% to 3.0%; entropy 0.47 to 0.56; gradient norm 0.29 to 0.61;
    response length 748 to 825 tokens, 8% to 13% at the 2,048 limit. `q15b__c1__s0` at
    its steps 1 to 5: mean |log ratio| 0.0090 to 0.0102, k3 KL 0.00036 to 0.00041, p99
    1.096 to 1.099, fraction 1.8% to 2.0%, reward 0.37 to 0.41, validation 0.640 at
    step 0.
- **Possible explanation:** the failed download was a dropped connection at Hugging
  Face's end on the first request for a model not yet in the Volume's cache; the same
  call worked four minutes later. The memory peak above the estimate is likely the
  update's activations for a 4,096-token micro-batch at 7B on top of the sharded
  weights, gradients and optimizer state: the estimate scaled the 1.5B activations by
  too little. The mismatch metrics being somewhat higher than at 1.5B at the same steps
  is recorded only: five steps of one seed.
- **Follow-up:** the launch table, priced at 42.7 s a step (D-088). Modal's bills for
  the two launches are read at the next `scripts/modal_sync.py`; the smoke allowance row
  is then set from them. Whether the two smoke checkpoints (183 GB) are deleted is the
  user's call (Q55). The retry of the download has not been seen to work on a real
  failure. One host and five steps: a full run may differ in speed by more than 10%
  (D-088 item 7).

## O-083 — The 7B C1 configuration, checked before the launch: it differs from `q15b__c1__s0` in the model and in the number of GPUs (2 to 4) and in nothing else; 46 of base.yaml's 49 values are carried unchanged

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Run id(s):** the proposed `q7b__c1__s0` and `q7b__c2__s0` (no run file yet; resolved
  with `runconfig.resolve_run` from the run definition of D-088), against `q15b__c1__s0`
  and against `p10_smoke_c1_qwen7b_math_h100x4_s0` as it ran
- **What was seen** (asked by the user: "confirm the 7B config matches the plan ... Show
  the diff between the 7B config and the 1.5B C1 config"):
  - **Resolved configs, 7B C1 against `q15b__c1__s0`.** The same 67 verl keys in both.
    One value differs: `trainer.n_gpus_per_node` 2 and 4. Outside verl: the model
    (`Qwen/Qwen2.5-Math-1.5B` at `4a83ca6e` and `Qwen/Qwen2.5-Math-7B` at `b101308f`,
    its id and scale), the run id, the phase, the W&B name and tags, the config hash
    (`3f02d960b2f9` and `145ec4589b4b`). The task block is equal, value for value.
  - **7B C1 against 7B C2:** `actor_rollout_ref.rollout.dtype` (bfloat16 and float16)
    and the trainer's `mixed_precision.param_dtype` (bf16 and fp16): two condition
    fields, nothing else.
  - **Against `configs/base.yaml`** (unchanged since `f2ffce6`, as are the condition
    files): 46 of its 49 values are carried unchanged. The three replaced, by the model
    file's `replaces_base`: `data.max_response_length` 1024 to 2048,
    `data.max_prompt_length` 512 to 1024 (both as at 1.5B, D-069) and
    `trainer.n_gpus_per_node` 1 to 4. The 18 keys base.yaml does not hold: 12 condition
    fields, 4 seeds from the launcher, and gradient checkpointing (off) and vLLM's GPU
    share (0.4) from the model file, both as at 1.5B.
  - **The plan's fields:** 64 prompts a step x 8 rollouts (512 responses), mini-batch 64
    and 1 epoch (one update per rollout batch), 2,048 response tokens, 1,024 prompt
    tokens, lr 1e-6, validation and checkpoint every 25 steps, 4 GPUs on one node.
  - **What verl composed, defaults included** (`hydra/.hydra/config.yaml` of the 1.5B
    run and of the 7B smoke test, 902 keys each, the same key set): the differences are
    the model path, `trainer.n_gpus_per_node`, the run's name and folders, and the smoke
    test's own `save_freq`, `test_freq` and step count (3, 3 and 5 against 25, 25 and
    400). No FSDP setting differs: strategy `fsdp`, `fsdp_size` -1 (all GPUs),
    no parameter or optimizer offload, `reshard_after_forward` true, vLLM with
    `tensor_model_parallel_size` 1 (one engine per GPU) and `free_cache_engine` true.
    The smoke test's checkpoint confirms the layout: `fsdp_config.json` has
    `"FSDP_version": 1, "world_size": 4`, and the model and optimizer are four shards,
    ranks 0 to 3.
- **Possible explanation:** none needed; this is what D-087 set out to do and what
  `tests/test_runconfig.py` asserts for C1 and C2.
- **Follow-up:** the run files are written from the same definition when the launch
  table is approved; the test then reads them from the files.

## O-084 — The 7B runs at step 25: C1 passes and goes on; C2 passes everything except the gradient-norm mark (median 0.70 of C1's, the mark was within 25%) and was stopped at step 31 as instructed, with its step-25 checkpoint kept

- **Date:** 2026-12-25 (2026-12-26 UTC)
- **Run id(s):** `q7b__c1__s0` (approval `4fe7cd6b2c79`, app `ap-zpAPqYOHmzpVfiXlHrN1YK`,
  container from 03:51:54 UTC, running) and `q7b__c2__s0` (approval `49cdd13b9799`, app
  `ap-yfFtbXCWSJM89rJFCZ7IO2`, container from 03:53:07 UTC, stopped at 04:25:46 UTC).
  Qwen2.5-Math-7B on MATH, seed 0, 400 steps planned, 4 x H100 each (D-089).
- **What was seen** (`scripts/step_check.py <run_id> --through 25 --gpu H100 --cap-left
  110`; the scratch script of D-089's marks (f) to (i); `results/raw/<run_id>/`):
  - **C1, step 25: pass.** 25 of 25 steps with every required metric; validation at
    step 0 (strict 0.676, flex 0.680) and step 25 (0.734, 0.734), 500 problems each; the
    checkpoint of step 25 on the Volume. vLLM started with `--dtype bfloat16`, the
    trainer composed with `param_dtype: bf16` over `model_dtype: fp32`. No
    out-of-memory error; peak GPU memory 69.1 to 70.5 GiB of 79.6; trainer 57.2 GB
    allocated. No non-finite value. 43.0 s a step wall clock, validation and
    checkpoints included (medians: generation 16.2 s, scoring 4.9, update 16.8, step
    40.0, checkpoint 56.7, validation 17.1). Projected: 5.02 h and $96.76 for the whole
    run, against the estimate of $96.19 and the cap of $120.24.
  - **C2, step 25, the usual marks (a) to (e): pass.** 25 of 25 steps; validation at
    step 0 (strict 0.668, flex 0.670) and step 25 (0.740, 0.740); the checkpoint of step
    25 on the Volume (12 shard files, world size 4). No out-of-memory error; peak GPU
    memory 69.8 to 70.2 GiB; trainer 57.3 GB. 47.2 s a step wall clock (medians:
    generation 16.4 s, scoring 5.3, update 17.6, step 43.0, checkpoint 74.8, validation
    21.1): 10% slower than C1's host. Projected: 5.49 h and $105.70 for the whole run,
    inside the $120.24 cap (it would not have fitted a 10% cap with room to spare).
  - **(f) FP16 on both sides: pass, with the mark corrected.** The mark written in
    D-089, "`dtype=torch.float16` in the log of each of the four engines", was wrong:
    that string is in a transformers warning about Flash Attention that every run
    prints, C1's included (three times in each log). What the log does hold is the
    argument list each vLLM server prints at its start: `'--dtype', 'float16'` for C2
    and `'--dtype', 'bfloat16'` for C1 (one server's copy is shown; Ray folds repeated
    lines). The config verl composed for C2: `rollout.dtype: float16`,
    `mixed_precision: {param_dtype: fp16, reduce_dtype: fp32, buffer_dtype: fp32}`,
    `model_dtype: fp32`. And the mismatch, steps 1 to 25, medians, C2 against C1: mean
    |log ratio| 0.00097 against 0.0101 (0.096 of C1's; the mark was a fifth; 1.5B: a
    tenth), k3 KL 6.3e-6 against 4.8e-4, largest importance ratio 1.14 against 2.62,
    fraction with |log ratio| > 0.1: 0.001% against 2.7%.
  - **(g) Loss scaler: pass.** No step with a non-finite gradient norm in the 31 steps
    logged, so no skipped step; verl's warning for a non-finite norm does not appear.
    The scale, derived and not read (D-089, Q56): 65,536, its initial value.
  - **(h) No inf or NaN: pass.** 51 logged values checked at each of the 25 steps
    (`actor/loss`, `actor/pg_loss`, `actor/grad_norm`, `actor/entropy`, `actor/ppo_kl`,
    every `mismatch/*` and `rollout_corr/*`): all finite. `mismatch/n_nonfinite` 0 of
    9,770,097 tokens.
  - **(i) Gradient norms: fail on the first of the two marks.** Steps 1 to 25: C2
    median 0.224 (0.126 to 0.664), C1 median 0.321 (0.210 to 0.709): C2 at 0.70 of C1,
    and the mark was within 25%. The second mark holds, barely: C2's largest norm is
    2.97 times its median (mark: 3). No step of either run reaches the 1.0 clip. 1.5B
    C2 over the same steps: median 0.084 to 0.086, 0.068 to 0.108, flat.
    By blocks of five steps, C1 then C2:

    | steps | gradient norm | C2 / C1 | reward | entropy |
    |---|---|---|---|---|
    | 1 to 5 | 0.494, 0.400 | 0.81 | 0.442, 0.445 | 0.523, 0.548 |
    | 6 to 10 | 0.460, 0.450 | 0.98 | 0.463, 0.484 | 0.532, 0.477 |
    | 11 to 15 | 0.324, 0.209 | 0.65 | 0.520, 0.647 | 0.408, 0.238 |
    | 16 to 20 | 0.258, 0.190 | 0.74 | 0.570, 0.708 | 0.311, 0.173 |
    | 21 to 25 | 0.266, 0.161 | 0.61 | 0.642, 0.757 | 0.259, 0.156 |

  - **The stop.** `scripts/modal_stop.py --app ap-yfFtbXCWSJM89rJFCZ7IO2` at 04:25:33
    UTC, exit code 0 ("stopped app ...; nothing of it runs any more"). C2's last logged
    step is 31; its newest checkpoint is step 25. Settled with `modal_sync.py
    --settle-unfinished`: 0.548 h, the formula's estimate $10.73; Modal had billed $2.22
    when read (not yet complete). C1 was not touched: at step 38 when C2 was stopped,
    its values finite.
  - **Budget after the stop:** main line $681.58 committed of $799.71 (C1 at its worst
    case of $120.13, C2 at $2.22 so far), $118.13 left.
- **Possible explanation** (recorded, not concluded; one seed of each): in both runs
  the gradient norm falls as the policy's entropy falls, and C2's entropy fell sooner
  (0.24 by steps 11 to 15, where C1 has 0.41) while its reward rose sooner (0.65
  against 0.52). Over steps 1 to 10, before the two part, the norms are about equal
  (0.81 and 0.98 of C1's by block). At like entropy (0.23 to 0.29: C1's steps 18 to 25,
  C2's steps 11 to 13) C2's mean norm is 0.217 against C1's 0.253. On this reading the
  failed mark measures C2 being further along at step 25, not a numerical fault of
  FP16: nothing is non-finite, no step was skipped and nothing reaches the clip. The
  mark was written from 1.5B, where the norm stayed flat over the first 25 steps
  although C2's entropy also fell sooner there (0.26 against 0.51 at steps 21 to 25;
  norm 0.082 against 0.090), so it did not allow for a norm that tracks the entropy.
  Whether C2 learning faster than C1 in its first 25 steps is an effect of the
  condition or of the seed is not something one run of each can say.
- **Follow-up:** whether C2 resumes from its step-25 checkpoint is the user's call
  (Q57). C1 goes on; it is re-projected at step 200.


## O-085 — 7B C2's low gradient norm, checked without a GPU: no sign of FP16 underflow in the logs or in the saved optimizer state; the 1.5B ratio over the same steps is 0.96 to 0.97; and at 7B the logged norm is mostly the gradient of one embedding row (`<|im_start|>`), which it is not at 1.5B

- **Date:** 2026-12-26 (04:50 to 05:50 UTC)
- **Run id(s):** `q7b__c2__s0` (stopped at step 31; its checkpoint of step 25),
  `q7b__c1__s0` (running; its checkpoints of steps 75, 100 and 125, read before they
  were pruned), `p10_smoke_c1_qwen7b_math_h100x4_s0` (checkpoint of step 5),
  `q15b__c1__s{0,1,2}` and `q15b__c2__s{0,1,2}` (logs; seed 0's checkpoints of step 400).
- **What was asked.** The user: "Don't resume C2 yet. Two checks, no GPU: (1) The ratio
  of median gradient norm between 1.5B C2 and 1.5B C1 over the same steps (1–31), across
  all 3 seeds, next to 7B's 0.70. (2) Underflow signs for 7B C2's first 31 steps: the
  loss scale over time and any skipped steps, the fraction of gradient elements that are
  exactly zero compared with 7B C1, whether gradients are reduced and clipped in FP32,
  and the share of tokens clipped by the PPO ratio compared with C1. Report, then
  recommend resume or not."
- **What was seen** (`results/raw/<run_id>/metrics.jsonl` and `hydra/.hydra/config.yaml`;
  the optimizer shards `checkpoints/global_step_N/actor/optim_world_size_W_rank_R.pt` on
  the Volume, streamed and counted by two scratch scripts, `opt_stream.py` and
  `opt_rows.py`, in `/private/tmp/claude-501/s/283051238753/scratchpad/p10/`, with their
  JSON outputs `s_*.json` and `r_*.json` beside them; verl 0.9.1 and torch 2.11.0 source):
  - **(1) The 1.5B ratio, steps 1 to 31, median gradient norm, C2 over C1.** Seed 0:
    0.0857 / 0.0882 = 0.971. Seed 1: 0.0830 / 0.0856 = 0.970. Seed 2: 0.0834 / 0.0873 =
    0.955. Seeds pooled: 0.0838 / 0.0868 = 0.966; all nine pairs of a C2 seed with a C1
    seed: 0.942 to 1.001. **7B over the same steps: 0.1878 / 0.3208 = 0.585.** The 0.70
    of O-084 was steps 1 to 25 (0.698); the six steps after it were lower still. By
    window, 1.5B seeds 0, 1, 2 and then 7B: steps 1 to 10: 1.006, 0.953, 0.934 and 0.930;
    steps 11 to 20: 0.974, 1.067, 0.954 and 0.702; steps 21 to 31: 0.921, 0.938, 0.946
    and 0.573. So 7B starts where 1.5B is and leaves after step 10. At 1.5B C2 is also
    ahead of C1 at steps 21 to 31 in all three seeds (entropy 0.25 to 0.27 against 0.48
    to 0.49, reward 0.55 to 0.58 against 0.44 to 0.46) and the norm ratio still stays at
    0.92 to 0.95.
  - **(2a) Loss scale and skipped steps.** No skipped step in steps 1 to 31, on two
    grounds. The saved optimizer state of step 25 carries AdamW's own step counter, 25
    in each of the 29 parameter groups' states on all four ranks: 25 updates applied in
    25 steps (a step the scaler skips does not call the optimizer). And the logged
    gradient norm is finite at each of the 31 steps (a skip needs a non-finite
    gradient), with no "not finite" line in `train.log`. The scale itself is still not
    read (Q56): torch changes it only in `update()`, halving it after a skipped step and
    doubling it after 400 unskipped steps in a row (verl builds
    `ShardedGradScaler(growth_interval=400)`, initial scale 65,536), so with no skip it
    was 65,536 at every one of the 31 steps. The reader is checked against the log: the
    four shards' second moments add up to a norm of 0.3187, and the root mean square of
    the 25 logged, clipped norms is 0.3187.
  - **(2b) Gradient elements exactly zero.** Measured as elements whose AdamW second
    moment is exactly 0, which means a gradient of exactly 0 at every step so far; all
    four ranks, 7,615,616,512 elements. **The 28 transformer layers
    (6,525,618,176 elements): 7B C2 after 25 steps: 59. 7B C1 after 75 to 100 steps: 0.
    The C1 smoke run after 5 steps (ranks 0 and 3 only): 0.** The rest is one block, the
    embedding table, the final norm weight and the output layer (1,089,998,336
    elements): C2 420,207,421, C1 389,172,916. Those are embedding rows of tokens that
    never occurred in a prompt or response: 117,245 whole rows in C2 after 25 steps,
    108,023 in C1 after 125. Inside rows that did get a gradient, C2 has 4,925 zero
    elements (in 1,238 rows) and C1 after 125 steps 11,309 (in 7,553 rows); the BF16
    smoke run has 1,844 in the upper half of the table after 5 steps where C2 has 393
    after 25. The output layer has no zero element in any run, the rows of rare tokens
    included. The small end of the distribution is the same in both: 0.0004% of
    elements have a nonzero root-mean-square gradient below 1e-12 in C2 and 0.0004% in
    C1, 0.29% and 0.32% below 1e-10, and elements below 1e-9 hold 5.6e-10 of the squared
    norm in C2 and 4.6e-10 in C1. No non-finite value in either state. So FP16 does not
    zero more elements than BF16, and the elements small enough to be at risk carry
    nothing of the norm.
  - **(2c) Where gradients are reduced and clipped.** FP32, by the code and the composed
    config. Each GPU computes the backward pass of each micro-batch (at most 4,096
    tokens; about 28 a GPU a step) in FP16 on the loss times 65,536. torch then casts
    that gradient to `reduce_dtype` (`fp32` in the composed config) before the
    reduce-scatter across the four GPUs, casts the shard to the parameter's FP32, and
    adds it to the shard kept from earlier micro-batches in FP32
    (`use_no_sync_for_gradient_accumulation: false`, so no micro-batch is summed in FP16
    first). The unscaling, the non-finite check, the norm, the clip at 1.0 and AdamW all
    work on those FP32 shards and FP32 master weights; the saved moments are float32.
    The only FP16 arithmetic is the forward and backward pass. A typical gradient
    element is 2.1e-6 in both 7B C2 and 1.5B C2 (norm over the square root of the
    parameter count), 0.14 after scaling, against FP16's smallest normal number 6.1e-5:
    the same headroom at 7B as at 1.5B, with half as many micro-batches a GPU.
  - **(2d) Tokens clipped by the PPO ratio.** 0 in C2 and 0 in C1, at every step:
    `actor/pg_clipfrac`, `actor/pg_clipfrac_lower` and `actor/ppo_kl` are exactly 0.0 in
    all 31 steps of C2, all steps of C1 so far, and all 400 steps of each of the six
    1.5B runs. With one update a step (64 prompts in one mini-batch, one epoch) the old
    log-prob is the trainer's own, computed with the weights the update starts from, so
    the ratio is 1 and the clip never acts. It cannot be why C2's norm is lower.
  - **What the 7B norm is made of.** Summed by token row, the embedding row of
    `<|im_start|>` (id 151644) alone holds 68% of the squared norm in C2 over steps 1 to
    25 (norm 0.263 of 0.319), 81% in C1 over steps 1 to 125 (0.323 of 0.359) and 63% in
    the smoke run over steps 1 to 5 (0.324 of 0.407); `<|im_end|>` holds another 9%, 5%
    and 18%. At 1.5B (seed 0, step 400) the same row holds 1% (norm 0.006 in C2, 0.007
    in C1, of 0.067 and 0.072), and the largest single row is `the` at 0.9%. So the 1.5B
    norm is spread over the model and steady from step to step, and the 7B norm is
    mostly the gradient reaching one token's embedding and jumps from step to step (C2
    0.126 to 0.664 in 31 steps; C1 above the 1.0 clip at steps 46, 57 and 67 with 1.44,
    1.14 and 4.41). In the other 25 of 28 layers of the shards read at unlike steps (C2
    1 to 25, C1 1 to 75), the two runs' sizes agree within 3%.
  - **Like state, not like step.** C1 reaches C2's state of steps 21 to 31 (reward
    0.749, entropy 0.156) at steps 71 to 112 (reward 0.753, entropy 0.155). There C1's
    median norm is 0.205 (quartiles 0.169 and 0.282, range 0.099 to 0.574, 42 steps)
    against C2's 0.156 (range 0.126 to 0.186, 11 steps): 0.76, with C2 inside C1's range
    but in its lower part (14% of C1's steps are at or below C2's median). Entropy alone
    does not line them up: C1's steps 31 to 70 have C2's entropy (0.17 to 0.18) but a
    lower reward and block medians of 0.27 to 0.37. Two BF16 runs with the same seed and
    config already differ by this much: the smoke run's steps 1 to 5 have a median of
    0.368 and C1's 0.474 (0.78); C2's is 0.400.
  - **A failure on the way: the first scan filled the laptop's disk.** It held one 15 GB
    shard in memory. The Mac had 8.3 GiB of disk free and about 46 GB already in swap,
    so the scan pushed it 8.6 GB further into swap (swap files 43 to 52, 04:56 to 04:58
    UTC) and the disk went to 143 MiB free; shell commands failed for about two minutes
    and the scan died with them. Nothing in the repo or in `results/raw/` was lost, the
    Modal run was not touched, and free space was back to 4 GiB within two minutes and
    11 GiB by 05:48. The scan was rewritten to stream each shard 16 MB at a time (about
    0.3 GB of memory) and checked on a small file against torch before it was used.
- **Possible explanation.** Not underflow, as far as anything readable without a GPU can
  show: no skipped step, no excess of exact zeros, the same small end of the
  distribution, FP32 from the reduce on, and the same headroom as 1.5B. Claude's reading:
  the mark of D-089 item 6 (i) took the 1.5B norm as the model for the 7B norm, and they
  are different quantities: at 7B the norm is mostly one embedding row's gradient, which
  moves with what the policy does and with the batch. About half of the gap at like
  steps goes away at like reward and entropy (0.585 becomes 0.76); the rest is within
  what two BF16 runs of the same seed differ by, on one run of each condition. The
  reading of O-084, that the norm tracks the entropy, does not hold as written: entropy
  alone does not line the runs up, and at 1.5B a larger entropy gap moved the ratio by 5
  to 8%. What these checks cannot rule out is a difference between the FP16 and the BF16
  backward pass that leaves no zeros and no skipped step; only the gradient of one batch
  computed in FP32, BF16 and FP16 from the same checkpoint would show that, and that
  needs a GPU. Recorded, not concluded: C2 is ahead of C1 over the first 31 steps at both
  sizes.
- **Follow-up:** the recommendation is under Q57 in DECISIONS.md; the user decides. C2
  stays stopped. C1 goes on; its step-200 re-projection is still to come.

## O-086 — 7B C1 at step 200: every check passes, 40.5 s a step, and the whole run projects to about $93 against its $120.24 cap; C2 has no step 200 because it is still stopped at step 31

- **Date:** 2026-12-26 (06:15 UTC)
- **Run id(s):** `q7b__c1__s0` (running, approval `4fe7cd6b2c79`, app
  `ap-zpAPqYOHmzpVfiXlHrN1YK`); `q7b__c2__s0` (stopped at step 31, not resumed)
- **Why now:** the user's instruction of the launch: "Re-project both runs at step 200 as
  well."
- **What was seen** (`scripts/step_check.py q7b__c1__s0 --through 200 --gpu H100
  --cap-left 74.00`, exit code 0; files in `results/raw/q7b__c1__s0/`):
  - **Logging:** 200 of 200 steps with every required metric; nine validations (steps 0
    to 200, every 25) with all 500 problems each.
  - **Finite values:** no non-finite value in any logged field of steps 1 to 200;
    `mismatch/n_nonfinite` sums to 0.
  - **Speed:** 40.5 s a step wall clock with validation and checkpoints (199 intervals);
    medians: generation 16.2 s, old log-probs 4.4 s, update 14.4 s, step 37.0 s,
    checkpoint 59.1 s, validation 17.6 s. The step median went from 40.0 s (steps 1 to
    25) to 36.0 s (steps 151 to 200) as responses got shorter (791 to 637 tokens mean).
  - **GPUs:** median utilisation 96 to 99% on all four, peak memory 69.2 to 70.5 GiB;
    trainer peak 57.3 GB allocated per GPU.
  - **Cost:** step 200 was logged at 06:12:58 UTC, 2.351 h after the start (03:51:54
    UTC), which is $45.39 by the billed-cost formula. The script estimates 2.50 h and
    $48.29 for the remaining 200 steps. Whole run: about 4.85 h and $93.44, finishing
    near 08:42 UTC; at the plain 40.5 s a step it is 4.60 h and $88.67, near 08:28 UTC.
    The step-25 projection was 5.02 h and $96.76 (O-084). The cap is $120.24 and the
    guard's approved worst case is 6.22 h.
  - **Validation accuracy (strict):** 0.676 (step 0), 0.734 (25), 0.742 (50), 0.740 (75),
    0.744 (100), 0.746 (125), 0.760 (150), 0.754 (175), 0.746 (200).
  - **Training, by window (means unless said):**

    | steps | reward | entropy | grad norm, median (max) | response length | k3 KL | frac abs log ratio > 0.1 | max importance ratio |
    |---|---|---|---|---|---|---|---|
    | 1 to 25 | 0.527 | 0.406 | 0.321 (0.71) | 791 | 4.8e-4 | 2.7% | 5.17 |
    | 26 to 100 | 0.733 | 0.172 | 0.266 (4.41) | 684 | 3.6e-4 | 2.1% | 9.30 |
    | 101 to 200 | 0.773 | 0.137 | 0.148 (0.52) | 643 | 3.2e-4 | 1.9% | 6.15 |

  - **Gradient norm:** above the 1.0 clip at three steps only (46: 1.44, 57: 1.14, 67:
    4.41), none since step 67. PPO clip share 0 at every step.
  - **C2:** no step 200 to re-project. Its last settled numbers are those of O-084 (0.548
    h, estimated $10.73, $109.51 left of its cap). A resume from step 25 would cost about
    $99 plus about $2 for the restart at C2's measured speed (Q57).
- **Possible explanation.** The run is cheaper than projected at step 25 because the
  responses got shorter as the reward rose, which shortens generation and the update.
  Validation accuracy has been flat between 0.74 and 0.76 since step 25 while the
  training reward still rises slowly (0.733 to 0.773); recorded, not concluded.
- **Follow-up:** C1 runs to step 400 (the in-container stop rule of D-084 is on); then
  `modal_sync.py q7b__c1__s0`, the health check and the ledger. C2 waits for the user's
  answer to Q57.

## O-087 — 7B C2 against 7B C1 over steps 1 to 31: C2 is ahead on reward, level with C1 on validation, lower on entropy without collapse, shorter and less truncated, and its mismatch is about 70 times smaller; the share of zero-advantage groups was never logged; C2 is resumed

- **Date:** 2026-12-26 (06:40 to 06:50 UTC)
- **Run id(s):** `q7b__c2__s0` (steps 1 to 31 of the stopped launch, approval
  `49cdd13b9799`; resumed under approval `eca4b0c6c143`), `q7b__c1__s0` (running, at
  step 241 when read); for reference `q15b__c{1,2}__s{0,1,2}`
- **Why now:** the user's instruction before the resume (quoted in D-090).
- **What was seen** (`results/raw/<run>/metrics.jsonl` and `validation/`; means over the
  steps of each window, C1 then C2):

  | | steps 1 to 10 | steps 11 to 20 | steps 21 to 31 | steps 1 to 31 |
  |---|---|---|---|---|
  | training reward | 0.452 / 0.464 | 0.545 / 0.678 | 0.656 / 0.749 | 0.555 / 0.634 |
  | entropy | 0.528 / 0.513 | 0.359 / 0.206 | 0.230 / 0.156 | 0.368 / 0.287 |
  | response length, tokens | 773 / 794 | 818 / 779 | 768 / 670 | 786 / 745 |
  | truncated at 2,048 tokens | 10.5% / 11.4% | 10.3% / 7.6% | 8.5% / 3.9% | 9.7% / 7.5% |
  | log-prob gap, mean | -5.2e-4 / -9e-6 | -4.8e-4 / -8e-6 | -3.8e-4 / -3e-6 | -4.6e-4 / -7e-6 |
  | abs log ratio, mean | 0.0109 / 0.0014 | 0.0094 / 0.0009 | 0.0075 / 0.0008 | 0.0092 / 0.0010 |
  | k3 KL | 5.3e-4 / 9e-6 | 4.7e-4 / 6e-6 | 3.9e-4 / 5e-6 | 4.6e-4 / 7e-6 |
  | importance ratio, p99 | 1.116 / 1.015 | 1.113 / 1.013 | 1.108 / 1.012 | 1.112 / 1.013 |
  | importance ratio, max (mean of steps) | 3.23 / 1.25 | 2.47 / 1.15 | 2.51 / 1.12 | 2.73 / 1.17 |
  | frac abs log ratio > 0.1 | 2.9% / 0 | 2.7% / 0 | 2.3% / 0 | 2.6% / 0 |
  | gradient norm, median | 0.442 / 0.412 | 0.280 / 0.197 | 0.272 / 0.156 | 0.321 / 0.188 |

  - **Validation (strict, 500 problems):** step 0: C1 0.676, C2 0.668; step 25: C1
    0.734, C2 0.740. Boxed answers at step 25: 0.960 and 0.964.
  - **Reward:** C2 rises through all three windows; its lowest step after step 10 is
    step 31 (0.613), where C1 also drops (0.547, from 0.699): the two runs draw the same
    prompts at the same step. No aborted response and no non-finite log-prob in either
    run.
  - **Entropy:** C2 falls from 0.59 (step 6) to 0.17 by step 16 and then stays between
    0.143 and 0.177 for steps 16 to 31. C1 reaches the same level later and goes on
    below it without collapse: 0.155 over steps 71 to 112, 0.131 over steps 151 to 200,
    with reward 0.78 and validation 0.746 at step 200 (O-086).
  - **Length and truncation:** C2's responses get shorter as its reward rises (670
    tokens and 3.9% truncated over steps 21 to 31). C1 does the same later (637 tokens
    over steps 151 to 200, 1.8% truncated over its last 66 steps to 200).
  - **Mismatch:** C2's is far below C1's on every measure, as at 1.5B. Over steps 1 to
    31 at 1.5B, three seeds: k3 KL 3.8e-4 (C1) against 4.2e-6 to 4.3e-6 (C2); frac abs
    log ratio > 0.1: 1.9% against 0; mean of the steps' max importance ratio 2.9 to 3.8
    against 1.16 to 1.21.
  - **Share of groups with zero advantage (all 8 rewards equal): not available.** It was
    never logged, and no run saved its training rollouts (`trainer.rollout_data_dir` is
    null in every composed config), so the rewards by group of steps 1 to 31 cannot be
    recovered. The mean reward does not bound it usefully (at a reward of 0.75 the share
    can be anything from 0 to 1). What the logs do hold is each step's largest and
    smallest advantage, which say only which groups existed: the largest is 2.475 (a
    group with one right answer in eight) at every step of C1 and at 28 of C2's 31; at
    C2's steps 20, 25 and 30 it is 1.620, so no group had exactly one right answer
    there. The smallest is -2.475 (seven right in eight) at every step of both runs.
- **Possible explanation.** No collapse: C2's reward and validation go up and its
  entropy settles at a level C1 passes through later with no harm. C2 looks like C1
  some tens of steps on, which is also what its shorter responses and lower truncation
  say. Recorded, not concluded: C2 ahead of C1 over the first 31 steps, on one seed.
  Claude's guess for the low gradient norm, which the logs cannot test: with a higher
  reward more groups have eight right answers and so no advantage, and their tokens
  still count in the token mean, which lowers the gradient; the zero-advantage share
  that would test this was not logged.
- **Follow-up:** C2 resumed from step 25 (D-090). Its steps 26 to 31 are run again, so
  `metrics.jsonl` will hold those steps twice, as after the earlier resumes. Gradient
  norm, reward, validation and entropy are read against C1 at step 200.

## O-088 — The 7B C2 against C1 table of steps 1 to 31 with the step-25 validation added; the zero-advantage group share could not be added because it was never logged, so "more zero-advantage groups" stays a proposed explanation of C2's lower gradient norm; C2 resumed from step 25 and is running

- **Date:** 2026-12-26 (06:53 to 07:05 UTC)
- **Run id(s):** `q7b__c2__s0` (steps 1 to 31 of the stopped launch; resumed under
  approval `eca4b0c6c143`, app `ap-y85riDfLnrp3cKBXUS7kWO`), `q7b__c1__s0` (running)
- **Why now:** the user asked for an entry with the table of O-087, the zero-advantage
  group share and the step-25 validation for both runs (words quoted in D-091). O-087
  stands as written; this entry adds to it.
- **What was seen** (`results/raw/<run>/metrics.jsonl`; means over the steps of each
  window, C1 then C2; the gradient norm is the median):

  | | steps 1 to 10 | steps 11 to 20 | steps 21 to 31 | steps 1 to 31 |
  |---|---|---|---|---|
  | training reward | 0.452 / 0.464 | 0.545 / 0.678 | 0.656 / 0.749 | 0.555 / 0.634 |
  | entropy | 0.528 / 0.513 | 0.359 / 0.206 | 0.230 / 0.156 | 0.368 / 0.287 |
  | response length, tokens | 773 / 794 | 818 / 779 | 768 / 670 | 786 / 745 |
  | truncated at 2,048 tokens | 10.5% / 11.4% | 10.3% / 7.6% | 8.5% / 3.9% | 9.7% / 7.5% |
  | gradient norm, median | 0.442 / 0.412 | 0.280 / 0.197 | 0.272 / 0.156 | 0.321 / 0.188 |
  | k3 KL | 5.3e-4 / 9e-6 | 4.7e-4 / 6e-6 | 3.9e-4 / 5e-6 | 4.6e-4 / 7e-6 |
  | abs log ratio, mean | 0.0109 / 0.0014 | 0.0094 / 0.0009 | 0.0075 / 0.0008 | 0.0092 / 0.0010 |
  | importance ratio, p99 | 1.116 / 1.015 | 1.113 / 1.013 | 1.108 / 1.012 | 1.112 / 1.013 |
  | frac abs log ratio > 0.1 | 2.9% / 0 | 2.7% / 0 | 2.3% / 0 | 2.6% / 0 |
  | zero-advantage groups (all 8 rewards equal) | not logged | not logged | not logged | not logged |

  | validation, 500 problems | step 0 | step 25 | change |
  |---|---|---|---|
  | C1, strict | 0.676 | 0.734 | +0.058 |
  | C2, strict | 0.668 | 0.740 | +0.072 |
  | C1, flex | 0.680 | 0.734 | +0.054 |
  | C2, flex | 0.670 | 0.740 | +0.070 |
  | C1, answers boxed | 0.946 | 0.960 | +0.014 |
  | C2, answers boxed | 0.942 | 0.964 | +0.022 |

  - **In words:** C2 is ahead of C1 on training reward from step 11 on; its entropy
    falls faster and then holds near 0.15; its responses are shorter and less often
    truncated; its gradient norm is lower (0.585 of C1's over steps 1 to 31); its
    validation at step 25 is level with C1's (0.740 against 0.734, three problems of
    500).
  - **The zero-advantage group share cannot be given.** Checked again: the only reward
    figures in `metrics.jsonl` and in `train.log` are each step's mean, largest and
    smallest score, reward and advantage; `trainer.rollout_data_dir` is null, so no
    rollout or reward by group was saved in either run; and C1's step-25 checkpoint is
    pruned, so it cannot be measured again at like steps either. The only trace: the
    largest advantage is 2.475 (a group with one right answer in eight) at every step of
    C1 and at 28 of C2's 31 steps; at C2's steps 20, 25 and 30 it is 1.620, so no group
    there had exactly one right answer.
  - **What the logs do show about the gradient norm and the reward:** in C1 alone the
    median norm falls as the reward rises (0.321 at reward 0.53 over steps 1 to 25,
    0.266 at 0.73 over steps 26 to 100, 0.148 at 0.77 over steps 101 to 200; O-086),
    and at like reward and entropy C2's norm is 0.76 of C1's instead of 0.585 (O-085).
  - **The resume:** C2 started again from its step-25 checkpoint at 06:44 UTC. The
    resume validation at step 25 is 0.740, the same as before the stop; steps 26 to 28
    were logged from 06:50 UTC (reward 0.729, 0.770, 0.793; entropy 0.155, 0.157,
    0.147; gradient norm 0.132, 0.129, 0.135; about 35 s a step). FP16 on both sides in
    the new launch. The four failure checks of D-091 pass on everything logged so far.
- **Possible explanation.** For the lower gradient norm, the explanation the user named
  and Claude also proposed in O-087: with a higher reward C2 has more groups in which
  all eight answers are right; those groups have zero advantage, and their tokens still
  count in the token mean, so the gradient is smaller. It fits what the logs show (the
  norm falls with rising reward inside C1 too, and part of the gap closes at like
  reward), but it is **not measured**: the share of zero-advantage groups, which would
  test it, was not logged in any run. Recorded, not concluded: C2 ahead of C1 on reward
  over the first 31 steps, on one seed.
- **Follow-up:** both runs are reported at step 200 (C1's is O-086; C2's when it gets
  there, with its gradient norm). If the zero-advantage share is wanted for the paper,
  it has to be logged in a new run or measured from saved checkpoints on a GPU; neither
  is planned or approved.

## O-089 — 7B C1 is complete: 400 of 400 steps, every metric and all 17 validations logged, no non-finite value, 4.53 h on 4 x H100, estimated bill $87.21 against a $120.24 cap

- **Date:** 2026-12-26 (finished 08:23:33 UTC; synced 08:26 UTC)
- **Run id(s):** `q7b__c1__s0` (approval `4fe7cd6b2c79`, app
  `ap-zpAPqYOHmzpVfiXlHrN1YK`, one container, no restart)
- **What was seen** (`scripts/modal_sync.py q7b__c1__s0 --no-summary`, then
  `scripts/step_check.py q7b__c1__s0`, exit code 0; files in
  `results/raw/q7b__c1__s0/`):
  - **End:** "attempt 1 ended: finished", exit code 0; the in-container stop rule ran
    270 checks and never fired.
  - **Logging:** 400 of 400 steps with every required metric; 17 validations (steps 0 to
    400, every 25) with all 500 problems each; histograms at steps 100, 200, 300 and
    400. No non-finite value in any logged field.
  - **Time and cost:** 4.527 h in one container, 39.8 s a step with validation and
    checkpoints. Estimated bill $87.21 (hours x rate $86.90); Modal's report showed
    $79.44 at sync time, which may still be incomplete. The step-200 projection was
    about $93 (O-086); the cap is $120.24.
  - **Validation accuracy (strict), steps 225 to 400:** 0.746, 0.766, 0.760, 0.748,
    0.770, 0.728, 0.754, 0.760. Over the whole run it is 0.676 at step 0, 0.734 at step
    25, and between 0.728 and 0.770 from then on; the highest is 0.770 at step 325 and
    the largest drop between two evals is 0.042 (step 325 to 350).
  - **Training, by window (means unless said):**

    | steps | reward | entropy | grad norm, median (max) | response length | truncated | k3 KL | frac abs log ratio > 0.1 |
    |---|---|---|---|---|---|---|---|
    | 1 to 100 | 0.682 | 0.231 | 0.282 (4.41) | 711 | 5.4% | 3.9e-4 | 2.3% |
    | 101 to 200 | 0.773 | 0.137 | 0.148 (0.52) | 643 | 1.9% | 3.2e-4 | 1.9% |
    | 201 to 300 | 0.802 | 0.113 | 0.109 (0.52) | 635 | 1.8% | 3.0e-4 | 1.7% |
    | 301 to 400 | 0.818 | 0.085 | 0.113 (0.37) | 631 | 1.7% | 3.1e-4 | 1.6% |

    Highest step reward 0.920 (step 365); lowest step entropy 0.060; no step above the
    1.0 gradient clip after step 67.
  - **The four failure checks of D-091,** run on C1 for information only (they are
    C2's): none would have fired.
  - **Checkpoints kept on the Volume:** steps 100, 200, 300, 375 and 400.
  - **Summary:** `results/summary.parquet` was not rebuilt (`--no-summary`): C2 is
    still running and its logs are being fetched every three minutes; the summary is
    rebuilt once, when C2 is done.
- **Possible explanation.** A clean run. The training reward keeps rising slowly to the
  end (0.773 to 0.818 over the last 300 steps) while validation stays flat around 0.75
  from step 25 on, and the entropy keeps falling (0.137 to 0.085); recorded, not
  concluded.
- **Follow-up:** read Modal's final bill for this app at the next sync. C2's step-200
  report next to C1's (D-091 item 8). After C2 ends: sync, rebuild the summary, then
  the P10 evaluation and figure panel (Q55 (d): the 7B evaluation is not yet priced or
  approved).

## O-090 — 7B C2 at step 200, next to C1 at step 200: every check passes, the run projects to about $89 to $95 against its $120.24 cap, and its gradient norm is 0.56 of C1's at like steps but 0.92 of C1's at like reward and entropy

- **Date:** 2026-12-26 (08:43 UTC)
- **Run id(s):** `q7b__c2__s0` (running; steps 1 to 25 from the stopped launch
  `49cdd13b9799`, steps 26 on from the resumed launch `eca4b0c6c143`, app
  `ap-y85riDfLnrp3cKBXUS7kWO`); `q7b__c1__s0` (complete, O-089)
- **Why now:** the user's instructions: "Re-project both runs at step 200 as well", "Keep
  monitoring C2's gradient norm and report it at step 200" and "Report both runs at step
  200." C1's own step-200 check is O-086.
- **What was seen** (`scripts/step_check.py q7b__c2__s0 --through 200 --gpu H100
  --cap-left 60`, exit code 0; `results/raw/q7b__c2__s0/`; a step logged twice counts
  once, by its later row):
  - **Logging:** 200 of 200 steps with every required metric; nine validations with all
    500 problems each. No non-finite value in any logged field; `mismatch/n_nonfinite`
    sums to 0.
  - **Failure checks of D-091:** all pass through step 204. Lowest step entropy 0.071;
    highest truncation 13.3% (step 1); largest validation drop between two evals 0.018
    (step 125 to 150); no NaN or inf.
  - **Speed:** 37.9 s a step over steps 26 to 200 in the resumed container, checkpoints
    and validation included (step median 35.4 s). The stopped container ran at 47.2 s a
    step.
  - **Cost:** step 200 was logged at 08:40:25 UTC, 1.938 h into the resumed launch:
    $37.44 by the billed-cost formula. The remaining 200 steps: 2.10 h and $40.42 at the
    measured speed, or 2.42 h and $46.63 by the script's estimate. Resumed launch in
    all: $77.86 to $84.07 against its approved worst case of $109.37. Whole run with
    the stopped launch ($10.73 estimated): $88.59 to $94.80 against the $120.24 cap.
    Expected end between 10:46 and 11:05 UTC.
  - **Both runs at step 200** (means over the steps unless said; C1, C2, C2 over C1):

    | | steps 1 to 25 | steps 26 to 100 | steps 101 to 200 |
    |---|---|---|---|
    | training reward | 0.527, 0.608, 1.15 | 0.733, 0.776, 1.06 | 0.773, 0.813, 1.05 |
    | entropy | 0.406, 0.319, 0.78 | 0.172, 0.134, 0.78 | 0.137, 0.104, 0.76 |
    | gradient norm, median | 0.321, 0.224, 0.70 | 0.266, 0.115, 0.43 | 0.148, 0.096, 0.65 |
    | gradient norm, highest step | 0.71, 0.66 | 4.41, 0.18 | 0.52, 0.24 |
    | response length, tokens | 791, 763 | 684, 637 | 643, 611 |
    | truncated | 10.1%, 8.4% | 3.8%, 2.2% | 1.9%, 1.5% |
    | k3 KL | 4.8e-4, 6.9e-6 | 3.6e-4, 4.8e-6 | 3.2e-4, 4.5e-6 |
    | abs log ratio, mean | 0.0097, 0.0011 | 0.0067, 0.0007 | 0.0058, 0.0006 |
    | importance ratio, p99 | 1.114, 1.014 | 1.104, 1.012 | 1.094, 1.011 |
    | importance ratio, highest step max | 5.17, 1.53 | 9.30, 1.30 | 6.15, 1.77 |
    | frac abs log ratio > 0.1 | 2.7%, 0.002% | 2.1%, 0 | 1.9%, 0.001% |

    | validation, strict | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
    |---|---|---|---|---|---|---|---|---|---|
    | C1 | 0.676 | 0.734 | 0.742 | 0.740 | 0.744 | 0.746 | 0.760 | 0.754 | 0.746 |
    | C2 | 0.668 | 0.740 | 0.758 | 0.756 | 0.770 | 0.774 | 0.756 | 0.754 | 0.750 |

  - **Gradient norm, the item the user asked to have reported:**
    - At like steps C2's median is below C1's throughout: 0.70 of it (steps 1 to 25),
      0.43 (26 to 100), 0.65 (101 to 200); 0.108 against 0.195 over steps 1 to 200
      (0.56).
    - At like reward and entropy the gap nearly closes. C2's steps 151 to 200 have
      reward 0.819, entropy 0.098 and a median norm of 0.098. The 50-step window of C1
      closest to that reward and entropy is steps 294 to 343 (reward 0.812, entropy
      0.098), with a median norm of 0.106: C2 is at 0.92 of it. At step 31 the same
      comparison gave 0.76 (O-085).
    - C2 has no step above the 1.0 clip in its 200 steps (highest 0.66, at step 6); C1
      had three (46, 57, 67; highest 4.41).
    - All 200 norms are finite.
- **Possible explanation.** The gradient norm falls as a run's reward rises and its
  entropy falls, in both runs; C2 is further along at any given step, so at like steps
  its norm is lower, and at like reward and entropy it is within 8% of C1's. That fits
  the proposed explanation of O-088 (more groups with zero advantage at a higher
  reward), which is still not measured: the share was not logged. It does not fit an
  FP16 fault that grows with training: the gap at like state shrank from step 31 to
  step 200. Recorded, not concluded, on one seed: C2 ahead of C1 on training reward at
  every window through step 200 (by 0.04 over steps 101 to 200); on validation C2 is
  ahead at steps 50 to 125 (by 0.016 to 0.028, eight to fourteen problems of 500) and
  level with C1 at steps 150 to 200.
- **Follow-up:** the failure-check watcher goes on to step 400. When C2 ends: sync,
  settle the ledger, the final health check, rebuild `results/summary.parquet`, and the
  P10 comparison at 400 steps. The 7B evaluation (Q55 (d)) is still not priced or
  approved.

## O-091 — 7B C2 is complete: 400 of 400 steps, every metric and all 17 validations logged, no failure check fired, estimated bill $87.48 against a $120.24 cap; next to C1 over 400 steps C2 has the higher training reward in every window and the same validation over the last eight evals

- **Date:** 2026-12-26 (10:52 UTC)
- **Run id(s):** `q7b__c2__s0` (complete; steps 1 to 25 from the stopped launch
  `49cdd13b9799`, steps 26 to 400 from the resumed launch `eca4b0c6c143`, app
  `ap-y85riDfLnrp3cKBXUS7kWO`); `q7b__c1__s0` (complete, O-089). For reference only:
  `q15b__c1__s{0,1,2}`, `q15b__c2__s{0,1,2}`.
- **What was seen** (`scripts/modal_sync.py q7b__c2__s0`, exit code 0;
  `scripts/step_check.py q7b__c2__s0`, exit code 0; `results/raw/q7b__c2__s0/`; a step
  logged twice counts once, by its later row):
  - **End:** the resumed container ended at 10:43:09 UTC with exit code 0 and reason
    "finished", 3.983 h after its start. The in-container stop rule (D-084) ran 237
    checks and never fired.
  - **Logging:** 400 of 400 steps with every required metric; 17 validations with all 500
    problems each. No non-finite value in any logged field; `mismatch/n_nonfinite` sums
    to 0. 37.9 s a step, checkpoints and validation included.
  - **Resume:** `resume_checks.jsonl` has the step-25 validation at 0.740 before the stop
    and 0.740 after the resume, not flagged; model, optimizer, learning-rate schedule,
    random state and data loader all restored.
  - **Failure checks of D-091:** all pass through step 400. Lowest step entropy 0.046
    (step 344); highest truncation 13.3% (step 1); largest validation drop between two
    evals 0.026 (0.772 at step 325 to 0.746 at step 350); no NaN or inf. On C1, for
    information, none would have fired either (lowest entropy 0.060, largest drop 0.042).
  - **Cost:** the resumed launch settled at 3.983 h, estimated bill $76.75 (approved worst
    case $109.37). With the stopped launch ($10.73 estimated) the run is at $87.48
    against its $120.24 cap; C1 is at $87.21. Modal's own bills read at 10:47 UTC are
    $10.51 for the stopped launch (it read $2.22 right after the stop) and $62.69 for the
    resumed one; the second was read four minutes after the end and is not final, and
    C1's $79.44 was read two minutes after its end. `scripts/modal_budget.py --status`
    with those early bills: $944.96 of the $1,900 credit committed (stop and ask at
    $1,615); main line $711.87 of $799.71, $87.84 left. With the estimated bills in
    their place the main line would be at about $733.92, $65.79 left.
  - **Both runs over 400 steps** (means over the steps unless said; C1, C2):

    | | steps 1 to 100 | 101 to 200 | 201 to 300 | 301 to 400 | 1 to 400 |
    |---|---|---|---|---|---|
    | training reward | 0.682, 0.734 | 0.773, 0.813 | 0.802, 0.845 | 0.818, 0.858 | 0.769, 0.813 |
    | entropy | 0.231, 0.180 | 0.137, 0.104 | 0.113, 0.070 | 0.085, 0.057 | 0.142, 0.103 |
    | gradient norm, median | 0.282, 0.128 | 0.148, 0.096 | 0.109, 0.106 | 0.113, 0.103 | 0.137, 0.106 |
    | C2 median over C1 median | 0.45 | 0.65 | 0.97 | 0.91 | 0.77 |
    | response length, tokens | 711, 668 | 643, 611 | 635, 593 | 631, 608 | 655, 620 |
    | truncated | 5.4%, 3.8% | 1.9%, 1.5% | 1.8%, 1.3% | 1.7%, 1.0% | 2.7%, 1.9% |
    | k3 KL | 3.9e-4, 5.4e-6 | 3.2e-4, 4.5e-6 | 3.0e-4, 4.8e-6 | 3.1e-4, 5.1e-6 | 3.3e-4, 4.9e-6 |
    | abs log ratio, mean | 0.0075, 0.0008 | 0.0058, 0.0006 | 0.0053, 0.0005 | 0.0047, 0.0005 | 0.0058, 0.0006 |
    | importance ratio, p99 | 1.106, 1.012 | 1.094, 1.011 | 1.087, 1.009 | 1.075, 1.008 | 1.091, 1.010 |
    | importance ratio, highest step max | 9.30, 1.53 | 6.15, 1.77 | 5.29, 1.45 | 7.89, 1.73 | 9.30, 1.77 |
    | frac abs log ratio > 0.1 | 2.3%, 0.001% | 1.9%, 0.001% | 1.7%, 0.002% | 1.6%, 0.003% | 1.9%, 0.001% |

    | validation, strict | 225 | 250 | 275 | 300 | 325 | 350 | 375 | 400 | mean of the eight |
    |---|---|---|---|---|---|---|---|---|---|
    | C1 | 0.746 | 0.766 | 0.760 | 0.748 | 0.770 | 0.728 | 0.754 | 0.760 | 0.754 |
    | C2 | 0.760 | 0.756 | 0.756 | 0.758 | 0.772 | 0.746 | 0.744 | 0.754 | 0.756 |

    Steps 0 to 200 are in O-090. Best single eval: C1 0.770 (step 325), C2 0.774 (step
    125). One eval is 500 problems, so its standard error is about 0.019. Highest step
    reward: C1 0.920, C2 0.953, both at step 365.
  - **Gradient norm:**
    - At like steps C2's median is below C1's in the first half (0.45 and 0.65 of it)
      and close to it in the second (0.97 and 0.91). Over steps 1 to 400: 0.106 against
      0.137 (0.77).
    - At like reward and entropy: C2's steps 151 to 200 against C1's steps 294 to 343
      gave 0.92 (O-090). The other way round, C1's last 50 steps (reward 0.824, entropy
      0.075, median norm 0.120) are closest to C2's steps 181 to 230 (reward 0.835,
      entropy 0.075, median norm 0.096): 0.80. C2's last 50 steps (reward 0.863, entropy
      0.055, median norm 0.097) have no like window in C1, which never reached that
      reward or entropy.
    - C2 has no step above the 1.0 clip in 400 steps (highest 0.66, at step 6); C1 had
      three (46, 57, 67; highest 4.41). All 400 norms are finite in both runs.
  - **The 1.5B runs, for reference** (`results/summary.parquet` as rebuilt today; seeds
    0, 1, 2; training-time validation, not the P8 evaluation):

    | | 1.5B C1 | 1.5B C2 | 7B C1 | 7B C2 |
    |---|---|---|---|---|
    | training reward, steps 301 to 400 | 0.664, 0.667, 0.655 | 0.699, 0.702, 0.695 | 0.818 | 0.858 |
    | validation, mean of the last eight evals | 0.706, 0.705, 0.708 | 0.722, 0.728, 0.720 | 0.754 | 0.756 |
    | k3 KL, steps 1 to 400 | 2.5e-4 (all three) | 2.9e-6, 3.0e-6, 2.9e-6 | 3.3e-4 | 4.9e-6 |

    C2 minus C1: training reward +0.037 at 1.5B (mean of seeds) and +0.040 at 7B;
    validation +0.017 at 1.5B and +0.002 at 7B. Recorded, not concluded: 7B is one seed
    per condition, and the validation gap at 7B is a tenth of one eval's standard error.
  - **Summary:** `modal_sync.py` re-graded validation and rebuilt
    `results/summary.parquet` (11,778 rows, 170 metric columns); both 7B runs are in it
    with 400 steps and 17 validations each. The grader printed "Timeout during
    comparison" once during the re-grade.
- **Possible explanation:** the mismatch metrics at 7B repeat the 1.5B pattern (C2's k3
  about 70 times below C1's), and C2's training reward is ahead by about the same margin
  as at 1.5B. The gradient-norm gap is largest while C2's reward is rising fastest and
  nearly closes at like steps in the second half, which fits a norm that follows the
  share of groups with zero advantage and does not fit an FP16 fault growing with
  training; that share was never logged (O-088), so this stays a proposed explanation.
  At like reward and entropy the two pairings above give 0.92 and 0.80; with one seed
  per condition that difference cannot be told from noise.
- **Follow-up:** P10 item 3 (the P8 evaluation of the 7B checkpoints and the 7B panel in
  the P9 figures) is not priced or approved (Q55 (d)); nothing is launched until the
  user approves it. Modal's bills for both 7B apps are re-read at a later sync. The loss
  scale is still not logged (Q56). The Volume keeps each run's checkpoints at steps 100,
  200, 300, 375 and 400.
