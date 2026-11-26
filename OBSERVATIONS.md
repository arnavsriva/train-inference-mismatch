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

