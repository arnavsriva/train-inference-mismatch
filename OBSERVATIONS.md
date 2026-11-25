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
