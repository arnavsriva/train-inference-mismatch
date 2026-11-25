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

---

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
