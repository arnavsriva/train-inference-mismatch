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
