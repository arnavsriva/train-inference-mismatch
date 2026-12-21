# mismatch-rl — project rules for Claude Code

## What this project is
A controlled study of train–inference mismatch in LLM RL post-training.
Rollouts come from vLLM; gradients come from an FSDP trainer. We ask whether
mismatch lowers RL's reward plateau, slows learning, or both, and whether
correction fixes either. Framework: verl (GRPO). Target: ICML 2027.

## Conditions (never change their meaning)
C0 HF sampling (no-mismatch reference, 0.5B only)
C1 vLLM BF16 + FSDP BF16 (default)
C2 vLLM FP16 + FSDP FP16
C3 vLLM FP8 rollouts + FSDP BF16 (H100 only)
C4 C1 + truncated importance sampling

## Hard rules
- Every run is one YAML in configs/runs/, launched by scripts/launch.py.
- Conditions differ ONLY in the fields listed in configs/conditions/*.yaml.
  A diff between two condition configs outside those fields is a bug.
- Every run checkpoints every 25 steps and resumes from its latest checkpoint.
- Log every step: reward, val acc (every 25), rollout-vs-trainer log-prob gap,
  k3 KL, max/p99 importance ratio, frac |log ratio|>0.1, entropy, grad norm,
  response length. Missing metrics = failed run.
- Record git commit, config hash, platform, GPU type, library versions in each run.
- Pin vllm, verl, torch, transformers versions. No upgrades without a
  DECISIONS.md entry; an upgrade invalidates earlier runs.
- configs/base.yaml is frozen (DECISIONS.md D-018). No hyperparameter changes
  without my explicit approval and a new DECISIONS.md entry.
- GPU type: 0.5B grid runs on A100 only (80GB; 40GB only if 80GB is unavailable),
  GPU type recorded in every row. L4 only for smoke tests and evaluation, never
  for grid runs. scripts/launch.py refuses a grid run on any other GPU unless the
  run YAML sets allow_gpu.
- Colab = single GPU. Modal = multi-GPU, or FP8 (C3), or C3's matched baseline
  (C1 on H100:1, run ids q05b__c1h100__s{0,1,2}; C3 is compared only against it).
  Nothing else goes to Modal, with one fallback: single-GPU runs may go to Modal
  only if (a) Colab has failed to assign an A100 for 24 hours or the Colab quota
  is exhausted, AND (b) I approve each batch. Fallback runs use Modal A100-80GB
  (not H100), count against a separate $250 cap enforced by
  scripts/modal_budget.py, and each one is logged with its reason in
  OBSERVATIONS.md.
- Never launch on Modal without scripts/modal_budget.py approving the cost.
- Stopping on Modal: use scripts/modal_stop.py --container ta-... (the run resumes
  in a new container) or --app ap-... (the run ends), and in an emergency
  scripts/modal_stop_all.py, which stops every running app of this project. They
  exit non-zero with the reason if a stop is refused or fails; a stop counts only
  when its exit code is 0. The commands behind them work only WITH --yes:
  `modal container stop --yes ta-...` and `modal app stop --yes ap-...`. Without
  --yes Modal asks for confirmation, aborts and stops nothing.
- Never edit results by hand. Figures come only from results/summary.parquet.
- Smoke test (20 steps) before any full run.

## Decision and observation log
- Log every decision in DECISIONS.md and every observation in OBSERVATIONS.md,
  the same session they happen. Append only; never rewrite or delete entries.
- Decision entry: date, title, decision, why, alternatives considered,
  what would make us revisit it, phase ID (P0-P11).
- Observation entry: date, run id(s), what was seen (with numbers and the
  path to the plot or log), possible explanation, follow-up if any.
- Surprises, failed runs, collapses and dead ends are observations too.

## Git: I commit and push, you don't
- Never run git commit, git push, git tag, git rebase or git reset.
  Read-only git (status, diff, log) is fine.
- At the end of each task, give me: the list of changed files, the exact
  git add / git commit / git push commands, and a commit message in the
  format "P<n>: <imperative summary>" with a short body of bullet points.
- Never stage results/raw/, checkpoints, .env files, tokens or credentials.
- Never read, print or edit .env; secrets come only from environment variables.

## When unsure
Stop and ask. Write the question under "Open questions" in DECISIONS.md.