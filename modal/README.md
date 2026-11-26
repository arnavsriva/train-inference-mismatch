# modal/

Modal launch code. Modal is for multi-GPU runs and FP8 (C3) only, and never without
`scripts/modal_budget.py` approving the cost first (see CLAUDE.md). A run that is neither
needs a decision in DECISIONS.md and an entry under `exceptions` in `budget.yaml`
(so far: the 100-step C1 check, D-017).

```
budget.yaml    the total cap, Modal's prices, container size, and the listed exceptions
ledger.jsonl   every approval, launch and settlement, append only
app.py         the Modal app: the pinned stack on NVIDIA's CUDA 13.0 image; runs scripts/launch.py
```

Launch, fetch, settle (from the repo root):

```bash
python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5
python scripts/modal_fetch.py <run_id>
python scripts/modal_budget.py --settle <approval_id> --actual-hours <hours>
python scripts/modal_budget.py --status
```

`modal_launch.py` asks `modal_budget.py` first. The launch is refused if the run does not
belong on Modal, or if its worst case (hourly rate x `--max-hours`, which becomes the
container's timeout) does not fit in what is left of the cap. `app.py` cannot be started
on its own: it needs the approval id the launcher passes it.

Outputs are on the Modal Volume `mismatch-rl` (`results/raw/<run_id>/`, plus model and
dataset caches). Launching the same config again resumes from the latest checkpoint there.

wandb: the key reaches a container only as the Modal secret `wandb` (it must define
`WANDB_API_KEY`). Without that secret the run logs offline on the Volume;
`python scripts/wandb_sync.py <run_id>` uploads it after `modal_fetch.py`.

Do not add an `__init__.py` to this directory: it would shadow the installed `modal`
package whenever the repo root is on `sys.path`. `tests/test_env.py` checks for this.
