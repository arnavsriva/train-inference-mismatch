# modal/

Modal launch code. Nothing runs here without `scripts/modal_budget.py` approving the cost
first (see CLAUDE.md). Spending is tracked on two budget lines with separate caps:

- **main** ($30, D-017): multi-GPU runs, FP8 (C3, H100 only), and runs listed under
  `exceptions` in `budget.yaml` with the decision that allowed them. So far: the 100-step
  C1 check (D-017) and C3's matched baseline, C1 on one H100, `q05b__c1h100__s{0,1,2}`
  (D-019).
- **fallback** ($150, D-020): single-GPU runs moved from Colab. Allowed only if Colab has
  failed to assign an A100 for 24 hours or its quota is exhausted, and the user has approved
  the batch. Each approved batch is an entry under `fallback.batches` in `budget.yaml` with
  the approval date, the reason, the OBSERVATIONS.md entry that records it, and its run
  ids. Fallback runs use `A100-80GB` only, to keep the hardware the same as the Colab grid.

```
budget.yaml    the caps, Modal's prices, container size, exceptions and fallback batches
ledger.jsonl   every approval, launch and settlement, append only; each names its budget line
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
belong on Modal, if the GPU type is not the one its rule allows, or if its worst case
(hourly rate x `--max-hours`, which becomes the container's timeout) does not fit in what is
left of its line's cap. `app.py` cannot be started on its own: it needs the approval id the
launcher passes it. Inside the container `scripts/launch.py` applies the GPU rule again
(D-019): a grid run starts only on an A100, or on the type its YAML names with `allow_gpu`.

Outputs are on the Modal Volume `mismatch-rl` (`results/raw/<run_id>/`, plus model and
dataset caches). Launching the same config again resumes from the latest checkpoint there.

wandb: the key reaches a container only as the Modal secret `wandb` (it must define
`WANDB_API_KEY`). Without that secret the run logs offline on the Volume;
`python scripts/wandb_sync.py <run_id>` uploads it after `modal_fetch.py`.

Do not add an `__init__.py` to this directory: it would shadow the installed `modal`
package whenever the repo root is on `sys.path`. `tests/test_env.py` checks for this.
