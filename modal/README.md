# modal/

Modal launch code. Nothing runs here without `scripts/modal_budget.py` approving the cost
first (see CLAUDE.md). Spending is tracked on two budget lines with separate caps:

- **main** ($130; $30 until D-061): multi-GPU runs, FP8 (C3, H100 only), and runs listed under
  `exceptions` in `budget.yaml` with the decision that allowed them. So far: the 100-step
  C1 check (D-017) and C3's matched baseline, C1 on one H100, `q05b__c1h100__s{0,1,2}`
  (D-019).
- **fallback** ($250, D-020, D-051): single-GPU runs moved from Colab. Allowed only if Colab has
  failed to assign an A100 for 24 hours or its quota is exhausted, and the user has approved
  the batch. Each approved batch is an entry under `fallback.batches` in `budget.yaml` with
  the approval date, the reason, the OBSERVATIONS.md entry that records it, and its run
  ids. Fallback runs use `A100-80GB` only, to keep the hardware the same as the Colab grid.

```
budget.yaml    the caps, the credit and its 85% stop, Modal's prices, container size per GPU, hours per container,
               exceptions and fallback batches
ledger.jsonl   every approval, launch, settlement and bill, append only; each names its budget line
               (the same as a table, one row per launch: results/modal_ledger.csv, written by modal_budget.py)
app.py         the Modal app: the pinned stack on NVIDIA's CUDA 13.0 image; runs scripts/launch.py
```

Launch, then bring the run home (from the repo root):

```bash
python scripts/modal_launch.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5 --max-usd 12
python scripts/modal_sync.py <run_id>
python scripts/modal_budget.py --status
```

`modal_launch.py` asks `modal_budget.py` first. The launch is refused if the run does not
belong on Modal, if the GPU type is not the one its rule allows, if its worst case (hourly
rate x `--max-hours`) is above `--max-usd`, if it does not fit in what is left of its
line's cap, or if it would take what has been committed since the credit was read
($1,900 on 2026-12-19) past 85% of it: the guard then says to stop and ask the user
(D-060, D-061). With `--sec-per-step <measured seconds>` the launch is also estimated,
(steps x seconds + 0.25 h) x the hourly rate, and `--max-usd` is checked against that
estimate instead of the worst case. `app.py` cannot be started on its own: it needs the approval id the launcher
passes it. Inside the container `scripts/launch.py` applies the GPU rule again (D-019): a
grid run starts only on an A100, or on the type its YAML names with `allow_gpu`.

**GPUs.** The GPU type is `--gpu`; the number of GPUs is the run's own
(`trainer.n_gpus_per_node` x `trainer.nnodes` in its resolved config), so a run asks Modal
for `H100`, `H100:2` or `H100:4`. The container's cores and memory are `budget.yaml`'s
amounts per GPU. No model file asks for more than one GPU yet.

**Hours, containers and resuming (D-059).** `--max-hours` is what the launch may use in
all, counted on the wall clock from its first container's start. One container runs for
at most 8 hours (`attempt_hours` in `budget.yaml`; `--attempt-hours` can lower it). Five
minutes before that the run is stopped and Modal starts the same call in a new container,
where `launch.py` resumes from the latest checkpoint. A container that is preempted or
stopped (`modal container stop <id>`) is replaced the same way. A run that fails by itself
is not started again. Launching the same config again by hand also resumes.

**The Volume `mismatch-rl`.**

```
results/raw/<run_id>/     run_meta.json, metrics.jsonl, train.log, histograms/, validation/,
                          val_resumed/, resume_checks.jsonl, hydra/, wandb/, checkpoints/,
                          modal_attempts.jsonl (one start and one end record per container)
approvals/<id>.json       when an approval's first container started; how many have run
hf/, data/                model and dataset caches
```

Checkpoints stay on the Volume: the last two and every 100th step (D-024).

**Cost.** `modal_sync.py` copies the logs back, settles each ended launch with the hours
in `modal_attempts.jsonl`, records what Modal billed for the launch's app (`modal billing
report`), and rebuilds `results/summary.parquet` with `regrade_validation.py` and
`build_summary.py`. Once a launch has a bill, the bill is what counts against the cap, not
hours x rate. Modal reports whole hours only, so run it again a few hours after a run ends.
Launches made before 2026-12-19 have no app id in the ledger; each line carries one
`reconciled` record for them instead (O-057). `modal_budget.py --settle` still settles a
launch by hand. Before a batch, compare the prices in `budget.yaml` with `modal billing
rates`: they changed once already (O-057).

Secrets: a container gets the Modal secrets `wandb` and `huggingface-secret` if the
workspace has them; their values never pass through this repository. wandb: the key
reaches a container only as the Modal secret `wandb` (it must define `WANDB_API_KEY`). Without that secret the run logs offline on the Volume;
`python scripts/wandb_sync.py <run_id>` uploads it after `modal_fetch.py`.

Do not add an `__init__.py` to this directory: it would shadow the installed `modal`
package whenever the repo root is on `sys.path`. `tests/test_env.py` checks for this.
