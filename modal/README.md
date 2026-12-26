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
budget.yaml    the caps, the credit and its 85% stop, Modal's prices, the billed-cost formula, the planned work,
               container size per GPU, hours per container, exceptions and fallback batches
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

**Preflight (D-062).** `modal_launch.py` first runs `scripts/modal_preflight.py` on this
machine, and stops there if a check fails: nothing is recorded, Modal is not called.
`--preflight-only` runs the checks alone. They are: every file `app.py` sends to the image
exists; `ledger.jsonl` is well formed and inside both caps, and `results/modal_ledger.csv`
is that ledger; the run YAML is in `configs/runs/`, named after its run id, and resolves;
the pinned Modal CLI is there; the tests the container will run pass here first, in a
temporary copy of exactly the files the image gets; the budget approves. A check that
needs files of the checkout belongs in the preflight, never in the image: in `tests/`
such a test is marked `repo_files`, and the container's own test run leaves those out. A
test that reaches for such a file without the mark fails in the local copy, before
anything is paid for. The launcher therefore needs `pytest` and `pyyaml` where it runs
(test files that need the GPU stack are left to the container and named in the output).

**Budget.** The launch is refused if the run does not
belong on Modal, if the GPU type is not the one its rule allows, if its worst case is
above `--max-usd`, if it does not fit in what is left of its
line's cap, or if it would take the project's spend to date (every row of the ledger,
both lines) past 85% of the $1,900 of Modal credit: the guard then says to stop and ask
the user (D-060, D-061, D-068). Every cost is an estimate of what Modal will bill (D-062):

    billed = $0.20 a launch + 1.12 x GPU-hours x the GPU's price ($4.29 an H100-hour)

fitted to Modal's bills for three launches and rounded up (`billed_cost` in
`budget.yaml`; `modal_budget.py --fit-billed H100` prints the fit and how each bill
compares). The worst case is the formula at `--max-hours`. With `--sec-per-step <measured
seconds>` the launch is also estimated, the formula at (steps x seconds + 0.25 h), and
`--max-usd` is checked against that estimate instead of the worst case.
`modal_budget.py --projection` costs the planned work (`plan` in `budget.yaml`) the same
way. Under the table it prints the spend to date (every row of the ledger, on both
lines), the remaining plan, and their total as a share of the credit, against the 85%
line and against the credit itself; then the same without the rows the playbook cuts
first, for information. Every launch has its own bill in the ledger: for a launch
made before app ids were recorded, `modal_budget.py --identify <approval> <app> --how ...
--billed <usd>` ties it to its app, and `--withdraw-reconciliation <line>` then takes the
line's lump-sum reconciliation back out (D-067). A plan row names its runs (`run_ids`); a run the ledger has as
finished leaves the remaining plan, so no run is counted twice (D-065). Evaluation has no
row yet: since D-082 the P8 evaluations run on Modal as jobs on the fallback line
(`python scripts/modal_launch.py --eval-job <job> --gpu A100-80GB --max-hours H --max-usd D`;
jobs in `configs/eval_jobs.yaml`; the container runs `scripts/eval_ckpt.py --job <job>` on
the mounted Volume; `python scripts/modal_sync.py <job> --no-summary` settles and bills the
launch, `python scripts/modal_sync.py --evals` brings the records home and rebuilds
`results/evals.parquet`). `app.py` cannot be started on its own: it needs the approval id the launcher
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
stopped (`python scripts/modal_stop.py --container ta-...`) is replaced the same way. A run that fails by itself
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

**The stop rule (D-076, D-084).** A run stops itself: its container applies the rule (a
NaN in the reward or a mismatch metric, or reward under half its peak for 50 steps in a
row) to the run's own `metrics.jsonl` once a minute. A run that meets it is stopped in the
container, keeps everything it wrote, ends with the reason `stop_rule` in
`modal_attempts.jsonl` and is not started again. `python scripts/stop_rule.py <run_id>
--fetch` applies the same rule from this machine: a second look, not the guard.

**Stopping (D-062).** Use the scripts: they pass `--yes`, check that what they stopped is
gone, and exit non-zero with the reason otherwise.

```bash
python scripts/modal_stop.py --container ta-...   # one container; Modal reruns its call and the run resumes
python scripts/modal_stop.py --app ap-...         # one app, for good
python scripts/modal_stop_all.py [--dry-run]      # emergency: every running app named mismatch-rl
```

The Modal commands behind them are `modal container stop --yes ta-...` and `modal app stop
--yes ap-...`. `--yes` is required: without it Modal asks for confirmation and, with no
terminal, aborts with exit code 1 and stops nothing (O-058). Ids come from `modal
container list`, `modal app list` or the `started` records of `ledger.jsonl`. Apps of
other projects in the workspace are never touched. After an app is stopped its launch has
no final record: settle it with `python scripts/modal_sync.py <run_id> --settle-unfinished`.

**Cost.** `modal_sync.py` copies the logs back, settles each ended launch with the hours
in `modal_attempts.jsonl`, records what Modal billed for the launch's app (`modal billing
report`), and rebuilds `results/summary.parquet` with `regrade_validation.py` and
`build_summary.py`. A settled launch holds the formula's estimate for the hours it used
(`estimated_usd`); once it has a bill, the bill is what counts against the cap. The
ledger and its table keep both (`estimated_billed_usd`, `billed_usd`). Modal reports whole hours only, so run it again a few hours after a run ends.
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
