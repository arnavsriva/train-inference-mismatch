#!/usr/bin/env python
"""Approve or refuse the cost of a Modal launch. Nothing launches on Modal without this.

    python scripts/modal_budget.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5 [--max-usd 12] [--sec-per-step 22]
    python scripts/modal_budget.py --status
    python scripts/modal_budget.py --settle <approval_id> --actual-hours 1.2

A launch is approved only if all of these hold (rules and prices: modal/budget.yaml):
  1. the run belongs on Modal. Main line: multi-GPU, or FP8 (condition C3, H100 only), or
     listed as an exception with the decision that allowed it. Fallback line: a single-GPU
     run in a batch the user approved because Colab could not supply an A100; the batch must
     name its reason and the OBSERVATIONS.md entry that records it, and the GPU must be the
     fallback GPU, A100-80GB (DECISIONS.md D-020). Nothing else goes to Modal (CLAUDE.md);
  2. the GPU type has a price in modal/budget.yaml;
  3. its worst case, hourly rate x --max-hours, fits in what is left of its line's cap
     (the two lines have separate caps), and in --max-usd if that is given. With
     --sec-per-step, a measured speed, the launch is also estimated: (the run's steps x
     seconds per step + overhead) x hourly rate; --max-usd is then checked against that
     estimate, and a launch whose estimate does not fit in --max-hours is refused;
  4. it does not take what has been committed since the credit was last read past 85% of
     that credit (modal/budget.yaml `credit`): the playbook's stop-and-ask line.
     --max-hours is
     the whole launch's allowance: a container runs for at most `attempt_hours` (8) of it,
     and the run is resumed in a new container until it ends or the hours are used
     (modal/app.py; DECISIONS.md D-059).

Without --record this only reports. With --record an approval is appended to
modal/ledger.jsonl and its id printed; modal/app.py refuses to start without a fresh,
unused approval id. The ledger is append only, and every record in it names its budget
line (records from before the fallback line existed belong to the main line). After a run,
--settle replaces its worst case with the hours it actually ran, which frees the difference;
scripts/modal_sync.py does that from the run's own attempt records and then records what
Modal billed for the launch's app, which is the cost that counts from then on.

Ledger events: approved, launched (the approval was claimed), started (the Modal app and
function call ids), settled (hours x the approval's rate), billed (Modal's bill for the
app), reconciled (a budget line's difference between Modal's bill and the ledger, for
launches made before app ids were recorded). results/modal_ledger.csv is the same ledger
as a table, one row per launch, rewritten from the JSON lines whenever they change.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml  # noqa: E402

from mismatch_rl import runconfig  # noqa: E402

BUDGET_FILE = REPO_ROOT / "modal" / "budget.yaml"
LEDGER_FILE = REPO_ROOT / "modal" / "ledger.jsonl"
REPO_LEDGER_FILE = LEDGER_FILE  # the table below is written for this ledger only, never for a test's
CSV_FILE = REPO_ROOT / "results" / "modal_ledger.csv"
CSV_COLUMNS = [
    "approval_id", "run_id", "budget_line", "gpu", "n_gpus", "approved_utc", "max_hours", "hourly_usd", "worst_case_usd",
    "max_usd", "estimate_usd", "app_id", "containers", "ended", "actual_hours", "hours_x_rate_usd", "billed_usd",
    "cost_usd", "cost_source",
]  # fmt: skip
OBSERVATIONS_FILE = REPO_ROOT / "OBSERVATIONS.md"
APPROVAL_VALID_MINUTES = 60
MAIN, FALLBACK = "main", "fallback"
# D-020, condition (a). The third is not condition (a): it records that the user waived it
# for that batch, in their own words, with a decision entry (first used in D-027).
FALLBACK_REASONS = ("colab_no_a100_24h", "colab_quota_exhausted", "user_waived_24h_rule")
FP8_GPU = "H100"  # C3 needs Hopper (CLAUDE.md)
ATTEMPT_HOURS = 8.0  # one container runs for at most this long (budget.yaml can lower it)
MAX_ATTEMPTS = 10  # a launch whose hours need more containers than this is refused
ATTEMPT_MARGIN_SECONDS = 300  # a run is stopped this long before its container's timeout
# How an attempt ended (modal/app.py). After the first group nothing more will run.
ATTEMPT_FINAL = ("finished", "failed", "tests_failed", "approval_hours_used", "no_hours_left")
ATTEMPT_RESUMES = ("attempt_limit", "interrupted")


class BudgetRefused(Exception):
    pass


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def load_budget(path: Path | None = None) -> dict:
    return yaml.safe_load((path or BUDGET_FILE).read_text())


def read_ledger(path: Path | None = None) -> list[dict]:
    path = path or LEDGER_FILE  # looked up at call time, so tests can point it elsewhere
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_ledger(record: dict, path: Path | None = None) -> None:
    path = path or LEDGER_FILE
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    if path == REPO_LEDGER_FILE:
        write_csv()


def ledger_rows(ledger: list[dict]) -> list[dict]:
    """The ledger as a table: one row per launch, then one per reconciliation of a line."""
    rows = []
    for a in (r for r in ledger if r["event"] == "approved"):
        events = [r for r in ledger if r.get("approval_id") == a["approval_id"]]
        settled = next((r for r in events if r["event"] == "settled"), {})
        billed = [r for r in events if r["event"] == "billed"]
        usd, source = cost_of(a, ledger)
        rows.append({
            "approval_id": a["approval_id"], "run_id": a["run_id"], "budget_line": line_of(a), "gpu": a["gpu"],
            "n_gpus": a.get("n_gpus", 1), "approved_utc": a["time_utc"], "max_hours": a["max_hours"],
            "hourly_usd": a["hourly_usd"], "worst_case_usd": a["worst_case_usd"], "max_usd": a.get("max_usd"),
            "estimate_usd": a.get("estimate_usd"), "app_id": app_of(a["approval_id"], ledger),
            "containers": settled.get("attempts"), "ended": settled.get("ended"), "actual_hours": settled.get("actual_hours"),
            "hours_x_rate_usd": settled.get("actual_usd"), "billed_usd": billed[-1]["billed_usd"] if billed else None,
            "cost_usd": usd, "cost_source": source,
        })  # fmt: skip
    for r in (r for r in ledger if r["event"] == "reconciled"):
        rows.append({
            "run_id": f"(Modal's bill for {r['approvals']} launches without an app id, through {r['through']})",
            "budget_line": line_of(r), "approved_utc": r["time_utc"], "hours_x_rate_usd": r["ledger_usd"],
            "billed_usd": r["modal_billed_usd"], "cost_usd": r["adjustment_usd"], "cost_source": "reconciled",
        })  # fmt: skip
    return rows


def write_csv(path: Path | None = None) -> Path:
    """Rewrite results/modal_ledger.csv from the JSON lines. Never edited by hand."""
    path = path or CSV_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger_rows(read_ledger(REPO_LEDGER_FILE)))
    return path


def container_size(budget: dict, n_gpus: int = 1) -> tuple[int, int]:
    """CPU cores and GiB of memory a container asks for: budget.yaml's amounts, per GPU."""
    resources = budget["resources"]
    return resources["cpu_cores"] * n_gpus, resources["memory_gib"] * n_gpus


def hourly_rate(budget: dict, gpu: str, n_gpus: int = 1) -> float:
    rates = budget["rates"]
    if gpu not in rates["gpu_per_second"]:
        raise BudgetRefused(f"no price for GPU {gpu!r} in modal/budget.yaml (known: {sorted(rates['gpu_per_second'])})")
    cpu_cores, memory_gib = container_size(budget, n_gpus)
    per_second = (
        rates["gpu_per_second"][gpu] * n_gpus
        + rates["cpu_core_per_second"] * cpu_cores
        + rates["memory_gib_per_second"] * memory_gib
    )
    return per_second * 3600


def line_of(record: dict) -> str:
    """The budget line of a ledger record. Records written before D-020 have none: main."""
    return record.get("budget_line", MAIN)


def line_cap(budget: dict, line: str) -> float:
    return budget["total_cap_usd"] if line == MAIN else (budget.get("fallback") or {}).get("cap_usd", 0.0)


def cost_of(approval: dict, ledger: list[dict]) -> tuple[float, str]:
    """What one approval counts for, and why: Modal's bill for its app if that is recorded
    and the launch is settled, else hours x rate if settled, else its worst case."""
    events = [r for r in ledger if r.get("approval_id") == approval["approval_id"]]
    settled = next((r for r in events if r["event"] == "settled"), None)
    billed = [r for r in events if r["event"] == "billed"]
    if settled and billed:
        return billed[-1]["billed_usd"], "billed"
    if settled:
        return settled["actual_usd"], "settled"
    return approval["worst_case_usd"], "worst case"


def reconciled(ledger: list[dict], line: str = MAIN) -> float:
    """USD added to a line because Modal billed more (or less) than the ledger had recorded."""
    return sum(r["adjustment_usd"] for r in ledger if r["event"] == "reconciled" and line_of(r) == line)


def spent_since(ledger: list[dict], as_of_utc: str) -> float:
    """USD committed on both lines by launches approved, and reconciliations made, since `as_of_utc`."""
    since = dt.datetime.fromisoformat(as_of_utc)
    recent = lambda r: dt.datetime.fromisoformat(r["time_utc"]) >= since  # noqa: E731
    launches = sum(cost_of(r, ledger)[0] for r in ledger if r["event"] == "approved" and recent(r))
    return launches + sum(r["adjustment_usd"] for r in ledger if r["event"] == "reconciled" and recent(r))


def credit_stop(budget: dict) -> tuple[float, str] | None:
    """The spend, since the credit was read, at which to stop and ask; None if no credit is recorded."""
    credit = budget.get("credit")
    if not credit:
        return None
    return credit["remaining_usd"] * credit["stop_fraction"], credit["as_of_utc"]


def committed(ledger: list[dict], line: str = MAIN) -> float:
    """USD already committed on one budget line: each approval's cost (see cost_of), plus
    the line's reconciliation with Modal's bill."""
    approved = (r for r in ledger if r["event"] == "approved" and line_of(r) == line)
    return sum(cost_of(r, ledger)[0] for r in approved) + reconciled(ledger, line)


def observation_logged(observation_id: str) -> bool:
    """True if OBSERVATIONS.md has an entry with this id (a heading `## O-018 ...`)."""
    if not OBSERVATIONS_FILE.exists():
        return False
    return re.search(rf"^## {re.escape(observation_id)}\b", OBSERVATIONS_FILE.read_text(), flags=re.M) is not None


def fallback_reason(run_id: str, gpu: str, budget: dict) -> str | None:
    """Why this run may use the fallback line, or None if no approved batch lists it.

    Raises BudgetRefused if a batch lists it but a condition of D-020 is not met.
    """
    fallback = budget.get("fallback") or {}
    batch = next((b for b in fallback.get("batches") or [] if run_id in (b.get("runs") or [])), None)
    if batch is None:
        return None
    name = batch.get("id", "?")
    if not batch.get("approved_on"):
        raise BudgetRefused(f"fallback batch {name} has no approved_on: the user approves each batch (D-020)")
    if batch.get("reason") not in FALLBACK_REASONS:
        raise BudgetRefused(f"fallback batch {name}: reason must be one of {list(FALLBACK_REASONS)}, got {batch.get('reason')!r}")
    if batch["reason"] == "user_waived_24h_rule" and not batch.get("decision"):
        raise BudgetRefused(f"fallback batch {name}: a waived 24-hour rule needs the decision entry that records it")
    observation = batch.get("observation")
    if not observation or not observation_logged(observation):
        raise BudgetRefused(
            f"fallback batch {name}: every fallback run and its reason is logged in OBSERVATIONS.md first (D-020); "
            f"no entry {observation!r} found there"
        )
    if gpu != fallback.get("gpu"):
        raise BudgetRefused(
            f"fallback runs use {fallback.get('gpu')} to keep the hardware the same as the Colab grid (D-020), not {gpu}"
        )
    return (
        f"fallback batch {name}, approved by the user on {batch['approved_on']}: {batch['reason']} "
        f"(OBSERVATIONS.md {observation}, DECISIONS.md {batch.get('decision') or fallback.get('decision', 'D-020')})"
    )


def belongs_on_modal(resolved: dict, budget: dict, gpu: str) -> tuple[str, str]:
    """Why this run may go to Modal, and on which budget line. Raises BudgetRefused if it may not."""
    verl, run_id = resolved["verl"], resolved["run"]["run_id"]
    n_gpus = int(verl.get("trainer.n_gpus_per_node", 1)) * int(verl.get("trainer.nnodes", 1))
    if n_gpus > 1:
        return f"multi-GPU ({n_gpus} GPUs)", MAIN
    if resolved["condition"].get("id") == "C3":
        if gpu != FP8_GPU:
            raise BudgetRefused(f"{run_id} is condition C3 (FP8 rollouts), which runs on {FP8_GPU} only, not {gpu}")
        return "FP8 rollouts (condition C3)", MAIN
    if entry := (budget.get("exceptions") or {}).get(run_id):
        decision, only_gpu = (entry.get("decision"), entry.get("gpu")) if isinstance(entry, dict) else (entry, None)
        if only_gpu and gpu != only_gpu:
            raise BudgetRefused(f"{run_id} is allowed on Modal by DECISIONS.md {decision} on {only_gpu} only, not {gpu}")
        return f"exception allowed by DECISIONS.md {decision}", MAIN
    if reason := fallback_reason(run_id, gpu, budget):
        return reason, FALLBACK
    raise BudgetRefused(
        f"{run_id} is single-GPU and not FP8: CLAUDE.md sends it to Colab. It may go to Modal only as a "
        "fallback: Colab has failed to assign an A100 for 24 hours or its quota is exhausted, the user has "
        "approved the batch, and the batch is listed under `fallback.batches` in modal/budget.yaml (D-020)."
    )


def evaluate(
    run_path: Path,
    gpu: str,
    max_hours: float,
    budget: dict | None = None,
    ledger: list[dict] | None = None,
    max_usd: float | None = None,
    attempt_hours: float | None = None,
    sec_per_step: float | None = None,
) -> dict:
    """The approval record for this launch. Raises BudgetRefused with the reason if it is refused."""
    budget = load_budget() if budget is None else budget
    ledger = read_ledger() if ledger is None else ledger
    resolved = runconfig.resolve(run_path)
    if not 0 < max_hours <= 24:
        raise BudgetRefused(f"--max-hours must be between 0 and 24, got {max_hours}")
    longest = float(budget.get("attempt_hours", ATTEMPT_HOURS))
    attempt_hours = longest if attempt_hours is None else attempt_hours
    if not 0 < attempt_hours <= longest:
        raise BudgetRefused(f"--attempt-hours must be between 0 and {longest:g} (modal/budget.yaml), got {attempt_hours}")
    if attempts_needed(max_hours, attempt_hours) > MAX_ATTEMPTS:
        raise BudgetRefused(
            f"{max_hours} h in containers of {attempt_hours:g} h is {attempts_needed(max_hours, attempt_hours)} "
            f"containers; the limit is {MAX_ATTEMPTS}"
        )
    reason, line = belongs_on_modal(resolved, budget, gpu)
    n_gpus = int(resolved["verl"].get("trainer.n_gpus_per_node", 1)) * int(resolved["verl"].get("trainer.nnodes", 1))
    rate = hourly_rate(budget, gpu, n_gpus)
    cpu_cores, memory_gib = container_size(budget, n_gpus)
    worst_case = rate * max_hours
    estimate_hours = estimate = None
    if sec_per_step is not None:
        # From a measured speed: the run's steps, plus what a run spends outside them.
        if sec_per_step <= 0:
            raise BudgetRefused(f"--sec-per-step must be positive, got {sec_per_step}")
        steps = int(resolved["run"]["total_steps"])
        estimate_hours = steps * sec_per_step / 3600 + float(budget.get("overhead_hours", 0.0))
        estimate = estimate_hours * rate
        if estimate_hours > max_hours + 1e-9:
            raise BudgetRefused(
                f"{steps} steps at {sec_per_step:g} s a step is an estimated {estimate_hours:.2f} h "
                f"(${estimate:.2f}); it does not fit in --max-hours {max_hours}"
            )
        if max_usd is not None and estimate > max_usd + 1e-9:
            raise BudgetRefused(
                f"estimated ${estimate:.2f} ({steps} steps x {sec_per_step:g} s + overhead = {estimate_hours:.2f} h "
                f"x ${rate:.2f}/h) is above --max-usd ${max_usd:.2f}"
            )
    elif max_usd is not None and worst_case > max_usd + 1e-9:
        raise BudgetRefused(
            f"worst case ${worst_case:.2f} ({max_hours} h x ${rate:.2f}/h) is above --max-usd ${max_usd:.2f}; "
            f"${max_usd:.2f} buys {max_usd / rate:.2f} h on {n_gpus} x {gpu}"
        )
    cap, already = line_cap(budget, line), committed(ledger, line)
    remaining = cap - already
    if worst_case > remaining + 1e-9:
        raise BudgetRefused(
            f"worst case ${worst_case:.2f} ({max_hours} h x ${rate:.2f}/h) exceeds what is left of the "
            f"${cap:.2f} {line} cap: ${remaining:.2f} (${already:.2f} already committed)"
        )
    stop = credit_stop(budget)
    credit_spent = spent_since(ledger, stop[1]) if stop else None
    if stop and credit_spent + worst_case > stop[0] + 1e-9:
        raise BudgetRefused(
            f"stop and ask the user: ${credit_spent:.2f} committed since {stop[1][:10]} plus this launch's worst case "
            f"${worst_case:.2f} passes ${stop[0]:.2f}, {budget['credit']['stop_fraction']:.0%} of the "
            f"${budget['credit']['remaining_usd']:.2f} of Modal credit that was left then (playbook, D-060)"
        )
    return {
        "event": "approved",
        "approval_id": uuid.uuid4().hex[:12],
        "time_utc": now().isoformat(timespec="seconds"),
        "run_id": resolved["run"]["run_id"],
        "config": str(Path(run_path).resolve().relative_to(REPO_ROOT)),
        "config_hash": resolved["config_hash"],
        "allowed_because": reason,
        "budget_line": line,
        "gpu": gpu,
        "n_gpus": n_gpus,
        "cpu_cores": cpu_cores,
        "memory_gib": memory_gib,
        "max_hours": max_hours,
        "attempt_hours": attempt_hours,
        "max_usd": max_usd,
        "sec_per_step": sec_per_step,
        "estimate_hours": None if estimate_hours is None else round(estimate_hours, 3),
        "estimate_usd": None if estimate is None else round(estimate, 2),
        "credit_spent_before_usd": None if credit_spent is None else round(credit_spent, 2),
        "credit_stop_usd": stop[0] if stop else None,
        "hourly_usd": round(rate, 4),
        "worst_case_usd": round(worst_case, 2),
        "committed_before_usd": round(already, 2),  # on this budget line
        "cap_usd": cap,  # of this budget line
        "prices_read_on": budget["rates"]["read_on"],
    }


def approve(
    run_path: Path,
    gpu: str,
    max_hours: float,
    max_usd: float | None = None,
    attempt_hours: float | None = None,
    sec_per_step: float | None = None,
) -> dict:
    """Evaluate and, if approved, record it in the ledger."""
    record = evaluate(run_path, gpu, max_hours, max_usd=max_usd, attempt_hours=attempt_hours, sec_per_step=sec_per_step)
    append_ledger(record)
    return record


# ---- One launch, several containers (DECISIONS.md D-059) -------------------------------
# A container runs for at most `attempt_hours`. When that is reached modal/app.py stops
# the run and Modal starts the same call again in a new container, where the run resumes
# from its latest checkpoint. The approval's --max-hours counts from the first container's
# start, on the wall clock, so it bounds what all of them together can cost.


def attempts_needed(max_hours: float, attempt_hours: float) -> int:
    return max(1, math.ceil(max_hours / attempt_hours - 1e-9))


def container_timeout_seconds(max_hours: float, attempt_hours: float) -> int:
    """Modal's own timeout for one container: the backstop if the run cannot be stopped from inside."""
    return int(round(min(max_hours, attempt_hours) * 3600))


def attempt_plan(max_hours: float, attempt_hours: float, first_start: dt.datetime, now: dt.datetime) -> dict:
    """How long the attempt starting `now` may run.

    `run_seconds`: until it is stopped from inside (0: do not start). `ends_the_approval`:
    stopping it then leaves nothing of the approved hours, so it will not be resumed.
    """
    left = max_hours * 3600 - (now - first_start).total_seconds()
    container = attempt_hours * 3600 - ATTEMPT_MARGIN_SECONDS
    ends = left <= container
    seconds = max(0.0, left - 60 if ends else container)  # a minute to save state before the hours end
    return {"seconds_left": left, "run_seconds": seconds, "ends_the_approval": ends}


def attempts_summary(records: list[dict], approval_id: str) -> dict | None:
    """What a run's modal_attempts.jsonl says about one approval; None if it has no record of it.

    `hours` is the wall clock from the first attempt's start to the last record: an upper
    bound on what was billed, since containers follow each other with a short gap.
    `ended` is how the last attempt ended, None if its end was not recorded (still
    running, or the container was killed before it could write).
    """
    mine = [r for r in records if r.get("approval_id") == approval_id]
    if not mine:
        return None
    times = [dt.datetime.fromisoformat(r["time_utc"]) for r in mine]
    last = mine[-1]
    return {
        "attempts": max(r["attempt"] for r in mine),
        "hours": (max(times) - min(times)).total_seconds() / 3600,
        "ended": last.get("reason") if last["event"] == "end" else None,
        "exit_code": last.get("exit_code") if last["event"] == "end" else None,
    }


def claim(approval_id: str) -> dict:
    """Use an approval for a launch: it must exist, be fresh and not have been used. Records the launch."""
    ledger = read_ledger()
    approvals = {r["approval_id"]: r for r in ledger if r["event"] == "approved"}
    if approval_id not in approvals:
        raise BudgetRefused(f"no approval {approval_id!r} in modal/ledger.jsonl; run scripts/modal_budget.py --record first")
    if any(r["event"] in ("launched", "settled") and r["approval_id"] == approval_id for r in ledger):
        raise BudgetRefused(f"approval {approval_id} has already been used; each launch needs its own")
    record = approvals[approval_id]
    age = (now() - dt.datetime.fromisoformat(record["time_utc"])).total_seconds() / 60
    if age > APPROVAL_VALID_MINUTES:
        raise BudgetRefused(f"approval {approval_id} is {age:.0f} minutes old (limit {APPROVAL_VALID_MINUTES}); get a new one")
    append_ledger({"event": "launched", "approval_id": approval_id, "time_utc": now().isoformat(timespec="seconds")})
    return record


def record_started(approval_id: str, app_id: str | None, function_call_id: str | None) -> dict:
    """Tie an approval to the Modal app that runs it, so that Modal's bill can be read for it."""
    record = {
        "event": "started",
        "approval_id": approval_id,
        "time_utc": now().isoformat(timespec="seconds"),
        "app_id": app_id,
        "function_call_id": function_call_id,
    }
    append_ledger(record)
    return record


def app_of(approval_id: str, ledger: list[dict]) -> str | None:
    return next((r.get("app_id") for r in ledger if r["event"] == "started" and r["approval_id"] == approval_id), None)


def record_billed(approval_id: str, billed_usd: float, ledger: list[dict] | None = None, confirm: bool = False) -> dict | None:
    """Record what Modal billed for an approval's app. Nothing is written if the latest record
    says the same, unless `confirm`: a re-read made once the bill is complete is recorded
    even when it changes nothing, so that the launch is known to be closed."""
    ledger = read_ledger() if ledger is None else ledger
    app_id = app_of(approval_id, ledger)
    if app_id is None:
        raise BudgetRefused(f"approval {approval_id} has no Modal app id in the ledger; its bill cannot be read")
    previous = [r for r in ledger if r["event"] == "billed" and r["approval_id"] == approval_id]
    billed_usd = round(billed_usd, 2)
    if previous and previous[-1]["billed_usd"] == billed_usd and not confirm:
        return None
    record = {
        "event": "billed",
        "approval_id": approval_id,
        "time_utc": now().isoformat(timespec="seconds"),
        "app_id": app_id,
        "billed_usd": billed_usd,  # from `modal billing report`, summed over the app
    }
    append_ledger(record)
    return record


def reconcile(line: str, modal_billed_usd: float, through: str, note: str) -> dict:
    """Bring a budget line up to Modal's bill for the launches that have no app id.

    `modal_billed_usd` is Modal's bill, up to `through`, for the apps of this line's
    approvals that are settled and have no `billed` record. The difference from what the
    ledger holds for them is recorded and counts against the line from then on.
    """
    if line not in (MAIN, FALLBACK):
        raise BudgetRefused(f"unknown budget line {line!r}")
    ledger = read_ledger()
    if any(r["event"] == "reconciled" and line_of(r) == line and r["through"] >= through for r in ledger):
        raise BudgetRefused(f"the {line} line is already reconciled through {through} or later")
    settled = {r["approval_id"]: r for r in ledger if r["event"] == "settled"}
    covered = [
        r
        for r in ledger
        if r["event"] == "approved"
        and line_of(r) == line
        and r["approval_id"] in settled
        and app_of(r["approval_id"], ledger) is None
        and r["time_utc"][:10] <= through
    ]
    ledger_usd = sum(settled[r["approval_id"]]["actual_usd"] for r in covered) + reconciled(ledger, line)
    record = {
        "event": "reconciled",
        "budget_line": line,
        "time_utc": now().isoformat(timespec="seconds"),
        "through": through,
        "approvals": len(covered),
        "modal_billed_usd": round(modal_billed_usd, 2),
        "ledger_usd": round(ledger_usd, 2),
        "adjustment_usd": round(modal_billed_usd - ledger_usd, 2),
        "note": note,
    }
    append_ledger(record)
    return record


def settle(approval_id: str, actual_hours: float, **details) -> dict:
    ledger = read_ledger()
    approvals = {r["approval_id"]: r for r in ledger if r["event"] == "approved"}
    if approval_id not in approvals:
        raise BudgetRefused(f"no approval {approval_id!r} in modal/ledger.jsonl")
    if any(r["event"] == "settled" and r["approval_id"] == approval_id for r in ledger):
        raise BudgetRefused(f"approval {approval_id} is already settled")
    approval = approvals[approval_id]
    record = {
        "event": "settled",
        "approval_id": approval_id,
        "time_utc": now().isoformat(timespec="seconds"),
        "actual_hours": actual_hours,
        # Computed from the approval's hourly rate. Modal's bill is the authority: once a
        # `billed` record exists for this approval, that is what counts (cost_of).
        "actual_usd": round(approval["hourly_usd"] * actual_hours, 2),
        **details,
    }
    append_ledger(record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, help="a YAML in configs/runs/")
    parser.add_argument("--gpu", help="Modal GPU type, e.g. L4, A100-40GB, H100")
    parser.add_argument("--max-hours", type=float, help="hours the launch may use in all; the worst case counts against the cap")
    parser.add_argument("--max-usd", type=float, help="refuse the launch if its cost (the estimate with --sec-per-step, else the worst case) is above this many dollars")
    parser.add_argument("--sec-per-step", type=float, help="measured seconds per training step; the launch is then estimated from the run's steps")
    parser.add_argument("--write-csv", action="store_true", help="rewrite results/modal_ledger.csv from the ledger")
    parser.add_argument("--attempt-hours", type=float, help=f"hours per container before the run is resumed in a new one (default and limit: {ATTEMPT_HOURS:g})")
    parser.add_argument("--record", action="store_true", help="record the approval and print its id")
    parser.add_argument("--status", action="store_true", help="show the cap and what is committed")
    parser.add_argument("--settle", metavar="APPROVAL_ID", help="replace an approval's worst case with actual hours")
    parser.add_argument("--actual-hours", type=float)
    parser.add_argument("--reconcile", metavar="LINE", help="record the difference between Modal's bill and a budget line's ledger")
    parser.add_argument("--modal-billed", type=float, help="with --reconcile: Modal's bill for that line's launches without an app id")
    parser.add_argument("--through", help="with --reconcile: the last day (YYYY-MM-DD) the bill covers")
    parser.add_argument("--note", default="", help="with --reconcile: where the figure comes from")
    args = parser.parse_args()

    try:
        if args.write_csv:
            print(f"wrote {write_csv().relative_to(REPO_ROOT)}")
            return 0
        if args.status:
            budget, ledger = load_budget(), read_ledger()
            if stop := credit_stop(budget):
                used = spent_since(ledger, stop[1])
                print(
                    f"credit   ${budget['credit']['remaining_usd']:.2f} left on {stop[1][:10]} | committed since ${used:.2f} | "
                    f"stop and ask at ${stop[0]:.2f} | ${stop[0] - used:.2f} to go"
                )
            settled = {r["approval_id"]: r for r in ledger if r["event"] == "settled"}
            for line in (MAIN, FALLBACK):
                cap, used = line_cap(budget, line), committed(ledger, line)
                print(f"{line:<8} cap ${cap:.2f} | committed ${used:.2f} | left ${cap - used:.2f}")
                for r in (r for r in ledger if r["event"] == "approved" and line_of(r) == line):
                    s, (usd, source) = settled.get(r["approval_id"]), cost_of(r, ledger)
                    if source == "billed":
                        cost = f"billed by Modal ${usd:.2f} ({s['actual_hours']} h; hours x rate ${s['actual_usd']:.2f})"
                    elif source == "settled":
                        cost = f"actual ${usd:.2f} ({s['actual_hours']} h x rate)"
                    else:
                        cost = f"worst case ${usd:.2f} (not settled)"
                    gpus = r["gpu"] if r.get("n_gpus", 1) == 1 else f"{r['gpu']}:{r['n_gpus']}"
                    print(f"  {r['approval_id']}  {r['time_utc']}  {r['run_id']}  {gpus}  {cost}")
                for r in (r for r in ledger if r["event"] == "reconciled" and line_of(r) == line):
                    print(
                        f"  reconciled through {r['through']}: Modal billed ${r['modal_billed_usd']:.2f} for {r['approvals']} "
                        f"launches the ledger had at ${r['ledger_usd']:.2f}; adjustment ${r['adjustment_usd']:+.2f}"
                    )
            return 0
        if args.reconcile:
            if args.modal_billed is None or not args.through:
                parser.error("--reconcile needs --modal-billed and --through")
            record = reconcile(args.reconcile, args.modal_billed, args.through, args.note)
            print(
                f"reconciled the {record['budget_line']} line through {record['through']}: Modal ${record['modal_billed_usd']:.2f}, "
                f"ledger ${record['ledger_usd']:.2f}, adjustment ${record['adjustment_usd']:+.2f}"
            )
            return 0
        if args.settle:
            if args.actual_hours is None:
                parser.error("--settle needs --actual-hours")
            record = settle(args.settle, args.actual_hours)
            print(f"settled {record['approval_id']}: {record['actual_hours']} h, ${record['actual_usd']:.2f}")
            return 0
        if not (args.config and args.gpu and args.max_hours):
            parser.error("--config, --gpu and --max-hours are required")
        check = approve if args.record else evaluate
        record = check(
            args.config, args.gpu, args.max_hours, max_usd=args.max_usd, attempt_hours=args.attempt_hours, sec_per_step=args.sec_per_step
        )
    except BudgetRefused as e:
        print(f"REFUSED: {e}")
        return 1

    print(f"APPROVED{'' if args.record else ' (not recorded; add --record to launch)'}: {record['run_id']} on {record['n_gpus']} x {record['gpu']}")
    print(f"  allowed on Modal because: {record['allowed_because']}")
    print(f"  rate ${record['hourly_usd']:.2f}/h, at most {record['max_hours']} h in containers of {record['attempt_hours']:g} h, worst case ${record['worst_case_usd']:.2f}")
    if record["estimate_usd"] is not None:
        print(f"  estimate from {record['sec_per_step']:g} s a step: {record['estimate_hours']:.2f} h, ${record['estimate_usd']:.2f}")
    if record["max_usd"] is not None:
        print(f"  --max-usd ${record['max_usd']:.2f}: the {'estimate' if record['estimate_usd'] is not None else 'worst case'} is within it")
    if record["credit_stop_usd"] is not None:
        print(f"  credit: ${record['credit_spent_before_usd']:.2f} committed since it was read; stop and ask at ${record['credit_stop_usd']:.2f}")
    print(f"  {record['budget_line']} line: cap ${record['cap_usd']:.2f}, committed before this ${record['committed_before_usd']:.2f}")
    if args.record:
        print(f"approval_id {record['approval_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
