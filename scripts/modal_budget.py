#!/usr/bin/env python
"""Approve or refuse the cost of a Modal launch. Nothing launches on Modal without this.

    python scripts/modal_budget.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5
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
     (the two lines have separate caps). --max-hours becomes the container's timeout, so
     the worst case is a real bound for one attempt.

Without --record this only reports. With --record an approval is appended to
modal/ledger.jsonl and its id printed; modal/app.py refuses to start without a fresh,
unused approval id. The ledger is append only, and every record in it names its budget
line (records from before the fallback line existed belong to the main line). After a run,
--settle replaces its worst case with the hours it actually ran, which frees the difference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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
OBSERVATIONS_FILE = REPO_ROOT / "OBSERVATIONS.md"
APPROVAL_VALID_MINUTES = 60
MAIN, FALLBACK = "main", "fallback"
# D-020, condition (a). The third is not condition (a): it records that the user waived it
# for that batch, in their own words, with a decision entry (first used in D-027).
FALLBACK_REASONS = ("colab_no_a100_24h", "colab_quota_exhausted", "user_waived_24h_rule")
FP8_GPU = "H100"  # C3 needs Hopper (CLAUDE.md)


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
    with open(path or LEDGER_FILE, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def hourly_rate(budget: dict, gpu: str, n_gpus: int = 1) -> float:
    rates, resources = budget["rates"], budget["resources"]
    if gpu not in rates["gpu_per_second"]:
        raise BudgetRefused(f"no price for GPU {gpu!r} in modal/budget.yaml (known: {sorted(rates['gpu_per_second'])})")
    per_second = (
        rates["gpu_per_second"][gpu] * n_gpus
        + rates["cpu_core_per_second"] * resources["cpu_cores"]
        + rates["memory_gib_per_second"] * resources["memory_gib"]
    )
    return per_second * 3600


def line_of(record: dict) -> str:
    """The budget line of a ledger record. Records written before D-020 have none: main."""
    return record.get("budget_line", MAIN)


def line_cap(budget: dict, line: str) -> float:
    return budget["total_cap_usd"] if line == MAIN else (budget.get("fallback") or {}).get("cap_usd", 0.0)


def committed(ledger: list[dict], line: str = MAIN) -> float:
    """USD already committed on one budget line: actual cost where settled, worst case otherwise."""
    settled = {r["approval_id"]: r["actual_usd"] for r in ledger if r["event"] == "settled"}
    approved = (r for r in ledger if r["event"] == "approved" and line_of(r) == line)
    return sum(settled.get(r["approval_id"], r["worst_case_usd"]) for r in approved)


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


def evaluate(run_path: Path, gpu: str, max_hours: float, budget: dict | None = None, ledger: list[dict] | None = None) -> dict:
    """The approval record for this launch. Raises BudgetRefused with the reason if it is refused."""
    budget = load_budget() if budget is None else budget
    ledger = read_ledger() if ledger is None else ledger
    resolved = runconfig.resolve(run_path)
    if not 0 < max_hours <= 24:
        raise BudgetRefused(f"--max-hours must be between 0 and 24, got {max_hours}")
    reason, line = belongs_on_modal(resolved, budget, gpu)
    n_gpus = int(resolved["verl"].get("trainer.n_gpus_per_node", 1)) * int(resolved["verl"].get("trainer.nnodes", 1))
    rate = hourly_rate(budget, gpu, n_gpus)
    worst_case = rate * max_hours
    cap, already = line_cap(budget, line), committed(ledger, line)
    remaining = cap - already
    if worst_case > remaining + 1e-9:
        raise BudgetRefused(
            f"worst case ${worst_case:.2f} ({max_hours} h x ${rate:.2f}/h) exceeds what is left of the "
            f"${cap:.2f} {line} cap: ${remaining:.2f} (${already:.2f} already committed)"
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
        "cpu_cores": budget["resources"]["cpu_cores"],
        "memory_gib": budget["resources"]["memory_gib"],
        "max_hours": max_hours,
        "hourly_usd": round(rate, 4),
        "worst_case_usd": round(worst_case, 2),
        "committed_before_usd": round(already, 2),  # on this budget line
        "cap_usd": cap,  # of this budget line
        "prices_read_on": budget["rates"]["read_on"],
    }


def approve(run_path: Path, gpu: str, max_hours: float) -> dict:
    """Evaluate and, if approved, record it in the ledger."""
    record = evaluate(run_path, gpu, max_hours)
    append_ledger(record)
    return record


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


def settle(approval_id: str, actual_hours: float) -> dict:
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
        # Computed from the same hourly rate; Modal's billing page is the authority.
        "actual_usd": round(approval["hourly_usd"] * actual_hours, 2),
    }
    append_ledger(record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, help="a YAML in configs/runs/")
    parser.add_argument("--gpu", help="Modal GPU type, e.g. L4, A100-40GB, H100")
    parser.add_argument("--max-hours", type=float, help="container timeout; the worst case is billed against the cap")
    parser.add_argument("--record", action="store_true", help="record the approval and print its id")
    parser.add_argument("--status", action="store_true", help="show the cap and what is committed")
    parser.add_argument("--settle", metavar="APPROVAL_ID", help="replace an approval's worst case with actual hours")
    parser.add_argument("--actual-hours", type=float)
    args = parser.parse_args()

    try:
        if args.status:
            budget, ledger = load_budget(), read_ledger()
            settled = {r["approval_id"]: r for r in ledger if r["event"] == "settled"}
            for line in (MAIN, FALLBACK):
                cap, used = line_cap(budget, line), committed(ledger, line)
                print(f"{line:<8} cap ${cap:.2f} | committed ${used:.2f} | left ${cap - used:.2f}")
                for r in (r for r in ledger if r["event"] == "approved" and line_of(r) == line):
                    s = settled.get(r["approval_id"])
                    cost = f"actual ${s['actual_usd']:.2f} ({s['actual_hours']} h)" if s else f"worst case ${r['worst_case_usd']:.2f} (not settled)"
                    print(f"  {r['approval_id']}  {r['time_utc']}  {r['run_id']}  {r['gpu']}  {cost}")
            return 0
        if args.settle:
            if args.actual_hours is None:
                parser.error("--settle needs --actual-hours")
            record = settle(args.settle, args.actual_hours)
            print(f"settled {record['approval_id']}: {record['actual_hours']} h, ${record['actual_usd']:.2f}")
            return 0
        if not (args.config and args.gpu and args.max_hours):
            parser.error("--config, --gpu and --max-hours are required")
        record = approve(args.config, args.gpu, args.max_hours) if args.record else evaluate(args.config, args.gpu, args.max_hours)
    except BudgetRefused as e:
        print(f"REFUSED: {e}")
        return 1

    print(f"APPROVED{'' if args.record else ' (not recorded; add --record to launch)'}: {record['run_id']} on {record['n_gpus']} x {record['gpu']}")
    print(f"  allowed on Modal because: {record['allowed_because']}")
    print(f"  rate ${record['hourly_usd']:.2f}/h, timeout {record['max_hours']} h, worst case ${record['worst_case_usd']:.2f}")
    print(f"  {record['budget_line']} line: cap ${record['cap_usd']:.2f}, committed before this ${record['committed_before_usd']:.2f}")
    if args.record:
        print(f"approval_id {record['approval_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
