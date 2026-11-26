#!/usr/bin/env python
"""Approve or refuse the cost of a Modal launch. Nothing launches on Modal without this.

    python scripts/modal_budget.py --config configs/runs/<run_id>.yaml --gpu A100-40GB --max-hours 2.5
    python scripts/modal_budget.py --status
    python scripts/modal_budget.py --settle <approval_id> --actual-hours 1.2

A launch is approved only if all of these hold (rules and prices: modal/budget.yaml):
  1. the run belongs on Modal: multi-GPU, or FP8 (condition C3), or listed as an exception
     with the decision that allowed it (CLAUDE.md: nothing else goes to Modal);
  2. the GPU type has a price in modal/budget.yaml;
  3. its worst case, hourly rate x --max-hours, fits in what is left of the total cap.
     --max-hours becomes the container's timeout, so the worst case is a real bound for one
     attempt.

Without --record this only reports. With --record an approval is appended to
modal/ledger.jsonl and its id printed; modal/app.py refuses to start without a fresh,
unused approval id. The ledger is append only. After a run, --settle replaces its worst
case with the hours it actually ran, which frees the difference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import yaml  # noqa: E402

from mismatch_rl import runconfig  # noqa: E402

BUDGET_FILE = REPO_ROOT / "modal" / "budget.yaml"
LEDGER_FILE = REPO_ROOT / "modal" / "ledger.jsonl"
APPROVAL_VALID_MINUTES = 60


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


def committed(ledger: list[dict]) -> float:
    """USD already committed: actual cost where settled, worst case otherwise."""
    settled = {r["approval_id"]: r["actual_usd"] for r in ledger if r["event"] == "settled"}
    return sum(settled.get(r["approval_id"], r["worst_case_usd"]) for r in ledger if r["event"] == "approved")


def belongs_on_modal(resolved: dict, budget: dict) -> str:
    """Why this run may go to Modal. Raises BudgetRefused if it may not."""
    verl, run_id = resolved["verl"], resolved["run"]["run_id"]
    n_gpus = int(verl.get("trainer.n_gpus_per_node", 1)) * int(verl.get("trainer.nnodes", 1))
    if n_gpus > 1:
        return f"multi-GPU ({n_gpus} GPUs)"
    if resolved["condition"].get("id") == "C3":
        return "FP8 rollouts (condition C3)"
    if decision := (budget.get("exceptions") or {}).get(run_id):
        return f"exception allowed by DECISIONS.md {decision}"
    raise BudgetRefused(
        f"{run_id} is single-GPU and not FP8: CLAUDE.md sends it to Colab. To run it on Modal anyway, "
        "record the decision in DECISIONS.md and list the run under `exceptions` in modal/budget.yaml."
    )


def evaluate(run_path: Path, gpu: str, max_hours: float, budget: dict | None = None, ledger: list[dict] | None = None) -> dict:
    """The approval record for this launch. Raises BudgetRefused with the reason if it is refused."""
    budget = load_budget() if budget is None else budget
    ledger = read_ledger() if ledger is None else ledger
    resolved = runconfig.resolve(run_path)
    if not 0 < max_hours <= 24:
        raise BudgetRefused(f"--max-hours must be between 0 and 24, got {max_hours}")
    reason = belongs_on_modal(resolved, budget)
    n_gpus = int(resolved["verl"].get("trainer.n_gpus_per_node", 1)) * int(resolved["verl"].get("trainer.nnodes", 1))
    rate = hourly_rate(budget, gpu, n_gpus)
    worst_case = rate * max_hours
    already = committed(ledger)
    remaining = budget["total_cap_usd"] - already
    if worst_case > remaining + 1e-9:
        raise BudgetRefused(
            f"worst case ${worst_case:.2f} ({max_hours} h x ${rate:.2f}/h) exceeds what is left of the "
            f"${budget['total_cap_usd']:.2f} cap: ${remaining:.2f} (${already:.2f} already committed)"
        )
    return {
        "event": "approved",
        "approval_id": uuid.uuid4().hex[:12],
        "time_utc": now().isoformat(timespec="seconds"),
        "run_id": resolved["run"]["run_id"],
        "config": str(Path(run_path).resolve().relative_to(REPO_ROOT)),
        "config_hash": resolved["config_hash"],
        "allowed_because": reason,
        "gpu": gpu,
        "n_gpus": n_gpus,
        "cpu_cores": budget["resources"]["cpu_cores"],
        "memory_gib": budget["resources"]["memory_gib"],
        "max_hours": max_hours,
        "hourly_usd": round(rate, 4),
        "worst_case_usd": round(worst_case, 2),
        "committed_before_usd": round(already, 2),
        "total_cap_usd": budget["total_cap_usd"],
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
            used = committed(ledger)
            print(f"cap ${budget['total_cap_usd']:.2f} | committed ${used:.2f} | left ${budget['total_cap_usd'] - used:.2f}")
            settled = {r["approval_id"]: r for r in ledger if r["event"] == "settled"}
            for r in (r for r in ledger if r["event"] == "approved"):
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
    print(f"  cap ${record['total_cap_usd']:.2f}, committed before this ${record['committed_before_usd']:.2f}")
    if args.record:
        print(f"approval_id {record['approval_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
