#!/usr/bin/env python
"""Bring a Modal run home: logs, ledger, summary.

    python scripts/modal_sync.py [<run_id> ...] [--no-summary]
    python scripts/modal_sync.py --evals [<run_id> ...]
    python scripts/modal_sync.py --checkpoints <run_id> [--steps 100 200] --dest <folder>

For each run (default: every run with a launch that is not settled yet, or whose bill may
still be incomplete):
  1. copies its logs from the Volume into results/raw/<run_id>/ (scripts/modal_fetch.py);
  2. settles each of its launches that has ended, with the hours its containers ran
     (results/raw/<run_id>/modal_attempts.jsonl, written by modal/app.py);
  3. records what Modal billed for each launch's app (`modal billing report`), which is
     the cost that counts against the cap from then on (scripts/modal_budget.py).
Then it re-grades the validation text and rebuilds results/summary.parquet
(scripts/regrade_validation.py, scripts/build_summary.py; DECISIONS.md D-044: the
summary has one writer, and rebuilding it is safe to repeat).

A P8 evaluation job (scripts/modal_launch.py --eval-job, D-082) is a launch like a run:
name it here (`modal_sync.py p8_eval_pilot --no-summary`) to settle it and record its
bill. Its results are in the evaluated runs' folders, not its own:

With --evals it copies the P8 evaluation records (results/raw/<run_id>/evals/) of the
grid runs, or of the runs named, from the Volume, and rebuilds results/evals.parquet and
the table of final accuracy (scripts/build_evals.py, the only writer of both). It
touches neither the ledger nor the summary.

With --checkpoints it copies the model weights of a run's checkpoints from the Volume
into <dest>/<run_id>/global_step_<N>/actor, for a check on another machine (O-078); the
evaluation itself reads them on the Volume. Without --steps these are the checkpoints
configs/eval.yaml asks for: every 100th step and the run's last. The optimizer state stays
on the Volume. A 0.5B checkpoint is 2.5 GB and a 1.5B one 7.1 GB.

Modal reports cost for whole hours only, so a bill read within an hour or two of a run's
end can be short. Run this again later: a bill that has grown is recorded again and the
latest record counts. Launches made before app ids were recorded (before D-059) have no
bill of their own; their budget lines were reconciled with Modal's bill once.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_budget  # noqa: E402
import modal_fetch  # noqa: E402
import modal_stop  # noqa: E402
from modal_launch import modal_command  # noqa: E402

HOURLY_REPORT_DAYS = 7  # Modal's limit for an hourly report; a daily one may span 31 days
DAILY_REPORT_DAYS = 31
# A bill read sooner than this after a launch ended may still be missing its last hours.
BILL_SETTLES_AFTER = dt.timedelta(hours=3)


def billing_rows(start: dt.date, hourly: bool) -> list[dict]:
    """Modal's billing report from `start` to now: one row per app, interval and resource."""
    command = [*modal_command(), "billing", "report", "--start", start.isoformat(), "--json"]
    if hourly:
        command += ["--resolution", "h"]
    out = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT)
    if out.returncode != 0:
        raise SystemExit(f"`modal billing report` failed: {(out.stderr or out.stdout).strip()[-400:]}")
    return json.loads(out.stdout)


def billed_by_app(rows: list[dict]) -> dict[str, float]:
    """USD per app id, summed over every interval and resource of a billing report."""
    totals: dict[str, float] = {}
    for row in rows:
        totals[row["object_id"]] = totals.get(row["object_id"], 0.0) + float(row["cost"])
    return totals


def report_for(since: dt.date, today: dt.date) -> dict[str, float]:
    """USD per app for launches made on or after `since`, at the finest resolution Modal allows."""
    age = (today - since).days
    if age < HOURLY_REPORT_DAYS:
        return billed_by_app(billing_rows(since, hourly=True))
    if age < DAILY_REPORT_DAYS:
        return billed_by_app(billing_rows(since, hourly=False))
    raise SystemExit(f"a launch from {since} is older than Modal's {DAILY_REPORT_DAYS}-day report; read its bill on the dashboard")


def read_attempts(run_id: str) -> list[dict]:
    path = modal_fetch.run_dir(run_id) / "modal_attempts.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def open_approvals(ledger: list[dict], now: dt.datetime) -> list[dict]:
    """Approvals that were launched and still need something: settling, or a (fuller) bill."""
    launched = {r["approval_id"] for r in ledger if r["event"] == "launched"}
    settled = {r["approval_id"]: r for r in ledger if r["event"] == "settled"}
    todo = []
    for approval in (r for r in ledger if r["event"] == "approved" and r["approval_id"] in launched):
        aid = approval["approval_id"]
        if aid not in settled:
            todo.append(approval)
        elif modal_budget.app_of(aid, ledger):
            bills = [r for r in ledger if r["event"] == "billed" and r["approval_id"] == aid]
            complete_after = dt.datetime.fromisoformat(settled[aid]["time_utc"]) + BILL_SETTLES_AFTER
            if not bills or (dt.datetime.fromisoformat(bills[-1]["time_utc"]) < complete_after <= now):
                todo.append(approval)
    return todo


def app_stop(app_id: str | None) -> tuple[bool, dt.datetime | None]:
    """Is this app still running, and when did it stop (None if Modal no longer lists it)?"""
    if app_id is None:
        return False, None
    for row in modal_stop.listing("app", "list", "--limit", "0"):
        if modal_stop.field(row, "app_id") == app_id:
            stopped_at = modal_stop.field(row, "stopped_at")
            running = str(modal_stop.field(row, "state") or "").lower() != modal_stop.STOPPED
            return running, dt.datetime.fromisoformat(stopped_at).astimezone(dt.timezone.utc) if stopped_at else None
    return False, None


def settle_from_attempts(approval: dict, attempts: list[dict], force: bool = False, cut_off_at: dt.datetime | None = None) -> str:
    """Settle one launch from its attempt records, if they say it has ended. Returns what happened.

    With `force`, a launch whose last container left no final record is settled too. Its
    last record is then that container's start, so its hours run to `cut_off_at` (when
    its app was stopped), and never past the approval's --max-hours.
    """
    aid = approval["approval_id"]
    summary = modal_budget.attempts_summary(attempts, aid)
    if summary is None:
        return "no attempt record on the Volume (yet)"
    if summary["ended"] not in modal_budget.ATTEMPT_FINAL and not force:
        state = f"attempt {summary['attempts']} " + ("is running or was cut off" if summary["ended"] is None else f"ended ({summary['ended']}) and resumes")
        return f"not settled: {state}; pass --settle-unfinished once the app has stopped"
    hours, source = summary["hours"], "modal_attempts.jsonl"
    if summary["ended"] not in modal_budget.ATTEMPT_FINAL and cut_off_at is not None:
        first = min(dt.datetime.fromisoformat(r["time_utc"]) for r in attempts if r.get("approval_id") == aid)
        hours = max(hours, min((cut_off_at - first).total_seconds() / 3600, approval["max_hours"]))
        source = "modal_attempts.jsonl, to the time the app stopped"
    hours = round(hours, 3)
    record = modal_budget.settle(aid, hours, attempts=summary["attempts"], ended=summary["ended"], hours_from=source)
    cost = f"estimated bill ${record['estimated_usd']:.2f}" if "estimated_usd" in record else f"hours x rate ${record['actual_usd']:.2f}"
    return f"settled: {hours} h in {summary['attempts']} container(s), ended {summary['ended']}; {cost}"


def pull_checkpoints(run_ids: list[str], steps: list[int] | None, dest: Path | None) -> int:
    """Copy checkpoints' model weights from the Volume. Touches neither the ledger nor the summary."""
    if not run_ids or dest is None:
        print("--checkpoints needs at least one run id and --dest")
        return 2
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from mismatch_rl import evalplan

    spec = evalplan.load_spec()
    for run_id in run_ids:
        kept, latest = modal_fetch.checkpoint_listing(run_id)
        wanted = steps or evalplan.wanted_steps(kept, latest, spec["checkpoints"]["every"], spec["checkpoints"]["final"])
        if absent := [s for s in wanted if s not in kept or latest is None or s > latest]:
            print(f"{run_id}: no complete checkpoint at step(s) {absent}; the Volume has {kept}, latest complete {latest}")
            return 1
        for step in wanted:
            actor = modal_fetch.fetch_checkpoint(run_id, step, dest)
            size = sum(f.stat().st_size for f in actor.rglob("*") if f.is_file())
            print(f"{run_id} step {step}: {size / 1e9:.2f} GB in {actor}", flush=True)
    return 0


def pull_evals(run_ids: list[str]) -> int:
    """Copy evaluation records from the Volume and rebuild results/evals.parquet."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from mismatch_rl import evalplan

    grid = [r["run_id"] for r in evalplan.grid_runs()]
    if unknown := sorted(set(run_ids) - set(grid)):
        print(f"not grid runs: {unknown}")
        return 2
    counts = {run_id: modal_fetch.fetch_evals(run_id) for run_id in (run_ids or grid)}
    print(f"evaluation records here: {sum(counts.values())} in {sum(1 for n in counts.values() if n)} of {len(counts)} runs")
    if not sum(counts.values()):
        return 1
    print("$ python scripts/build_evals.py", flush=True)
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_evals.py")], cwd=REPO_ROOT).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_ids", nargs="*", help="default: every run with a launch that is not settled or not fully billed")
    parser.add_argument("--no-fetch", action="store_true", help="use the logs already in results/raw/")
    parser.add_argument("--no-summary", action="store_true", help="do not re-grade and rebuild results/summary.parquet")
    parser.add_argument("--settle-unfinished", action="store_true", help="settle a launch whose last container left no final record, up to the time its app stopped (refused while the app runs)")
    parser.add_argument("--evals", action="store_true", help="only copy the P8 evaluation records of the grid runs (or the runs named) and rebuild results/evals.parquet")
    parser.add_argument("--checkpoints", action="store_true", help="only copy the named runs' checkpoints (model weights) from the Volume")
    parser.add_argument("--steps", nargs="+", type=int, help="with --checkpoints: these steps (default: the ones configs/eval.yaml asks for)")
    parser.add_argument("--dest", type=Path, help="with --checkpoints: the folder the checkpoints go into")
    args = parser.parse_args()

    if args.evals:
        return pull_evals(args.run_ids)
    if args.checkpoints:
        return pull_checkpoints(args.run_ids, args.steps, args.dest)
    if args.steps or args.dest:
        parser.error("--steps and --dest go with --checkpoints")

    now = modal_budget.now()
    ledger = modal_budget.read_ledger()
    todo = [a for a in open_approvals(ledger, now) if not args.run_ids or a["run_id"] in args.run_ids]
    run_ids = args.run_ids or sorted({a["run_id"] for a in todo})
    if not run_ids:
        print("nothing to sync: every launch in the ledger is settled and billed")
    for run_id in run_ids:
        if not args.no_fetch:
            missing = modal_fetch.fetch(run_id)
            print(f"{run_id}: fetched into {modal_fetch.run_dir(run_id)}" + (f"; not on the Volume (yet): {missing}" if missing else ""))
        attempts = read_attempts(run_id)
        for approval in (a for a in todo if a["run_id"] == run_id):
            if any(r["event"] == "settled" and r["approval_id"] == approval["approval_id"] for r in modal_budget.read_ledger()):
                continue
            cut_off_at = None
            if args.settle_unfinished:
                # Only a launch whose app has stopped: a running one is still spending.
                app_id = modal_budget.app_of(approval["approval_id"], ledger)
                running, stopped_at = app_stop(app_id)
                if running:
                    print(f"  {approval['approval_id']}  not settled: its app {app_id} is still running; stop it first (python scripts/modal_stop.py --app {app_id})")
                    continue
                cut_off_at = stopped_at or now
            print(f"  {approval['approval_id']}  {settle_from_attempts(approval, attempts, args.settle_unfinished, cut_off_at)}")

    ledger = modal_budget.read_ledger()
    settled = {r["approval_id"] for r in ledger if r["event"] == "settled"}
    to_bill = [a for a in todo if a["approval_id"] in settled and modal_budget.app_of(a["approval_id"], ledger)]
    if to_bill:
        since = min(dt.datetime.fromisoformat(a["time_utc"]).date() for a in to_bill)
        bill = report_for(since, now.date())
        for approval in to_bill:
            aid, app_id = approval["approval_id"], modal_budget.app_of(approval["approval_id"], ledger)
            if app_id not in bill:
                print(f"  {aid}  Modal's report has no cost for {app_id} yet; run this again in an hour or two")
                continue
            # Read after the bill is complete: recorded even if unchanged, which closes the launch.
            settled_at = next(r["time_utc"] for r in ledger if r["event"] == "settled" and r["approval_id"] == aid)
            complete = now >= dt.datetime.fromisoformat(settled_at) + BILL_SETTLES_AFTER
            record = modal_budget.record_billed(aid, bill[app_id], confirm=complete)
            print(f"  {aid}  Modal billed ${bill[app_id]:.2f} for {app_id}" + ("" if record else " (already recorded)"))
    for approval in todo:
        if modal_budget.app_of(approval["approval_id"], ledger) is None and approval["approval_id"] in settled:
            print(f"  {approval['approval_id']}  launched before app ids were recorded: no bill of its own")

    ledger = modal_budget.read_ledger()
    for approval in todo:
        usd, source = modal_budget.cost_of(approval, ledger)
        print(f"ledger: {approval['run_id']} {approval['approval_id']} on {approval['n_gpus']} x {approval['gpu']}: ${usd:.2f} ({source})")

    if args.no_summary:
        return 0
    for script in ("regrade_validation.py", "build_summary.py"):
        print(f"$ python scripts/{script}", flush=True)
        code = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script)], cwd=REPO_ROOT).returncode
        if code != 0:
            print(f"FAILED: scripts/{script} exited with code {code}")
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
