"""scripts/modal_sync.py: logs home, ledger settled with the hours used and Modal's bill, summary rebuilt (D-059)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_budget as mb  # noqa: E402
import modal_sync as ms  # noqa: E402

CHECK = REPO_ROOT / "configs" / "runs" / "p1_check_c1_qwen05b_gsm8k_s0.yaml"
RUN_ID = "p1_check_c1_qwen05b_gsm8k_s0"
BUDGET = {
    "total_cap_usd": 30.0,
    "rates": {"read_on": "2026-12-19", "gpu_per_second": {"A100-40GB": 0.000583}, "cpu_core_per_second": 0.0000131, "memory_gib_per_second": 0.00000222},
    "resources": {"cpu_cores": 4, "memory_gib": 40},
    "exceptions": {RUN_ID: "D-017"},
}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A ledger and a results directory of our own; no Modal, no summary rebuild."""
    monkeypatch.setattr(mb, "LEDGER_FILE", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(mb, "load_budget", lambda path=None: BUDGET)
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    fetched, scripts = [], []
    monkeypatch.setattr(ms.modal_fetch, "fetch", lambda run_id, parts=None: fetched.append(run_id) or [])
    monkeypatch.setattr(ms.subprocess, "run", lambda command, **kw: scripts.append(Path(command[-1]).name) or type("R", (), {"returncode": 0})())
    return {"tmp": tmp_path, "fetched": fetched, "scripts": scripts}


def launch(app_id="ap-1"):
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    mb.claim(record["approval_id"])
    if app_id:
        mb.record_started(record["approval_id"], app_id, "fc-1")
    return record


def write_attempts(tmp, approval_id, rows):
    run_dir = tmp / "results" / "raw" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [{"approval_id": approval_id, "event": e, "attempt": n, "time_utc": t, **extra} for e, n, t, extra in rows]
    (run_dir / "modal_attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))


def sync(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["modal_sync.py", *argv])
    return ms.main()


def test_the_bill_is_summed_per_app_over_intervals_and_resources():
    rows = [
        {"object_id": "ap-1", "interval_start": "2026-12-19T12:00:00", "resource": "H100", "cost": "1.50"},
        {"object_id": "ap-1", "interval_start": "2026-12-19T12:00:00", "resource": "Memory", "cost": "0.10"},
        {"object_id": "ap-1", "interval_start": "2026-12-19T13:00:00", "resource": "H100", "cost": "0.40"},
        {"object_id": "ap-2", "interval_start": "2026-12-19T12:00:00", "resource": "CPU", "cost": "0.05"},
    ]
    assert ms.billed_by_app(rows) == {"ap-1": pytest.approx(2.0), "ap-2": pytest.approx(0.05)}


def test_a_finished_launch_is_settled_from_its_attempts_and_billed_by_modal(world, monkeypatch, capsys):
    record = launch()
    aid = record["approval_id"]
    write_attempts(world["tmp"], aid, [
        ("start", 1, "2026-12-19T12:00:00+00:00", {}),
        ("end", 1, "2026-12-19T12:10:00+00:00", {"reason": "interrupted", "exit_code": None}),
        ("start", 2, "2026-12-19T12:11:00+00:00", {}),
        ("end", 2, "2026-12-19T12:30:00+00:00", {"reason": "finished", "exit_code": 0}),
    ])  # fmt: skip
    monkeypatch.setattr(ms, "report_for", lambda since, today: {"ap-1": 1.4321, "ap-other": 9.0})
    assert sync(monkeypatch) == 0
    ledger = mb.read_ledger()
    settled = next(r for r in ledger if r["event"] == "settled")
    assert (settled["actual_hours"], settled["attempts"], settled["ended"]) == (0.5, 2, "finished")
    assert mb.cost_of(record, ledger) == (1.43, "billed")
    assert world["fetched"] == [RUN_ID]
    assert world["scripts"] == ["regrade_validation.py", "build_summary.py"]  # the summary is rebuilt, in this order
    out = capsys.readouterr().out
    assert "Modal billed $1.43 for ap-1" in out and f"ledger: {RUN_ID} {aid} on 1 x A100-40GB: $1.43 (billed)" in out
    # Run again straight away: nothing is left to do, and nothing is written twice.
    before = mb.read_ledger()
    assert sync(monkeypatch, "--no-summary") == 0
    assert mb.read_ledger() == before and "nothing to sync" in capsys.readouterr().out


def test_a_launch_that_is_still_running_is_not_settled(world, monkeypatch, capsys):
    record = launch()
    write_attempts(world["tmp"], record["approval_id"], [
        ("start", 1, "2026-12-19T12:00:00+00:00", {}),
        ("end", 1, "2026-12-19T20:00:00+00:00", {"reason": "attempt_limit", "exit_code": 4}),
        ("start", 2, "2026-12-19T20:01:00+00:00", {}),
    ])  # fmt: skip
    monkeypatch.setattr(ms, "report_for", lambda since, today: pytest.fail("no bill is read for an unsettled launch"))
    assert sync(monkeypatch, "--no-summary") == 0
    assert not [r for r in mb.read_ledger() if r["event"] in ("settled", "billed")]
    assert mb.cost_of(record, mb.read_ledger())[1] == "worst case"
    assert "not settled: attempt 2 is running or was cut off" in capsys.readouterr().out
    assert world["scripts"] == []
    # Once the app has stopped, the user can settle it with what the records show.
    monkeypatch.setattr(ms, "report_for", lambda since, today: {"ap-1": 30.0})
    assert sync(monkeypatch, "--no-summary", "--settle-unfinished") == 0
    assert next(r for r in mb.read_ledger() if r["event"] == "settled")["actual_hours"] == pytest.approx(8.017, abs=0.001)


def test_a_bill_read_too_soon_is_read_again_later(world, monkeypatch):
    record = launch()
    aid = record["approval_id"]
    write_attempts(world["tmp"], aid, [
        ("start", 1, "2026-12-19T12:00:00+00:00", {}),
        ("end", 1, "2026-12-19T12:30:00+00:00", {"reason": "finished", "exit_code": 0}),
    ])  # fmt: skip
    monkeypatch.setattr(ms, "report_for", lambda since, today: {})
    assert sync(monkeypatch, "--no-summary") == 0  # Modal's report has nothing for the app yet
    assert mb.cost_of(record, mb.read_ledger())[1] == "settled"
    monkeypatch.setattr(ms, "report_for", lambda since, today: {"ap-1": 1.0})
    assert sync(monkeypatch, "--no-summary") == 0
    assert mb.cost_of(record, mb.read_ledger()) == (1.0, "billed")
    # Within three hours of settling, the bill may still grow, so the launch stays open ...
    assert [a["approval_id"] for a in ms.open_approvals(mb.read_ledger(), mb.now() + mb.dt.timedelta(hours=4))] == [aid]
    later = mb.now() + mb.dt.timedelta(hours=4)
    monkeypatch.setattr(mb, "now", lambda: later)
    monkeypatch.setattr(ms, "report_for", lambda since, today: {"ap-1": 2.4})
    assert sync(monkeypatch, "--no-summary") == 0
    assert mb.cost_of(record, mb.read_ledger()) == (2.4, "billed")
    # ... and is closed once a bill has been read after that.
    assert ms.open_approvals(mb.read_ledger(), later + mb.dt.timedelta(hours=1)) == []


def test_a_complete_bill_that_did_not_change_still_closes_the_launch(world, monkeypatch):
    record = launch()
    write_attempts(world["tmp"], record["approval_id"], [
        ("start", 1, "2026-12-19T12:00:00+00:00", {}),
        ("end", 1, "2026-12-19T12:30:00+00:00", {"reason": "finished", "exit_code": 0}),
    ])  # fmt: skip
    monkeypatch.setattr(ms, "report_for", lambda since, today: {"ap-1": 1.0})
    assert sync(monkeypatch, "--no-summary") == 0
    later = mb.now() + mb.dt.timedelta(hours=4)
    monkeypatch.setattr(mb, "now", lambda: later)
    assert sync(monkeypatch, "--no-summary") == 0  # the same $1.00, read after the bill is complete
    assert [r["billed_usd"] for r in mb.read_ledger() if r["event"] == "billed"] == [1.0, 1.0]
    assert ms.open_approvals(mb.read_ledger(), later + mb.dt.timedelta(hours=1)) == []


def test_a_launch_from_before_app_ids_has_no_bill_of_its_own(world, monkeypatch, capsys):
    record = launch(app_id=None)
    mb.settle(record["approval_id"], 1.0)
    assert ms.open_approvals(mb.read_ledger(), mb.now()) == []
    assert sync(monkeypatch, "--no-summary") == 0
    assert "nothing to sync" in capsys.readouterr().out
