"""Nothing launches on Modal unless the budget check approves it (CLAUDE.md, DECISIONS.md D-017, D-019, D-020)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_budget as mb  # noqa: E402

CHECK = REPO_ROOT / "configs" / "runs" / "p1_check_c1_qwen05b_gsm8k_s0.yaml"
SMOKE = REPO_ROOT / "configs" / "runs" / "p1_smoke_c1_qwen05b_gsm8k_s0.yaml"
BUDGET = {
    "total_cap_usd": 30.0,
    "rates": {
        "read_on": "2026-11-25",
        "gpu_per_second": {"L4": 0.000222, "A100-40GB": 0.000583, "A100-80GB": 0.000694, "H100": 0.001097},
        "cpu_core_per_second": 0.0000131,
        "memory_gib_per_second": 0.00000222,
    },
    "resources": {"cpu_cores": 4, "memory_gib": 40},
    "exceptions": {"p1_check_c1_qwen05b_gsm8k_s0": "D-017"},
    "fallback": {"cap_usd": 150.0, "gpu": "A100-80GB", "decision": "D-020", "batches": []},
}
SMOKE_ID = "p1_smoke_c1_qwen05b_gsm8k_s0"  # single-GPU, not FP8: stands in for a Colab grid run


def with_batch(**changes) -> dict:
    """BUDGET plus one fallback batch that lists the smoke run; `changes` edit the batch."""
    batch = {"id": "F1", "approved_on": "2026-12-01", "reason": "colab_no_a100_24h", "observation": "O-900", "runs": [SMOKE_ID]}
    batch.update(changes)
    return {**BUDGET, "fallback": {**BUDGET["fallback"], "batches": [batch]}}


@pytest.fixture
def observations(tmp_path, monkeypatch):
    path = tmp_path / "OBSERVATIONS.md"
    path.write_text("# Observations\n\n## O-900 — Colab gave no A100 for 24 hours; batch F1 moved to Modal\n")
    monkeypatch.setattr(mb, "OBSERVATIONS_FILE", path)
    return path


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(mb, "LEDGER_FILE", path)
    monkeypatch.setattr(mb, "load_budget", lambda path=None: BUDGET)
    return path


def test_hourly_rate_is_gpu_plus_cpu_plus_memory():
    # 0.000583*3600 + 4*0.0000131*3600 + 40*0.00000222*3600
    assert mb.hourly_rate(BUDGET, "A100-40GB") == pytest.approx(2.0988 + 0.18864 + 0.31968)
    # The container's cores and memory are per GPU (D-059): two GPUs, twice of each.
    assert mb.hourly_rate(BUDGET, "L4", n_gpus=2) == pytest.approx(2 * (0.7992 + 0.18864 + 0.31968))
    assert mb.container_size(BUDGET, 1) == (4, 40) and mb.container_size(BUDGET, 4) == (16, 160)
    with pytest.raises(mb.BudgetRefused, match="no price"):
        mb.hourly_rate(BUDGET, "B200")


def test_listed_exception_is_approved_with_its_worst_case():
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[])
    assert r["allowed_because"] == "exception allowed by DECISIONS.md D-017"
    assert r["worst_case_usd"] == pytest.approx(2.5 * 2.60712, abs=0.01)
    assert r["gpu"] == "A100-40GB" and r["max_hours"] == 2.5 and r["n_gpus"] == 1


def test_single_gpu_non_fp8_run_is_refused_without_an_exception():
    with pytest.raises(mb.BudgetRefused, match="single-GPU and not FP8"):
        mb.evaluate(SMOKE, "L4", 1.0, budget=BUDGET, ledger=[])
    with pytest.raises(mb.BudgetRefused, match="single-GPU and not FP8"):
        mb.evaluate(SMOKE, "A100-80GB", 1.0, budget=BUDGET, ledger=[])


def test_refused_when_the_worst_case_does_not_fit_the_cap():
    with pytest.raises(mb.BudgetRefused, match="exceeds what is left"):
        mb.evaluate(CHECK, "A100-40GB", 12.0, budget=BUDGET, ledger=[])
    spent = [{"event": "approved", "approval_id": "a", "worst_case_usd": 25.0}]
    with pytest.raises(mb.BudgetRefused, match="exceeds what is left"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=spent)


def test_settling_frees_the_unused_part():
    ledger = [
        {"event": "approved", "approval_id": "a", "worst_case_usd": 25.0},
        {"event": "settled", "approval_id": "a", "actual_usd": 5.0},
    ]
    assert mb.committed(ledger) == 5.0
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=ledger)["committed_before_usd"] == 5.0


def test_an_approval_can_be_claimed_once_and_only_if_recorded(ledger):
    with pytest.raises(mb.BudgetRefused, match="no approval"):
        mb.claim("")
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    assert mb.claim(record["approval_id"])["run_id"] == "p1_check_c1_qwen05b_gsm8k_s0"
    with pytest.raises(mb.BudgetRefused, match="already been used"):
        mb.claim(record["approval_id"])


def test_a_stale_approval_is_refused(ledger, monkeypatch):
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    later = mb.now() + mb.dt.timedelta(minutes=mb.APPROVAL_VALID_MINUTES + 1)
    monkeypatch.setattr(mb, "now", lambda: later)
    with pytest.raises(mb.BudgetRefused, match="minutes old"):
        mb.claim(record["approval_id"])


def test_settle_records_actual_cost_once(ledger):
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    mb.claim(record["approval_id"])
    settled = mb.settle(record["approval_id"], 1.0)
    assert settled["actual_usd"] == pytest.approx(record["hourly_usd"], abs=0.01)
    assert mb.committed(mb.read_ledger()) == settled["actual_usd"]
    with pytest.raises(mb.BudgetRefused, match="already settled"):
        mb.settle(record["approval_id"], 1.0)


def test_repo_budget_file_is_well_formed():
    budget = mb.load_budget(mb.BUDGET_FILE)
    assert budget["total_cap_usd"] > 0
    for gpu in budget["rates"]["gpu_per_second"]:
        assert mb.hourly_rate(budget, gpu) > 0
    # D-020: the fallback line has its own cap ($250 since D-051) and uses the A100 80GB, never an H100.
    assert budget["fallback"]["cap_usd"] == 250.0 and budget["fallback"]["gpu"] == "A100-80GB"
    assert budget["fallback"]["gpu"] in budget["rates"]["gpu_per_second"]
    for batch in budget["fallback"]["batches"] or []:
        assert batch["approved_on"] and batch["reason"] in mb.FALLBACK_REASONS and batch["observation"] and batch["runs"]
    # D-019: C3's matched C1 baseline is allowed on Modal, on an H100 only.
    for seed in (0, 1, 2):
        assert budget["exceptions"][f"q05b__c1h100__s{seed}"] == {"decision": "D-019", "gpu": "H100"}


# --- Fallback line (D-020) ---


def test_fallback_run_is_approved_on_its_own_line(observations):
    r = mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(), ledger=[])
    assert r["budget_line"] == "fallback" and r["cap_usd"] == 150.0
    assert "approved by the user on 2026-12-01" in r["allowed_because"] and "O-900" in r["allowed_because"]
    # The listed exception stays on the main line.
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=with_batch(), ledger=[])["budget_line"] == "main"


def test_fallback_needs_a_batch_the_user_approved(observations):
    with pytest.raises(mb.BudgetRefused, match="only as a fallback"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=BUDGET, ledger=[])  # in no batch
    with pytest.raises(mb.BudgetRefused, match="user approves each batch"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(approved_on=None), ledger=[])
    with pytest.raises(mb.BudgetRefused, match="reason must be one of"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(reason="colab_is_slow"), ledger=[])
    # A waived 24-hour rule is allowed only with the decision entry that records the waiver.
    with pytest.raises(mb.BudgetRefused, match="needs the decision entry"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(reason="user_waived_24h_rule"), ledger=[])
    r = mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(reason="user_waived_24h_rule", decision="D-999"), ledger=[])
    assert "user_waived_24h_rule" in r["allowed_because"] and "D-999" in r["allowed_because"]


def test_fallback_needs_its_reason_logged_in_observations(observations):
    with pytest.raises(mb.BudgetRefused, match="logged in OBSERVATIONS.md first"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(observation="O-901"), ledger=[])
    with pytest.raises(mb.BudgetRefused, match="logged in OBSERVATIONS.md first"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(observation=None), ledger=[])
    assert mb.observation_logged("O-900") and not mb.observation_logged("O-90")


@pytest.mark.parametrize("gpu", ["H100", "A100-40GB", "L4"])
def test_fallback_uses_the_a100_80gb_only(observations, gpu):
    with pytest.raises(mb.BudgetRefused, match="fallback runs use A100-80GB"):
        mb.evaluate(SMOKE, gpu, 3.0, budget=with_batch(), ledger=[])


def test_the_two_lines_have_separate_caps(observations):
    main_full = [{"event": "approved", "approval_id": "m", "worst_case_usd": 30.0}]  # no budget_line: main
    r = mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(), ledger=main_full)
    assert r["committed_before_usd"] == 0 and mb.committed(main_full, "fallback") == 0
    with pytest.raises(mb.BudgetRefused, match=r"left of the \$30.00 main cap"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=with_batch(), ledger=main_full)

    fallback_full = [{"event": "approved", "approval_id": "f", "worst_case_usd": 145.0, "budget_line": "fallback"}]
    with pytest.raises(mb.BudgetRefused, match=r"left of the \$150.00 fallback cap: \$5.00"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=with_batch(), ledger=fallback_full)
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=with_batch(), ledger=fallback_full)["committed_before_usd"] == 0
    settled = fallback_full + [{"event": "settled", "approval_id": "f", "actual_usd": 100.0}]
    assert mb.committed(settled, "fallback") == 100.0 and mb.committed(settled) == 0


def test_fallback_approval_is_recorded_with_its_line(ledger, observations, monkeypatch):
    monkeypatch.setattr(mb, "load_budget", lambda path=None: with_batch())
    record = mb.approve(SMOKE, "A100-80GB", 3.0)
    assert mb.claim(record["approval_id"])["budget_line"] == "fallback"
    assert mb.committed(mb.read_ledger(), "fallback") == record["worst_case_usd"] and mb.committed(mb.read_ledger()) == 0


# --- GPU type of the runs that belong on Modal (D-019) ---


def test_an_exception_can_be_tied_to_one_gpu_type():
    budget = {**BUDGET, "exceptions": {SMOKE_ID: {"decision": "D-019", "gpu": "H100"}}}
    r = mb.evaluate(SMOKE, "H100", 3.0, budget=budget, ledger=[])
    assert r["allowed_because"] == "exception allowed by DECISIONS.md D-019" and r["budget_line"] == "main"
    with pytest.raises(mb.BudgetRefused, match="on H100 only, not A100-80GB"):
        mb.evaluate(SMOKE, "A100-80GB", 3.0, budget=budget, ledger=[])


def test_c3_goes_to_an_h100_only():
    c3 = {"verl": {}, "run": {"run_id": "x"}, "condition": {"id": "C3"}}
    assert mb.belongs_on_modal(c3, BUDGET, "H100") == ("FP8 rollouts (condition C3)", "main")
    with pytest.raises(mb.BudgetRefused, match="H100 only"):
        mb.belongs_on_modal(c3, BUDGET, "A100-80GB")


# --- A dollar limit per launch, containers of at most 8 hours, and Modal's bill (D-059) ---


def test_a_launch_above_max_usd_is_refused():
    # 2.5 h on an A100 40GB is $6.52 at the worst.
    with pytest.raises(mb.BudgetRefused, match=r"worst case \$6.52 .* is above --max-usd \$5.00"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[], max_usd=5.0)
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[], max_usd=7.0)
    assert r["max_usd"] == 7.0 and r["worst_case_usd"] == pytest.approx(6.52, abs=0.01)
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[])["max_usd"] is None


def test_max_usd_does_not_lift_the_cap():
    spent = [{"event": "approved", "approval_id": "a", "worst_case_usd": 25.0}]
    with pytest.raises(mb.BudgetRefused, match="exceeds what is left"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=spent, max_usd=100.0)


def test_a_container_runs_for_at_most_eight_hours():
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[])
    assert r["attempt_hours"] == 8.0
    assert mb.container_timeout_seconds(2.5, 8.0) == 9000  # a short launch: its own hours
    assert mb.container_timeout_seconds(20.0, 8.0) == 8 * 3600
    assert [mb.attempts_needed(h, 8.0) for h in (0.5, 8.0, 8.1, 16.0, 24.0)] == [1, 1, 2, 2, 3]
    # A shorter container can be asked for, a longer one cannot; nor more than ten containers.
    assert mb.evaluate(CHECK, "A100-40GB", 1.0, budget=BUDGET, ledger=[], attempt_hours=0.25)["attempt_hours"] == 0.25
    with pytest.raises(mb.BudgetRefused, match="--attempt-hours must be between 0 and 8"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[], attempt_hours=9.0)
    with pytest.raises(mb.BudgetRefused, match="the limit is 10"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[], attempt_hours=0.2)
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget={**BUDGET, "attempt_hours": 2}, ledger=[])["attempt_hours"] == 2.0


def test_the_hours_of_a_launch_count_from_its_first_container():
    start = mb.dt.datetime(2026, 12, 19, 12, 0, tzinfo=mb.dt.timezone.utc)
    hours = lambda h: mb.dt.timedelta(hours=h)  # noqa: E731
    # 20 approved hours, containers of 8: the first runs to 5 minutes before its timeout and is resumed.
    first = mb.attempt_plan(20.0, 8.0, start, start)
    assert first["run_seconds"] == 8 * 3600 - 300 and not first["ends_the_approval"]
    second = mb.attempt_plan(20.0, 8.0, start, start + hours(8))
    assert second["run_seconds"] == 8 * 3600 - 300 and not second["ends_the_approval"]
    # The third has 4 hours left: it stops a minute before they end and is not resumed.
    third = mb.attempt_plan(20.0, 8.0, start, start + hours(16))
    assert third["run_seconds"] == 4 * 3600 - 60 and third["ends_the_approval"]
    # Nothing left: do not start.
    assert mb.attempt_plan(20.0, 8.0, start, start + hours(20))["run_seconds"] == 0
    assert mb.attempt_plan(20.0, 8.0, start, start + hours(30))["run_seconds"] == 0
    # A launch shorter than one container: its own hours, less the minute.
    assert mb.attempt_plan(1.0, 8.0, start, start) == {"seconds_left": 3600.0, "run_seconds": 3540.0, "ends_the_approval": True}


def attempt(event, n, minute, approval="a", **fields):
    return {"event": event, "approval_id": approval, "attempt": n, "time_utc": f"2026-12-19T12:{minute:02d}:00+00:00", **fields}


def test_attempt_records_give_the_hours_and_how_the_launch_ended():
    records = [
        attempt("start", 1, 0), attempt("end", 1, 12, reason="interrupted", exit_code=None),
        attempt("start", 2, 13), attempt("end", 2, 30, reason="finished", exit_code=0),
        attempt("start", 1, 40, approval="b"),
    ]  # fmt: skip
    assert mb.attempts_summary(records, "a") == {"attempts": 2, "hours": 0.5, "ended": "finished", "exit_code": 0}
    assert mb.attempts_summary(records, "b") == {"attempts": 1, "hours": 0.0, "ended": None, "exit_code": None}
    assert mb.attempts_summary(records, "c") is None
    assert "finished" in mb.ATTEMPT_FINAL and "interrupted" in mb.ATTEMPT_RESUMES and "attempt_limit" in mb.ATTEMPT_RESUMES


def test_modals_bill_replaces_hours_times_rate_once_the_launch_is_settled(ledger):
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    aid = record["approval_id"]
    mb.claim(aid)
    with pytest.raises(mb.BudgetRefused, match="no Modal app id"):
        mb.record_billed(aid, 3.0)
    mb.record_started(aid, "ap-123", "fc-456")
    assert mb.app_of(aid, mb.read_ledger()) == "ap-123"
    # A bill read while the launch is still running does not free its reservation.
    mb.record_billed(aid, 1.0)
    assert mb.cost_of(record, mb.read_ledger()) == (record["worst_case_usd"], "worst case")
    settled = mb.settle(aid, 1.0, attempts=2, ended="finished")
    assert settled["attempts"] == 2 and mb.cost_of(record, mb.read_ledger()) == (1.0, "billed")
    # The bill grows as Modal's report catches up: the latest record counts; a repeat writes nothing.
    assert mb.record_billed(aid, 2.874)["billed_usd"] == 2.87
    assert mb.record_billed(aid, 2.87) is None
    assert mb.committed(mb.read_ledger()) == 2.87
    assert [r["event"] for r in mb.read_ledger()] == ["approved", "launched", "started", "billed", "settled", "billed"]


def test_a_line_is_reconciled_with_modals_bill_for_launches_without_an_app_id(ledger):
    old = mb.approve(CHECK, "A100-40GB", 2.5)
    mb.claim(old["approval_id"])
    mb.settle(old["approval_id"], 1.0)  # $2.61 by hours x rate
    before = mb.committed(mb.read_ledger())
    record = mb.reconcile("main", 2.80, "2026-12-19", "modal billing report")
    assert (record["approvals"], record["ledger_usd"], record["adjustment_usd"]) == (1, before, round(2.80 - before, 2))
    assert mb.committed(mb.read_ledger()) == pytest.approx(2.80)
    assert mb.committed(mb.read_ledger(), "fallback") == 0.0
    with pytest.raises(mb.BudgetRefused, match="already reconciled"):
        mb.reconcile("main", 2.90, "2026-12-19", "again")
    with pytest.raises(mb.BudgetRefused, match="unknown budget line"):
        mb.reconcile("other", 1.0, "2026-12-20", "")
    # A later reconciliation counts only what has changed since.
    assert mb.reconcile("main", 2.95, "2026-12-20", "later")["adjustment_usd"] == pytest.approx(0.15)
    assert mb.committed(mb.read_ledger()) == pytest.approx(2.95)


def test_the_repo_ledger_adds_up():
    """Every record names an approval or a line; each launch is settled at most once."""
    ledger = mb.read_ledger(mb.LEDGER_FILE)
    approvals = {r["approval_id"] for r in ledger if r["event"] == "approved"}
    for r in ledger:
        assert r["event"] in ("approved", "launched", "started", "settled", "billed", "reconciled")
        assert r["event"] == "reconciled" or r["approval_id"] in approvals
    settled = [r["approval_id"] for r in ledger if r["event"] == "settled"]
    assert len(settled) == len(set(settled))
    budget = mb.load_budget(mb.BUDGET_FILE)
    assert budget["attempt_hours"] == 8
    for line in (mb.MAIN, mb.FALLBACK):
        assert 0 <= mb.committed(ledger, line) <= mb.line_cap(budget, line)


# --- The credit stop, the estimate from a measured speed, and the ledger as a table (D-061) ---

CREDIT = {"remaining_usd": 100.0, "as_of_utc": "2026-12-19T08:00:00+00:00", "stop_fraction": 0.85}


def test_a_launch_that_would_pass_85_percent_of_the_credit_is_refused():
    budget = {**BUDGET, "total_cap_usd": 1000.0, "credit": CREDIT}
    spent = [
        # Before the credit was read: does not count against it (it counts against the cap).
        {"event": "approved", "approval_id": "old", "worst_case_usd": 500.0, "time_utc": "2026-12-18T00:00:00+00:00"},
        {"event": "approved", "approval_id": "a", "worst_case_usd": 60.0, "time_utc": "2026-12-19T09:00:00+00:00", "budget_line": "fallback"},
        {"event": "approved", "approval_id": "b", "worst_case_usd": 20.0, "time_utc": "2026-12-19T10:00:00+00:00"},
    ]
    assert mb.spent_since(spent, CREDIT["as_of_utc"]) == 80.0  # both lines
    with pytest.raises(mb.BudgetRefused, match=r"stop and ask the user: \$80.00 committed .* worst case \$6.52 passes \$85.00, 85%"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=spent)
    r = mb.evaluate(CHECK, "A100-40GB", 1.0, budget=budget, ledger=spent)  # $2.61: 82.61 of 85
    assert (r["credit_spent_before_usd"], r["credit_stop_usd"]) == (80.0, 85.0)
    # Settling b at $5 frees room; a reconciliation made since counts too.
    spent.append({"event": "settled", "approval_id": "b", "actual_usd": 5.0, "time_utc": "2026-12-19T11:00:00+00:00"})
    assert mb.spent_since(spent, CREDIT["as_of_utc"]) == 65.0
    spent.append({"event": "reconciled", "budget_line": "main", "adjustment_usd": 1.5, "time_utc": "2026-12-19T12:00:00+00:00"})
    assert mb.spent_since(spent, CREDIT["as_of_utc"]) == 66.5
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[])["credit_stop_usd"] is None  # no credit recorded


def test_a_launch_is_estimated_from_measured_seconds_per_step():
    budget = {**BUDGET, "overhead_hours": 0.25}
    # The check run is 100 steps: 100 x 36 s = 1 h, plus 0.25 h, at $2.61 an hour.
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=[], sec_per_step=36.0, max_usd=4.0)
    assert (r["estimate_hours"], r["estimate_usd"], r["sec_per_step"]) == (1.25, 3.26, 36.0)
    assert r["worst_case_usd"] == pytest.approx(6.52, abs=0.01)  # the reservation is still the worst case
    with pytest.raises(mb.BudgetRefused, match=r"estimated \$3.26 .* is above --max-usd \$3.00"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=[], sec_per_step=36.0, max_usd=3.0)
    with pytest.raises(mb.BudgetRefused, match="does not fit in --max-hours 1.0"):
        mb.evaluate(CHECK, "A100-40GB", 1.0, budget=budget, ledger=[], sec_per_step=36.0)
    with pytest.raises(mb.BudgetRefused, match="must be positive"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=[], sec_per_step=0)
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=[])["estimate_usd"] is None


def test_the_ledger_table_has_one_row_per_launch_and_one_per_reconciliation(ledger, tmp_path):
    record = mb.approve(CHECK, "A100-40GB", 2.5, max_usd=7.0)
    aid = record["approval_id"]
    mb.claim(aid)
    mb.record_started(aid, "ap-1", "fc-1")
    mb.settle(aid, 1.0, attempts=2, ended="finished")
    mb.record_billed(aid, 2.9)
    other = mb.approve(CHECK, "A100-40GB", 1.0)
    rows = mb.ledger_rows(mb.read_ledger())
    assert [r["approval_id"] for r in rows] == [aid, other["approval_id"]]
    first = rows[0]
    assert (first["app_id"], first["containers"], first["ended"], first["actual_hours"]) == ("ap-1", 2, "finished", 1.0)
    assert (first["hours_x_rate_usd"], first["billed_usd"], first["cost_usd"], first["cost_source"]) == (2.61, 2.9, 2.9, "billed")
    assert (rows[1]["cost_usd"], rows[1]["cost_source"]) == (other["worst_case_usd"], "worst case")
    assert set(first) == set(mb.CSV_COLUMNS)
    # A test's ledger never reaches the repository's table.
    assert mb.LEDGER_FILE != mb.REPO_LEDGER_FILE


def test_the_repo_table_is_the_repo_ledger():
    """results/modal_ledger.csv is what write_csv gives for modal/ledger.jsonl now."""
    import csv

    if not (mb.CSV_FILE.exists() and mb.REPO_LEDGER_FILE.exists()):
        pytest.skip("the ledger is not part of the Modal image")
    with open(mb.CSV_FILE, newline="") as f:
        table = list(csv.DictReader(f))
    rows = mb.ledger_rows(mb.read_ledger(mb.REPO_LEDGER_FILE))
    assert len(table) == len(rows)
    for got, want in zip(table, rows):
        assert got["run_id"] == want["run_id"] and got["cost_source"] == want["cost_source"]
        assert float(got["cost_usd"]) == pytest.approx(want["cost_usd"])
    budget = mb.load_budget(mb.BUDGET_FILE)
    assert budget["credit"]["stop_fraction"] == 0.85 and budget["total_cap_usd"] == 130.0
