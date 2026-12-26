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
    with pytest.raises(mb.BudgetRefused, match=r"worst-case bill \$6.52 .* is above --max-usd \$5.00; \$5.00 buys 1.92 h"):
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


def test_a_line_is_reconciled_with_modals_bill_for_launches_without_an_app_id(ledger, monkeypatch):
    # The clock is fixed: the reconciliation below covers launches approved up to a named day.
    monkeypatch.setattr(mb, "now", lambda: mb.dt.datetime(2026, 12, 19, 12, tzinfo=mb.dt.timezone.utc))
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


@pytest.mark.repo_files
def test_the_repo_ledger_adds_up_and_its_table_is_that_ledger():
    """The launcher's preflight check, on the repository's own files: every record names an
    approval or a line, each launch is settled at most once, both lines are inside their
    caps, and results/modal_ledger.csv is what write_csv gives for modal/ledger.jsonl now."""
    import modal_preflight

    assert mb.REPO_LEDGER_FILE.exists() and mb.CSV_FILE.exists()
    assert modal_preflight.ledger_problems() == []
    budget = mb.load_budget(mb.BUDGET_FILE)
    assert budget["attempt_hours"] == 8 and budget["credit"] == {"total_usd": 1900.0, "stop_fraction": 0.85} and budget["total_cap_usd"] == 576.75  # batch 7b (D-079, D-080)


# --- The credit stop, the estimate from a measured speed, and the ledger as a table (D-061) ---

CREDIT = {"total_usd": 100.0, "stop_fraction": 0.85}


def test_a_launch_that_would_pass_85_percent_of_the_credit_is_refused():
    budget = {**BUDGET, "total_cap_usd": 1000.0, "credit": CREDIT}
    spent = [
        # Every row counts against the credit, whenever it was launched and on either line (D-068).
        {"event": "approved", "approval_id": "old", "worst_case_usd": 30.0, "time_utc": "2026-11-27T00:00:00+00:00", "budget_line": "fallback"},
        {"event": "approved", "approval_id": "a", "worst_case_usd": 30.0, "time_utc": "2026-12-19T09:00:00+00:00", "budget_line": "fallback"},
        {"event": "approved", "approval_id": "b", "worst_case_usd": 20.0, "time_utc": "2026-12-19T10:00:00+00:00"},
    ]
    assert mb.spent_total(spent) == 80.0
    with pytest.raises(mb.BudgetRefused, match=r"stop and ask the user: \$80.00 committed .* worst case \$6.52 passes \$85.00, 85%"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=spent)
    r = mb.evaluate(CHECK, "A100-40GB", 1.0, budget=budget, ledger=spent)  # $2.61: 82.61 of 85
    assert (r["credit_spent_before_usd"], r["credit_stop_usd"]) == (80.0, 85.0)
    # Settling b at $5 frees room; a reconciliation counts too.
    spent.append({"event": "settled", "approval_id": "b", "actual_usd": 5.0, "time_utc": "2026-12-19T11:00:00+00:00"})
    assert mb.spent_total(spent) == 65.0
    spent.append({"event": "reconciled", "budget_line": "main", "adjustment_usd": 1.5, "time_utc": "2026-12-19T12:00:00+00:00"})
    assert mb.spent_total(spent) == 66.5
    assert mb.evaluate(CHECK, "A100-40GB", 2.5, budget=BUDGET, ledger=[])["credit_stop_usd"] is None  # no credit recorded


def test_a_launch_is_estimated_from_measured_seconds_per_step():
    budget = {**BUDGET, "overhead_hours": 0.25}
    # The check run is 100 steps: 100 x 36 s = 1 h, plus 0.25 h, at $2.61 an hour.
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=budget, ledger=[], sec_per_step=36.0, max_usd=4.0)
    assert (r["estimate_hours"], r["estimate_usd"], r["sec_per_step"]) == (1.25, 3.26, 36.0)
    assert r["worst_case_usd"] == pytest.approx(6.52, abs=0.01)  # the reservation is still the worst case
    with pytest.raises(mb.BudgetRefused, match=r"estimated bill \$3.26 .* is above --max-usd \$3.00"):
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


# --- Cost is an estimate of Modal's bill: fixed per launch + multiplier x GPU-hours x price (D-062) ---

FITTED = {**BUDGET, "billed_cost": {"fixed_per_launch_usd": 0.20, "rate_multiplier": 1.30}}
H100_HOUR = 0.001097 * 3600  # $3.9492


def test_without_a_fit_the_formula_is_hours_times_the_containers_rate():
    assert mb.billed_terms(BUDGET, "H100") == (0.0, pytest.approx(mb.hourly_rate(BUDGET, "H100") / H100_HOUR))
    assert mb.billed_estimate(BUDGET, "H100", 2, 3.0) == pytest.approx(3.0 * mb.hourly_rate(BUDGET, "H100", 2))


def test_the_guard_estimates_the_bill_with_the_fitted_formula():
    assert mb.billed_terms(FITTED, "H100") == (0.20, 1.30)
    assert mb.billed_estimate(FITTED, "H100", 1, 2.0) == pytest.approx(0.20 + 1.30 * 2.0 * H100_HOUR)
    # GPU-hours are hours x GPUs; the fixed part is per launch, not per GPU.
    assert mb.billed_estimate(FITTED, "H100", 4, 2.0) == pytest.approx(0.20 + 1.30 * 8.0 * H100_HOUR)
    r = mb.evaluate(CHECK, "A100-40GB", 2.5, budget=FITTED, ledger=[])
    assert (r["billed_fixed_usd"], r["billed_multiplier"], r["gpu_hourly_usd"]) == (0.20, 1.30, 2.0988)
    assert r["worst_case_usd"] == pytest.approx(0.20 + 1.30 * 2.5 * 2.0988, abs=0.01)  # 7.02, not 2.5 h x $2.61 = 6.52
    with pytest.raises(mb.BudgetRefused, match=r"worst-case bill \$7.02 \(\$0.20 \+ 1.3 x 1 x 2.5 h x \$2.10/A100-40GB-hour\) is above --max-usd \$7.00"):
        mb.evaluate(CHECK, "A100-40GB", 2.5, budget=FITTED, ledger=[], max_usd=7.0)


def test_the_multiplier_is_never_below_what_cores_and_memory_add():
    low = {**BUDGET, "billed_cost": {"fixed_per_launch_usd": 0.20, "rate_multiplier": 1.01}}
    container = mb.hourly_rate(BUDGET, "L4") / (0.000222 * 3600)  # 1.64 on an L4
    assert mb.billed_terms(low, "L4") == (0.20, pytest.approx(container))
    assert mb.billed_estimate(low, "L4", 1, 1.0) == pytest.approx(0.20 + mb.hourly_rate(BUDGET, "L4"))


def test_a_settled_launch_holds_its_estimate_and_then_modals_bill(ledger, monkeypatch):
    monkeypatch.setattr(mb, "load_budget", lambda path=None: FITTED)
    record = mb.approve(CHECK, "A100-40GB", 2.5)
    aid = record["approval_id"]
    mb.claim(aid)
    mb.record_started(aid, "ap-1", "fc-1")
    settled = mb.settle(aid, 1.0, attempts=1, ended="finished")
    assert settled["estimated_usd"] == pytest.approx(0.20 + 1.30 * 2.0988, abs=0.01) == 2.93
    assert settled["actual_usd"] == 2.61  # hours x the container's rate, kept beside it
    assert mb.cost_of(record, mb.read_ledger()) == (2.93, "estimated")
    mb.record_billed(aid, 2.80)
    assert mb.cost_of(record, mb.read_ledger()) == (2.8, "billed")
    row = mb.ledger_rows(mb.read_ledger())[0]
    assert (row["hours_x_rate_usd"], row["estimated_billed_usd"], row["billed_usd"], row["cost_usd"]) == (2.61, 2.93, 2.8, 2.8)


def test_a_launch_settled_before_the_formula_gets_its_estimate_added(ledger):
    old = {"event": "approved", "approval_id": "old", "run_id": "r", "gpu": "H100", "n_gpus": 1, "time_utc": "2026-12-19T09:00:00+00:00",
           "max_hours": 1.0, "hourly_usd": 4.8, "worst_case_usd": 4.8}  # fmt: skip
    for r in (old, {"event": "started", "approval_id": "old", "app_id": "ap-1", "time_utc": "2026-12-19T09:00:01+00:00"},
              {"event": "settled", "approval_id": "old", "actual_hours": 0.5, "actual_usd": 2.4, "time_utc": "2026-12-19T10:00:00+00:00"}):  # fmt: skip
        mb.append_ledger(r)
    assert mb.estimate_for(old, 0.5) is None and mb.estimated_of(old, mb.read_ledger()) is None
    assert mb.cost_of(old, mb.read_ledger()) == (2.4, "settled")
    added = mb.estimate_settled(FITTED)
    assert [r["approval_id"] for r in added] == ["old"] and added[0]["event"] == "estimated"
    assert added[0]["estimated_usd"] == pytest.approx(0.20 + 1.30 * 0.5 * H100_HOUR, abs=0.01)
    assert mb.cost_of(old, mb.read_ledger()) == (added[0]["estimated_usd"], "estimated")
    assert mb.estimate_settled(FITTED) == []  # once


def test_the_fit_is_least_squares_of_the_bill_on_gpu_hours_times_price():
    ledger = []
    for i, (hours, billed) in enumerate([(0.0, 0.1), (1.0, 0.1 + 1.2 * H100_HOUR), (2.0, 0.1 + 2.4 * H100_HOUR)]):
        aid = f"a{i}"
        ledger += [
            {"event": "approved", "approval_id": aid, "run_id": "r", "gpu": "H100", "n_gpus": 1},
            {"event": "settled", "approval_id": aid, "actual_hours": hours, "actual_usd": 0.0},
            {"event": "billed", "approval_id": aid, "billed_usd": billed},
        ]
    ledger.append({"event": "approved", "approval_id": "unbilled", "run_id": "r", "gpu": "H100"})
    fit = mb.fit_billed(ledger, BUDGET, "H100")
    assert (fit["fixed_usd"], fit["multiplier"]) == (pytest.approx(0.1), pytest.approx(1.2)) and len(fit["points"]) == 3
    assert mb.fit_billed(ledger, BUDGET, "L4") is None
    assert (mb.round_up(0.1304, 0.1), mb.round_up(1.1144, 0.01), mb.round_up(0.2, 0.1)) == (0.2, 1.12, 0.2)


def test_the_plan_is_costed_with_the_formula_against_the_credit():
    budget = {**FITTED, "credit": CREDIT, "plan": [
        {"name": "a", "gpu": "H100", "launches": 3, "gpu_hours_each": 4.0, "measured_gpu_hours_each": 2.0},
        {"name": "b", "gpu": "H100", "n_gpus": 2, "launches": 1, "gpu_hours_each": 16.0, "cut": 1},
        {"name": "smoke", "allowance_usd": 10.0},
    ]}  # fmt: skip
    p = mb.projection(budget, [])
    a, b, smoke = p["rows"]
    assert a["usd"] == pytest.approx(3 * (0.20 + 1.30 * 4.0 * H100_HOUR)) and a["usd_measured"] == pytest.approx(3 * (0.20 + 1.30 * 2.0 * H100_HOUR))
    # Two GPUs for 8 hours are 16 GPU-hours, and one launch: one fixed part.
    assert b["usd"] == b["usd_measured"] == pytest.approx(0.20 + 1.30 * 16.0 * H100_HOUR) and b["gpu_hours"] == 16.0
    assert (smoke["usd"], smoke["usd_measured"]) == (10.0, 10.0)
    assert (p["stop_usd"], p["credit_usd"], p["spent_usd"]) == (85.0, 100.0, 0)
    # Nothing has run: all of the plan remains.
    assert [r["left"] for r in p["rows"]] == [3, 1, 0] and all(r["usd_left"] == r["usd"] for r in p["rows"])


def test_a_finished_run_leaves_the_remaining_plan_and_is_not_counted_twice():
    row = {"name": "a", "gpu": "H100", "launches": 3, "gpu_hours_each": 4.0, "run_ids": ["x__s0", "x__s1", "x__s2"]}
    budget = {**FITTED, "credit": CREDIT, "plan": [row, {"name": "smoke", "allowance_usd": 10.0}]}
    each = 0.20 + 1.30 * 4.0 * H100_HOUR
    approved = lambda i, run: {"event": "approved", "approval_id": i, "run_id": run, "time_utc": "2026-12-19T09:00:00+00:00", "worst_case_usd": 30.0}  # noqa: E731
    settled = lambda i, ended: {"event": "settled", "approval_id": i, "actual_hours": 4.0, "actual_usd": 20.0, "ended": ended}  # noqa: E731
    ledger = [approved("1", "x__s0"), settled("1", "finished"), approved("2", "x__s1"), settled("2", "interrupted"), approved("3", "other"), settled("3", "finished")]
    assert mb.finished_runs(ledger) == {"x__s0", "other"}
    a, smoke = mb.projection(budget, ledger)["rows"]
    # x__s0 is finished and leaves the plan; x__s1 was cut off and is still to run; a run
    # of no row changes no row. The whole row is still shown at its full cost.
    assert (a["left"], a["usd_left"], a["usd"]) == (2, pytest.approx(2 * each), pytest.approx(3 * each))
    assert smoke["usd_left"] == 10.0
    # What the three launches cost is in the spend to date.
    assert mb.projection(budget, ledger)["spent_usd"] == pytest.approx(60.0)


def test_an_early_launch_gets_its_own_bill_and_the_lines_reconciliation_is_withdrawn(ledger, monkeypatch):
    clock = {"t": mb.dt.datetime(2026, 12, 17, 12, tzinfo=mb.dt.timezone.utc)}
    monkeypatch.setattr(mb, "now", lambda: clock["t"])
    old = mb.approve(CHECK, "A100-40GB", 2.5)  # a launch from before app ids were recorded
    mb.claim(old["approval_id"])
    mb.settle(old["approval_id"], 1.0)  # $2.61 by hours x rate
    mb.reconcile("main", 2.80, "2026-12-18", "the line's bill")
    assert mb.committed(mb.read_ledger()) == pytest.approx(2.80)
    with pytest.raises(mb.BudgetRefused, match="still has settled launches without a bill"):
        mb.withdraw_reconciliation("main", "too early")
    # Three days later the launch's app is found.
    clock["t"] = mb.dt.datetime(2026, 12, 20, 12, tzinfo=mb.dt.timezone.utc)
    with pytest.raises(mb.BudgetRefused, match="app id .* and how it was found"):
        mb.identify_app(old["approval_id"], "ap-OLD", "")
    record = mb.identify_app(old["approval_id"], "ap-OLD", "its console log names this app")
    assert (record["event"], mb.app_of(old["approval_id"], mb.read_ledger())) == ("identified", "ap-OLD")
    with pytest.raises(mb.BudgetRefused, match="already has the app ap-OLD"):
        mb.identify_app(old["approval_id"], "ap-OTHER", "again")
    mb.record_billed(old["approval_id"], 2.80)
    # Bill and reconciliation would now count the difference twice ...
    assert mb.committed(mb.read_ledger()) == pytest.approx(2.80 + 0.19)
    withdrawn = mb.withdraw_reconciliation("main", "each launch has its own bill")
    assert (withdrawn["withdrawn"], withdrawn["adjustment_usd"], withdrawn["through"]) == (True, -0.19, "2026-12-18")
    # ... and after the withdrawal the line is Modal's bill again, row by row.
    after = mb.read_ledger()
    assert mb.committed(after) == pytest.approx(2.80) and mb.cost_of(old, after) == (2.80, "billed")
    assert mb.spent_total(after) == pytest.approx(2.80)
    rows = mb.ledger_rows(after)
    assert (rows[0]["app_id"], rows[0]["billed_usd"], rows[0]["cost_source"]) == ("ap-OLD", 2.80, "billed")
    assert "withdrawn" in rows[-1]["run_id"] and sum(r["cost_usd"] for r in rows) == pytest.approx(2.80)
    with pytest.raises(mb.BudgetRefused, match="no reconciliation to withdraw"):
        mb.withdraw_reconciliation("main", "twice")
    new = mb.approve(CHECK, "A100-40GB", 1.0)
    with pytest.raises(mb.BudgetRefused, match="already the app of approval"):
        mb.identify_app(new["approval_id"], "ap-OLD", "the same app")


def test_spend_to_date_is_every_row_of_the_ledger_and_all_of_it_counts_against_the_credit():
    row = {"name": "a", "gpu": "H100", "launches": 1, "gpu_hours_each": 4.0}
    budget = {**FITTED, "total_cap_usd": 1000.0, "credit": {"total_usd": 1000.0, "stop_fraction": 0.85}, "plan": [row]}
    approved = lambda i, when, line: {"event": "approved", "approval_id": i, "run_id": i, "time_utc": when, "worst_case_usd": 99.0, "budget_line": line}  # noqa: E731
    settled = lambda i, usd: {"event": "settled", "approval_id": i, "actual_hours": 1.0, "actual_usd": usd}  # noqa: E731
    ledger = [
        approved("c0", "2026-12-17T18:00:00+00:00", "fallback"), settled("c0", 120.0),  # the C0 batch, on the fallback line
        approved("p5", "2026-12-19T09:00:00+00:00", "main"), settled("p5", 5.0),
    ]  # fmt: skip
    p = mb.projection(budget, ledger)
    assert (p["spent_usd"], p["stop_usd"], p["credit_usd"]) == (125.0, 850.0, 1000.0)
    # The guard counts the same $125: a launch on the main line starts from it.
    assert mb.evaluate(CHECK, "A100-40GB", 1.0, budget=budget, ledger=ledger)["credit_spent_before_usd"] == 125.0


def test_a_run_that_ended_early_and_is_not_run_again_leaves_the_remaining_plan():
    row = {"name": "a", "gpu": "H100", "launches": 3, "gpu_hours_each": 4.0, "run_ids": ["x__s0", "x__s1", "x__s2"]}
    budget = lambda ended: {**FITTED, "credit": CREDIT, "plan": [{**row, "ended_run_ids": ended}]}  # noqa: E731
    each = 0.20 + 1.30 * 4.0 * H100_HOUR
    approved = lambda i, run: {"event": "approved", "approval_id": i, "run_id": run, "time_utc": "2026-12-19T09:00:00+00:00", "worst_case_usd": 30.0}  # noqa: E731
    settled = lambda i, ended: {"event": "settled", "approval_id": i, "actual_hours": 4.0, "actual_usd": 20.0, "ended": ended}  # noqa: E731
    ledger = [approved("1", "x__s0"), settled("1", "finished"), approved("2", "x__s1"), settled("2", "interrupted")]
    # x__s1 was cut off: without the row saying so it is still to run.
    assert mb.projection(budget([]), ledger)["rows"][0]["left"] == 2
    (a,) = mb.projection(budget(["x__s1"]), ledger)["rows"]
    assert (a["left"], a["usd_left"], a["usd"]) == (1, pytest.approx(each), pytest.approx(3 * each))
    # A run named both finished and ended is counted once.
    assert mb.projection(budget(["x__s0", "x__s1"]), ledger)["rows"][0]["left"] == 1
    with pytest.raises(mb.BudgetRefused, match="ended_run_ids names"):
        mb.projection(budget(["y__s0"]), ledger)


@pytest.mark.parametrize("run_ids", [["x__s0"], ["x__s0", "x__s0"], ["x__s0", "y__s0"]])
def test_a_plan_row_must_name_each_of_its_launches_once(run_ids):
    plan = [
        {"name": "a", "gpu": "H100", "launches": 2, "gpu_hours_each": 4.0, "run_ids": run_ids},
        {"name": "b", "gpu": "H100", "launches": 1, "gpu_hours_each": 4.0, "run_ids": ["y__s0"]},
    ]
    with pytest.raises(mb.BudgetRefused, match="run_ids must name each"):
        mb.projection({**FITTED, "credit": CREDIT, "plan": plan}, [])


@pytest.mark.repo_files
def test_the_repo_plan_counts_the_first_15b_run_as_seed_0_of_c1_and_prices_the_evaluation_jobs():
    rows = mb.projection(mb.load_budget(mb.BUDGET_FILE), [])["rows"]
    holding = [r for r in rows if "q15b__c1__s0" in (r.get("run_ids") or [])]
    assert len(holding) == 1 and holding[0]["launches"] == 9 and holding[0]["n_gpus"] == 2
    assert {"q15b__c1__s1", "q15b__c1__s2"} <= set(holding[0]["run_ids"])
    # D-065 kept the P8 evaluations on Colab and out of this plan. Since D-082 they run on
    # Modal: one row, the two full jobs on the fallback line's GPU, one GPU each (D-083).
    evals = [r for r in rows if "eval" in r["name"].lower()]
    assert len(evals) == 1 and evals[0]["run_ids"] == ["p8_eval_q05b", "p8_eval_q15b"]
    assert (evals[0]["gpu"], evals[0].get("n_gpus", 1), evals[0]["launches"]) == ("A100-80GB", 1, 2)


@pytest.mark.repo_files
def test_the_repo_formula_covers_every_bill_it_was_fitted_to():
    budget, ledger = mb.load_budget(mb.BUDGET_FILE), mb.read_ledger(mb.REPO_LEDGER_FILE)
    fixed, multiplier = mb.billed_terms(budget, "H100")
    assert (fixed, multiplier) == (0.20, 1.12)
    fit = mb.fit_billed(ledger, budget, "H100")
    fitted_to = budget["billed_cost"]["least_squares"]["launches"]
    points = [p for p in fit["points"] if p["approval_id"] in fitted_to]
    assert len(points) == len(fitted_to) == 3
    for p in points:
        assert fixed + multiplier * p["base_usd"] >= p["billed_usd"] - 0.005


# ---- P8 evaluation jobs (D-082) ---------------------------------------------------------


def eval_batch(**changes) -> dict:
    return with_batch(runs=["p8_eval_smoke"], reason="user_waived_24h_rule", decision="D-082", **changes)


def test_an_evaluation_job_is_a_fallback_launch_on_one_gpu(observations):
    r = mb.evaluate(None, "A100-80GB", 0.5, budget=eval_batch(), ledger=[], max_usd=2.0, job="p8_eval_smoke")
    assert (r["run_id"], r["kind"], r["budget_line"], r["n_gpus"], r["config"]) == ("p8_eval_smoke", "eval", "fallback", 1, "configs/eval_jobs.yaml")
    assert "evaluation of saved checkpoints" in r["allowed_because"] and "O-900" in r["allowed_because"]
    assert r["worst_case_usd"] == mb.evaluate(SMOKE, "A100-80GB", 0.5, budget=with_batch(), ledger=[])["worst_case_usd"]
    # A run's record has no kind: modal/app.py starts launch.py for it.
    assert "kind" not in mb.evaluate(SMOKE, "A100-80GB", 0.5, budget=with_batch(), ledger=[])


def test_an_evaluation_job_needs_a_batch_the_user_approved_and_the_fallback_gpu(observations):
    with pytest.raises(mb.BudgetRefused, match="only in a batch the user approved"):
        mb.evaluate(None, "A100-80GB", 0.5, budget=BUDGET, ledger=[], job="p8_eval_smoke")
    with pytest.raises(mb.BudgetRefused, match="not an evaluation job"):
        mb.evaluate(None, "A100-80GB", 0.5, budget=eval_batch(), ledger=[], job="p8_eval_nothing")
    with pytest.raises(mb.BudgetRefused, match="A100-80GB"):
        mb.evaluate(None, "H100", 0.5, budget=eval_batch(), ledger=[], job="p8_eval_smoke")
    with pytest.raises(mb.BudgetRefused, match="above --max-usd"):
        mb.evaluate(None, "A100-80GB", 5.0, budget=eval_batch(), ledger=[], job="p8_eval_smoke", max_usd=2.0)
    with pytest.raises(mb.BudgetRefused, match="either a run config or an evaluation job"):
        mb.evaluate(SMOKE, "A100-80GB", 0.5, budget=eval_batch(), ledger=[], job="p8_eval_smoke")
    with pytest.raises(mb.BudgetRefused, match="either a run config or an evaluation job"):
        mb.evaluate(None, "A100-80GB", 0.5, budget=eval_batch(), ledger=[])

