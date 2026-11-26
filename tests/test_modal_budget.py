"""Nothing launches on Modal unless the budget check approves it (CLAUDE.md, DECISIONS.md D-017)."""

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
        "gpu_per_second": {"L4": 0.000222, "A100-40GB": 0.000583},
        "cpu_core_per_second": 0.0000131,
        "memory_gib_per_second": 0.00000222,
    },
    "resources": {"cpu_cores": 4, "memory_gib": 40},
    "exceptions": {"p1_check_c1_qwen05b_gsm8k_s0": "D-017"},
}


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(mb, "LEDGER_FILE", path)
    monkeypatch.setattr(mb, "load_budget", lambda path=None: BUDGET)
    return path


def test_hourly_rate_is_gpu_plus_cpu_plus_memory():
    # 0.000583*3600 + 4*0.0000131*3600 + 40*0.00000222*3600
    assert mb.hourly_rate(BUDGET, "A100-40GB") == pytest.approx(2.0988 + 0.18864 + 0.31968)
    assert mb.hourly_rate(BUDGET, "L4", n_gpus=2) == pytest.approx(2 * 0.7992 + 0.18864 + 0.31968)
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
