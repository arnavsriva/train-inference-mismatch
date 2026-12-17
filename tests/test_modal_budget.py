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
