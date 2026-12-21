"""scripts/modal_preflight.py: what can be checked on the launching machine is checked there, before Modal is called (D-062)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_budget as mb  # noqa: E402
import modal_launch as ml  # noqa: E402
import modal_preflight as mp  # noqa: E402

CHECK = REPO_ROOT / "configs" / "runs" / "p1_check_c1_qwen05b_gsm8k_s0.yaml"
BUDGET = {
    "total_cap_usd": 30.0,
    "rates": {"read_on": "2026-12-19", "gpu_per_second": {"A100-40GB": 0.000583}, "cpu_core_per_second": 0.0000131, "memory_gib_per_second": 0.00000222},
    "resources": {"cpu_cores": 4, "memory_gib": 40},
    "exceptions": {"p1_check_c1_qwen05b_gsm8k_s0": "D-017"},
}
APP = '''
image = (
    modal.Image.from_registry(CUDA_IMAGE)
    .add_local_file(REPO / "requirements.txt", "/repo/requirements.txt", copy=True)
    .add_local_dir(REPO / "src", "/repo/src", ignore=["**/__pycache__/**"])
    .add_local_file(REPO / "modal" / "budget.yaml", "/repo/modal/budget.yaml")
)
tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not repo_files"], cwd="/repo", env=env)
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A ledger, its table and a budget of our own."""
    monkeypatch.setattr(mb, "LEDGER_FILE", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(mb, "REPO_LEDGER_FILE", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(mb, "CSV_FILE", tmp_path / "modal_ledger.csv")
    monkeypatch.setattr(mb, "load_budget", lambda path=None: BUDGET)
    monkeypatch.setattr(mp, "file_problems", lambda root=None: [])
    monkeypatch.setattr(mp, "modal_problems", lambda: [])
    # Not here: that check runs this very test suite.
    monkeypatch.setattr(mp, "image_test_problems", lambda root=None: ([], {}))
    mb.write_csv()
    return tmp_path


def test_the_image_paths_are_read_from_the_app_itself():
    assert mp.image_paths(APP) == ["requirements.txt", "src", "modal/budget.yaml"]


def test_a_missing_file_is_found_before_the_launch(tmp_path):
    (tmp_path / "modal").mkdir()
    (tmp_path / "modal" / "app.py").write_text(APP)
    problems = mp.file_problems(tmp_path)
    assert "requirements.txt is missing (sent to the image)" in problems and "src is missing (sent to the image)" in problems
    assert "modal/ledger.jsonl is missing (read by the launcher)" in problems
    for path in ("requirements.txt", "modal/budget.yaml", "modal/ledger.jsonl", "scripts/launch.py", "scripts/modal_budget.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    (tmp_path / "src").mkdir()
    assert mp.file_problems(tmp_path) == []
    # The image's own test run must leave out the tests that need the checkout.
    (tmp_path / "modal" / "app.py").write_text(APP.replace(', "-m", "not repo_files"', ""))
    assert any("not repo_files" in p for p in mp.file_problems(tmp_path))
    (tmp_path / "modal" / "app.py").unlink()
    assert mp.file_problems(tmp_path) == ["modal/app.py is missing"]


def test_a_table_that_is_not_the_ledger_is_found_before_the_launch(world):
    assert mp.ledger_problems() == []
    record = mb.approve(CHECK, "A100-40GB", 1.0)  # rewrites the table too
    assert mp.ledger_problems() == []
    (world / "modal_ledger.csv").write_text((world / "modal_ledger.csv").read_text().replace(record["approval_id"], "edited-by-hand"))
    assert any("is not the ledger as a table" in p for p in mp.ledger_problems())
    (world / "modal_ledger.csv").unlink()
    assert any("is missing" in p for p in mp.ledger_problems())


def test_a_malformed_ledger_is_found_before_the_launch(world):
    mb.append_ledger({"event": "settled", "approval_id": "nobody", "actual_usd": 1.0})
    assert any("names no approval" in p for p in mp.ledger_problems())
    (world / "ledger.jsonl").write_text('{"event": "refunded"}\n')
    assert any("unknown event 'refunded'" in p for p in mp.ledger_problems())
    (world / "ledger.jsonl").write_text("not json\n")
    assert any("not valid JSON lines" in p for p in mp.ledger_problems())
    over = {"event": "approved", "approval_id": "a", "run_id": "r", "gpu": "H100", "time_utc": "t", "max_hours": 1, "hourly_usd": 1, "worst_case_usd": 31.0}
    (world / "ledger.jsonl").write_text(__import__("json").dumps(over) + "\n")
    assert any("the main line has $31.00 committed against a cap of $30.00" in p for p in mp.ledger_problems())


def test_a_config_must_be_a_run_file_named_after_its_run_id(tmp_path):
    problems, resolved = mp.config_problems(CHECK)
    assert problems == [] and resolved["run"]["run_id"] == "p1_check_c1_qwen05b_gsm8k_s0"
    assert mp.config_problems(tmp_path / "nothing.yaml") == ([f"{tmp_path / 'nothing.yaml'} does not exist"], None)
    copy = tmp_path / "renamed.yaml"
    copy.write_text(CHECK.read_text())
    problems, _ = mp.config_problems(copy)
    assert any("is not in configs/runs/" in p for p in problems)
    bad = tmp_path / "bad.yaml"
    bad.write_text(CHECK.read_text() + "learning_rate: 1.0\n")
    problems, resolved = mp.config_problems(bad)
    assert resolved is None and any("does not resolve" in p for p in problems)


def test_the_preflight_passes_and_records_nothing(world):
    passed, lines = mp.preflight(CHECK, "A100-40GB", 2.5, max_usd=7.0)
    assert passed and [line.split()[0] for line in lines] == ["files", "ledger", "config", "modal", "tests", "budget"]
    assert all(" ok: " in line for line in lines) and "worst-case bill $6.52" in lines[-1]
    assert mb.read_ledger() == []


def test_the_preflight_fails_on_a_refused_budget_or_a_failed_check(world, monkeypatch):
    passed, lines = mp.preflight(CHECK, "A100-40GB", 2.5, max_usd=5.0)
    assert not passed and "budget  REFUSED: worst-case bill $6.52" in lines[-1] and "is above --max-usd $5.00" in lines[-1]
    monkeypatch.setattr(mp, "file_problems", lambda root=None: ["tests is missing (sent to the image)"])
    passed, lines = mp.preflight(CHECK, "A100-40GB", 2.5)
    assert not passed and "files   FAILED: tests is missing (sent to the image)" in lines[0] and " ok: " in lines[-1]
    assert "  tests   not run: files are missing" in lines
    # Without a valid ledger the budget cannot be judged, and is not.
    (world / "modal_ledger.csv").unlink()
    passed, lines = mp.preflight(CHECK, "A100-40GB", 2.5)
    assert not passed and "budget  not checked" in lines[-1]


def launcher(monkeypatch, *argv) -> tuple[int, list]:
    calls = []
    monkeypatch.setattr(ml.subprocess, "run", lambda command, **kw: calls.append(command) or type("R", (), {"returncode": 0})())
    monkeypatch.setattr(ml, "modal_command", lambda: ["modal"])
    monkeypatch.setattr(sys, "argv", ["modal_launch.py", "--config", str(CHECK), "--gpu", "A100-40GB", "--max-hours", "2.5", *argv])
    return ml.main(), calls


def test_the_launcher_calls_modal_only_after_the_preflight_passes(world, monkeypatch, capsys):
    code, calls = launcher(monkeypatch, "--max-usd", "5")
    assert code == 1 and calls == [] and mb.read_ledger() == []
    assert "PREFLIGHT FAILED: nothing was recorded and Modal was not called" in capsys.readouterr().out
    code, calls = launcher(monkeypatch, "--preflight-only")
    assert code == 0 and calls == [] and mb.read_ledger() == []
    assert "PREFLIGHT PASSED" in capsys.readouterr().out
    monkeypatch.setattr(mp, "file_problems", lambda root=None: ["tests is missing (sent to the image)"])
    code, calls = launcher(monkeypatch)
    assert code == 1 and calls == [] and mb.read_ledger() == []
    monkeypatch.setattr(mp, "file_problems", lambda root=None: [])
    code, calls = launcher(monkeypatch)
    assert code == 0 and calls == [["modal", "run", "--detach", "modal/app.py"]]
    assert [r["event"] for r in mb.read_ledger()] == ["approved"]


def image_like(tmp_path, test_source: str) -> Path:
    """A tiny checkout: an app that sends `tests` and pytest.ini to the image, and one test."""
    (tmp_path / "modal").mkdir()
    (tmp_path / "modal" / "app.py").write_text('image = base.add_local_dir(REPO / "tests", "/repo/tests").add_local_file(REPO / "pytest.ini", "/repo/pytest.ini")\n')
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = tests\nmarkers =\n    repo_files: needs the checkout\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_it.py").write_text(test_source)
    (tmp_path / "ledger.jsonl").write_text("{}\n")  # in the checkout, not sent to the image
    return tmp_path


NEEDS_THE_CHECKOUT = "from pathlib import Path\nimport pytest\n{mark}\ndef test_ledger():\n    assert (Path(__file__).parents[1] / 'ledger.jsonl').exists()\n"


def test_a_test_that_needs_a_file_the_image_lacks_fails_before_the_launch(tmp_path):
    root = image_like(tmp_path, NEEDS_THE_CHECKOUT.format(mark=""))
    problems, left_out = mp.image_test_problems(root)
    assert "fail in a copy of the image's files" in problems[0] and any("test_it.py::test_ledger" in p for p in problems)
    assert left_out == {}


def test_a_test_marked_repo_files_is_left_out_of_the_images_run(tmp_path):
    marked = NEEDS_THE_CHECKOUT.format(mark="@pytest.mark.repo_files") + "def test_other():\n    assert True\n"
    assert mp.image_test_problems(image_like(tmp_path, marked)) == ([], {})


def test_a_test_file_that_needs_a_package_missing_here_is_left_to_the_container(tmp_path):
    root = image_like(tmp_path, "def test_fine():\n    assert True\n")
    (root / "tests" / "test_gpu.py").write_text("import a_package_of_the_pinned_stack\n\ndef test_gpu():\n    assert True\n")
    assert mp.image_test_problems(root) == ([], {"tests/test_gpu.py": "a_package_of_the_pinned_stack"})
    # A module of this repository that the image does not get is not excused.
    (root / "modal" / "helper_of_ours.py").write_text("X = 1\n")
    (root / "tests" / "test_ours.py").write_text("import helper_of_ours\n\ndef test_ours():\n    assert True\n")
    problems, left_out = mp.image_test_problems(root)
    assert "tests/test_ours.py" not in left_out and any("tests/test_ours.py" in p for p in problems)


@pytest.mark.repo_files
def test_the_repo_passes_its_own_file_checks():
    assert mp.file_problems() == []
    sent = mp.image_paths()
    assert {"requirements.txt", "requirements.lock", "src", "scripts", "configs", "tests", "pytest.ini", "modal/budget.yaml"} <= set(sent)
    # Nothing that holds results, secrets or the ledger goes to the image.
    assert not any(p.startswith(("results", ".env")) or p.endswith("ledger.jsonl") for p in sent)
