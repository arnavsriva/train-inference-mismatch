"""The 0.5B grid (P4): its run files, the status table and the quicklook figure."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from mismatch_rl import grid  # noqa: E402
from mismatch_rl import runconfig as rc  # noqa: E402

SCRIPTS = rc.REPO_ROOT / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_grid_is_four_conditions_by_three_seeds_in_the_spec_order():
    order = grid.launch_order()
    assert len(order) == len(set(order)) == 12
    assert {c for c, _ in order} == {"c0", "c1", "c2", "c4"} and {s for _, s in order} == {0, 1, 2}
    # C1 and C2 for all seeds first, then C4, then C0 (P4 spec).
    assert {c for c, _ in order[:6]} == {"c1", "c2"}
    assert [c for c, _ in order[6:9]] == ["c4"] * 3 and [c for c, _ in order[9:]] == ["c0"] * 3
    # Within the first group every seed's C1 is followed by its C2.
    assert order[:6] == [("c1", 0), ("c2", 0), ("c1", 1), ("c2", 1), ("c1", 2), ("c2", 2)]
    assert grid.run_id("c1", 0) == "q05b__c1__s0"  # the id format CLAUDE.md uses


def test_the_grid_run_files_are_in_place_and_are_grid_runs():
    """configs/runs/ holds exactly what scripts/make_grid.py writes, and each is held to the A100 rule."""
    hashes = set()
    for condition, seed in grid.launch_order():
        path = rc.CONFIG_DIR / "runs" / f"{grid.run_id(condition, seed)}.yaml"
        assert path.read_text() == grid.run_file_text(condition, seed)
        r = rc.resolve(path)
        assert r["run"]["purpose"] == "grid" and r["run"]["phase"] == "P4"
        assert (r["run"]["total_steps"], r["run"]["seed"], r["condition"]["id"]) == (300, seed, condition.upper())
        assert rc.required_gpu(r["run"]) == "A100" and "allow_gpu" not in r["run"]
        assert rc.gpu_problem(r["run"], "NVIDIA L4") and rc.gpu_problem(r["run"], "NVIDIA A100-SXM4-40GB") is None
        hashes.add(r["config_hash"])
    assert len(hashes) == 12


def test_make_grid_writes_once_and_never_overwrites(tmp_path):
    configs = tmp_path / "configs"
    shutil.copytree(rc.CONFIG_DIR, configs)
    for path in (configs / "runs").glob("q05b__*.yaml"):
        path.unlink()

    def make(*args):
        return subprocess.run([sys.executable, str(SCRIPTS / "make_grid.py"), "--config-dir", str(configs), *args], capture_output=True, text=True)

    assert make("--check").returncode == 1  # nothing there yet
    first = make()
    assert first.returncode == 0 and "wrote 12 file(s)" in first.stdout
    again = make()
    assert again.returncode == 0 and "wrote 0 file(s)" in again.stdout
    assert make("--check").returncode == 0
    edited = configs / "runs" / "q05b__c2__s1.yaml"
    edited.write_text(edited.read_text().replace("total_steps: 300", "total_steps: 10"))
    refused = make()
    assert refused.returncode == 1 and "q05b__c2__s1.yaml exists with other contents" in refused.stdout
    assert "total_steps: 10" in edited.read_text()  # left as it was


def write_run(run_dir: Path, launches: list[tuple[str, str]], records: list[dict]) -> None:
    run_dir.mkdir(parents=True)
    meta = {"launches": [{"started_utc": start, "gpu": [{"name": gpu}]} for start, gpu in launches]}
    (run_dir / "run_meta.json").write_text(json.dumps(meta))
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


T0 = 1_800_000_000.0  # 2027-01-15T08:00:00+00:00
START = "2027-01-15T08:00:00+00:00"


def test_run_status_not_started_partial_and_done(tmp_path):
    assert grid.run_status(tmp_path / "absent")["state"] == grid.NOT_STARTED

    val0 = {"step": 0, "kind": "val_only", "time": T0 + 600, "val_acc_flex": 0.46, "val_acc_strict": 0.0}
    steps = [{"step": s, "kind": "train", "time": T0 + 600 + 36 * s} for s in range(1, 11)]
    steps[4].update(val_acc_flex=0.50, val_acc_strict=0.31)  # the validation at step 5
    write_run(tmp_path / "partial", [(START, "NVIDIA A100-SXM4-40GB")], [val0, *steps])
    s = grid.run_status(tmp_path / "partial", total_steps=20)
    assert (s["state"], s["last_step"], s["val_step"], s["val_acc_flex"]) == (grid.PARTIAL, 10, 5, 0.50)
    assert s["a100_hours"] == pytest.approx((600 + 360) / 3600) and s["other_gpu_hours"] == 0

    # The last step without its validation is not done: validation accuracy is a required metric.
    write_run(tmp_path / "no_final_val", [(START, "NVIDIA A100-SXM4-40GB")], [val0, *steps])
    assert grid.run_status(tmp_path / "no_final_val", total_steps=10)["state"] == grid.PARTIAL
    steps[9].update(val_acc_flex=0.61, val_acc_strict=0.60)
    write_run(tmp_path / "done", [(START, "NVIDIA A100-SXM4-40GB")], [val0, *steps])
    s = grid.run_status(tmp_path / "done", total_steps=10)
    assert (s["state"], s["last_step"], s["val_step"], s["val_acc_flex"]) == (grid.DONE, 10, 10, 0.61)

    # Step-0 validation only: started, nothing trained yet.
    write_run(tmp_path / "val_only", [(START, "NVIDIA A100-SXM4-40GB")], [val0])
    s = grid.run_status(tmp_path / "val_only", total_steps=10)
    assert (s["state"], s["last_step"], s["val_step"]) == (grid.PARTIAL, 0, 0)


def test_run_status_adds_up_the_hours_of_every_launch_and_keeps_other_gpus_apart(tmp_path):
    """A resumed run: launch 1 logs steps 1-6 on an A100, launch 2 (an hour later, an L4 by
    mistake) repeats steps 6-7, launch 3 dies before logging, launch 4 finishes on an A100."""
    launches = [
        (START, "NVIDIA A100-SXM4-40GB"),
        ("2027-01-15T09:00:00+00:00", "NVIDIA L4"),
        ("2027-01-15T10:00:00+00:00", "NVIDIA A100-SXM4-40GB"),
        ("2027-01-15T10:30:00+00:00", "NVIDIA A100 80GB PCIe"),
    ]
    records = [{"step": s, "kind": "train", "time": T0 + 300 * s} for s in range(1, 7)]  # ends 30 min in
    records += [{"step": s, "kind": "train", "time": T0 + 3600 + 600 * (s - 5)} for s in (6, 7)]  # ends 20 min in
    records += [{"step": s, "kind": "train", "time": T0 + 9000 + 900 * (s - 7)} for s in (8, 9, 10)]  # ends 45 min in
    records[-1].update(val_acc_flex=0.6, val_acc_strict=0.6)
    write_run(tmp_path / "resumed", launches, records)
    s = grid.run_status(tmp_path / "resumed", total_steps=10)
    assert s["state"] == grid.DONE and s["launches"] == 4
    assert s["a100_hours"] == pytest.approx(0.5 + 0.75) and s["other_gpu_hours"] == pytest.approx(20 / 60)
    assert s["gpus"] == ["NVIDIA A100-SXM4-40GB", "NVIDIA L4", "NVIDIA A100 80GB PCIe"]


def test_status_table_lists_all_twelve_runs_in_launch_order(tmp_path):
    status = load_script("status")
    val = {"step": 300, "kind": "train", "time": T0 + 7200, "val_acc_flex": 0.7, "val_acc_strict": 0.69}
    write_run(tmp_path / "q05b__c1__s0", [(START, "NVIDIA A100-SXM4-40GB")], [val])
    write_run(tmp_path / "q05b__c2__s0", [(START, "NVIDIA L4")], [{"step": 40, "kind": "train", "time": T0 + 3600}])
    rows = status.collect(tmp_path)
    assert [r["run_id"] for r in rows] == [grid.run_id(c, s) for c, s in grid.launch_order()]
    assert [r["state"] for r in rows[:3]] == [grid.DONE, grid.PARTIAL, grid.NOT_STARTED]
    text = status.table(rows)
    lines = text.splitlines()
    assert lines[0].split()[:3] == ["run", "state", "step"] and len(lines) == 2 + 12 + 2
    assert "0.700 at step 300" in lines[2] and "2.00" in lines[2]
    assert "40/300" in lines[3] and "1.00 h on another GPU" in lines[3] and "GPU: NVIDIA L4" in lines[3]
    assert lines[-1] == "1 done, 1 partial, 10 not started of 12; 2.00 A100-hours used"


def summary_rows(run_id: str, condition: str, seed: int, purpose: str, steps: int, total: int, level: float, kl: float) -> list[dict]:
    rows = [{"run_id": run_id, "step": 0, "kind": "val_only", "val_acc_flex": 0.46, "mismatch/k3_kl": None}]
    for step in range(1, steps + 1):
        val = level * step / total + 0.46 * (1 - step / total) if step % 5 == 0 else None
        rows.append({"run_id": run_id, "step": step, "kind": "train", "val_acc_flex": val, "mismatch/k3_kl": kl * (1 + 0.01 * step)})
    return [dict(r, condition=condition, seed=seed, purpose=purpose, total_steps=total) for r in rows]


def test_quicklook_draws_only_finished_grid_runs(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")
    quicklook = load_script("quicklook")
    rows = []
    rows += summary_rows("q05b__c1__s0", "C1", 0, "grid", 20, 20, 0.60, 6e-4)
    rows += summary_rows("q05b__c1__s1", "C1", 1, "grid", 20, 20, 0.64, 7e-4)
    rows += summary_rows("q05b__c2__s0", "C2", 0, "grid", 20, 20, 0.70, 1e-5)
    rows += summary_rows("q05b__c0__s0", "C0", 0, "grid", 20, 20, 0.72, 2e-11)
    rows += summary_rows("q05b__c4__s0", "C4", 0, "grid", 12, 20, 0.60, 6e-4)  # still running
    rows += summary_rows("p3_smoke_c2", "C2", 0, "smoke", 20, 20, 0.50, 1e-5)  # finished, not a grid run
    summary = pd.DataFrame(rows)

    finished = quicklook.finished_runs(summary)
    assert sorted(finished["run_id"].unique()) == ["q05b__c0__s0", "q05b__c1__s0", "q05b__c1__s1", "q05b__c2__s0"]
    c1 = quicklook.condition_series(finished, "val_acc_flex", "C1", markers=True)
    assert c1.x == [0, 5, 10, 15, 20] and c1.end_label == "C1"
    assert c1.y[-1] == pytest.approx(0.62) and (c1.lo[-1], c1.hi[-1]) == pytest.approx((0.60, 0.64))
    c2 = quicklook.condition_series(finished, "val_acc_flex", "C2", markers=True)
    assert c2.lo is None and c2.hi is None  # one seed: a line, no band

    path = tmp_path / "summary.parquet"
    summary.to_parquet(path, index=False)
    command = [sys.executable, str(SCRIPTS / "quicklook.py"), "--summary", str(path), "--out-dir", str(tmp_path / "figures")]
    done = subprocess.run([*command, "--date", "2027-01-15"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "figures" / "quicklook_2027-01-15.png").stat().st_size > 10_000
    assert "q05b__c4__s0" not in done.stdout and "p3_smoke_c2" not in done.stdout

    summary[summary["purpose"] == "smoke"].to_parquet(path, index=False)
    none = subprocess.run(command, capture_output=True, text=True)
    assert none.returncode == 1 and "no finished grid runs" in none.stdout


@pytest.mark.repo_files  # the notebook is not copied into the Modal image
def test_the_colab_notebook_rebuilds_the_summary_after_each_run_and_skips_finished_runs():
    path = rc.REPO_ROOT / "notebooks" / "colab_runner.ipynb"
    notebook = json.loads(path.read_text())
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for source in code:
        compile(source, "cell", "exec")
    run_cell = code[-1]
    order = [run_cell.index(f'sh([PY, "scripts/{name}.py"') for name in ("launch", "regrade_validation", "build_summary", "status")]
    assert order == sorted(order)  # in the loop, in this order: the summary is built on the re-grade's table (D-056)
    assert run_cell.index("if finished(config)") < order[0] and "aggregate" not in run_cell  # D-044: no aggregate.py


@pytest.mark.repo_files  # the notebook is not copied into the Modal image
def test_the_smoke_notebook_keeps_its_run_off_drive_and_tries_the_fallback_only_on_out_of_memory():
    notebook = json.loads((rc.REPO_ROOT / "notebooks" / "colab_p6_smoke.ipynb").read_text())
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for source in code:
        compile(source, "cell", "exec")
    parameters, local, run_cell, report = code[0], code[-3], code[-2], code[-1]
    configs = [line.strip().strip('",') for line in parameters.splitlines() if line.strip().startswith('"configs/runs/')]
    assert [rc.resolve(rc.REPO_ROOT / c)["run"]["run_id"] for c in configs] == [
        "p6_smoke_colab_c1_qwen15b_math_s0",
        "p6_smoke_colab_offload_c1_qwen15b_math_s0",
    ]
    # D-073: the model cache and the checkpoints stay on the VM's disk; Drive gets the small files.
    assert 'os.environ["HF_HOME"] = str(LOCAL / "hf_home")' in local and 'os.environ["RESULTS_DIR"] = str(LOCAL / "results")' in local
    assert 'ignore_patterns("checkpoints")' in run_cell and "small_files(RAW_DIR / run_id, DRIVE_RESULTS" in report
    assert run_cell.index("if outcome[config] != OOM:") < run_cell.index("free_gpu()\nprint")  # the fallback only after out-of-memory
    assert "VERDICT" in report and "aggregate" not in report
    assert report.index('sh([PY, "scripts/regrade_validation.py"])') < report.index('sh([PY, "scripts/build_summary.py"])')
