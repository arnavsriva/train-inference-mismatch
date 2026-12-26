"""P8: which checkpoints are evaluated, how one is scored, and how the table is built (D-081).

No GPU and no vLLM: the engine is replaced by an object that answers from a table.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mismatch_rl import data, evalplan, evalrun, evalsets  # noqa: E402

SPEC = {
    "spec_version": 1,
    "engine": {"name": "vllm", "dtype": "bfloat16", "quantization": None, "gpu_memory_utilization": 0.9},
    "checkpoints": {"every": 100, "final": True},
    "datasets": {"math500": {}, "gsm8k500": {}},
    "modes": {"greedy": {"temperature": 0.0, "samples": 1}, "sample": {"temperature": 0.6, "samples": 4}},
    "sampling": {"top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "seed": 0},
}


# --- the plan --------------------------------------------------------------------------------


def test_every_hundredth_checkpoint_and_the_last_one():
    assert evalplan.wanted_steps([100, 200, 275, 300], 300, 100) == [100, 200, 300]
    assert evalplan.wanted_steps([100, 200, 300, 375, 400], 400, 100) == [100, 200, 300, 400]
    # A run the stop rule ended: its last checkpoint is not a multiple of 100.
    assert evalplan.wanted_steps([100, 125], 125, 100) == [100, 125]
    assert evalplan.wanted_steps([100, 200, 250, 275], 275, 100) == [100, 200, 275]


def test_a_save_that_did_not_finish_is_never_evaluated():
    assert evalplan.wanted_steps([100, 200, 225], 200, 100) == [100, 200]
    assert evalplan.wanted_steps([100], None, 100) == []
    assert evalplan.wanted_steps([], 0, 100) == []


def test_the_grid_runs_are_the_runs_evaluated():
    runs = evalplan.grid_runs()
    ids = {r["run_id"] for r in runs}
    assert len(runs) == 32 and all(r["purpose"] == "grid" for r in runs)
    assert {"q7b__c1__s0", "q7b__c2__s0"} <= ids  # the 7B runs of P10 (D-089)
    assert {f"q15b__{c}__s{s}" for c in ("c1", "c2", "c3", "c4") for s in (0, 1, 2)} <= ids
    assert {f"q05b__{c}__s{s}" for c in ("c0", "c1", "c2", "c3", "c4", "c1h100") for s in (0, 1, 2)} <= ids
    assert not any(i.startswith(("p1_", "p2_", "p3_", "p5_", "p6_", "p7_")) for i in ids)


def record(run_id="q05b__c1__s0", step=100, spec=SPEC, **changes):
    results = [{"dataset": d, "mode": m} for d, m in evalplan.cells(spec)]
    return {"run_id": run_id, "step": step, "smoke": False, "spec_hash": evalplan.spec_hash(spec), "results": results, **changes}


def put(raw: Path, rec: dict, name: str | None = None) -> None:
    folder = evalplan.record_dir(raw, rec["run_id"], rec["step"])
    folder = folder.with_name(name) if name else folder
    folder.mkdir(parents=True)
    (folder / evalplan.RECORD_FILE).write_text(json.dumps(rec))


def test_a_checkpoint_is_done_only_under_the_present_spec_and_in_full(tmp_path):
    assert evalplan.record_problem(record(), SPEC) is None
    assert evalplan.record_problem(None, SPEC) == "not evaluated"
    assert "smoke" in evalplan.record_problem(record(smoke=True), SPEC)
    changed = {**SPEC, "sampling": {**SPEC["sampling"], "seed": 1}}
    assert "another" in evalplan.record_problem(record(), changed)
    assert "missing" in evalplan.record_problem(record(results=[{"dataset": "math500", "mode": "greedy"}]), SPEC)


def test_the_plan_skips_what_has_a_record_or_is_in_the_table(tmp_path):
    put(tmp_path, record(step=100))
    table = [{"run_id": "q05b__c1__s0", "step": 200, "dataset": d, "mode": m, "spec_hash": evalplan.spec_hash(SPEC)} for d, m in evalplan.cells(SPEC)]
    entries = evalplan.plan({"q05b__c1__s0": ([100, 200, 275, 300], 300)}, SPEC, tmp_path, table)
    assert [(e["step"], e["done"], e["final"]) for e in entries] == [(100, True, False), (200, True, False), (300, False, True)]
    assert entries[2]["why_not"] == "not evaluated"
    # Rows for only part of a checkpoint, or under another spec, do not cover it.
    assert evalplan.done_in_table(table[:-1], SPEC) == set()
    assert evalplan.done_in_table([{**r, "spec_hash": "x"} for r in table], SPEC) == set()


# --- the spec --------------------------------------------------------------------------------


def test_the_spec_is_bf16_vllm_with_the_sets_and_modes_of_the_task():
    spec = evalplan.load_spec()
    assert spec["engine"] == {"name": "vllm", "dtype": "bfloat16", "quantization": None, "gpu_memory_utilization": 0.9}
    assert spec["checkpoints"] == {"every": 100, "final": True}
    assert list(spec["datasets"]) == ["math500", "gsm8k500", "aime2024"]
    assert spec["modes"] == {"greedy": {"temperature": 0.0, "samples": 1}, "sample": {"temperature": 0.6, "samples": 4}}
    assert [spec["datasets"][d]["problems"] for d in spec["datasets"]] == [500, 500, 30]


def test_the_spec_names_the_validation_sets_the_runs_used():
    spec = evalplan.load_spec()
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text())["task"]
    math = yaml.safe_load((REPO_ROOT / "configs" / "models" / "qwen15b_math.yaml").read_text())["task"]
    gsm8k, math500 = spec["datasets"]["gsm8k500"], spec["datasets"]["math500"]
    assert (gsm8k["repo"], gsm8k["config"], gsm8k["revision"], gsm8k["val_ids"]) == (base["dataset"], base["dataset_config"], base["dataset_revision"], base["val_ids"])
    assert (math500["repo"], math500["revision"]) == (math["val_dataset"], math["val_dataset_revision"])


# --- the test sets ---------------------------------------------------------------------------


def test_aime_rows_are_boxed_whole_numbers_in_the_order_of_their_ids():
    rows = evalsets.aime_rows([{"id": "61", "problem": "Q2", "answer": "073"}, {"id": "60", "problem": "Q1", "answer": "204"}], "HuggingFaceH4/aime_2024")
    assert [(r["row"], r["ground_truth"]) for r in rows] == [(60, "\\boxed{204}"), (61, "\\boxed{73}")]
    assert rows[0]["prompt"] == [{"role": "user", "content": f"Q1 {data.MATH_INSTRUCTION}"}] and rows[0]["dataset"] == "aime2024"
    with pytest.raises(ValueError, match="whole number"):
        evalsets.aime_rows([{"id": "1", "problem": "Q", "answer": "1/2"}], "x")


def test_gsm8k_rows_are_the_listed_problems_with_the_hashes_instruction():
    test = [{"prompt": [{"role": "user", "content": f"Q{i} {data.GSM8K_INSTRUCTION}"}], "reward_model": {"ground_truth": str(i)}, "extra_info": {"index": i}} for i in range(5)]
    rows = evalsets.gsm8k500_rows(test, [3, 1])
    assert [(r["row"], r["ground_truth"], r["prompt"][0]["content"]) for r in rows] == [(1, "1", f"Q1 {data.GSM8K_INSTRUCTION}"), (3, "3", f"Q3 {data.GSM8K_INSTRUCTION}")]
    with pytest.raises(ValueError, match="no problem"):
        evalsets.gsm8k500_rows(test, [9])


def test_math500_rows_keep_the_files_order_and_box_the_reference():
    rows = evalsets.math500_rows([{"problem": "P", "answer": "\\frac{1}{2}", "level": 3, "subject": "Algebra", "unique_id": "u"}], "HuggingFaceH4/MATH-500")
    assert rows == [{"dataset": "math500", "row": 0, "prompt": [{"role": "user", "content": f"P {data.MATH_INSTRUCTION}"}], "ground_truth": "\\boxed{\\frac{1}{2}}"}]


# --- one evaluation --------------------------------------------------------------------------

SETS = {
    "math500": [{"dataset": "math500", "row": i, "prompt": [{"role": "user", "content": f"m{i}"}], "ground_truth": "\\boxed{7}"} for i in range(3)],
    "gsm8k500": [{"dataset": "gsm8k500", "row": i, "prompt": [{"role": "user", "content": f"g{i}"}], "ground_truth": "18"} for i in (4, 9)],
}


def encode(messages):
    return [ord(c) for c in messages[0]["content"]]


class TableEngine:
    """Answers correctly for greedy requests and for samples 0 and 1; samples 2 and 3 are wrong, and sample 3 is cut off."""

    def generate(self, requests):
        out = []
        for r in requests:
            right = "The answer is \\boxed{7}" if r["dataset"] == "math500" else "so 18\n#### 18"
            good = r["mode"] == "greedy" or r["sample"] < 2
            cut = r["mode"] == "sample" and r["sample"] == 3
            out.append({"text": right if good else "I am not sure", "tokens": 1024 if cut else 12, "finish_reason": "length" if cut else "stop"})
        return out


def test_one_request_per_response_with_its_own_seed():
    requests = evalrun.build_requests(SETS, SPEC, encode)
    assert len(requests) == (3 + 2) * (1 + 4)
    sampled = [r for r in requests if r["mode"] == "sample" and r["dataset"] == "gsm8k500"]
    assert [(r["row"], r["sample"], r["seed"], r["temperature"]) for r in sampled[:5]] == [
        (4, 0, 4, 0.6), (4, 1, 100_004, 0.6), (4, 2, 200_004, 0.6), (4, 3, 300_004, 0.6), (9, 0, 9, 0.6),
    ]  # fmt: skip
    greedy = [r for r in requests if r["mode"] == "greedy"]
    assert {r["temperature"] for r in greedy} == {0.0} and greedy[0]["prompt_ids"] == [ord("m"), ord("0")]
    assert len(evalrun.build_requests(SETS, SPEC, encode, limit=1)) == 2 * 5


def test_scores_are_the_mean_over_problems_of_the_mean_over_samples():
    pytest.importorskip("math_verify")
    requests = evalrun.build_requests(SETS, SPEC, encode)
    rows = evalrun.grade(requests, TableEngine().generate(requests), workers=2)
    results = {(r["dataset"], r["mode"]): r for r in evalrun.results(rows, SPEC)}
    assert list(results) == evalplan.cells(SPEC)
    for dataset, problems in (("math500", 3), ("gsm8k500", 2)):
        greedy, sample = results[(dataset, "greedy")], results[(dataset, "sample")]
        assert (greedy["problems"], greedy["samples"], greedy["responses"], greedy["acc_flex"], greedy["acc_strict"]) == (problems, 1, problems, 1.0, 1.0)
        assert (sample["problems"], sample["samples"], sample["responses"]) == (problems, 4, 4 * problems)
        assert sample["acc_flex"] == 0.5 and sample["acc_strict"] == 0.5 and sample["truncated_frac"] == 0.25
        assert math.isclose(sample["response_tokens_mean"], (3 * 12 + 1024) / 4)
    cut = [r for r in rows if r["finish_reason"] == "length"]
    assert cut and all(r["truncated"] and r["acc_flex"] == 0.0 for r in cut)


def test_results_refuse_a_problem_with_the_wrong_number_of_responses():
    rows = [{"dataset": "math500", "mode": "sample", "row": 0, "truncated": False, "response_tokens": 1, **dict.fromkeys(evalrun.SCORES, 1.0)}]
    with pytest.raises(ValueError, match="responses a problem"):
        evalrun.results(rows, SPEC)


def test_the_engine_refuses_anything_but_bf16_vllm_without_quantisation():
    for engine in ({**SPEC["engine"], "dtype": "float16"}, {**SPEC["engine"], "quantization": "fp8"}, {**SPEC["engine"], "name": "hf"}):
        with pytest.raises(ValueError, match="BF16"):
            evalrun.VllmEngine("x", {**SPEC, "engine": engine}, 16)


def test_a_record_is_written_responses_first_and_read_back(tmp_path):
    rows = [{"dataset": "math500", "row": 0, "response": "é \\boxed{7}"}]
    evalrun.write_record(tmp_path / "step_100", {"run_id": "r", "step": 100}, rows)
    assert sorted(p.name for p in (tmp_path / "step_100").iterdir()) == [evalplan.RECORD_FILE, evalplan.RESPONSES_FILE]
    assert evalrun.read_responses(tmp_path / "step_100") == rows
    assert json.loads((tmp_path / "step_100" / evalplan.RECORD_FILE).read_text()) == {"run_id": "r", "step": 100}


# --- the table -------------------------------------------------------------------------------


def full_record(run_id, step, final, flex, spec):
    results = [{"dataset": d, "mode": m, "problems": 500, "samples": spec["modes"][m]["samples"], "responses": 500 * spec["modes"][m]["samples"],
                "acc_flex": flex, "acc_strict": flex - 0.1, "acc_flex_v1": flex, "truncated_frac": 0.0, "response_tokens_mean": 200.0}
               for d, m in evalplan.cells(spec)]  # fmt: skip
    group = run_id.split("__")[1]
    return {
        "run_id": run_id, "step": step, "final": final, "last_checkpoint_step": 300, "smoke": False, "spec_version": 1,
        "spec_hash": evalplan.spec_hash(spec), "max_tokens": 1024,
        "run": {"condition": group[:2].upper(), "model": "qwen2.5-0.5b", "scale": "0.5b", "seed": int(run_id[-1]), "total_steps": 300, "config_hash": "h"},
        "engine": {"name": "vllm", "dtype": "bfloat16", "version": "0.24.0"},
        "library_versions": {"torch": "2.11.0", "transformers": "5.9.0", "verl": "0.9.1", "math-verify": "0.9.0"},
        "gpu": [{"name": "NVIDIA A100-SXM4-80GB"}], "platform": {"name": "modal"}, "git": {"commit": "abc", "dirty": False},
        "finished_utc": "2026-12-26T00:00:00+00:00", "results": results,
    }  # fmt: skip


def test_the_table_has_one_row_per_checkpoint_set_and_mode_and_keeps_rows_it_has_no_record_for(tmp_path):
    pytest.importorskip("pandas")
    import build_evals

    for seed, flex in ((0, 0.50), (1, 0.60), (2, 0.70)):
        put(tmp_path, full_record(f"q05b__c1__s{seed}", 300, True, flex, SPEC))
    put(tmp_path, full_record("q05b__c1__s0", 100, False, 0.4, SPEC))
    put(tmp_path, {**full_record("q05b__c1__s0", 200, False, 0.9, SPEC), "smoke": True}, name="step_200_smoke")
    old = [
        {**build_evals.record_rows(full_record("q05b__c1h100__s0", 300, True, 0.55, SPEC))[0]},
        {**build_evals.record_rows(full_record("q05b__c1__s0", 300, True, 0.1, SPEC))[0]},  # replaced by its record
        {**build_evals.record_rows(full_record("q05b__c2__s0", 300, True, 0.3, SPEC))[0], "spec_hash": "old"},
    ]
    rows, notes = build_evals.build(tmp_path, SPEC, old)
    assert len(rows) == 4 * len(evalplan.cells(SPEC)) + 1
    assert set(build_evals.COLUMNS) == set(rows[0])
    assert not any(r["run_id"] == "q05b__c2__s0" for r in rows) and any("another configs/eval.yaml" in n for n in notes)
    assert [r["acc_flex"] for r in rows if (r["run_id"], r["step"], r["dataset"], r["mode"]) == ("q05b__c1__s0", 300, "math500", "greedy")] == [0.5]
    assert {r["group"] for r in rows} == {"c1", "c1h100"}

    table = {(t["group"], t["dataset"], t["mode"]): t for t in build_evals.final_table(rows)}
    cell = table[("c1", "math500", "greedy")]
    assert (cell["seeds"], cell["steps"]) == (3, [300]) and math.isclose(cell["mean"], 0.6) and math.isclose(cell["std"], 0.1)
    single = table[("c1h100", "math500", "greedy")]
    assert single["seeds"] == 1 and math.isnan(single["std"])
    text = build_evals.table_markdown(build_evals.final_table(rows), "acc_flex", list(SPEC["datasets"]), list(SPEC["modes"]))
    assert "| 0.5b | c1 | 3 | step 300 | 0.600 ± 0.100 |" in text and "c1h100 (C1)" in text


# --- pulling a checkpoint --------------------------------------------------------------------


def test_the_model_shards_are_one_per_rank_of_one_world_size():
    import modal_fetch

    entry = lambda name, size=1: {"name": name, "type": "file", "size": size}  # noqa: E731
    two = [entry("optim_world_size_2_rank_0.pt"), entry("model_world_size_2_rank_1.pt"), entry("model_world_size_2_rank_0.pt"), entry("fsdp_config.json")]
    assert [e["name"] for e in modal_fetch.model_shards(two)] == ["model_world_size_2_rank_0.pt", "model_world_size_2_rank_1.pt"]
    with pytest.raises(modal_fetch.VolumeError, match="ranks 0 to 1"):
        modal_fetch.model_shards(two[:2])
    with pytest.raises(modal_fetch.VolumeError, match="one world size"):
        modal_fetch.model_shards([entry("model_world_size_1_rank_0.pt"), entry("model_world_size_2_rank_0.pt")])
    with pytest.raises(modal_fetch.VolumeError, match="none"):
        modal_fetch.model_shards([entry("fsdp_config.json")])


def test_a_checkpoint_pull_takes_the_model_and_tokenizer_and_leaves_the_optimizer(tmp_path, monkeypatch):
    import modal_fetch

    remote = "results/raw/q05b__c1__s0/checkpoints/global_step_300/actor"
    volume = {
        remote: [("model_world_size_1_rank_0.pt", "file", 5), ("optim_world_size_1_rank_0.pt", "file", 9), ("extra_state_world_size_1_rank_0.pt", "file", 2), ("fsdp_config.json", "file", 3), ("huggingface", "dir", 0)],
        f"{remote}/huggingface": [("config.json", "file", 4), ("tokenizer.json", "file", 6)],
    }  # fmt: skip
    got = []

    def listing(path):
        return [{"name": n, "type": t, "size": s} for n, t, s in volume[path]]

    def get(path, target):
        got.append(path)
        size = next(s for n, _, s in volume[path.rsplit("/", 1)[0]] if n == path.rsplit("/", 1)[1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * size)

    monkeypatch.setattr(modal_fetch, "volume_listing", listing)
    monkeypatch.setattr(modal_fetch, "volume_get", get)
    actor = modal_fetch.fetch_checkpoint("q05b__c1__s0", 300, tmp_path)
    assert actor == tmp_path / "q05b__c1__s0" / "global_step_300" / "actor"
    assert sorted(str(p.relative_to(actor)) for p in actor.rglob("*") if p.is_file()) == ["fsdp_config.json", "huggingface/config.json", "huggingface/tokenizer.json", "model_world_size_1_rank_0.pt"]
    assert not any("optim" in path or "extra_state" in path for path in got)
    # A second pull downloads nothing; a file of the wrong size is downloaded again.
    got.clear()
    modal_fetch.fetch_checkpoint("q05b__c1__s0", 300, tmp_path)
    assert got == []
    (actor / "model_world_size_1_rank_0.pt").write_bytes(b"x")
    modal_fetch.fetch_checkpoint("q05b__c1__s0", 300, tmp_path)
    assert got == [f"{remote}/model_world_size_1_rank_0.pt"]


# --- where an evaluation may run ---------------------------------------------------------------


def test_an_evaluation_runs_only_in_a_modal_container_the_budget_guard_started(monkeypatch):
    import eval_ckpt

    gpu = [{"name": "NVIDIA A100-SXM4-80GB", "memory_total": "81920 MiB", "driver_version": "580.82.07"}]
    for key in ("MODAL_TASK_ID", eval_ckpt.APPROVAL_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(eval_ckpt, "installed_version", lambda name: eval_ckpt.read_pins()[name])
    assert "Modal container" in eval_ckpt.refusal(gpu)
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    assert "budget guard" in eval_ckpt.refusal(gpu)
    monkeypatch.setenv(eval_ckpt.APPROVAL_ENV, "abc123")
    assert eval_ckpt.refusal(gpu) is None
    assert "one GPU" in eval_ckpt.refusal(gpu * 2) and "one GPU" in eval_ckpt.refusal([])
    monkeypatch.setattr(eval_ckpt, "installed_version", lambda name: "0.25.0")
    assert "vllm 0.25.0 is installed" in eval_ckpt.refusal(gpu)


def test_in_a_container_the_checkpoints_are_read_from_the_mounted_volume(tmp_path, monkeypatch):
    import eval_ckpt

    folder = tmp_path / "raw" / "q05b__c3__s0" / "checkpoints"
    for step in (100, 125, 150):
        (folder / f"global_step_{step}" / "actor").mkdir(parents=True)
    (folder / "latest_checkpointed_iteration.txt").write_text("125")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    assert eval_ckpt.checkpoints_of(["q05b__c3__s0"]) == {"q05b__c3__s0": ([100, 125, 150], 125)}
    assert eval_ckpt.checkpoints_dir("q05b__c3__s0") == folder


# --- evaluation jobs (D-082) -------------------------------------------------------------------


def test_the_jobs_cover_every_grid_run_and_the_smoke_job_is_never_a_result():
    jobs = evalplan.load_jobs()
    grid = [r["run_id"] for r in evalplan.grid_runs()]
    by_size = [evalplan.job_runs(jobs[name], grid) for name in ("p8_eval_q05b", "p8_eval_q15b", "p10_eval_q7b")]
    assert set().union(*by_size) == set(grid) and sum(len(runs) for runs in by_size) == len(grid)
    assert by_size[2] == ["q7b__c1__s0", "q7b__c2__s0"]
    assert evalplan.job_runs(jobs["p8_eval_pilot"], grid) == ["q05b__c1__s0", "q15b__c1__s0"]
    assert jobs["p8_eval_smoke"]["limit"] == 8 and jobs["p8_eval_smoke"]["final_only"] is True
    assert not any(job.get("limit") for name, job in jobs.items() if name != "p8_eval_smoke")
    with pytest.raises(ValueError, match="matches no grid run"):
        evalplan.job_runs({"runs": ["q99b__*"]}, grid)


def test_a_job_takes_its_runs_checkpoints_or_only_their_last(tmp_path):
    entries = evalplan.plan({"q05b__c1__s0": ([100, 200, 300], 300)}, SPEC, tmp_path)
    assert [e["step"] for e in evalplan.job_entries({"runs": ["q05b__c1__s0"]}, entries)] == [100, 200, 300]
    assert [e["step"] for e in evalplan.job_entries({"runs": ["q05b__c1__s0"], "final_only": True}, entries)] == [300]


def test_a_malformed_job_file_is_refused(tmp_path):
    path = tmp_path / "jobs.yaml"
    path.write_text("jobs:\n  a: {runs: [x], gpu: H100}\n")
    with pytest.raises(ValueError, match="may have only"):
        evalplan.load_jobs(path)
    path.write_text("jobs:\n  a: {final_only: true}\n")
    with pytest.raises(ValueError, match="needs `runs`"):
        evalplan.load_jobs(path)
