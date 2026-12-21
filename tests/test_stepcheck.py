"""The step-25 check (D-070) and the GPU-utilisation samples it reads (D-071)."""

from __future__ import annotations

import datetime as dt
import json
import time

import pytest

from mismatch_rl import gpu_usage, stepcheck

T0 = 1_800_000_000.0


def record(step: int, t: float, **extra) -> dict:
    base = {key: 0.1 for key in stepcheck.HEADLINE}
    timings = {"timing_s/gen": 30.0, "timing_s/update_actor": 15.0, "timing_s/step": 50.0}
    return {"run_id": "r", "step": step, "kind": "train", "time": t, **base, **timings, "actor/perf/max_memory_allocated_gb": 30.0 + step, **extra}


def write_run(tmp_path, records, validations=(0, 25), rows=500, launches=(T0 - 300,)):
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "validation").mkdir(exist_ok=True)
    for step in validations:
        (tmp_path / "validation" / f"{step}.jsonl").write_text("{}\n" * rows)
    starts = [{"started_utc": dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()} for t in launches]
    (tmp_path / "run_meta.json").write_text(json.dumps({"launches": starts}))
    return tmp_path


def good_run(steps=25, seconds=60.0):
    val = {"val_acc_strict": 0.3, "val_acc_flex": 0.4, "val_acc_flex_v1": 0.4, "val_has_boxed": 0.9}
    records = [{"run_id": "r", "step": 0, "kind": "val_only", "time": T0, **val}]
    records += [record(s, T0 + seconds * s, **(val if s % 25 == 0 else {})) for s in range(1, steps + 1)]
    return records


def test_a_complete_run_passes_and_gives_its_speed(tmp_path):
    r = stepcheck.report(write_run(tmp_path, good_run()), 25, [0, 25], 500)
    assert r["problems"] == [] and r["steps_logged"] == 25
    assert r["seconds_per_step"] == pytest.approx(60.0) and r["intervals"] == 24
    assert r["validations"][25] == {"rows": 500, "val_acc_strict": 0.3, "val_acc_flex": 0.4, "val_acc_flex_v1": 0.4, "val_has_boxed": 0.9, "val_has_hashes": None}
    assert r["timings_median_s"] == {"gen": 30.0, "update_actor": 15.0, "step": 50.0} and r["memory_gb"] == 55.0
    assert r["metrics"]["mismatch/k3_kl"] == {"first": pytest.approx(0.1), "last": pytest.approx(0.1), "all": pytest.approx(0.1)}
    assert stepcheck.projected_hours(60.0, 375, 0.25) == pytest.approx(6.5)


def test_what_is_missing_is_named(tmp_path):
    records = good_run()
    del records[10]  # step 10
    records[12]["mismatch/k3_kl"] = None  # step 13: nan was written as null
    records[-1].pop("val_acc_flex")
    r = stepcheck.report(write_run(tmp_path, records, rows=497), 25, [0, 25], 500)
    assert "step 10 was not logged" in r["problems"]
    assert "step 13 has no finite value for ['mismatch/k3_kl']" in r["problems"]
    assert "the validation at step 25 has no finite value for ['val_acc_flex']" in r["problems"]
    assert "the validation at step 0 saved 497 problems, not 500" in r["problems"]
    # Steps past the one checked are not looked at.
    assert stepcheck.report(tmp_path, 9, [0], 497)["problems"] == []


def test_the_stop_between_two_launches_is_not_training_time(tmp_path):
    records = good_run(steps=30)
    for r in records:  # an hour's pause after step 25, then a second launch
        if r["step"] > 25:
            r["time"] += 3600
    run = write_run(tmp_path, records, launches=(T0 - 300, T0 + 25 * 60 + 1800))
    wall, intervals = stepcheck.seconds_per_step(stepcheck.latest_by_step(stepcheck.read_records(run), True), stepcheck.launch_starts(run))
    assert wall == pytest.approx(60.0) and intervals == 28  # 29 intervals less the one that holds the pause
    # A step logged twice (a resume repeats it) counts once, as it was last written.
    again = records + [record(25, T0 + 99999.0)]
    assert len(stepcheck.latest_by_step(again, True)) == 30


def test_the_headline_metrics_are_among_the_required_ones():
    runlog = pytest.importorskip("mismatch_rl.runlog")  # needs torch
    assert set(stepcheck.HEADLINE) <= set(runlog.REQUIRED_EVERY_STEP)
    assert stepcheck.VALIDATION == runlog.REQUIRED_AT_VALIDATION


# --- GPU utilisation ---


def test_nvidia_smi_rows_are_parsed_and_bad_rows_left_out():
    out = "0, 97, 40321\n1, 3, 512\n[N/A], [N/A], [N/A]\n"
    assert gpu_usage.parse(out) == [{"index": 0, "util": 97, "mem_mib": 40321}, {"index": 1, "util": 3, "mem_mib": 512}]
    assert gpu_usage.parse("") == []


def test_the_sampler_appends_until_it_is_stopped(tmp_path):
    path = tmp_path / gpu_usage.USAGE_FILE
    calls = iter([[{"index": 0, "util": 90, "mem_mib": 100}], [], OSError("disk"), [{"index": 0, "util": 10, "mem_mib": 300}]])

    def read():
        value = next(calls, [])
        if isinstance(value, Exception):
            raise value
        return value

    with gpu_usage.Sampler(path, every=0.01, read=read):
        deadline = time.time() + 5
        while len(gpu_usage.read_samples(path)) < 2 and time.time() < deadline:
            time.sleep(0.01)
    samples = gpu_usage.read_samples(path)
    assert [s["gpus"][0]["util"] for s in samples] == [90, 10]  # the empty read and the failed one wrote nothing
    assert gpu_usage.read_samples(tmp_path / "absent.jsonl") == []


def test_utilisation_is_summarised_per_gpu_inside_the_window():
    samples = [
        {"time": 10.0, "gpus": [{"index": 0, "util": 0, "mem_mib": 5}, {"index": 1, "util": 0, "mem_mib": 5}]},  # before the window
        {"time": 20.0, "gpus": [{"index": 0, "util": 100, "mem_mib": 1000}, {"index": 1, "util": 40, "mem_mib": 900}]},
        {"time": 30.0, "gpus": [{"index": 0, "util": 60, "mem_mib": 2000}, {"index": 1, "util": 20, "mem_mib": 800}]},
    ]
    s = gpu_usage.summarise(samples, start=15.0, end=30.0)
    assert s["samples"] == 2
    assert s["gpus"][0] == {"util_mean": 80.0, "util_median": 80.0, "busy_share": 1.0, "mem_peak_mib": 2000}
    assert s["gpus"][1] == {"util_mean": 30.0, "util_median": 30.0, "busy_share": 0.0, "mem_peak_mib": 900}
    assert gpu_usage.summarise([]) == {"samples": 0, "gpus": {}}
