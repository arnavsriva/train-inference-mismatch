"""The per-run JSONL log: complete steps are written, incomplete steps fail the run."""

from __future__ import annotations

import json
import math

import pytest

from mismatch_rl import runlog
from mismatch_rl.metrics import metric_keys
from mismatch_rl.runlog import (
    REQUIRED_EVERY_STEP,
    MissingMetricsError,
    RunLogger,
    missing_required,
    read_metrics,
)


def full_step() -> dict:
    metrics = {key: 0.5 for key in REQUIRED_EVERY_STEP}
    metrics.update({key: 0.01 for key in metric_keys("mismatch")})
    metrics["mismatch/pos_512_plus/abs_log_ratio_mean"] = math.nan  # an empty bucket is allowed
    return metrics


def test_required_list_covers_the_project_rules():
    for needed in (
        "critic/score/mean",
        "actor/entropy",
        "actor/grad_norm",
        "response_length/mean",
        "mismatch/abs_log_ratio_mean",
        "mismatch/abs_log_ratio_p99",
        "mismatch/k3_kl",
        "mismatch/is_ratio_max",
        "mismatch/is_ratio_p99",
        "mismatch/frac_abs_log_ratio_gt_0p1",
    ):
        assert needed in REQUIRED_EVERY_STEP


def test_complete_step_is_written_with_nan_as_null(tmp_path):
    log = RunLogger(tmp_path, "run_a")
    log.log_step(1, full_step(), is_val_step=False)
    (record,) = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert record["run_id"] == "run_a" and record["step"] == 1 and record["kind"] == "train"
    assert record["mismatch/k3_kl"] == 0.01
    assert record["mismatch/pos_512_plus/abs_log_ratio_mean"] is None


def test_missing_or_nonfinite_metric_fails_the_step(tmp_path):
    log = RunLogger(tmp_path, "run_a")
    incomplete = full_step()
    del incomplete["actor/grad_norm"]
    with pytest.raises(MissingMetricsError, match="actor/grad_norm"):
        log.log_step(1, incomplete, is_val_step=False)
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 1  # still written, for inspection

    nonfinite = full_step()
    nonfinite["mismatch/k3_kl"] = math.nan
    assert missing_required(nonfinite, is_val_step=False) == ["mismatch/k3_kl (non-finite)"]


def test_validation_steps_need_a_validation_metric(tmp_path):
    log = RunLogger(tmp_path, "run_a")
    with pytest.raises(MissingMetricsError, match="val_acc_strict"):
        log.log_step(25, full_step(), is_val_step=True)
    with pytest.raises(MissingMetricsError, match="val_acc_flex"):  # both extractors are required (D-023)
        log.log_step(25, full_step() | {"val_acc_strict": 0.4}, is_val_step=True)
    with pytest.raises(MissingMetricsError, match="non-finite"):
        log.log_step(25, full_step() | {"val_acc_strict": 0.4, "val_acc_flex": math.nan}, is_val_step=True)
    with_val = full_step() | {"val_acc_strict": 0.4, "val_acc_flex": 0.5}
    log.log_step(25, with_val, is_val_step=True)


def test_numpy_scalars_are_serialised(tmp_path):
    np = pytest.importorskip("numpy")
    log = RunLogger(tmp_path, "run_a")
    metrics = full_step() | {"training/num_turns/mean": np.float64(2.0), "count": np.int64(3)}
    log.log_step(1, metrics, is_val_step=False)
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert record["training/num_turns/mean"] == 2.0 and record["count"] == 3


def test_read_metrics_keeps_the_last_record_per_step(tmp_path):
    log = RunLogger(tmp_path, "run_a")
    log.log_validation_only(0, {"val-core/x": 0.1})
    for step, value in ((1, 0.1), (2, 0.2), (2, 0.9)):  # step 2 re-run after a resume
        log.log_step(step, full_step() | {"critic/score/mean": value}, is_val_step=False)
    records = read_metrics(tmp_path / "metrics.jsonl")
    assert [(r["kind"], r["step"]) for r in records] == [("val_only", 0), ("train", 1), ("train", 2)]
    assert records[2]["critic/score/mean"] == 0.9


def test_the_original_step_0_validation_stands_when_a_later_launch_repeats_it(tmp_path):
    # D-052. Runs logged before it hold a second step-0 record from the launch that started again.
    log = RunLogger(tmp_path, "run_a")
    log.log_validation_only(0, {"val_acc_flex": 0.472, "val_acc_strict": 0.004})
    log.log_step(1, full_step() | {"critic/score/mean": 0.1}, is_val_step=False)
    log.log_validation_only(0, {"val_acc_flex": 0.484, "val_acc_strict": 0.002})
    log.log_step(1, full_step() | {"critic/score/mean": 0.7}, is_val_step=False)
    records = read_metrics(tmp_path / "metrics.jsonl")
    assert [(r["kind"], r["step"]) for r in records] == [("val_only", 0), ("train", 1)]
    assert records[0]["val_acc_flex"] == 0.472  # the original launch's validation
    assert records[1]["critic/score/mean"] == 0.7  # the steps of the launch that went on
    assert runlog.standing_validation(tmp_path / "metrics.jsonl", 0)["val_acc_flex"] == 0.472
    assert runlog.standing_validation(tmp_path / "metrics.jsonl", 1) is None  # step 1 was not a validation step
    assert runlog.standing_validation(tmp_path / "absent.jsonl", 0) is None


def test_a_resume_check_is_flagged_only_above_0_01():
    values = runlog.resume_check_values({"val_acc_flex": 0.570, "val_acc_strict": 0.572}, {"val_acc_flex": 0.562, "val_acc_strict": 0.564})
    assert values["first_val_acc_flex"] == 0.570 and values["resumed_val_acc_flex"] == 0.562
    assert values["first_val_acc_strict"] == 0.572 and values["resumed_val_acc_strict"] == 0.564
    assert math.isclose(values["abs_diff_val_acc_flex"], 0.008) and values["flagged"] is False
    assert runlog.resume_check_values({"val_acc_flex": 0.570}, {"val_acc_flex": 0.560})["flagged"] is False  # exactly 0.01
    assert runlog.resume_check_values({"val_acc_flex": 0.472}, {"val_acc_flex": 0.484})["flagged"] is True
    assert runlog.resume_check_values({"val_acc_flex": 0.472}, {})["flagged"] is False  # nothing to compare


def test_a_resume_check_is_written_beside_the_metrics_never_into_them(tmp_path):
    log = RunLogger(tmp_path, "run_a")
    log.log_step(250, full_step() | {"val_acc_flex": 0.570, "val_acc_strict": 0.572}, is_val_step=True)
    before = (tmp_path / "metrics.jsonl").read_text()
    first = runlog.standing_validation(tmp_path / "metrics.jsonl", 250)
    restore = {"model": True, "optimizer": True, "lr_scheduler": True, "rng": True, "dataloader": True}
    record = log.log_resume_check(250, 2, first, {"val_acc_flex": 0.562, "val_acc_strict": 0.564}, restore)
    assert (tmp_path / "metrics.jsonl").read_text() == before
    assert record["flagged"] is False and record["launch"] == 2
    (saved,) = runlog.read_resume_checks(tmp_path)
    assert saved["kind"] == "resume_check" and saved["step"] == 250 and saved["restore"] == restore
    assert saved["first_val_acc_flex"] == 0.570 and saved["resumed_val_acc_flex"] == 0.562
    assert runlog.read_resume_checks(tmp_path / "no_such_run") == []


def test_histogram_is_saved_as_parquet(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    log = RunLogger(tmp_path, "run_a")
    rows = [{"bucket": "all", "bin_lo": -math.inf, "bin_hi": 0.0, "count": 3}]
    path = log.save_histogram(100, rows)
    assert path.name == "step_000100.parquet"
    frame = pd.read_parquet(path)
    assert list(frame.columns) == ["run_id", "step", "bucket", "bin_lo", "bin_hi", "count"]
    assert frame.loc[0, "step"] == 100 and frame.loc[0, "count"] == 3


def test_validation_steps_follow_verl():
    """Every test_freq steps, the last step, and step 0 before training."""
    assert runlog.validation_steps(300, 25) == list(range(0, 301, 25))
    assert runlog.validation_steps(20, 25) == [0, 20]  # the smoke test validates at its last step
    assert runlog.validation_steps(110, 50, before_train=False) == [50, 100, 110]
    assert runlog.validation_steps(100, 0) == []


def test_missing_validation_dumps_are_found(tmp_path):
    """The bootstrap needs every validation's per-problem file (DECISIONS.md D-021)."""
    folder = tmp_path / runlog.VALIDATION_DIR
    assert runlog.missing_validation_dumps(tmp_path, [0, 25]) == [0, 25]
    folder.mkdir()
    (folder / "0.jsonl").write_text('{"input": "q", "output": "a", "score": 1.0, "step": 0}\n')
    (folder / "25.jsonl").write_text("")  # an empty file is as good as none
    assert runlog.missing_validation_dumps(tmp_path, [0, 25]) == [25]


def test_a_repeated_validation_is_filed_in_val_resumed_and_nothing_else_is_touched(tmp_path):
    from mismatch_rl.runlog import file_resumed_validation, resumed_validation_files, resumed_validation_incoming

    original = tmp_path / "validation" / "250.jsonl"
    original.parent.mkdir()
    original.write_text('{"output": "original"}\n')
    # verl's dump of an ordinary validation is left where it is
    assert file_resumed_validation(tmp_path / "validation", 250) is None
    assert original.read_text() == '{"output": "original"}\n'

    for launch, name in ((2, "step_250.jsonl"), (3, "step_250.launch_3.jsonl"), (None, "step_250.launch_unknown.jsonl")):
        incoming = resumed_validation_incoming(tmp_path, launch)
        assert incoming.parent == tmp_path / "val_resumed"
        incoming.mkdir(parents=True)
        (incoming / "250.jsonl").write_text(f'{{"output": "launch {launch}"}}\n')
        assert file_resumed_validation(incoming, 250) == tmp_path / "val_resumed" / name
        assert not incoming.exists()
    assert [p.name for p in resumed_validation_files(tmp_path, 250)] == ["step_250.jsonl", "step_250.launch_3.jsonl", "step_250.launch_unknown.jsonl"]
    assert resumed_validation_files(tmp_path, 25) == [] and original.read_text() == '{"output": "original"}\n'
    # a dump that has not been written is not an error
    assert file_resumed_validation(resumed_validation_incoming(tmp_path, 4), 250) is None
