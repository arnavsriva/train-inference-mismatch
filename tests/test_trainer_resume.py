"""The trainer hook: a resumed launch's first validation is a resume check (D-052).

Needs verl, so it runs on the pinned stack (the Modal container, Colab) and is skipped elsewhere.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("verl")
pytest.importorskip("transfer_queue")
torch = pytest.importorskip("torch")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync  # noqa: E402

from mismatch_rl.runlog import RunLogger, read_metrics, read_resume_checks  # noqa: E402
from mismatch_rl.trainer import MismatchTrainerSync  # noqa: E402


def make_trainer(run_dir, loaded_step: int, flex: float, strict: float, monkeypatch, launch: int = 2):
    """A trainer with verl's own validation replaced by one that dumps a file and returns accuracies."""
    config = OmegaConf.create({
        "trainer": {"validation_data_dir": str(run_dir / "validation"), "default_local_dir": str(run_dir / "checkpoints")},
        "actor_rollout_ref": {"actor": {"checkpoint": {"save_contents": ["model", "optimizer", "extra"], "load_contents": "${.save_contents}"}}},
    })  # fmt: skip
    OmegaConf.set_struct(config, True)

    def fake_validate(self):
        folder = self.config.trainer.validation_data_dir
        import os

        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"{self.global_steps}.jsonl"), "w") as f:
            f.write(json.dumps({"written_by_launch": launch}) + "\n")
        return {"val-core/openai/gsm8k/acc_flex/mean@1": flex, "val-core/openai/gsm8k/acc_strict/mean@1": strict}

    monkeypatch.setattr(PPOTrainerSync, "_validate", fake_validate)
    monkeypatch.setenv("MISMATCH_LAUNCH", str(launch))
    trainer = object.__new__(MismatchTrainerSync)
    trainer.config, trainer.global_steps, trainer._loaded_step = config, loaded_step, loaded_step
    trainer._run_log = RunLogger(run_dir, "run_a")
    return trainer


def save_checkpoint(run_dir, step: int, with_optimizer: bool = True) -> None:
    actor = run_dir / "checkpoints" / f"global_step_{step}" / "actor"
    actor.mkdir(parents=True)
    torch.save({}, actor / "model_world_size_1_rank_0.pt")
    if with_optimizer:
        torch.save({}, actor / "optim_world_size_1_rank_0.pt")
    torch.save({"lr_scheduler": {"last_epoch": step}, "rng": {"cpu": torch.get_rng_state()}}, actor / "extra_state_world_size_1_rank_0.pt")
    torch.save({}, actor.parent / "data.pt")


def log_original(run_dir, step: int, flex: float, strict: float) -> None:
    from mismatch_rl.metrics import metric_keys
    from mismatch_rl.runlog import REQUIRED_EVERY_STEP

    log = RunLogger(run_dir, "run_a")
    if step == 0:
        log.log_validation_only(0, {"val_acc_flex": flex, "val_acc_strict": strict})
    else:
        metrics = {key: 0.5 for key in REQUIRED_EVERY_STEP} | {key: 0.01 for key in metric_keys("mismatch")}
        log.log_step(step, metrics | {"val_acc_flex": flex, "val_acc_strict": strict}, is_val_step=True)
    (run_dir / "validation").mkdir(exist_ok=True)
    (run_dir / "validation" / f"{step}.jsonl").write_text(json.dumps({"written_by_launch": 1}) + "\n")


def test_a_fresh_run_logs_its_step_0_validation_as_before(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path, 0, 0.470, 0.002, monkeypatch, launch=1)
    metrics = trainer._validate()
    assert metrics["val_acc_flex"] == 0.470 and "val-core/openai/gsm8k/acc_flex/mean@1" in metrics
    (record,) = read_metrics(tmp_path / "metrics.jsonl")
    assert (record["kind"], record["step"], record["val_acc_flex"]) == ("val_only", 0, 0.470)
    assert read_resume_checks(tmp_path) == [] and not (tmp_path / "validation_resume").exists()


@pytest.mark.parametrize("step", [0, 250])
def test_a_later_launch_validates_into_a_resume_check(tmp_path, monkeypatch, step):
    log_original(tmp_path, step, 0.570, 0.572)
    if step:
        save_checkpoint(tmp_path, step)
    before = (tmp_path / "metrics.jsonl").read_text()
    trainer = make_trainer(tmp_path, step, 0.562, 0.564, monkeypatch)

    metrics = trainer._validate()

    assert (tmp_path / "metrics.jsonl").read_text() == before  # the original validation stands
    assert json.loads((tmp_path / "validation" / f"{step}.jsonl").read_text()) == {"written_by_launch": 1}
    assert json.loads((tmp_path / "validation_resume" / "launch_2" / f"{step}.jsonl").read_text()) == {"written_by_launch": 2}
    assert trainer.config.trainer.validation_data_dir == str(tmp_path / "validation")  # later validations go back there
    assert metrics and all(key.startswith("resume_check/") for key in metrics)
    (check,) = read_resume_checks(tmp_path)
    assert (check["step"], check["launch"], check["flagged"]) == (step, 2, False)
    assert (check["first_val_acc_flex"], check["resumed_val_acc_flex"]) == (0.570, 0.562)
    assert (check["first_val_acc_strict"], check["resumed_val_acc_strict"]) == (0.572, 0.564)
    assert check["restore"] == (dict.fromkeys(("model", "optimizer", "lr_scheduler", "rng", "dataloader"), True) if step else None)

    # The launch's next validation is an ordinary one: a re-executed step replaces the earlier record's dump.
    trainer.global_steps = step + 25
    assert "val_acc_flex" in trainer._validate()
    assert json.loads((tmp_path / "validation" / f"{step + 25}.jsonl").read_text()) == {"written_by_launch": 2}
    assert len(read_resume_checks(tmp_path)) == 1


def test_a_flagged_check_continues_only_if_the_checkpoint_restored_everything(tmp_path, monkeypatch):
    log_original(tmp_path, 250, 0.570, 0.572)
    save_checkpoint(tmp_path, 250)
    trainer = make_trainer(tmp_path, 250, 0.550, 0.552, monkeypatch)
    assert trainer._validate()  # flagged (0.020), everything restored: the run goes on
    assert read_resume_checks(tmp_path)[0]["flagged"] is True

    other = tmp_path / "other"
    other.mkdir()
    log_original(other, 250, 0.570, 0.572)
    save_checkpoint(other, 250, with_optimizer=False)
    trainer = make_trainer(other, 250, 0.550, 0.552, monkeypatch)
    with pytest.raises(RuntimeError, match="did not restore \\['optimizer'\\]"):
        trainer._validate()
    assert read_resume_checks(other)[0]["flagged"] is True  # recorded before the run stops


def test_a_validation_of_a_step_this_launch_trained_is_never_a_resume_check(tmp_path, monkeypatch):
    # Launch 1 logged step 275 but its checkpoint did not finish; launch 2 resumed from 250 and reaches 275 itself.
    log_original(tmp_path, 275, 0.570, 0.572)
    trainer = make_trainer(tmp_path, 250, 0.560, 0.560, monkeypatch)
    trainer._validated_once = True
    trainer.global_steps = 275
    assert "val_acc_flex" in trainer._validate()
    assert read_resume_checks(tmp_path) == []
    assert json.loads((tmp_path / "validation" / "275.jsonl").read_text()) == {"written_by_launch": 2}
