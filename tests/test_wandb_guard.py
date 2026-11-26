"""A wandb failure must never stop a run (DECISIONS.md D-015)."""

from __future__ import annotations

import types

import pytest

from mismatch_rl import wandb_guard


def fake_wandb(init_fails_in=(), log_fails=False, finish_fails=False):
    calls = {"init": [], "log": 0, "finish": 0}

    def init(**kwargs):
        mode = kwargs.get("mode", "online")
        calls["init"].append(mode)
        if mode in init_fails_in:
            raise RuntimeError("secret-looking text that must not be printed")
        return f"run:{mode}"

    def log(data, step=None):
        calls["log"] += 1
        if log_fails:
            raise BrokenPipeError("service down")

    def finish(exit_code=None):
        calls["finish"] += 1
        if finish_fails:
            raise RuntimeError("boom")

    return types.SimpleNamespace(init=init, log=log, finish=finish), calls


@pytest.fixture(autouse=True)
def _clean_mode(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)


def test_healthy_wandb_is_untouched():
    wandb, calls = fake_wandb()
    wandb_guard.install(wandb)
    assert wandb.init(project="p") == "run:online"
    wandb.log({"a": 1}, step=1)
    wandb.finish()
    assert calls == {"init": ["online"], "log": 1, "finish": 1}


def test_init_failure_falls_back_to_offline(capsys):
    import os

    wandb, calls = fake_wandb(init_fails_in=("online",))
    wandb_guard.install(wandb)
    assert wandb.init(project="p") == "run:offline"
    assert calls["init"] == ["online", "offline"]
    assert os.environ["WANDB_MODE"] == "offline"
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "secret-looking" not in err


def test_init_failure_everywhere_disables_wandb_and_does_not_raise():
    wandb, calls = fake_wandb(init_fails_in=("online", "offline", "disabled"))
    wandb_guard.install(wandb)
    assert wandb.init(project="p") is None
    assert calls["init"] == ["online", "offline", "disabled"]


def test_log_and_finish_errors_are_swallowed(capsys):
    wandb, calls = fake_wandb(log_fails=True, finish_fails=True)
    wandb_guard.install(wandb)
    for step in range(150):
        wandb.log({"a": 1}, step=step)
    wandb.finish()
    assert calls["log"] == 150 and calls["finish"] == 1
    # reported the first time and every 100th, not 150 times
    assert capsys.readouterr().err.count("wandb.log failed") == 2


def test_install_is_idempotent():
    wandb, calls = fake_wandb(log_fails=True)
    wandb_guard.install(wandb)
    first = wandb.log
    wandb_guard.install(wandb)
    assert wandb.log is first
