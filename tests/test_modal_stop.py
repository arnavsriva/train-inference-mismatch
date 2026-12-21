"""scripts/modal_stop.py and modal_stop_all.py: a stop that is refused or fails exits non-zero and says why (D-062)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import modal_stop as stop  # noqa: E402
import modal_stop_all as stop_all  # noqa: E402


class Modal:
    """A stand-in for the Modal CLI: apps and containers, and what a stop does to them."""

    def __init__(self, apps, containers, refuse=(), ignore=(), list_fails=False):
        self.apps, self.containers = apps, containers  # {app_id: (name, state)}, {container_id: app_id}
        self.refuse, self.ignore, self.list_fails, self.calls = set(refuse), set(ignore), list_fails, []

    def __call__(self, *args):
        self.calls.append(args)
        done = lambda code, out="", err="": type("R", (), {"returncode": code, "stdout": out, "stderr": err})()  # noqa: E731
        if args[:2] == ("app", "list"):
            if self.list_fails:
                return done(1, err="Token missing. Could not authenticate client.")
            rows = [{"app_id": a, "description": name, "state": state, "tasks": "1"} for a, (name, state) in self.apps.items()]
            return done(0, json.dumps(rows))
        if args[:2] == ("container", "list"):
            rows = [{"container_id": c, "app_id": a, "app_name": self.apps[a][0]} for c, a in self.containers.items()]
            if "--app-id" in args:
                rows = [r for r in rows if r["app_id"] == args[args.index("--app-id") + 1]]
            return done(0, json.dumps(rows))
        if args[1] == "stop":
            if "--yes" not in args:  # what Modal does without a terminal (O-058)
                return done(1, err="Aborted: no interactive terminal detected. Rerun with --yes (-y) to skip confirmation.")
            target = args[-1]
            if target in self.refuse:
                return done(1, err=f"Error: could not stop {target}")
            if target not in self.ignore:
                if args[0] == "container":
                    self.containers.pop(target)
                else:
                    self.apps[target] = (self.apps[target][0], "stopped")
                    self.containers = {c: a for c, a in self.containers.items() if a != target}
            return done(0)
        raise AssertionError(args)


@pytest.fixture
def world(monkeypatch):
    def make(**kw):
        apps = {"ap-1": ("mismatch-rl", "ephemeral (detached)"), "ap-2": ("mismatch-rl", "ephemeral (detached)"),
                "ap-old": ("mismatch-rl", "stopped"), "ap-other": ("tuneguard", "deployed")}  # fmt: skip
        modal = Modal(apps, {"ta-1": "ap-1", "ta-2": "ap-2", "ta-other": "ap-other"}, **kw)
        monkeypatch.setattr(stop, "modal", modal)
        monkeypatch.setattr(stop, "CHECK_SECONDS", 0)
        monkeypatch.setattr(stop, "launches_of", lambda app_ids: [{"app_id": a, "approval_id": "x" + a, "run_id": "run_" + a[3:]} for a in app_ids])
        return modal

    return make


def run(monkeypatch, module, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    return module.main()


def test_only_this_projects_running_apps_and_containers_are_listed(world):
    world()
    assert [a["app_id"] for a in stop.running_apps()] == ["ap-1", "ap-2"]
    assert [c["container_id"] for c in stop.containers()] == ["ta-1", "ta-2"]
    assert stop.containers("ap-2") == [{"container_id": "ta-2", "app_id": "ap-2"}]


def test_a_container_is_stopped_with_yes_and_checked_gone(world, monkeypatch, capsys):
    modal = world()
    assert run(monkeypatch, stop, "--container", "ta-1") == 0
    assert ("container", "stop", "--yes", "ta-1") in modal.calls and "ta-1" not in modal.containers
    assert "stopped container ta-1" in capsys.readouterr().out


def test_a_refused_stop_exits_non_zero_and_says_why(world, monkeypatch, capsys):
    world(refuse=["ta-1", "ap-2"])
    assert run(monkeypatch, stop, "--container", "ta-1") == 1
    assert "STOP FAILED: `modal container stop --yes ta-1` was refused (exit code 1): Error: could not stop ta-1" in capsys.readouterr().err
    assert run(monkeypatch, stop, "--app", "ap-2") == 1
    assert "STOP FAILED: `modal app stop --yes ap-2` was refused (exit code 1)" in capsys.readouterr().err


def test_a_stop_that_modal_accepts_but_does_not_carry_out_fails(world, monkeypatch, capsys):
    world(ignore=["ta-1", "ap-2"])
    assert run(monkeypatch, stop, "--container", "ta-1") == 1
    assert "container ta-1 is still listed as running" in capsys.readouterr().err
    assert run(monkeypatch, stop, "--app", "ap-2") == 1
    assert "app ap-2 is still listed as running" in capsys.readouterr().err


def test_what_is_not_this_projects_or_not_running_is_never_stopped(world, monkeypatch, capsys):
    modal = world()
    for argv, said in ((("--container", "ta-other"), "no running container ta-other"), (("--app", "ap-other"), "no running app ap-other"),
                       (("--app", "ap-old"), "no running app ap-old"), (("--container", "ap-1"), "is not a container id"),
                       (("--app", "ta-1"), "is not an app id")):  # fmt: skip
        assert run(monkeypatch, stop, *argv) == 1
        assert said in capsys.readouterr().err
    assert not any(call[1] == "stop" for call in modal.calls)


def test_a_listing_that_fails_is_a_failure_not_an_empty_list(world, monkeypatch, capsys):
    modal = world(list_fails=True)
    assert run(monkeypatch, stop, "--app", "ap-1") == 1
    assert "`modal app list --limit 0` failed (exit code 1): Token missing" in capsys.readouterr().err
    assert run(monkeypatch, stop_all) == 1
    assert "cannot list the running apps, so nothing was stopped" in capsys.readouterr().err
    assert not any(call[1] == "stop" for call in modal.calls)


def test_stop_all_stops_every_running_app_of_the_project_and_nothing_else(world, monkeypatch, capsys):
    modal = world()
    assert run(monkeypatch, stop_all) == 0
    out = capsys.readouterr().out
    assert "all 2 app(s) stopped" in out and "python scripts/modal_sync.py run_1 run_2 --settle-unfinished" in out
    assert modal.apps["ap-1"][1] == modal.apps["ap-2"][1] == "stopped" and modal.apps["ap-other"] == ("tuneguard", "deployed")
    assert modal.containers == {"ta-other": "ap-other"}
    # Again: nothing is running, and that is not an error.
    assert run(monkeypatch, stop_all) == 0
    assert "nothing to stop" in capsys.readouterr().out


def test_stop_all_dry_run_stops_nothing(world, monkeypatch, capsys):
    modal = world()
    assert run(monkeypatch, stop_all, "--dry-run") == 0
    assert "2 app(s) would be stopped; nothing was" in capsys.readouterr().out
    assert not any(call[1] == "stop" for call in modal.calls)


def test_stop_all_goes_on_after_a_failure_and_exits_non_zero(world, monkeypatch, capsys):
    modal = world(refuse=["ap-1"])
    assert run(monkeypatch, stop_all) == 1
    captured = capsys.readouterr()
    assert "stopped ap-2" in captured.out and modal.apps["ap-2"][1] == "stopped"
    assert "`modal app stop --yes ap-1` was refused" in captured.err
    assert "1 stop(s) failed; still running: ap-1, ta-1. Stop them on the Modal dashboard." in captured.err


def test_the_documented_stop_commands_carry_yes():
    for path in ("scripts/modal_stop.py", "scripts/modal_stop_all.py"):
        text = (REPO_ROOT / path).read_text()
        assert "stop --yes" in text
