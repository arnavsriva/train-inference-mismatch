#!/usr/bin/env python
"""Stop one Modal container or one Modal app of this project, and check that it stopped.

    python scripts/modal_stop.py --container ta-...   # the run resumes in a new container
    python scripts/modal_stop.py --app ap-...         # the run ends

Exit code 0 only if Modal accepted the stop AND the container or app is then gone; any
refusal or failure exits 1 with the reason. To stop everything at once, in an emergency:
scripts/modal_stop_all.py.

Stopping a container cancels the call in it; Modal runs the call again in a new container,
where the run resumes from its latest checkpoint (modal/app.py, DECISIONS.md D-059). Use it
to move a run off a bad machine or to test the resume. Stopping an app is final: nothing
of it runs again, and its launch is then settled with
`python scripts/modal_sync.py <run_id> --settle-unfinished`.

The commands behind this, which work only WITH `--yes` (without it Modal asks for
confirmation and, with no terminal, aborts with exit code 1 and stops nothing;
OBSERVATIONS.md O-058):

    modal container stop --yes ta-...
    modal app stop --yes ap-...

Ids: `modal container list`, `modal app list`, or the `started` records of
modal/ledger.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from modal_launch import modal_command  # noqa: E402

APP_NAME = "mismatch-rl"  # modal/app.py
STOPPED = "stopped"
CHECK_SECONDS = 90  # how long a stop may take to show in Modal's listing
CHECK_EVERY = 5


class StopFailed(Exception):
    pass


def modal(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([*modal_command(), *args], capture_output=True, text=True, cwd=REPO_ROOT, stdin=subprocess.DEVNULL)


def listing(*args: str) -> list[dict]:
    """A `modal ... list --json` listing. A listing that cannot be read is a failure, never an empty list."""
    out = modal(*args, "--json")
    if out.returncode != 0:
        raise StopFailed(f"`modal {' '.join(args)}` failed (exit code {out.returncode}): {said(out)}")
    try:
        rows = json.loads(out.stdout)
    except json.JSONDecodeError:
        raise StopFailed(f"`modal {' '.join(args)}` did not return JSON: {out.stdout.strip()[-300:]!r}") from None
    if not isinstance(rows, list):
        raise StopFailed(f"`modal {' '.join(args)}` returned {type(rows).__name__}, not a list")
    return rows


def said(out: subprocess.CompletedProcess) -> str:
    return " ".join((out.stdout + " " + out.stderr).split())[-400:] or "(no output)"


def field(row: dict, *names: str):
    """A listing's field by any of its spellings (Modal's JSON keys have changed between versions)."""
    lowered = {k.lower().replace(" ", "_"): v for k, v in row.items()}
    return next((lowered[n] for n in names if n in lowered), None)


def running_apps() -> list[dict]:
    """This project's apps that are not stopped: [{app_id, state, tasks}]. Other apps of the workspace are never listed."""
    apps = []
    for row in listing("app", "list", "--limit", "0"):
        if field(row, "description", "name") != APP_NAME:
            continue
        state = str(field(row, "state") or "")
        if state.lower() != STOPPED:
            apps.append({"app_id": field(row, "app_id"), "state": state, "tasks": field(row, "tasks")})
    return apps


def containers(app_id: str | None = None) -> list[dict]:
    """Running containers of this project (of one app, if given): [{container_id, app_id}]."""
    rows = listing("container", "list", *(["--app-id", app_id] if app_id else []))
    mine = [r for r in rows if field(r, "app_name", "app") == APP_NAME or (app_id and field(r, "app_id") == app_id)]
    return [{"container_id": field(r, "container_id"), "app_id": field(r, "app_id")} for r in mine]


def wait_until(gone, what: str, seconds: int | None = None) -> None:
    seconds = CHECK_SECONDS if seconds is None else seconds
    deadline = time.monotonic() + seconds
    while True:
        if gone():
            return
        if time.monotonic() >= deadline:
            raise StopFailed(f"Modal accepted the stop, but {what} is still listed as running after {seconds} s")
        time.sleep(CHECK_EVERY)


def stop_container(container_id: str, seconds: int | None = None) -> None:
    """Stop one container of this project and check that it is gone. Raises StopFailed otherwise."""
    if not container_id.startswith("ta-"):
        raise StopFailed(f"{container_id!r} is not a container id (ta-...); see `modal container list`")
    if container_id not in {c["container_id"] for c in containers()}:
        raise StopFailed(f"no running container {container_id} of the app {APP_NAME}; see `modal container list`")
    out = modal("container", "stop", "--yes", container_id)
    if out.returncode != 0:
        raise StopFailed(f"`modal container stop --yes {container_id}` was refused (exit code {out.returncode}): {said(out)}")
    wait_until(lambda: container_id not in {c["container_id"] for c in containers()}, f"container {container_id}", seconds)


def stop_app(app_id: str, seconds: int | None = None) -> None:
    """Stop one app of this project for good and check that it and its containers are gone."""
    if not app_id.startswith("ap-"):
        raise StopFailed(f"{app_id!r} is not an app id (ap-...); see `modal app list`")
    if app_id not in {a["app_id"] for a in running_apps()}:
        raise StopFailed(f"no running app {app_id} named {APP_NAME}; see `modal app list`")
    out = modal("app", "stop", "--yes", app_id)
    if out.returncode != 0:
        raise StopFailed(f"`modal app stop --yes {app_id}` was refused (exit code {out.returncode}): {said(out)}")
    wait_until(lambda: app_id not in {a["app_id"] for a in running_apps()} and not containers(app_id), f"app {app_id}", seconds)


def launches_of(app_ids: list[str]) -> list[dict]:
    """The ledger's launches that run in these apps: [{app_id, approval_id, run_id}]."""
    import modal_budget

    ledger = modal_budget.read_ledger()
    runs = {r["approval_id"]: r["run_id"] for r in ledger if r["event"] == "approved"}
    started = [r for r in ledger if r["event"] == "started" and r.get("app_id") in app_ids]
    return [{"app_id": r["app_id"], "approval_id": r["approval_id"], "run_id": runs.get(r["approval_id"])} for r in started]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--container", metavar="ta-...", help="stop this container; its run resumes in a new one")
    target.add_argument("--app", metavar="ap-...", help="stop this app for good")
    args = parser.parse_args()
    try:
        if args.container:
            stop_container(args.container)
            print(f"stopped container {args.container}; Modal runs its call again in a new container (see `modal container list`)")
        else:
            stop_app(args.app)
            runs = sorted({launch["run_id"] for launch in launches_of([args.app]) if launch["run_id"]})
            print(f"stopped app {args.app}; nothing of it runs any more")
            if runs:
                print(f"settle its launch: python scripts/modal_sync.py {' '.join(runs)} --settle-unfinished")
    except StopFailed as e:
        print(f"STOP FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
