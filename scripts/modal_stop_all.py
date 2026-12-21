#!/usr/bin/env python
"""Emergency stop: stop every running Modal app of this project, in one command.

    python scripts/modal_stop_all.py             # stop them all
    python scripts/modal_stop_all.py --dry-run   # only list what would be stopped

Stops every app named `mismatch-rl` that is not already stopped, with its containers, and
checks afterwards that none is left. Apps of other projects in the workspace are never
touched. Stopping an app is final: its run does not resume by itself. Launch the run
again to continue it from its latest checkpoint.

Exit code 0 only if nothing of this project is running at the end. If a stop is refused
or fails, or something is still running, it exits 1 and says what, and the rest are still
attempted. Then stop what is left on the Modal dashboard.

Afterwards settle the stopped launches, which frees what they did not use:

    python scripts/modal_sync.py <run_id> ... --settle-unfinished

The command behind this, which works only WITH `--yes`: `modal app stop --yes ap-...`
(scripts/modal_stop.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal_stop  # noqa: E402


def stop_all(dry_run: bool = False) -> int:
    try:
        apps = modal_stop.running_apps()
    except modal_stop.StopFailed as e:
        print(f"STOP FAILED: cannot list the running apps, so nothing was stopped: {e}", file=sys.stderr)
        return 1
    if not apps:
        print(f"no app named {modal_stop.APP_NAME} is running; nothing to stop")
        return 0
    launches = modal_stop.launches_of([a["app_id"] for a in apps])
    for app in apps:
        runs = [f"{x['run_id']} ({x['approval_id']})" for x in launches if x["app_id"] == app["app_id"]]
        print(f"{app['app_id']}  {app['state']}  containers: {app['tasks']}  {', '.join(runs) or 'not in the ledger'}")
    if dry_run:
        print(f"dry run: {len(apps)} app(s) would be stopped; nothing was")
        return 0

    failures = []
    for app in apps:
        try:
            modal_stop.stop_app(app["app_id"])
            print(f"stopped {app['app_id']}")
        except modal_stop.StopFailed as e:
            failures.append(str(e))
            print(f"STOP FAILED: {e}", file=sys.stderr)
    try:
        left = modal_stop.running_apps()
        left_containers = modal_stop.containers()
    except modal_stop.StopFailed as e:
        print(f"STOP FAILED: cannot check what is still running: {e}", file=sys.stderr)
        return 1
    if failures or left or left_containers:
        still = [a["app_id"] for a in left] + [c["container_id"] for c in left_containers]
        print(
            f"STOP FAILED: {len(failures)} stop(s) failed; still running: {', '.join(still) or 'nothing listed'}. "
            "Stop them on the Modal dashboard.",
            file=sys.stderr,
        )
        return 1
    runs = sorted({x["run_id"] for x in launches if x["run_id"]})
    print(f"all {len(apps)} app(s) stopped; nothing of {modal_stop.APP_NAME} is running")
    if runs:
        print(f"settle the launches: python scripts/modal_sync.py {' '.join(runs)} --settle-unfinished")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="list what would be stopped; stop nothing")
    return stop_all(parser.parse_args().dry_run)


if __name__ == "__main__":
    sys.exit(main())
