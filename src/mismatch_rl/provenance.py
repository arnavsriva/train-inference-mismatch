"""Which code a run used: git commit and uncommitted changes.

On a machine with the repository (local, Colab) this asks git. On Modal the container holds
the code but not the repository, so the launcher passes what it read locally through the
MISMATCH_GIT_INFO environment variable (JSON, same shape).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict:
    commit = _git("rev-parse", "HEAD")
    if commit is None and os.environ.get("MISMATCH_GIT_INFO"):
        return {**json.loads(os.environ["MISMATCH_GIT_INFO"]), "read_on": "launching machine"}
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD") if commit else None
    return {
        "commit": commit,
        "dirty": bool(status) if commit else None,
        # Identifies uncommitted changes to tracked files, when there are any.
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "untracked_or_modified": status.splitlines() if status else [],
    }
