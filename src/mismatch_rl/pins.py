"""Read the pinned stack from requirements.txt.

Standard library only, so it can run before the stack is installed.
"""

from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = REPO_ROOT / "requirements.txt"

# Every package the project requires to be pinned (CLAUDE.md + P0 task).
REQUIRED_PINS = (
    "verl",
    "vllm",
    "torch",
    "transformers",
    "flash-attn",
    "datasets",
    "math-verify",
    "pandas",
    "pyarrow",
    "scipy",
    "matplotlib",
    "wandb",
    "modal",
    "pytest",
)

# Distribution name -> import name, where they differ.
IMPORT_NAMES = {
    "flash-attn": "flash_attn",
    "math-verify": "math_verify",
    "transferqueue": "transfer_queue",
    "python-dotenv": "dotenv",
}

_EXACT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)$")
_URL = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*(\S+)$")
_WHEEL_VERSION = re.compile(r"/[A-Za-z0-9_.]+-([0-9][^-/]*)-[^/]*\.whl")
_GIT_COMMIT = re.compile(r"^git\+\S+@([0-9a-f]{40})$")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: Path = REQUIREMENTS) -> dict[str, str]:
    """Return {normalized distribution name: exact pinned version}.

    Accepts `name==version`, `name @ https://.../name-version-....whl`, and
    `name @ git+https://...@<40-hex commit>` (reported as "git:<commit>").
    Any other requirement form is an error: this file holds exact pins only.
    """
    pins: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        if m := _EXACT.match(line):
            name, version = m.group(1), m.group(2)
        elif (m := _URL.match(line)) and (v := _WHEEL_VERSION.search(m.group(2))):
            name, version = m.group(1), v.group(1)
        elif (m := _URL.match(line)) and (g := _GIT_COMMIT.match(m.group(2))):
            name, version = m.group(1), f"git:{g.group(1)}"
        else:
            raise ValueError(f"{path.name}: not an exact pin: {raw!r}")
        name = normalize(name)
        if name in pins:
            raise ValueError(f"{path.name}: {name} is pinned twice")
        pins[name] = version
    return pins


def import_name(dist: str) -> str:
    return IMPORT_NAMES.get(dist, dist.replace("-", "_"))


def installed_version(dist: str) -> str | None:
    """What is installed, in the same form read_pins() uses, or None if not installed.

    "git:<commit>" for a package installed from a git commit, otherwise the version with
    any local build tag (+cu130) removed.
    """
    try:
        distribution = metadata.distribution(dist)
    except metadata.PackageNotFoundError:
        return None
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        if commit:
            return f"git:{commit}"
    return distribution.version.split("+")[0]
