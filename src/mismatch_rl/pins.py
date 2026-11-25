"""Read the pinned stack from requirements.txt.

Standard library only, so it can run before the stack is installed.
"""

from __future__ import annotations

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
IMPORT_NAMES = {"flash-attn": "flash_attn", "math-verify": "math_verify"}

_EXACT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)$")
_URL = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*(\S+)$")
_WHEEL_VERSION = re.compile(r"/[A-Za-z0-9_.]+-([0-9][^-/]*)-[^/]*\.whl")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: Path = REQUIREMENTS) -> dict[str, str]:
    """Return {normalized distribution name: exact pinned version}.

    Accepts `name==version` and `name @ https://.../name-version-....whl`.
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
    """Installed version with any local build tag (+cu130) removed, or None."""
    try:
        return metadata.version(dist).split("+")[0]
    except metadata.PackageNotFoundError:
        return None
