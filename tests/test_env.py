"""The pinned stack is complete, installed at the pinned versions, and importable."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from mismatch_rl.pins import REPO_ROOT, REQUIRED_PINS, import_name, installed_version, read_pins

PINS = read_pins()

# vllm and the flash-attn wheel exist only for Linux, so the stack cannot be installed elsewhere.
needs_stack = pytest.mark.skipif(
    sys.platform != "linux", reason="the pinned stack (vllm, flash-attn) is Linux/CUDA only"
)


def test_every_required_package_is_pinned():
    missing = [p for p in REQUIRED_PINS if p not in PINS]
    assert not missing, f"requirements.txt has no exact pin for: {missing}"


@needs_stack
@pytest.mark.parametrize("dist", sorted(PINS))
def test_installed_version_matches_pin(dist):
    assert installed_version(dist) == PINS[dist], (
        f"{dist}: installed {installed_version(dist)}, pinned {PINS[dist]}. "
        "Reinstall with: uv pip install -r requirements.txt -c requirements.lock"
    )


@needs_stack
@pytest.mark.parametrize("dist", sorted(PINS))
def test_pinned_package_imports(dist):
    module = importlib.import_module(import_name(dist))
    # The repo has a top-level modal/ directory. If it ever gains an __init__.py it will
    # shadow the real `modal` package; this catches any such local shadowing.
    origin = getattr(module, "__file__", None)
    assert origin is not None, f"{dist} imported as a namespace package, not the installed one"
    assert REPO_ROOT not in Path(origin).resolve().parents, f"{dist} resolved to repo file {origin}"
