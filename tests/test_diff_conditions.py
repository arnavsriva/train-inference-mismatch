"""scripts/diff_conditions.py: every pair of conditions differs only in the allowed fields."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from mismatch_rl import runconfig as rc  # noqa: E402

SCRIPT = rc.REPO_ROOT / "scripts" / "diff_conditions.py"
spec = importlib.util.spec_from_file_location("diff_conditions", SCRIPT)
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def test_every_pair_passes():
    out = run("--all")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "OK: 10 pair(s)" in out.stdout and "OUTSIDE" not in out.stdout


def test_one_pair_prints_the_fields_that_differ():
    out = run("c1", "c2")
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'verl.actor_rollout_ref.rollout.dtype' in out.stdout and 'C1: "bfloat16"  |  C2: "float16"' in out.stdout
    assert "mixed_precision.param_dtype" in out.stdout and "2 differ" in out.stdout
    out = run("c1", "c3")
    assert "launch guard (not a config field): C3 runs only on ['H100', 'H200']" in out.stdout


def test_bad_arguments():
    assert run().returncode == 2 and run("c1").returncode == 2 and run("c1", "c9").returncode == 2
    assert run("c1", "c2", "--all").returncode == 2


def test_a_difference_outside_the_allowed_fields_fails(tmp_path):
    """Nothing in configs/ can produce one (runconfig refuses it first), so the comparison
    itself is given two effective configs that differ in a shared setting."""
    left = dc.effective(dc.resolve("c1", "qwen2.5-0.5b", rc.CONFIG_DIR))
    right = dict(dc.effective(dc.resolve("c4", "qwen2.5-0.5b", rc.CONFIG_DIR)))
    allowed = {f"verl.{k.lstrip('+')}" for k in rc.condition_keys()}
    inside, following, outside = dc.compare(left, right, allowed)
    assert [k for k, _, _ in inside] == ["verl.algorithm.rollout_correction.rollout_is"] and not following and not outside
    right["verl.actor_rollout_ref.actor.optim.lr"] = 2.0e-6
    right["task.dataset_revision"] = "other"
    del right["verl.trainer.save_freq"]
    inside, following, outside = dc.compare(left, right, allowed)
    assert [k for k, _, _ in outside] == ["task.dataset_revision", "verl.actor_rollout_ref.actor.optim.lr", "verl.trainer.save_freq"]
    assert outside[2][2] == "(absent)"


def test_a_field_in_one_condition_file_only_fails_the_script(tmp_path):
    configs = tmp_path / "configs"
    shutil.copytree(rc.CONFIG_DIR, configs)
    path = configs / "conditions" / "c2.yaml"
    data = yaml.safe_load(path.read_text())
    data["verl"]["actor_rollout_ref.actor.optim.lr"] = 2.0e-6
    path.write_text(yaml.safe_dump(data))
    out = run("--all", "--config-dir", str(configs))
    assert out.returncode == 1 and "do not set the same fields" in out.stdout


def test_nested_fields_and_copies_are_classified():
    allowed = {"a.b", "a.c"}
    assert dc.is_allowed("a.b", allowed) and dc.is_allowed("a.b.x", allowed) and not dc.is_allowed("a.bc", allowed)
    assert dc.flatten({"a": {"b": {"x": 1}, "c": None}, "d": []}) == {"a.b.x": 1, "a.c": None, "d": []}
    written = {"z.copy": "${oc.select:a.b}", "z.default": "${oc.select:a.c,vllm}", "z.other": "${oc.select:q.r}", "z.mix": "x${a.b}"}
    assert dc.follows("z.copy", written, allowed) == "a.b" and dc.follows("z.default", written, allowed) == "a.c"
    assert dc.follows("z.other", written, allowed) is None and dc.follows("z.mix", written, allowed) is None
    inside, following, outside = dc.compare({"a.b": 1, "z.copy": 1, "z.other": 1}, {"a.b": 2, "z.copy": 2, "z.other": 2}, allowed, written)
    assert len(inside) == 1 and [k for k, _, _ in following] == ["z.copy  (= a.b)"] and [k for k, _, _ in outside] == ["z.other"]


def test_composed_config_differs_only_in_allowed_fields():
    """Needs verl's config files and hydra: runs on the pinned stack, skipped elsewhere."""
    pytest.importorskip("hydra")
    if importlib.util.find_spec("verl") is None:
        pytest.skip("verl is not installed")
    out = run("--all", "--composed")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "composed verl config" in out.stdout and "OUTSIDE" not in out.stdout
