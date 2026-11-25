"""Run-config resolution: the rules in CLAUDE.md are enforced, not just documented."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from mismatch_rl import runconfig as rc  # noqa: E402

SMOKE = rc.CONFIG_DIR / "runs" / "p1_smoke_c1_qwen05b_gsm8k_s0.yaml"


@pytest.fixture
def configs(tmp_path) -> Path:
    shutil.copytree(rc.CONFIG_DIR, tmp_path / "configs")
    return tmp_path / "configs"


def edit(path: Path, fn) -> None:
    data = yaml.safe_load(path.read_text())
    fn(data)
    path.write_text(yaml.safe_dump(data))


def test_smoke_run_resolves():
    r = rc.resolve(SMOKE)
    assert r["condition"]["id"] == "C1"
    assert r["verl"]["actor_rollout_ref.rollout.dtype"] == "bfloat16"
    assert r["verl"]["trainer.save_freq"] == 25 and r["verl"]["trainer.test_freq"] == 25
    assert all(r["verl"][k] == r["run"]["seed"] for k in rc.SEED_KEYS)
    assert len(r["config_hash"]) == 64
    # Sampling must stay untruncated or the comparison is not like for like (D-008).
    assert r["verl"]["actor_rollout_ref.rollout.top_p"] == 1.0
    assert r["verl"]["actor_rollout_ref.rollout.top_k"] == -1


def test_hash_changes_with_seed_and_not_with_run_id(configs):
    run = configs / "runs" / SMOKE.name
    h0 = rc.resolve(run, configs)["config_hash"]
    edit(run, lambda d: d.update(phase="P9", purpose="other"))
    assert rc.resolve(run, configs)["config_hash"] == h0
    edit(run, lambda d: d.update(seed=1))
    assert rc.resolve(run, configs)["config_hash"] != h0


def test_run_file_rejects_unknown_keys(configs):
    run = configs / "runs" / SMOKE.name
    edit(run, lambda d: d.update(verl={"actor_rollout_ref.rollout.dtype": "float16"}))
    with pytest.raises(rc.ConfigError, match="not allowed in a run file"):
        rc.resolve(run, configs)


def test_base_and_model_cannot_set_condition_fields(configs):
    run = configs / "runs" / SMOKE.name
    edit(configs / "base.yaml", lambda d: d["verl"].update({"actor_rollout_ref.rollout.dtype": "float16"}))
    with pytest.raises(rc.ConfigError, match="belong to a condition"):
        rc.resolve(run, configs)


def test_config_files_cannot_set_seed_or_launcher_fields(configs):
    run = configs / "runs" / SMOKE.name
    edit(configs / "base.yaml", lambda d: d["verl"].update({"data.seed": 7}))
    with pytest.raises(rc.ConfigError, match="launcher-owned"):
        rc.resolve(run, configs)


def test_condition_files_must_set_the_same_fields(configs):
    c1 = configs / "conditions" / "c1.yaml"
    other = configs / "conditions" / "cx.yaml"
    shutil.copy(c1, other)
    assert rc.condition_keys(configs) == set(yaml.safe_load(c1.read_text())["verl"])
    edit(other, lambda d: d["verl"].update({"data.train_batch_size": 1}))
    with pytest.raises(rc.ConfigError, match="do not set the same fields"):
        rc.condition_keys(configs)


def test_file_name_must_match_run_id(configs):
    run = configs / "runs" / SMOKE.name
    renamed = run.with_name("something_else.yaml")
    run.rename(renamed)
    with pytest.raises(rc.ConfigError, match="must match run_id"):
        rc.resolve(renamed, configs)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "null"),
        (True, "true"),
        (False, "false"),
        (25, "25"),
        (1e-6, "1e-06"),
        ("bfloat16", "bfloat16"),
        (["console", "wandb"], "[console,wandb]"),
        ({"param_dtype": "bf16", "reduce_dtype": "fp32"}, "{param_dtype:bf16,reduce_dtype:fp32}"),
        ("/content/drive/My Drive/x", "'/content/drive/My Drive/x'"),
    ],
)
def test_hydra_value(value, expected):
    assert rc.hydra_value(value) == expected
