"""Run-config resolution: the rules in CLAUDE.md are enforced, not just documented."""

from __future__ import annotations

import json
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


def test_every_run_file_resolves():
    for path in sorted((rc.CONFIG_DIR / "runs").glob("*.yaml")):
        assert rc.resolve(path)["run"]["run_id"] == path.stem


def test_shared_settings_match_d013():
    """The Q6 answer (DECISIONS.md D-013), so a silent edit of base.yaml fails a test."""
    v = rc.resolve(SMOKE)["verl"]
    a, r = "actor_rollout_ref.actor.", "actor_rollout_ref.rollout."
    expected = {
        "data.train_batch_size": 64, r + "n": 8, a + "ppo_mini_batch_size": 64, a + "ppo_epochs": 1,
        "data.max_prompt_length": 512, "data.max_response_length": 1024,
        r + "do_sample": True, r + "temperature": 1.0, r + "top_p": 1.0, r + "top_k": -1,
        r + "val_kwargs.do_sample": False, r + "val_kwargs.temperature": 0,
        a + "optim.lr": 1.0e-6, a + "optim.lr_scheduler_type": "constant", a + "optim.lr_warmup_steps": 10,
        a + "optim.clip_grad": 1.0, a + "optim.weight_decay": 0.0,
        a + "clip_ratio": 0.2, a + "clip_ratio_low": 0.2, a + "clip_ratio_high": 0.2,
        a + "loss_agg_mode": "token-mean",
        a + "use_kl_loss": False, a + "kl_loss_coef": 0.0, "algorithm.kl_ctrl.kl_coef": 0.0,
        "algorithm.use_kl_in_reward": False, a + "entropy_coeff": 0,
        r + "full_determinism": False,  # D-014
        "reward.custom_reward_function.path": "pkg://mismatch_rl.reward",  # D-022
        "reward.custom_reward_function.name": "compute_score",
        "trainer.max_actor_ckpt_to_keep": None,  # retention by the trainer hook (D-024)
        "trainer.test_freq": 25, "trainer.save_freq": 25,
        "trainer.project_name": "train-inference-mismatch",  # D-015
    }  # fmt: skip
    assert {k: v[k] for k in expected} == expected


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("actor_rollout_ref.actor.ppo_epochs", 2, "ppo_epochs must be 1"),
        ("actor_rollout_ref.actor.ppo_mini_batch_size", 32, "one update per rollout batch"),
        ("actor_rollout_ref.rollout.top_p", 0.95, "not truncated"),
        ("actor_rollout_ref.rollout.top_k", 50, "not truncated"),
        ("actor_rollout_ref.rollout.do_sample", False, "do_sample must be true"),
    ],
)
def test_extra_off_policy_sources_are_rejected(configs, key, value, match):
    edit(configs / "base.yaml", lambda d: d["verl"].update({key: value}))
    with pytest.raises(rc.ConfigError, match=match):
        rc.resolve(configs / "runs" / SMOKE.name, configs)


def test_wandb_identity():
    r = rc.resolve(SMOKE)
    assert r["wandb"] == {"name": r["run"]["run_id"], "group": "C1", "tags": ["0.5b", "C1", "seed0"]}


def test_hash_changes_with_seed_and_not_with_run_id(configs):
    run = configs / "runs" / SMOKE.name
    h0 = rc.resolve(run, configs)["config_hash"]
    edit(run, lambda d: d.update(phase="P9", purpose="other"))
    assert rc.resolve(run, configs)["config_hash"] == h0
    edit(run, lambda d: d.update(seed=1))
    assert rc.resolve(run, configs)["config_hash"] != h0


def test_base_yaml_is_marked_frozen():
    """D-018: the shared values are frozen; the file says so and points at the decision log."""
    text = (rc.CONFIG_DIR / "base.yaml").read_text()
    assert "STATUS: frozen 2026-11-26, see DECISIONS.md" in text and "on trial" not in text
    assert "D-022 to D-025" in text  # the approved change of 2026-11-27 is named in the status


def test_validation_subset_is_part_of_the_run_identity(configs):
    """D-025: the 500 validation ids are in the config hash, by content."""
    run = configs / "runs" / SMOKE.name
    r = rc.resolve(run, configs)
    assert r["task"]["val_ids"] == "configs/gsm8k_val_ids.json" and len(r["task"]["val_ids_sha256"]) == 64
    ids = configs.parent / "configs" / "gsm8k_val_ids.json"
    data = json.loads(ids.read_text())
    data["ids"] = data["ids"][:-1] + [1318]
    ids.write_text(json.dumps(data))
    assert rc.resolve(run, configs)["config_hash"] != r["config_hash"]
    ids.unlink()
    with pytest.raises(rc.ConfigError, match="val_ids"):
        rc.resolve(run, configs)


def test_validation_ids_file_is_what_the_script_writes():
    data = json.loads((rc.CONFIG_DIR / "gsm8k_val_ids.json").read_text())
    assert data["n"] == len(data["ids"]) == len(set(data["ids"])) == 500
    assert data["ids"] == sorted(data["ids"]) and 0 <= data["ids"][0] and data["ids"][-1] < data["split_rows"] == 1319
    assert data["revision"] == yaml.safe_load((rc.CONFIG_DIR / "base.yaml").read_text())["task"]["dataset_revision"]


@pytest.mark.parametrize(
    ("purpose", "allow_gpu", "gpu", "ok"),
    [
        ("grid", None, "NVIDIA A100-SXM4-80GB", True),
        ("grid", None, "NVIDIA A100-SXM4-40GB", True),
        ("grid", None, "NVIDIA L4", False),
        ("grid", None, "NVIDIA H100 80GB HBM3", False),
        (None, None, "NVIDIA L4", False),  # no purpose given: held to the grid rule
        ("hparam_check", None, "NVIDIA L4", False),
        ("smoke", None, "NVIDIA L4", True),  # an L4 is for smoke tests
        ("grid", "H100", "NVIDIA H100 80GB HBM3", True),  # C3 and its matched C1 baseline
        ("grid", "H100", "NVIDIA A100-SXM4-80GB", False),  # allow_gpu names the one type allowed
        ("grid", "L4", "NVIDIA L4", True),
    ],
)
def test_grid_runs_start_only_on_their_gpu_type(purpose, allow_gpu, gpu, ok):
    """D-019: grid runs on an A100 only, unless the run file sets allow_gpu."""
    run = {"run_id": "r", "purpose": purpose, "allow_gpu": allow_gpu}
    run = {k: v for k, v in run.items() if v is not None}
    problem = rc.gpu_problem(run, gpu)
    assert (problem is None) == ok
    if not ok:
        assert gpu in problem and ("A100" in problem or "allow_gpu" in problem)


def test_allow_gpu_is_a_run_key_outside_the_config_hash(configs):
    """The same configuration on other hardware keeps its hash: q05b__c1h100__s0 must match its A100 twin."""
    run = configs / "runs" / SMOKE.name
    h0 = rc.resolve(run, configs)["config_hash"]
    edit(run, lambda d: d.update(allow_gpu="H100", purpose="grid"))
    r = rc.resolve(run, configs)
    assert r["config_hash"] == h0 and rc.required_gpu(r["run"]) == "H100"
    edit(run, lambda d: d.update(allow_gpu=""))
    with pytest.raises(rc.ConfigError, match="allow_gpu must be a GPU type"):
        rc.resolve(run, configs)


def test_existing_runs_keep_their_gpu_rule():
    assert rc.required_gpu(rc.resolve(SMOKE)["run"]) is None
    check = rc.resolve(rc.CONFIG_DIR / "runs" / "p1_check_c1_qwen05b_gsm8k_s0.yaml")
    assert rc.required_gpu(check["run"]) == "A100"
    # The P1 check ran with verl's GSM8K scorer and all 1319 test problems (hash 372835dd...).
    # The approved change of D-022 to D-025 changes what its YAML resolves to, so a relaunch
    # of it is refused by launch.py's hash check instead of silently running something else.
    assert check["config_hash"] != "372835dd5af91b7e7bd2f58e384ebbf2f61b9a5dd01b9253f65b1f28f693ee2e"


def test_p2_runs():
    runs = {p.stem: rc.resolve(p) for p in (rc.CONFIG_DIR / "runs").glob("p2_*.yaml")}
    assert set(runs) == {"p2_smoke_c1_qwen05b_gsm8k_s0", "p2_recheck_c1_qwen05b_gsm8k_s0", "p2_c1_qwen05b_gsm8k_s0"}
    assert {k: (r["run"]["total_steps"], rc.required_gpu(r["run"])) for k, r in runs.items()} == {
        "p2_smoke_c1_qwen05b_gsm8k_s0": (20, None),
        "p2_recheck_c1_qwen05b_gsm8k_s0": (100, "A100"),
        "p2_c1_qwen05b_gsm8k_s0": (300, "A100"),
    }
    assert len({r["config_hash"] for r in runs.values()}) == 3  # same settings, different step counts
    assert all(r["condition"]["id"] == "C1" and r["run"]["seed"] == 0 for r in runs.values())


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
    edit(configs / "base.yaml", lambda d: (d["verl"].pop("data.seed"), d["verl"].update({"trainer.validation_data_dir": "/x"})))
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


# --- P3: the five conditions (DECISIONS.md D-031 to D-035) ---

CONDITIONS = ("c0", "c1", "c2", "c3", "c4")
R, T = "actor_rollout_ref.rollout.", "+actor_rollout_ref.actor.fsdp_config.mixed_precision"
IS = "algorithm.rollout_correction."


def condition(name: str, config_dir: Path = rc.CONFIG_DIR, model: str = "qwen2.5-0.5b") -> dict:
    run = {"run_id": "x", "phase": "P3", "purpose": "smoke", "condition": name, "model": model, "seed": 0, "total_steps": 20}
    return rc.resolve_run(run, config_dir)


def test_the_five_conditions_mean_what_claude_md_says():
    """CLAUDE.md: conditions never change their meaning. Each row is one condition's definition."""
    assert sorted(p.stem for p in (rc.CONFIG_DIR / "conditions").glob("*.yaml")) == list(CONDITIONS)
    got = {}
    for name in CONDITIONS:
        r = condition(name)
        v = r["verl"]
        assert r["condition"]["id"] == name.upper()
        got[name] = (v[R + "name"], v[R + "dtype"], v[R + "quantization"], v[T]["param_dtype"], v[IS + "rollout_is"])
        # Shared by all five: fp32 master weights, the cap, and verl really recomputing log-probs.
        assert v["actor_rollout_ref.actor.fsdp_config.model_dtype"] == "fp32"
        assert v[T]["reduce_dtype"] == v[T]["buffer_dtype"] == "fp32"
        assert v[IS + "rollout_is_threshold"] == 2.0 and v[IS + "bypass_mode"] is False
    assert got == {
        "c0": ("hf", "float32", None, "fp32", None),  # HF sampling, fp32 on both sides (D-037)
        "c1": ("vllm", "bfloat16", None, "bf16", None),  # vLLM BF16 + FSDP BF16
        "c2": ("vllm", "float16", None, "fp16", None),  # vLLM FP16 + FSDP FP16
        "c3": ("vllm", "bfloat16", "fp8", "bf16", None),  # vLLM FP8 rollouts + FSDP BF16
        "c4": ("vllm", "bfloat16", None, "bf16", "token"),  # C1 + truncated importance sampling
    }


def test_conditions_differ_from_c1_only_in_their_defining_fields():
    c1 = condition("c1")["verl"]
    differs = {name: sorted(k for k, v in condition(name)["verl"].items() if v != c1[k]) for name in CONDITIONS}
    assert differs == {
        # engine and precision (D-037), and what fp32 needs: sdpa attention on padded batches (D-038)
        # and smaller micro-batches, which fp32 logits over padded batches need (D-041)
        "c0": sorted([T, rc.ATTENTION, rc.REMOVE_PADDING, rc.SCORING_TOKENS, rc.UPDATE_TOKENS, R + "dtype", R + "name"]),
        "c1": [],
        "c2": [T, R + "dtype"],
        "c3": [R + "quantization"],
        "c4": [IS + "rollout_is"],
    }
    assert set().union(*map(set, differs.values())) <= rc.condition_keys()
    assert len(rc.condition_keys()) == 12
    # C1 to C4 keep verl's defaults for the two fields added by D-038.
    for name in ("c1", "c2", "c3", "c4"):
        v = condition(name)["verl"]
        assert v[rc.ATTENTION] == "flash_attention_2" and v[rc.REMOVE_PADDING] is True
        # ... and the micro-batch sizes of the P1 and P2 runs (D-041).
        assert (v[rc.UPDATE_TOKENS], v[rc.SCORING_TOKENS]) == (4096, 8192)
    v = condition("c0")["verl"]
    assert v[rc.ATTENTION] == "sdpa" and v[rc.REMOVE_PADDING] is False
    assert (v[rc.UPDATE_TOKENS], v[rc.SCORING_TOKENS]) == (2048, 4096)


@pytest.mark.parametrize("size", [0, -4096, 4096.0, "4096", None, True])
def test_micro_batch_sizes_must_be_positive_whole_numbers(configs, size):
    edit(configs / "conditions" / "c1.yaml", lambda d: d["verl"].update({rc.UPDATE_TOKENS: size}))
    with pytest.raises(rc.ConfigError, match="positive whole number of tokens"):
        condition("c1", configs)


def test_the_model_file_no_longer_sets_the_micro_batch_sizes(configs):
    """D-041: they are condition fields now; a model file that set one would be refused."""
    model = yaml.safe_load((rc.CONFIG_DIR / "models" / "qwen2.5-0.5b.yaml").read_text())
    assert rc.UPDATE_TOKENS not in model["verl"] and rc.SCORING_TOKENS not in model["verl"]
    assert {rc.UPDATE_TOKENS, rc.SCORING_TOKENS} <= rc.condition_keys()
    edit(configs / "models" / "qwen2.5-0.5b.yaml", lambda d: d["verl"].update({rc.UPDATE_TOKENS: 2048}))
    with pytest.raises(rc.ConfigError, match="belong to a condition"):
        condition("c1", configs)


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        ("c0", {rc.ATTENTION: "flash_attention_2", rc.REMOVE_PADDING: True}, "runs only in fp16 or bf16"),
        ("c0", {rc.REMOVE_PADDING: True}, "sdpa cannot read packed batches"),
        ("c1", {rc.ATTENTION: "sdpa"}, "sdpa cannot read packed batches"),
        ("c1", {rc.REMOVE_PADDING: False}, "must be true"),
        ("c1", {rc.ATTENTION: "eager"}, "must be one of"),
        ("c1", {rc.REMOVE_PADDING: "no"}, "must be true or false"),
    ],
)
def test_attention_kernel_and_batch_layout_must_fit_the_precision(configs, name, change, match):
    """D-038: flash-attention has no fp32 mode, and sdpa cannot read verl's packed batches."""
    edit(configs / "conditions" / f"{name}.yaml", lambda d: d["verl"].update(change))
    with pytest.raises(rc.ConfigError, match=match):
        condition(name, configs)


def test_base_no_longer_sets_the_batch_layout():
    """D-038: it is a condition field now; a base that set it would be refused."""
    import yaml

    base = yaml.safe_load((rc.CONFIG_DIR / "base.yaml").read_text())
    assert rc.REMOVE_PADDING not in base["verl"] and rc.REMOVE_PADDING in rc.condition_keys()


def test_only_c3_names_a_gpu_and_no_run_setting_lifts_it():
    """D-034: FP8 rollouts start on a Hopper GPU or not at all, smoke tests included."""
    assert {n: condition(n)["condition"].get("requires_gpu") for n in CONDITIONS} == {
        "c0": None, "c1": None, "c2": None, "c3": ["H100", "H200"], "c4": None,
    }  # fmt: skip
    c3 = condition("c3")["condition"]
    for run in ({"run_id": "r", "purpose": "smoke"}, {"run_id": "r", "purpose": "grid", "allow_gpu": "A100"}, {"run_id": "r", "allow_gpu": "L4"}):
        for gpu in ("NVIDIA A100-SXM4-80GB", "NVIDIA L4", "Tesla T4", "NVIDIA RTX 4090"):
            problem = rc.gpu_problem(run, gpu, c3)
            assert problem and "Hopper" in problem and gpu in problem and "C3" in problem
    assert rc.gpu_problem({"run_id": "r", "purpose": "grid", "allow_gpu": "H100"}, "NVIDIA H100 80GB HBM3", c3) is None
    assert rc.gpu_problem({"run_id": "r", "purpose": "smoke"}, "NVIDIA H200", c3) is None
    # The condition's rule is added to the run's rule, it does not replace it: a C3 grid
    # run without allow_gpu is still held to the A100 rule and so cannot start anywhere.
    assert "allow_gpu" in rc.gpu_problem({"run_id": "r", "purpose": "grid"}, "NVIDIA H100 80GB HBM3", c3)
    # The other conditions are untouched by the guard.
    assert rc.gpu_problem({"run_id": "r", "purpose": "smoke"}, "NVIDIA L4", condition("c1")["condition"]) is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: d["verl"].update({R + "name": "sglang"}), "must be one of"),
        (lambda d: d["verl"].update({R + "dtype": "float8"}), "must be one of"),
        (lambda d: d.update(notes="x"), "not allowed in a condition file"),
        (lambda d: d.update(requires_gpu="H100"), "non-empty list"),
    ],
)
def test_a_malformed_condition_file_is_refused(configs, change, match):
    edit(configs / "conditions" / "c1.yaml", change)
    with pytest.raises(rc.ConfigError, match=match):
        condition("c1", configs)


def test_c0_cannot_claim_a_rollout_precision_of_its_own(configs):
    """D-032: C0 samples with the actor, so its rollout dtype is the trainer's by definition."""
    edit(configs / "conditions" / "c0.yaml", lambda d: d["verl"].update({R + "dtype": "float16"}))
    with pytest.raises(rc.ConfigError, match="must equal the trainer's param_dtype"):
        condition("c0", configs)
    edit(configs / "conditions" / "c0.yaml", lambda d: d["verl"].update({R + "dtype": "float32", R + "quantization": "fp8"}))
    with pytest.raises(rc.ConfigError, match="quantization must be null"):
        condition("c0", configs)


@pytest.mark.parametrize(("rollout", "trainer"), [("bfloat16", "bf16"), ("float16", "fp16")])
def test_c0_is_fp32_or_nothing(configs, rollout, trainer):
    """D-037: in bf16 or fp16 the sampler disagrees with the trainer as much as vLLM does
    (D-036), so C0 in either would not be a no-mismatch reference."""

    def change(d):
        d["verl"][R + "dtype"] = rollout
        d["verl"][T]["param_dtype"] = trainer

    edit(configs / "conditions" / "c0.yaml", change)
    with pytest.raises(rc.ConfigError, match="param_dtype must be fp32"):
        condition("c0", configs)


def test_a_field_added_to_one_condition_only_is_refused(configs):
    edit(configs / "conditions" / "c4.yaml", lambda d: d["verl"].update({"actor_rollout_ref.actor.clip_ratio": 0.3}))
    with pytest.raises(rc.ConfigError, match="do not set the same fields"):
        condition("c1", configs)


def test_p3_smoke_runs():
    runs = {p.stem: rc.resolve(p) for p in (rc.CONFIG_DIR / "runs").glob("p3_*.yaml")}
    names = ("c0", "c0fp32", "c0modal", "c1", "c1a100", "c1half", "c1full", "c2", "c2a100", "c2half", "c2full", "c4", "c4full")
    assert set(runs) == {f"p3_smoke_{c}_qwen05b_gsm8k_s0" for c in names}
    assert all(r["run"]["total_steps"] == 20 and r["run"]["seed"] == 0 and rc.required_gpu(r["run"]) is None for r in runs.values())
    # Four conditions, thirteen files. A run file is a record of a run; when the config under
    # it changed, the run kept the hash it ran with and the file moved on:
    #   p3_smoke_c0 ran under C0's first definition (bf16) and now resolves to the fp32
    #   config of p3_smoke_c0fp32 (D-037);
    #   c1a100 and c2a100 repeat c1 and c2 on an A100 (the GPU is not part of the config);
    #   c1half and c2half ran with the micro-batches D-039 halved for every condition, and
    #   resolve to the full sizes again since D-041 made the sizes condition fields;
    #   c1full, c2full and c4full are the runs at the config of D-041;
    #   c0modal repeats c0fp32 on Modal's A100-80GB (D-043).
    assert len({r["config_hash"] for r in runs.values()}) == 4
    assert runs["p3_smoke_c0_qwen05b_gsm8k_s0"]["config_hash"] == runs["p3_smoke_c0fp32_qwen05b_gsm8k_s0"]["config_hash"]
    # D-041 moved C0's micro-batch sizes between files without changing them: the fp32
    # smoke run of 2026-12-08 (191e4819...) is still a run of the current C0.
    assert runs["p3_smoke_c0fp32_qwen05b_gsm8k_s0"]["config_hash"].startswith("191e48196507")
    assert runs["p3_smoke_c0modal_qwen05b_gsm8k_s0"]["config_hash"] == runs["p3_smoke_c0fp32_qwen05b_gsm8k_s0"]["config_hash"]
    for c in ("c1", "c2"):
        for variant in ("a100", "half", "full"):
            assert runs[f"p3_smoke_{c}{variant}_qwen05b_gsm8k_s0"]["config_hash"] == runs[f"p3_smoke_{c}_qwen05b_gsm8k_s0"]["config_hash"]
    assert runs["p3_smoke_c4full_qwen05b_gsm8k_s0"]["config_hash"] == runs["p3_smoke_c4_qwen05b_gsm8k_s0"]["config_hash"]
    # The half-size runs' hashes (f118eae7... for C1, 90a26a52... for C2) belong to no current config.
    assert not {r["config_hash"][:8] for r in runs.values()} & {"f118eae7", "90a26a52"}
    # Same settings as the P2 smoke test apart from the condition (and the phase, which is not hashed).
    assert runs["p3_smoke_c1_qwen05b_gsm8k_s0"]["config_hash"] == rc.resolve(rc.CONFIG_DIR / "runs" / "p2_smoke_c1_qwen05b_gsm8k_s0.yaml")["config_hash"]


def test_only_a_smoke_test_may_set_its_checkpoint_interval(tmp_path):
    """D-061: every run checkpoints as base.yaml says (25 steps); a smoke test may say otherwise."""
    smoke = rc.resolve(rc.CONFIG_DIR / "runs" / "p5_smoke_c3_qwen05b_gsm8k_s0.yaml")
    assert smoke["verl"]["trainer.save_freq"] == 5 and smoke["condition"]["id"] == "C3"
    assert smoke["verl"]["trainer.test_freq"] == 25 and smoke["run"]["total_steps"] == 20
    grid = rc.resolve(rc.CONFIG_DIR / "runs" / "q05b__c1__s0.yaml")
    assert grid["verl"]["trainer.save_freq"] == 25

    def run_file(**keys):
        run = {"run_id": "x", "phase": "P5", "condition": "c1", "model": "qwen2.5-0.5b", "seed": 0, "total_steps": 20, **keys}
        path = tmp_path / "x.yaml"
        path.write_text("".join(f"{k}: {v}\n" for k, v in run.items()))
        return path

    with pytest.raises(rc.ConfigError, match="save_freq is for smoke tests only"):
        rc.resolve(run_file(purpose="grid", save_freq=5))
    with pytest.raises(rc.ConfigError, match="save_freq is for smoke tests only"):
        rc.resolve(run_file(save_freq=5))  # no purpose: held to the grid's rules
    with pytest.raises(rc.ConfigError, match="whole number of steps"):
        rc.resolve(run_file(purpose="smoke", save_freq=0))
    # The interval is part of what the run is: its hash differs from the same run without it.
    assert rc.resolve(run_file(purpose="smoke", save_freq=5))["config_hash"] != rc.resolve(run_file(purpose="smoke"))["config_hash"]


# --- The second model: Qwen2.5-Math-1.5B on MATH (D-069) ---

M15 = "qwen15b_math"
RESPONSE, PROMPT, N_GPUS = "data.max_response_length", "data.max_prompt_length", "trainer.n_gpus_per_node"


def test_the_15b_run_differs_from_a_05b_run_only_where_d069_says():
    small = rc.resolve(rc.CONFIG_DIR / "runs" / "q05b__c1__s0.yaml")
    big = rc.resolve(rc.CONFIG_DIR / "runs" / "q15b__c1__s0.yaml")
    assert set(small["verl"]) == set(big["verl"])
    changed = {k: (small["verl"][k], big["verl"][k]) for k in big["verl"] if small["verl"][k] != big["verl"][k]}
    assert changed == {RESPONSE: (1024, 2048), PROMPT: (512, 1024), N_GPUS: (1, 2)}
    # 8 rollouts per prompt, validation every 25 steps and greedy, as at 0.5B.
    v = big["verl"]
    assert (v["actor_rollout_ref.rollout.n"], v["trainer.test_freq"], v["trainer.save_freq"], v["data.train_batch_size"]) == (8, 25, 25, 64)
    assert v["actor_rollout_ref.rollout.val_kwargs.do_sample"] is False and v["actor_rollout_ref.rollout.val_kwargs.n"] == 1
    assert big["run"]["total_steps"] == 400 and small["run"]["total_steps"] == 300
    assert big["task"] == {
        "name": "math", "dataset": "DigitalLearningGmbH/MATH-lighteval", "dataset_revision": "0530c78699ea5e8eb5530600900e1f328b48acad",
        "train_levels": [3, 4, 5], "val_dataset": "HuggingFaceH4/MATH-500", "val_dataset_revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    }  # fmt: skip
    assert big["model"]["hf_repo"] == "Qwen/Qwen2.5-Math-1.5B" and len(big["model"]["hf_revision"]) == 40
    assert small["task"]["name"] == "gsm8k" and big["wandb"]["tags"] == ["1.5b", "C1", "seed0"]
    # On Modal, two H100s: a grid run that names its GPU.
    assert rc.gpu_count(big["verl"]) == 2 and rc.gpu_count(small["verl"]) == 1
    assert rc.required_gpu(big["run"]) == "H100" and rc.gpu_problem(big["run"], "NVIDIA H100 80GB HBM3", big["condition"]) is None
    assert "allow_gpu: H100" in rc.gpu_problem(big["run"], "NVIDIA A100-SXM4-80GB", big["condition"])


def test_the_05b_runs_keep_their_config_hashes():
    """D-069 changed how a run is resolved; no run made before it may change its identity."""
    for name, start in (("p5_smoke_c3_qwen05b_gsm8k_s0", "388390af5e27"), ("q05b__c1__s0", "9682b257283f")):
        assert rc.resolve(rc.CONFIG_DIR / "runs" / f"{name}.yaml")["config_hash"].startswith(start)


def test_every_condition_resolves_with_the_15b_model():
    for name in ("c0", "c1", "c2", "c3", "c4"):
        r = condition(name, model=M15)
        assert r["verl"][RESPONSE] == 2048 and r["task"]["name"] == "math"


def test_a_model_changes_a_base_value_only_by_naming_it(configs):
    model, run = configs / "models" / f"{M15}.yaml", configs / "runs" / "q15b__c1__s0.yaml"
    assert rc.resolve(run, configs)["verl"][RESPONSE] == 2048
    # Under `verl:` a base.yaml key is still an error, as it always was.
    edit(model, lambda d: d["verl"].update({RESPONSE: 4096}))
    with pytest.raises(rc.ConfigError, match="already set by base.yaml"):
        rc.resolve(run, configs)
    edit(model, lambda d: d["verl"].pop(RESPONSE))
    # `replaces_base` holds only keys base.yaml sets, and never a condition's field.
    edit(model, lambda d: d["replaces_base"].update({"actor_rollout_ref.rollout.max_num_seqs": 256}))
    with pytest.raises(rc.ConfigError, match="replaces_base names fields base.yaml does not set"):
        rc.resolve(run, configs)
    edit(model, lambda d: (d["replaces_base"].pop("actor_rollout_ref.rollout.max_num_seqs"), d["replaces_base"].update({rc.UPDATE_TOKENS: 8192})))
    with pytest.raises(rc.ConfigError, match="replaces_base names fields|belong to a condition"):
        rc.resolve(run, configs)
    edit(model, lambda d: (d["replaces_base"].pop(rc.UPDATE_TOKENS), d["replaces_base"].update({"data.seed": 3})))
    with pytest.raises(rc.ConfigError, match="replaces_base names fields|launcher-owned"):
        rc.resolve(run, configs)
    edit(model, lambda d: (d["replaces_base"].pop("data.seed"), d["replaces_base"].update({"actor_rollout_ref.actor.ppo_epochs": 2})))
    with pytest.raises(rc.ConfigError, match="only off-policy source"):
        rc.resolve(run, configs)
    edit(model, lambda d: (d["replaces_base"].pop("actor_rollout_ref.actor.ppo_epochs"), d.update(hyperparameters={"lr": 1})))
    with pytest.raises(rc.ConfigError, match="keys not allowed in a model file"):
        rc.resolve(run, configs)


def test_a_models_task_is_checked_and_is_part_of_the_run_identity(configs):
    model, run = configs / "models" / f"{M15}.yaml", configs / "runs" / "q15b__c1__s0.yaml"
    before = rc.resolve(run, configs)["config_hash"]
    edit(model, lambda d: d["task"].update(train_levels=[4, 5]))
    assert rc.resolve(run, configs)["config_hash"] != before
    edit(model, lambda d: d["task"].update(val_ids="configs/gsm8k_val_ids.json"))
    with pytest.raises(rc.ConfigError, match="a math task sets exactly"):
        rc.resolve(run, configs)
    edit(model, lambda d: d["task"].update(name="aime"))
    with pytest.raises(rc.ConfigError, match="task.name must be one of"):
        rc.resolve(run, configs)


def test_only_a_smoke_test_may_change_the_batch_or_the_number_of_gpus(tmp_path):
    # The Modal smoke test is the full run's configuration but for its length and checkpoints.
    full, modal = (rc.resolve(rc.CONFIG_DIR / "runs" / f"{n}.yaml") for n in ("q15b__c1__s0", "p6_smoke_c1_qwen15b_math_h100x2_s0"))
    assert {k for k in full["verl"] if full["verl"][k] != modal["verl"][k]} == {"trainer.save_freq"}
    assert modal["run"]["total_steps"] == 20 and rc.gpu_count(modal["verl"]) == 2 and rc.required_gpu(modal["run"]) == "H100"
    assert not rc.is_reduced(modal["run"]) and not rc.is_reduced(full["run"])  # its speed is the full run's

    def run_file(**keys):
        run = {"run_id": "x", "phase": "P6", "condition": "c1", "model": M15, "seed": 0, "total_steps": 10, **keys}
        path = tmp_path / "x.yaml"
        path.write_text(yaml.safe_dump(run))
        return path

    for key in ("train_batch_size", "n_gpus"):
        with pytest.raises(rc.ConfigError, match=f"{key} is for smoke tests only"):
            rc.resolve(run_file(purpose="grid", **{key: 1}))
        with pytest.raises(rc.ConfigError, match=f"{key} is for smoke tests only"):
            rc.resolve(run_file(**{key: 1}))
        with pytest.raises(rc.ConfigError, match=f"{key} must be a whole number"):
            rc.resolve(run_file(purpose="smoke", **{key: 0}))
    plain = rc.resolve(run_file(purpose="smoke"))
    small = rc.resolve(run_file(purpose="smoke", train_batch_size=16))
    assert [small["verl"][k] for k in rc.BATCH_KEYS] == [16, 16] and rc.is_reduced(small["run"])
    assert small["config_hash"] != plain["config_hash"] != rc.resolve(run_file(purpose="smoke", n_gpus=1))["config_hash"]


# --- The Colab smoke test: a reduced configuration, smoke only (D-072) ---

COLAB, COLAB_OFFLOAD = "p6_smoke_colab_c1_qwen15b_math_s0", "p6_smoke_colab_offload_c1_qwen15b_math_s0"
OFFLOAD = "actor_rollout_ref.actor.fsdp_config.optimizer_offload"


def test_the_colab_smoke_test_is_what_the_user_specified():
    full = rc.resolve(rc.CONFIG_DIR / "runs" / "q15b__c1__s0.yaml")
    colab = rc.resolve(rc.CONFIG_DIR / "runs" / f"{COLAB}.yaml")
    v, run = colab["verl"], colab["run"]
    assert run["purpose"] == "smoke" and rc.is_reduced(run) and rc.required_gpu(run) is None and rc.gpu_count(v) == 1
    assert (v["data.train_batch_size"], v["actor_rollout_ref.actor.ppo_mini_batch_size"], v["actor_rollout_ref.rollout.n"]) == (8, 8, 4)
    assert v[RESPONSE] == 512 and v["actor_rollout_ref.model.enable_gradient_checkpointing"] is True
    assert v["actor_rollout_ref.rollout.gpu_memory_utilization"] == 0.4
    # One sequence per micro-batch, in the update and in the scoring pass.
    assert v["actor_rollout_ref.actor.use_dynamic_bsz"] is False
    assert v["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"] == 1 and v["actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu"] == 1
    # 3 steps, a checkpoint and a validation at step 2, and the launcher stops it there once.
    assert (run["total_steps"], v["trainer.save_freq"], v["trainer.test_freq"], run["stop_after_step"]) == (3, 2, 2, 2)
    # Everything else is the full run's: the conditions' fields, the task, the model.
    assert all(v[k] == full["verl"][k] for k in colab["condition_fields"])
    assert colab["task"] == full["task"] and colab["model"] == full["model"]
    text = (rc.CONFIG_DIR / "runs" / f"{COLAB}.yaml").read_text()
    assert text.startswith("# SMOKE ONLY") and "no projection" in text
    # The fallback is the same test with the optimizer state offloaded, and nothing else.
    offload = rc.resolve(rc.CONFIG_DIR / "runs" / f"{COLAB_OFFLOAD}.yaml")
    assert {k for k in offload["verl"] if offload["verl"].get(k) != v.get(k)} == {OFFLOAD} and offload["verl"][OFFLOAD] is True
    assert offload["run"] | {"run_id": COLAB, "smoke_overrides": run["smoke_overrides"]} == run


def test_smoke_overrides_are_for_smoke_tests_and_never_touch_a_condition(tmp_path):
    def run_file(**keys):
        run = {"run_id": "x", "phase": "P6", "condition": "c1", "model": M15, "seed": 0, "total_steps": 10, **keys}
        path = tmp_path / "x.yaml"
        path.write_text(yaml.safe_dump(run))
        return path

    smaller = {"data.max_response_length": 512}
    assert rc.resolve(run_file(purpose="smoke", smoke_overrides=smaller))["verl"][RESPONSE] == 512
    assert rc.resolve(run_file(purpose="smoke", smoke_overrides=smaller))["config_hash"] != rc.resolve(run_file(purpose="smoke"))["config_hash"]
    for purpose in ({"purpose": "grid"}, {}):
        with pytest.raises(rc.ConfigError, match="smoke_overrides is for smoke tests only"):
            rc.resolve(run_file(**purpose, smoke_overrides=smaller))
    with pytest.raises(rc.ConfigError, match="must be a mapping"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides=[1]))
    with pytest.raises(rc.ConfigError, match="belong to a condition"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides={rc.UPDATE_TOKENS: 1024}))
    with pytest.raises(rc.ConfigError, match="belong to a condition"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides={"actor_rollout_ref.rollout.dtype": "float16"}))
    with pytest.raises(rc.ConfigError, match="launcher-owned"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides={"data.seed": 1}))
    # Mismatch stays the only off-policy source, in a smoke test too (D-013).
    with pytest.raises(rc.ConfigError, match="only off-policy source"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides={"actor_rollout_ref.actor.ppo_epochs": 2}))
    with pytest.raises(rc.ConfigError, match="only off-policy source"):
        rc.resolve(run_file(purpose="smoke", smoke_overrides={"data.train_batch_size": 8}))  # train_batch_size sets both


def test_a_run_stops_itself_only_in_a_smoke_test_and_only_at_a_checkpoint(tmp_path):
    def run_file(**keys):
        run = {"run_id": "x", "phase": "P6", "condition": "c1", "model": M15, "seed": 0, "total_steps": 3, **keys}
        path = tmp_path / "x.yaml"
        path.write_text(yaml.safe_dump(run))
        return path

    ok = rc.resolve(run_file(purpose="smoke", save_freq=2, stop_after_step=2))
    # How a run is stopped is not part of what it is.
    assert ok["config_hash"] == rc.resolve(run_file(purpose="smoke", save_freq=2))["config_hash"]
    with pytest.raises(rc.ConfigError, match="stop_after_step is for smoke tests only"):
        rc.resolve(run_file(purpose="grid", stop_after_step=2))
    with pytest.raises(rc.ConfigError, match="must be before the last step"):
        rc.resolve(run_file(purpose="smoke", save_freq=3, stop_after_step=3))
    with pytest.raises(rc.ConfigError, match="must be a step that is checkpointed"):
        rc.resolve(run_file(purpose="smoke", stop_after_step=2))  # checkpoints every 25 steps
    with pytest.raises(rc.ConfigError, match="must be a step that is checkpointed"):
        rc.resolve(run_file(purpose="smoke", save_freq=2, stop_after_step=1))


# --- The third model: Qwen2.5-Math-7B on MATH, four H100s (D-087) ---

M7 = "qwen7b_math"


def test_the_7b_run_differs_from_a_15b_run_only_in_its_model_and_its_gpus():
    big = rc.resolve(rc.CONFIG_DIR / "runs" / "q15b__c1__s0.yaml")
    for name in ("c1", "c2"):  # the two conditions of the 7B confirmation
        mid = rc.resolve_run({"run_id": "x", "phase": "P7", "purpose": "grid", "condition": name, "model": M15, "seed": 0, "total_steps": 400, "allow_gpu": "H100"})
        huge = rc.resolve_run({"run_id": "x", "phase": "P10", "purpose": "grid", "condition": name, "model": M7, "seed": 0, "total_steps": 400, "allow_gpu": "H100"})
        assert set(mid["verl"]) == set(huge["verl"])
        assert {k: (mid["verl"][k], huge["verl"][k]) for k in huge["verl"] if mid["verl"][k] != huge["verl"][k]} == {N_GPUS: (2, 4)}
        assert huge["task"] == mid["task"] == big["task"]  # same data, value for value
        assert rc.gpu_count(huge["verl"]) == 4 and huge["wandb"]["tags"] == ["7b", name.upper(), "seed0"]
        assert huge["config_hash"] != mid["config_hash"]
    assert huge["model"]["hf_repo"] == "Qwen/Qwen2.5-Math-7B" and len(huge["model"]["hf_revision"]) == 40
    v = huge["verl"]
    assert (v["actor_rollout_ref.rollout.n"], v["data.train_batch_size"], v[RESPONSE], v[PROMPT], v["trainer.test_freq"], v["trainer.save_freq"]) == (8, 64, 2048, 1024, 25, 25)
    assert (v[rc.UPDATE_TOKENS], v[rc.SCORING_TOKENS]) == (big["verl"][rc.UPDATE_TOKENS], big["verl"][rc.SCORING_TOKENS])


def test_the_7b_run_files_are_the_runs_the_launch_table_describes():
    for name in ("c1", "c2"):
        path = rc.CONFIG_DIR / "runs" / f"q7b__{name}__s0.yaml"
        run = rc.resolve(path)
        same = rc.resolve_run({"run_id": f"q7b__{name}__s0", "phase": "P10", "purpose": "grid", "condition": name, "model": M7, "seed": 0, "total_steps": 400, "allow_gpu": "H100"})
        assert run["verl"] == same["verl"] and run["config_hash"] == same["config_hash"] and run["task"] == same["task"]
        assert set(run["run"]) <= {"run_id", "phase", "purpose", "condition", "model", "seed", "total_steps", "allow_gpu", "hist_freq"}
        assert not rc.is_reduced(run["run"]) and rc.required_gpu(run["run"]) == "H100" and rc.gpu_count(run["verl"]) == 4
    assert rc.resolve(rc.CONFIG_DIR / "runs" / "q7b__c1__s0.yaml")["config_hash"].startswith("145ec4589b4b")


def test_the_7b_smoke_test_is_the_full_configuration_but_for_its_checkpoints_and_validations():
    smoke = rc.resolve(rc.CONFIG_DIR / "runs" / "p10_smoke_c1_qwen7b_math_h100x4_s0.yaml")
    full = rc.resolve_run({"run_id": "x", "phase": "P10", "purpose": "grid", "condition": "c1", "model": M7, "seed": 0, "total_steps": 400, "allow_gpu": "H100"})
    assert {k for k in full["verl"] if full["verl"][k] != smoke["verl"][k]} == {"trainer.save_freq", "trainer.test_freq"}
    run = smoke["run"]
    assert (run["total_steps"], run["save_freq"], run["stop_after_step"], run["smoke_overrides"]) == (5, 3, 3, {"trainer.test_freq": 3})
    assert rc.gpu_count(smoke["verl"]) == 4 and rc.required_gpu(run) == "H100" and run["purpose"] == "smoke"
    # Its wall clock is not a run's (two checkpoints and four validations in five steps): no projection from it.
    assert rc.is_reduced(run)
