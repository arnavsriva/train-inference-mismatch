"""Resolve a run YAML into verl overrides.

A run is configs/base.yaml + one model file + one condition file + the run file:

    configs/base.yaml              settings shared by every run
    configs/models/<model>.yaml    model identity and size-dependent settings; a model may bring
                                   its own task and replace named base.yaml values (D-069)
    configs/conditions/<c>.yaml    the ONLY fields allowed to differ between conditions
    configs/runs/<run>.yaml        run id, phase, condition, model, seed, steps

Rules enforced here (CLAUDE.md, DECISIONS.md D-011 and D-013):
  * a run file may contain only the keys in RUN_KEYS;
  * a key set by a condition file may not be set anywhere else;
  * every condition file must set exactly the same keys, and may hold nothing else but its
    id, a description and a GPU requirement;
  * a condition that names a GPU requirement (C3: Hopper) starts on no other GPU, whatever
    the run file says;
  * mismatch is the only off-policy source: one gradient update per rollout batch, and
    training rollouts sampled from the untruncated distribution;
  * a run that is not a smoke test starts only on the GPU type it is meant for (D-019);
  * a model file adds fields under `verl:` and changes a base.yaml value only under
    `replaces_base:`, where every key must be one base.yaml sets. base.yaml itself is
    frozen (D-018); a second model changes what its size and task need, in plain sight;
  * only a smoke test may change the batch size, the number of GPUs or the checkpoint
    interval in its run file (D-061, D-069), set other verl fields under `smoke_overrides`,
    or stop itself to test the resume (D-072). A smoke test that changes its model's
    configuration is "reduced": its speed is not the model's and feeds no projection.

Standard library plus PyYAML only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

RUN_KEYS = {
    "run_id", "phase", "purpose", "condition", "model", "seed", "total_steps", "hist_freq", "allow_gpu",
    "save_freq", "train_batch_size", "n_gpus", "smoke_overrides", "stop_after_step",
}  # fmt: skip
# A smoke test may checkpoint more often than base.yaml's every 25 steps, so that a 20-step
# run has something to resume from (DECISIONS.md D-061). No other run may set it.
SAVE_FREQ_KEY = "trainer.save_freq"
# A smoke test may also run with fewer prompts per step and on fewer GPUs than its model's
# runs, to catch configuration errors cheaply (D-069). The batch size sets both verl fields,
# so a smoke test still makes one update per rollout batch (D-013).
BATCH_KEYS = ("data.train_batch_size", "actor_rollout_ref.actor.ppo_mini_batch_size")
N_GPUS_KEY = "trainer.n_gpus_per_node"
SMOKE_ONLY_KEYS = {
    "save_freq": "every other run checkpoints as base.yaml says (D-061)",
    "train_batch_size": "every other run uses its model's batch size (D-069)",
    "n_gpus": "every other run uses its model's number of GPUs (D-069)",
    "stop_after_step": "every other run stops only when it is stopped (D-072)",
}
# `smoke_overrides` (D-072): verl fields a smoke test sets for itself, whatever base.yaml and
# its model file say, to fit a machine the model's runs are not meant for. Never a
# condition's field, a seed field or a launcher field. `stop_after_step` makes the first
# launch stop itself once that step is checkpointed and start again, to test the resume;
# it is not part of the config hash (how a run is stopped does not change what it computes).
SMOKE_OVERRIDES = "smoke_overrides"
# Run keys that make a smoke test something other than its model's configuration.
REDUCING_KEYS = ("train_batch_size", "n_gpus", SMOKE_OVERRIDES)
# What a model file may hold. `task` replaces base.yaml's task for this model; `replaces_base`
# changes values base.yaml sets (D-069).
MODEL_KEYS = {"id", "scale", "hf_repo", "hf_revision", "verl", "replaces_base", "task"}
TASK_KEYS = {
    "gsm8k": {"name", "dataset", "dataset_config", "dataset_revision", "val_ids"},
    "math": {"name", "dataset", "dataset_revision", "train_levels", "val_dataset", "val_dataset_revision"},
}
REQUIRED_RUN_KEYS = {"run_id", "phase", "condition", "model", "seed", "total_steps"}
DEFAULT_HIST_FREQ = 100

# GPU type (DECISIONS.md D-019). Grid runs use an A100; an L4 is for smoke tests only. Every
# run counts as a grid run unless its purpose is listed here, so a run file that leaves
# `purpose` out is held to the rule. A run file can name another GPU type with `allow_gpu`
# (e.g. `allow_gpu: H100` for C3 and its matched C1 baseline). Not part of the config hash:
# the same configuration on other hardware keeps its hash.
GRID_GPU = "A100"
ANY_GPU_PURPOSES = {"smoke"}

# What a condition file may hold besides the `verl:` fields. `requires_gpu` is a launch
# guard (a list of GPU names, one of which the machine's GPU name must contain); it is
# not a config field and is not part of the config hash.
CONDITION_KEYS = {"id", "description", "requires_gpu", "verl"}
# The fields of a condition, by role (DECISIONS.md D-011, D-031).
ROLLOUT_NAME = "actor_rollout_ref.rollout.name"
ROLLOUT_DTYPE = "actor_rollout_ref.rollout.dtype"
ROLLOUT_QUANTIZATION = "actor_rollout_ref.rollout.quantization"
TRAINER_PRECISION = "+actor_rollout_ref.actor.fsdp_config.mixed_precision"
ROLLOUT_ENGINES = ("vllm", "hf")
ATTENTION = "+actor_rollout_ref.model.override_config.attn_implementation"
REMOVE_PADDING = "actor_rollout_ref.model.use_remove_padding"
ATTENTION_KERNELS = ("flash_attention_2", "sdpa")
# Tokens per micro-batch in the trainer's update and in its scoring pass (D-041).
UPDATE_TOKENS = "actor_rollout_ref.actor.ppo_max_token_len_per_gpu"
SCORING_TOKENS = "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu"
# Names verl accepts for each precision, mapped to one spelling.
DTYPE_NAMES = {"bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16", "fp32": "fp32", "float32": "fp32"}

# verl keys that the run seed drives. No config file may set them.
SEED_KEYS = (
    "data.seed",
    "actor_rollout_ref.rollout.seed",
    "actor_rollout_ref.actor.data_loader_seed",
    "actor_rollout_ref.actor.fsdp_config.seed",
)
# verl keys scripts/launch.py sets itself (machine paths, run identity). No config file may set them.
LAUNCHER_KEYS = (
    "actor_rollout_ref.model.path",
    "data.train_files",
    "data.val_files",
    "trainer.experiment_name",
    "trainer.default_local_dir",
    "trainer.total_training_steps",
    "trainer.validation_data_dir",
)


class ConfigError(ValueError):
    pass


def _load(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"missing config file: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a YAML mapping")
    return data


def condition_keys(config_dir: Path = CONFIG_DIR) -> set[str]:
    """The fields a condition may set: the keys of the condition files, which must all agree."""
    paths = sorted(p for p in (config_dir / "conditions").glob("*.yaml") if not p.name.startswith("."))
    keysets = {p.name: set(_load(p).get("verl", {})) for p in paths}
    if not keysets:
        raise ConfigError("no condition files in configs/conditions/")
    names = list(keysets)
    for name in names[1:]:
        if keysets[name] != keysets[names[0]]:
            diff = sorted(keysets[name] ^ keysets[names[0]])
            raise ConfigError(f"condition files {names[0]} and {name} do not set the same fields: {diff}")
    return keysets[names[0]]


def condition_problems(condition: dict) -> list[str]:
    """What is wrong with one condition file, beyond the set of fields it sets."""
    problems = [f"key not allowed in a condition file: {k!r}" for k in sorted(set(condition) - CONDITION_KEYS)]
    verl = condition.get("verl") or {}
    engine = verl.get(ROLLOUT_NAME)
    if engine not in ROLLOUT_ENGINES:
        problems.append(f"{ROLLOUT_NAME} must be one of {ROLLOUT_ENGINES}, got {engine!r}")
    for key, value in ((ROLLOUT_DTYPE, verl.get(ROLLOUT_DTYPE)), ("param_dtype", (verl.get(TRAINER_PRECISION) or {}).get("param_dtype"))):
        if value not in DTYPE_NAMES:
            problems.append(f"{key} must be one of {sorted(DTYPE_NAMES)}, got {value!r}")
    if engine == "hf" and not problems:
        # C0 samples with the actor itself: there is no separate rollout precision to choose,
        # so the file must not claim one (D-032).
        trainer = DTYPE_NAMES[verl[TRAINER_PRECISION]["param_dtype"]]
        if DTYPE_NAMES[verl[ROLLOUT_DTYPE]] != trainer:
            problems.append(f"with {ROLLOUT_NAME}: hf, {ROLLOUT_DTYPE} must equal the trainer's param_dtype ({trainer})")
        # C0 is the no-mismatch reference, and only fp32 delivers that: in bf16 the sampler
        # and the trainer's scoring pass disagree as much as vLLM and the trainer (D-036, D-037).
        if trainer != "fp32":
            problems.append(f"with {ROLLOUT_NAME}: hf, the trainer's param_dtype must be fp32, got {trainer} (DECISIONS.md D-037)")
        if verl.get(ROLLOUT_QUANTIZATION) is not None:
            problems.append(f"with {ROLLOUT_NAME}: hf, {ROLLOUT_QUANTIZATION} must be null")
    # The trainer's attention kernel and batch layout (D-038). flash-attention has no fp32
    # mode; sdpa cannot read verl's packed batches (sequences would attend to each other).
    attention, packed = verl.get(ATTENTION), verl.get(REMOVE_PADDING)
    if attention not in ATTENTION_KERNELS:
        problems.append(f"{ATTENTION.lstrip('+')} must be one of {ATTENTION_KERNELS}, got {attention!r}")
    if not isinstance(packed, bool):
        problems.append(f"{REMOVE_PADDING} must be true or false, got {packed!r}")
    trainer_precision = DTYPE_NAMES.get((verl.get(TRAINER_PRECISION) or {}).get("param_dtype"))
    if attention == "flash_attention_2" and trainer_precision == "fp32":
        problems.append("flash_attention_2 runs only in fp16 or bf16: an fp32 trainer needs attn_implementation sdpa (D-038)")
    if attention == "flash_attention_2" and packed is False:
        problems.append(f"with flash_attention_2, {REMOVE_PADDING} must be true: that is verl's default pairing (D-038)")
    if attention == "sdpa" and packed is not False:
        problems.append(f"with attn_implementation sdpa, {REMOVE_PADDING} must be false: sdpa cannot read packed batches (D-038)")
    # Micro-batch sizes (D-041): memory and speed settings that C0 needs smaller than the rest.
    for key in (UPDATE_TOKENS, SCORING_TOKENS):
        size = verl.get(key)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            problems.append(f"{key} must be a positive whole number of tokens, got {size!r}")
    gpus = condition.get("requires_gpu")
    if gpus is not None and not (isinstance(gpus, list) and gpus and all(isinstance(g, str) and g.strip() for g in gpus)):
        problems.append(f"requires_gpu must be a non-empty list of GPU names, got {gpus!r}")
    return problems


def off_policy_problems(verl: dict) -> list[str]:
    """Settings that would add an off-policy source besides rollout-vs-trainer mismatch (D-013)."""
    actor, rollout = "actor_rollout_ref.actor.", "actor_rollout_ref.rollout."
    problems = []
    if verl.get(actor + "ppo_epochs") != 1:
        problems.append(f"{actor}ppo_epochs must be 1, got {verl.get(actor + 'ppo_epochs')!r}")
    if verl.get(actor + "ppo_mini_batch_size") != verl.get("data.train_batch_size"):
        problems.append(
            f"{actor}ppo_mini_batch_size ({verl.get(actor + 'ppo_mini_batch_size')!r}) must equal "
            f"data.train_batch_size ({verl.get('data.train_batch_size')!r}): one update per rollout batch"
        )
    if verl.get(rollout + "do_sample") is not True:
        problems.append(f"{rollout}do_sample must be true")
    if verl.get(rollout + "top_p") != 1.0 or verl.get(rollout + "top_k") != -1:
        problems.append(f"{rollout}top_p must be 1.0 and top_k -1: training rollouts are not truncated")
    return problems


def is_reduced(run: dict) -> bool:
    """True for a smoke test that is not its model's configuration (D-072): fewer prompts,
    fewer GPUs, or fields of its own. What it measures says nothing about a real run."""
    return any(key in run for key in REDUCING_KEYS)


def gpu_count(verl: dict) -> int:
    """How many GPUs a run uses: verl's GPUs per node times its nodes."""
    return int(verl.get(N_GPUS_KEY, 1)) * int(verl.get("trainer.nnodes", 1))


def required_gpu(run: dict) -> str | None:
    """The text the GPU's name must contain for this run to start, or None if any GPU will do."""
    if run.get("allow_gpu"):
        return str(run["allow_gpu"])
    return None if run.get("purpose") in ANY_GPU_PURPOSES else GRID_GPU


def gpu_problem(run: dict, gpu_name: str, condition: dict | None = None) -> str | None:
    """Why this run must not start on this GPU, or None if it may (D-019, D-034)."""
    # The condition's own requirement comes first and nothing in a run file lifts it:
    # C3's FP8 rollouts are defined on Hopper GPUs only.
    wanted = (condition or {}).get("requires_gpu")
    if wanted and not any(g.lower() in gpu_name.lower() for g in wanted):
        return (
            f"condition {condition.get('id')} ({condition.get('description')}) runs only on a GPU whose name "
            f"contains one of {wanted} (Hopper generation); this machine has {gpu_name!r}. "
            "This applies to smoke tests too, and no run YAML setting overrides it (DECISIONS.md D-034)."
        )
    need = required_gpu(run)
    if need is None or need.lower() in gpu_name.lower():
        return None
    if run.get("allow_gpu"):
        return f"{run['run_id']} sets allow_gpu: {need}, but this machine has {gpu_name!r}"
    return (
        f"{run['run_id']} is a grid run (purpose {run.get('purpose')!r}) and grid runs use an {GRID_GPU} only "
        f"(DECISIONS.md D-019); this machine has {gpu_name!r}. Get an {GRID_GPU}, or, if the run is meant for "
        "other hardware, set allow_gpu in its run YAML (e.g. allow_gpu: H100)."
    )


def resolve(run_path: Path, config_dir: Path = CONFIG_DIR) -> dict:
    """Load and validate a run. Returns the pieces, the merged verl overrides and the config hash."""
    run = _load(Path(run_path))
    unknown, missing = set(run) - RUN_KEYS, REQUIRED_RUN_KEYS - set(run)
    if unknown:
        raise ConfigError(f"{run_path}: keys not allowed in a run file: {sorted(unknown)}")
    if missing:
        raise ConfigError(f"{run_path}: missing keys: {sorted(missing)}")
    if "allow_gpu" in run and not (isinstance(run["allow_gpu"], str) and run["allow_gpu"].strip()):
        raise ConfigError(f"{run_path}: allow_gpu must be a GPU type such as H100, got {run['allow_gpu']!r}")
    for key, rule in SMOKE_ONLY_KEYS.items():
        if key not in run:
            continue
        if run.get("purpose") not in ANY_GPU_PURPOSES:
            raise ConfigError(f"{run_path}: {key} is for smoke tests only; {rule}")
        if not (isinstance(run[key], int) and not isinstance(run[key], bool) and run[key] >= 1):
            what = {"train_batch_size": "prompts", "n_gpus": "GPUs"}.get(key, "steps")
            raise ConfigError(f"{run_path}: {key} must be a whole number of {what}, got {run[key]!r}")
    if SMOKE_OVERRIDES in run:
        if run.get("purpose") not in ANY_GPU_PURPOSES:
            raise ConfigError(f"{run_path}: {SMOKE_OVERRIDES} is for smoke tests only; every other run is its model's configuration (D-072)")
        if not (isinstance(run[SMOKE_OVERRIDES], dict) and run[SMOKE_OVERRIDES]):
            raise ConfigError(f"{run_path}: {SMOKE_OVERRIDES} must be a mapping of verl fields to values")
    if "stop_after_step" in run:
        if not run["stop_after_step"] < run["total_steps"]:
            raise ConfigError(f"{run_path}: stop_after_step ({run['stop_after_step']}) must be before the last step ({run['total_steps']})")
        saves = run.get("save_freq")
        if not saves or run["stop_after_step"] % saves:
            raise ConfigError(f"{run_path}: stop_after_step ({run['stop_after_step']}) must be a step that is checkpointed: set save_freq to a divisor of it")
    if Path(run_path).stem != run["run_id"]:
        raise ConfigError(f"{run_path}: file name must match run_id {run['run_id']!r}")
    return resolve_run(run, config_dir)


def resolve_run(run: dict, config_dir: Path = CONFIG_DIR) -> dict:
    """Resolve a run given as a dict (the contents of a run file). scripts/diff_conditions.py
    uses this to resolve the same run under two conditions."""
    run = dict(run)
    run.setdefault("hist_freq", DEFAULT_HIST_FREQ)

    base = _load(config_dir / "base.yaml")
    model = _load(config_dir / "models" / f"{run['model']}.yaml")
    condition = _load(config_dir / "conditions" / f"{run['condition']}.yaml")

    allowed = condition_keys(config_dir)
    if problems := condition_problems(condition):
        raise ConfigError(f"conditions/{run['condition']}.yaml: " + "; ".join(problems))
    model_name = f"models/{run['model']}.yaml"
    if unknown := sorted(set(model) - MODEL_KEYS):
        raise ConfigError(f"{model_name}: keys not allowed in a model file: {unknown}")
    verl: dict = {}
    for name, part in (("base.yaml", base), (model_name, model)):
        part_verl = part.get("verl", {})
        if clash := sorted(set(part_verl) & allowed):
            raise ConfigError(f"{name} sets fields that belong to a condition: {clash}")
        if clash := sorted(set(part_verl) & set(verl)):
            raise ConfigError(f"{name} sets fields already set by base.yaml: {clash}")
        verl.update(part_verl)
    # Base values this model replaces (D-069): named one by one, never by accident.
    replaced = model.get("replaces_base") or {}
    if unknown := sorted(set(replaced) - set(base.get("verl", {}))):
        raise ConfigError(f"{model_name}: replaces_base names fields base.yaml does not set: {unknown} (a new field goes under verl)")
    if clash := sorted(set(replaced) & allowed):
        raise ConfigError(f"{model_name} sets fields that belong to a condition: {clash}")
    verl.update(replaced)
    verl.update(condition["verl"])
    if "train_batch_size" in run:
        verl.update({key: run["train_batch_size"] for key in BATCH_KEYS})
    if "n_gpus" in run:
        verl[N_GPUS_KEY] = run["n_gpus"]
    if overrides := run.get(SMOKE_OVERRIDES):
        if clash := sorted(set(overrides) & allowed):
            raise ConfigError(f"{SMOKE_OVERRIDES} sets fields that belong to a condition: {clash}")
        verl.update(overrides)
    if reserved := sorted(set(verl) & (set(SEED_KEYS) | set(LAUNCHER_KEYS))):
        raise ConfigError(f"config files may not set launcher-owned fields: {reserved}")
    if problems := off_policy_problems(verl):
        raise ConfigError("mismatch must be the only off-policy source (D-013): " + "; ".join(problems))
    verl.update({key: run["seed"] for key in SEED_KEYS})
    if "save_freq" in run:
        verl[SAVE_FREQ_KEY] = run["save_freq"]

    # The model's own task if it names one (D-069), else base.yaml's.
    task_file = model_name if model.get("task") else "base.yaml"
    task = dict(model.get("task") or base.get("task") or {})
    if task.get("name") not in TASK_KEYS:
        raise ConfigError(f"{task_file}: task.name must be one of {sorted(TASK_KEYS)}, got {task.get('name')!r}")
    if set(task) != TASK_KEYS[task["name"]]:
        raise ConfigError(f"{task_file}: a {task['name']} task sets exactly {sorted(TASK_KEYS[task['name']])}, got {sorted(task)}")
    if task.get("val_ids"):
        ids_path = config_dir.parent / task["val_ids"]
        if not ids_path.exists():
            raise ConfigError(f"{task_file} task.val_ids: {ids_path} does not exist")
        # The subset itself, not its file name, defines the run (D-025).
        task["val_ids_sha256"] = hashlib.sha256(ids_path.read_bytes()).hexdigest()

    identity = {
        "task": task,
        "model": {k: model.get(k) for k in ("id", "hf_repo", "hf_revision")},
        "condition": condition.get("id"),
        "verl": verl,
        "seed": run["seed"],
        "total_steps": run["total_steps"],
        "hist_freq": run["hist_freq"],
    }
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {
        "run": run,
        "task": task,
        "model": model,
        "condition": condition,
        "condition_fields": sorted(allowed),
        "verl": verl,
        "config_hash": config_hash,
        # How the run is filed in wandb (D-015): name = run_id, group = condition,
        # tags = [scale, condition, seed].
        "wandb": {
            "name": run["run_id"],
            "group": str(condition.get("id")),
            "tags": [str(model.get("scale", model.get("id"))), str(condition.get("id")), f"seed{run['seed']}"],
        },
    }


def hydra_value(value) -> str:
    """Format a YAML value for a Hydra command-line override."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, list | tuple):
        return "[" + ",".join(hydra_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{hydra_value(v)}" for k, v in value.items()) + "}"
    text = str(value)
    if any(ch in text for ch in " ,[]{}:=\"'") or text == "":
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"
    return text


def hydra_overrides(verl: dict) -> list[str]:
    return [f"{key}={hydra_value(value)}" for key, value in verl.items()]
