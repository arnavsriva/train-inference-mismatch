#!/usr/bin/env python
"""Print the effective config diff between two conditions; fail if they differ outside the allowed fields.

    python scripts/diff_conditions.py c1 c2            one pair
    python scripts/diff_conditions.py --all            every pair of configs/conditions/*.yaml
    python scripts/diff_conditions.py --all --composed also compare verl's full composed config

"Effective config" is what a run would actually be given. Two levels are compared:

  1. Resolved overrides (always). The same run (same model, seed and step count) is resolved
     under each condition with src/mismatch_rl/runconfig.py, exactly as scripts/launch.py
     does, and everything that defines the run is compared: every verl override, the task
     and the model.
  2. Composed config (--composed). The overrides are applied to verl's own config tree with
     Hydra and every value of the result is compared, defaults and interpolated values
     included. This catches a condition field that changes some other setting through
     verl's defaults. It needs verl's config files: the installed verl package, or
     --verl-config-dir. A value verl itself defines as a copy of an allowed field (written
     as `${...}` naming that field in verl's config) is reported as following that field
     and is not a failure: it cannot differ unless the allowed field does.

The allowed fields are the keys the condition files set under `verl:` (they must all set
the same keys). A difference anywhere else is a bug (CLAUDE.md) and the exit code is 1.

The model does not matter to the answer, but every model file is checked unless --model
names one. PyYAML only, plus hydra-core for --composed.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import runconfig  # noqa: E402

# Values scripts/launch.py fills in on the machine; the same placeholders for both sides.
LAUNCHER_PLACEHOLDERS = {
    "actor_rollout_ref.model.path": "MODEL_PATH",
    "data.train_files": "TRAIN_FILES",
    "data.val_files": "VAL_FILES",
    "trainer.experiment_name": "RUN_ID",
    "trainer.default_local_dir": "RUN_DIR/checkpoints",
    "trainer.total_training_steps": 300,
    "trainer.validation_data_dir": "RUN_DIR/validation",
}


def names(config_dir: Path, kind: str) -> list[str]:
    return sorted(p.stem for p in (config_dir / kind).glob("*.yaml") if not p.name.startswith("."))


def resolve(condition: str, model: str, config_dir: Path) -> dict:
    run = {"run_id": "diff", "phase": "P3", "purpose": "smoke", "condition": condition, "model": model, "seed": 0, "total_steps": 300}
    return runconfig.resolve_run(run, config_dir)


def flatten(value, prefix: str = "") -> dict:
    """Nested dicts as dotted keys, so that one changed leaf is one line of the diff."""
    if isinstance(value, dict) and value:
        out: dict = {}
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def effective(resolved: dict) -> dict:
    """Everything that defines the run, flattened. The condition's id and description are
    names, not settings, and are left out; so is the GPU requirement, which decides where a
    run may start and not what it computes."""
    verl = {key.lstrip("+"): value for key, value in resolved["verl"].items()}
    return {
        **flatten(verl, "verl"),
        **flatten(resolved["task"], "task"),
        **flatten({k: resolved["model"].get(k) for k in ("id", "hf_repo", "hf_revision")}, "model"),
    }


def is_allowed(key: str, allowed: set[str]) -> bool:
    """`key` is an allowed field, or a leaf inside one (mixed_precision is a mapping)."""
    return any(key == field or key.startswith(field + ".") for field in allowed)


def verl_config_dir(explicit: Path | None) -> Path:
    if explicit:
        return explicit.resolve()
    spec = importlib.util.find_spec("verl")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("--composed needs verl's config files: install the pinned stack or pass --verl-config-dir")
    return Path(next(iter(spec.submodule_search_locations))) / "trainer" / "config"


def composed(resolved: dict, config_dir: Path) -> tuple[dict, dict]:
    """verl's ppo_trainer config with this run's overrides applied, flattened: once with
    every `${...}` reference resolved (the effective values), once as written."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    overrides = runconfig.hydra_overrides({**resolved["verl"], **LAUNCHER_PLACEHOLDERS})
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=overrides)
    values = flatten(OmegaConf.to_container(config, resolve=True, throw_on_missing=False))
    as_written = flatten(OmegaConf.to_container(config, resolve=False))
    return values, as_written


def follows(key: str, as_written: dict, allowed: set[str]) -> str | None:
    """The allowed field `key` is defined as a copy of in verl's config, if any: its
    definition is a single `${...}` reference that names that field."""
    definition = as_written.get(key)
    if not (isinstance(definition, str) and definition.startswith("${") and definition.endswith("}") and definition.count("${") == 1):
        return None
    referenced = definition[2:-1].removeprefix("oc.select:").split(",")[0].strip()
    return referenced if is_allowed(referenced, allowed) else None


def compare(a: dict, b: dict, allowed: set[str], as_written: dict | None = None) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """Differences inside the allowed fields, differences that follow an allowed field, and
    differences outside them. Each row is (key, a, b)."""
    inside, following, outside = [], [], []
    missing = object()
    for key in sorted(set(a) | set(b)):
        left, right = a.get(key, missing), b.get(key, missing)
        if left == right:
            continue
        row = (key, "(absent)" if left is missing else left, "(absent)" if right is missing else right)
        if is_allowed(key, allowed):
            inside.append(row)
        elif as_written is not None and (source := follows(key, as_written, allowed)):
            following.append((f"{key}  (= {source})", row[1], row[2]))
        else:
            outside.append(row)
    return inside, following, outside


def show(rows: list[tuple], a: str, b: str) -> None:
    width = max(len(key) for key, _, _ in rows)
    for key, left, right in rows:
        print(f"    {key:<{width}}  {a}: {json.dumps(left, default=str)}  |  {b}: {json.dumps(right, default=str)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("conditions", nargs="*", help="two condition file names, e.g. c1 c2")
    parser.add_argument("--all", action="store_true", help="every pair of conditions")
    parser.add_argument("--model", help="a model file name (default: every model file)")
    parser.add_argument("--composed", action="store_true", help="also compare verl's full composed config (needs hydra-core)")
    parser.add_argument("--verl-config-dir", type=Path, help="verl/trainer/config, if verl is not installed")
    parser.add_argument("--config-dir", type=Path, default=runconfig.CONFIG_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args()

    available = names(args.config_dir, "conditions")
    if args.all == bool(args.conditions) or (args.conditions and len(args.conditions) != 2):
        parser.error("give two conditions, or --all")
    chosen = [c.lower() for c in args.conditions] or available
    if unknown := sorted(set(chosen) - set(available)):
        parser.error(f"no such condition file: {unknown}; available: {available}")
    models = [args.model] if args.model else names(args.config_dir, "models")
    hydra_dir = verl_config_dir(args.verl_config_dir) if args.composed else None

    try:
        fields = runconfig.condition_keys(args.config_dir)
    except runconfig.ConfigError as error:
        print(f"FAIL: {error}")
        return 1
    # Allowed, in the two namespaces compared: `verl.<field>` for the overrides, and the bare
    # field for the composed config.
    bare = {field.lstrip("+") for field in fields}
    allowed_overrides, allowed_composed = {f"verl.{field}" for field in bare}, bare
    print(f"allowed fields ({len(bare)}):")
    for field in sorted(bare):
        print(f"    {field}")

    failed = 0
    for a, b in itertools.combinations(chosen, 2):
        for model in models:
            try:
                left, right = resolve(a, model, args.config_dir), resolve(b, model, args.config_dir)
            except runconfig.ConfigError as error:
                print(f"\n{a} vs {b} (model {model}): FAIL: {error}")
                failed += 1
                continue
            label_a, label_b = left["condition"]["id"], right["condition"]["id"]
            levels = [("resolved overrides", effective(left), effective(right), allowed_overrides, None)]
            if hydra_dir:
                (x, written_x), (y, written_y) = composed(left, hydra_dir), composed(right, hydra_dir)
                # A definition must be the same reference on both sides to count as a copy.
                written = {k: v for k, v in written_x.items() if written_y.get(k) == v}
                levels.append(("composed verl config", x, y, allowed_composed, written))
            print(f"\n{label_a} vs {label_b} (model {model})")
            for name, x, y, allowed, written in levels:
                inside, following, outside = compare(x, y, allowed, written)
                print(f"  {name}: {len(x)} values compared, {len(inside)} differ, all in allowed fields" if not outside
                      else f"  {name}: {len(x)} values compared; {len(outside)} DIFFER OUTSIDE THE ALLOWED FIELDS")  # fmt: skip
                if inside:
                    show(inside, label_a, label_b)
                if following:
                    print("  defined by verl as a copy of an allowed field:")
                    show(following, label_a, label_b)
                if outside:
                    print("  outside the allowed fields:")
                    show(outside, label_a, label_b)
                    failed += 1
            for side in (left, right):
                if side["condition"].get("requires_gpu"):
                    print(f"  launch guard (not a config field): {side['condition']['id']} runs only on {side['condition']['requires_gpu']}")

    pairs = len(list(itertools.combinations(chosen, 2)))
    if failed:
        print(f"\nFAIL: {failed} comparison(s) differ outside the allowed fields")
        return 1
    print(f"\nOK: {pairs} pair(s) x {len(models)} model(s): conditions differ only in the allowed fields")
    return 0


if __name__ == "__main__":
    sys.exit(main())
