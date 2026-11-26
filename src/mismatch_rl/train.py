"""Training entry point: verl's `python -m verl.trainer.main_ppo`, with one change.

The change: inside the Ray actor that runs the training loop, verl's registered `sync`
trainer class is replaced by `mismatch_rl.trainer.MismatchTrainerSync`, which adds the
mismatch measurement and nothing else (DECISIONS.md D-009).

Not meant to be run by hand. scripts/launch.py builds the overrides from a run YAML:
    python -m mismatch_rl.train <hydra overrides>
"""

from __future__ import annotations

import hydra
import ray
from verl.trainer import main_ppo as verl_main
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device


def _undecorated(actor_class):
    """The plain class behind a `@ray.remote` class, so it can be subclassed."""
    try:
        return actor_class.__ray_metadata__.modified_class.__ray_actor_class__
    except AttributeError as e:  # a Ray internals change; fail with something readable
        raise RuntimeError(
            "cannot find the class behind verl's TaskRunnerV1; Ray's ActorClass layout changed "
            f"(ray {ray.__version__})"
        ) from e


@ray.remote
class MismatchTaskRunner(_undecorated(verl_main.TaskRunnerV1)):
    def run(self, config):
        # Runs inside the Ray actor process, which is where verl looks the trainer class up.
        from verl.trainer.ppo.v1 import trainer_base

        from mismatch_rl import wandb_guard
        from mismatch_rl.trainer import MismatchTrainerSync

        trainer_base.TRAINER_REGISTRY["sync"] = MismatchTrainerSync
        if "wandb" in config.trainer.logger:
            wandb_guard.install()  # a wandb failure must never stop a run (D-015)
        return super().run(config)


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
    if not config.trainer.use_v1 or config.trainer.v1.trainer_mode != "sync":
        raise ValueError("mismatch-rl runs verl's V1 trainer in `sync` mode only (DECISIONS.md D-008)")
    verl_main.run_ppo(config, task_runner_class=MismatchTaskRunner)


if __name__ == "__main__":
    main()
