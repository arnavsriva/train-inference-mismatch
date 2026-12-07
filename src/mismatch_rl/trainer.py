"""verl's synchronous GRPO trainer with the mismatch measurement added.

The measurement point and the reasons for it are in DECISIONS.md D-008 and D-009. This
subclass does not change what verl computes: it calls verl's methods unchanged and only
reads the tensors verl has already produced.

One exception, for condition C0 only (`rollout.name: hf`, D-032): the trainer's worker is
replaced by a subclass that can also sample, because C0's rollouts come from the actor
itself. Under every other rollout name the worker is verl's own.

Settings come from the environment, set by scripts/launch.py:
    MISMATCH_RUN_DIR    run directory (required)
    MISMATCH_RUN_ID     run id (required)
    MISMATCH_HIST_FREQ  save a log-ratio histogram every this many steps (default 100)
"""

from __future__ import annotations

import os

import torch
import transfer_queue as tq
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync

from mismatch_rl.checkpoints import prune_checkpoints
from mismatch_rl.metrics import compute_mismatch_metrics, log_ratio_histogram, token_log_ratios
from mismatch_rl.reward import named_validation_metrics
from mismatch_rl.runlog import RunLogger

PREFIX = "mismatch"
_FIELDS = ["rollout_log_probs", "old_log_probs", "response_mask"]
# Checkpoint retention (DECISIONS.md D-024): the last 2, plus every 100th step.
KEEP_LAST, KEEP_EVERY = 2, 100
# The rollout name of condition C0 (src/mismatch_rl/hf_rollout.py).
HF_ROLLOUT_NAME = "hf"


class MismatchTrainerSync(PPOTrainerSync):
    def __init__(self, config):
        super().__init__(config)
        if self.parameter_sync_step != 1:
            raise ValueError("the mismatch hook supports one sample-and-update per step (parameter_sync_step == 1)")
        correction = config.algorithm.get("rollout_correction", None)
        if correction and correction.get("bypass_mode", False):
            raise ValueError(
                "rollout_correction.bypass_mode=true makes verl copy rollout log-probs into old_log_probs; "
                "there would be nothing to compare"
            )
        if not config.actor_rollout_ref.rollout.calculate_log_probs:
            raise ValueError("rollout.calculate_log_probs must be true: the rollout engine has to return log-probs")

        self._run_log = RunLogger(os.environ["MISMATCH_RUN_DIR"], os.environ["MISMATCH_RUN_ID"])
        self._hist_freq = int(os.environ.get("MISMATCH_HIST_FREQ", "100"))
        self._described = False

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        if self.config.actor_rollout_ref.rollout.name != HF_ROLLOUT_NAME:
            return
        # C0: imported here so that no other condition loads this code. The import registers
        # the `hf` rollout with verl in this process; the worker processes register it when
        # they load the worker class.
        import ray
        from verl.trainer.ppo.utils import Role

        from mismatch_rl import hf_rollout

        roles = [role for role in self.role_worker_mapping if role is not Role.Critic]
        for role in roles:
            self.role_worker_mapping[role] = ray.remote(hf_rollout.HFSamplingActorWorker)
        print(f"[mismatch] rollout engine: HF sampling in the actor's process (roles {[str(r) for r in roles]})", flush=True)

    def _compute_old_log_prob(self, batch, metrics):
        batch = super()._compute_old_log_prob(batch, metrics=metrics)

        # Read back exactly what verl stored, the way verl's own _compute_advantage does.
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=_FIELDS)
        data = data.to_padded_tensor()
        keep = torch.tensor([not tag.get("is_padding", False) for tag in batch.tags], dtype=torch.bool)
        rollout_logp = data["rollout_log_probs"][keep]
        trainer_logp = data["old_log_probs"][keep]
        response_mask = data["response_mask"][keep]

        if not self._described:  # once per process: what the tensors look like
            print(
                f"[mismatch] rollout_log_probs {tuple(rollout_logp.shape)} {rollout_logp.dtype} | "
                f"old_log_probs {tuple(trainer_logp.shape)} {trainer_logp.dtype} | "
                f"response_mask {tuple(response_mask.shape)} {response_mask.dtype} | "
                f"{int(keep.sum())} of {len(keep)} samples are not padding",
                flush=True,
            )
            self._described = True

        metrics.update(compute_mismatch_metrics(rollout_logp, trainer_logp, response_mask, prefix=PREFIX))

        if self._hist_freq > 0 and self.global_steps % self._hist_freq == 0:
            log_ratio, position, _ = token_log_ratios(rollout_logp, trainer_logp, response_mask)
            path = self._run_log.save_histogram(self.global_steps, log_ratio_histogram(log_ratio, position))
            print(f"[mismatch] step {self.global_steps}: saved log-ratio histogram to {path}", flush=True)
        return batch

    def _validate(self):
        val_metrics = super()._validate()
        if val_metrics:
            val_metrics.update(named_validation_metrics(val_metrics))
        if self.global_steps == 0 and val_metrics:
            # verl logs the pre-training validation on its own, outside the step loop.
            self._run_log.log_validation_only(0, val_metrics)
        return val_metrics

    def _save_checkpoint(self):
        super()._save_checkpoint()
        # verl's own rotation keeps its list in memory, so it forgets checkpoints written
        # before a resume; this one reads the folder (D-024).
        removed = prune_checkpoints(self.config.trainer.default_local_dir, KEEP_LAST, KEEP_EVERY)
        if removed:
            print(f"[mismatch] step {self.global_steps}: removed checkpoints of steps {removed}", flush=True)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        result = super()._compute_metrics(batch, metrics, timing_raw, global_steps=global_steps, epoch=epoch)
        test_freq = self.config.trainer.test_freq
        is_val_step = test_freq > 0 and (
            global_steps % test_freq == 0 or global_steps >= self.total_training_steps
        )
        # `metrics` is now the complete dict verl is about to send to its tracking backends.
        self._run_log.log_step(global_steps, metrics, is_val_step=is_val_step)
        return result
