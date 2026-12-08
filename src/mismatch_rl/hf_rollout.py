"""C0: rollouts sampled by the trainer's own model, plugged into verl 0.9.1 (DECISIONS.md D-032).

verl 0.9.1's trainer talks to a rollout engine through three objects. C0 supplies its own
version of each, under the rollout name `hf`:

  verl's object                      C0's                      where it lives
  ---------------------------------  ------------------------  ---------------------------
  rollout server (vLLMHttpServer)    HFSamplingServer          its own small Ray actor;
                                                               holds no model
  server adapter in the worker       HFServerAdapter           the trainer's worker process
  the worker (ActorRolloutRefWorker) HFSamplingActorWorker     the trainer's worker process;
                                                               adds `hf_sample`

verl does not start the worker class as a Ray actor itself: it wraps it in a `WorkerDict`
actor that exposes only verl's registered methods. So the server reaches `hf_sample` through
Ray's `__ray_call__`, which runs a function inside the actor (`sample_in_worker` below), the
way verl's own vLLM replica asks its workers for their GPU ids.

`hf_sample` is where tokens are sampled: on the FSDP-wrapped actor module, in eval mode,
at the precision of the trainer's own log-prob pass. So the rollout model and the trainer's
model are one set of weights in one process at one precision. Weight sync has nothing to do.
That precision is fp32 (D-037): in bf16 the cached sampling pass and the trainer's packed
scoring pass disagreed as much as vLLM and the trainer do (D-036).

Importing this module registers the three under the name `hf`. It needs verl and Ray, so
nothing imports it unless a run's condition sets `actor_rollout_ref.rollout.name: hf`; the
vLLM conditions never load it.
"""

from __future__ import annotations

import ray
import torch
from verl.utils.device import get_device_id, get_device_name
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.rollout import base as verl_rollout_base
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.replica import RolloutReplica, RolloutReplicaRegistry

from mismatch_rl import hf_sampler

ROLLOUT_NAME = "hf"


def server_name(replica_rank: int) -> str:
    return f"hf_sampling_server_{replica_rank}"


class HFServerAdapter(BaseRollout):
    """What verl's worker calls to load weights into the rollout engine. Here the rollout
    engine is the worker's own actor, so there is nothing to load, release or resume; the
    only thing passed on is the step number, which verl attaches to every response."""

    def __init__(self, config, model_config, device_mesh, *args, **kwargs):
        super().__init__(config, model_config, device_mesh)
        self._server = None

    async def resume(self, tags: list[str]):
        return None

    async def release(self):
        return None

    async def update_weights(self, weights, wire_format: str = "named_tensors", global_steps: int | None = None, **kwargs):
        del weights  # the sampler reads the actor's parameters directly
        if self._server is None:
            self._server = ray.get_actor(server_name(0))
        await self._server.set_global_steps.remote(global_steps)


class HFSamplingActorWorker(ActorRolloutRefWorker):
    """verl's actor worker plus one method: sample a batch with the actor's own module."""

    def hf_sample(self, prompts: list[list[int]], max_new_tokens: list[int], temperature: float, seed: int):
        engine = self.actor.engine
        stop = self._hf_stop_tokens()
        device = torch.device(get_device_name(), get_device_id())
        generator = torch.Generator(device=device).manual_seed(int(seed))
        # The precision of the trainer's own forward pass (FSDPEngine.forward_step): bf16 or
        # fp16 autocast, or none at all for fp32 (C0, D-037).
        autocast_dtype = getattr(engine, "_autocast_dtype", torch.bfloat16)
        gpu_bytes = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
        rows = hf_sampler.rows_per_pass(autocast_dtype, gpu_bytes)
        results = []
        with engine.eval_mode():
            for start in range(0, len(prompts), rows):
                results += hf_sampler.sample_batch(
                    engine.module,
                    prompts[start : start + rows],
                    max_new_tokens[start : start + rows],
                    temperature=float(temperature),
                    eos_token_ids=stop["eos"],
                    pad_token_id=stop["pad"],
                    generator=generator,
                    autocast_dtype=autocast_dtype,
                    device=device,
                )
        if not getattr(self, "_hf_described", False):  # once per process
            self._hf_described = True
            print(
                f"[mismatch] hf sampler: batch of {len(prompts)} in passes of {rows}, temperature {temperature}, "
                f"autocast {autocast_dtype}, module {type(engine.module).__name__}, "
                f"end tokens {sorted(stop['eos'])}, pad {stop['pad']}, device {device}",
                flush=True,
            )
        return results

    def _hf_stop_tokens(self) -> dict:
        """End-of-sequence ids: the tokenizer's plus the model's generation_config's, which
        is the set vLLM stops on. Qwen2.5-Instruct: <|im_end|> and <|endoftext|>."""
        cached = getattr(self, "_hf_stop", None)
        if cached is not None:
            return cached
        model_config = self.actor.engine.model_config
        tokenizer = model_config.tokenizer
        eos: set[int] = set()
        for source in (tokenizer.eos_token_id, getattr(model_config.generation_config, "eos_token_id", None)):
            if isinstance(source, int):
                eos.add(source)
            elif source is not None:
                eos.update(int(t) for t in source)
        if not eos:
            raise ValueError("no end-of-sequence token id found for the HF sampler")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(eos)
        self._hf_stop = {"eos": eos, "pad": int(pad)}
        return self._hf_stop


def sample_in_worker(actor, prompts, max_new_tokens, temperature, seed):
    """Runs inside the trainer's Ray actor: find the sampling worker in it and sample."""
    inner = getattr(actor, "worker_dict", None) or getattr(actor, "fused_worker_dict", None) or {}
    for worker in [actor, *inner.values()]:
        if isinstance(worker, HFSamplingActorWorker):
            return worker.hf_sample(prompts, max_new_tokens, temperature, seed)
    raise RuntimeError(f"no HFSamplingActorWorker in the trainer's actor ({type(actor).__name__}: {sorted(inner)})")


class WorkerSampler:
    """The `sample` callable the server awaits: one batch, sampled in the trainer's actor."""

    def __init__(self, worker_actor):
        self.worker_actor = worker_actor

    def __call__(self, prompts, max_new_tokens, temperature, seed):
        return self.worker_actor.__ray_call__.remote(sample_in_worker, prompts, max_new_tokens, temperature, seed)


class HFReplica(RolloutReplica):
    """verl's handle on one rollout server. One trainer worker, one server."""

    async def launch_servers(self):
        if len(self.workers) != 1 or self.world_size != 1:
            raise ValueError(f"C0 runs on one GPU with one trainer worker; got {len(self.workers)} workers")
        name = server_name(self.replica_rank)
        server = (
            ray.remote(hf_sampler.HFSamplingServer)
            .options(name=name, max_concurrency=self.max_concurrency, num_cpus=0)
            .remote(
                WorkerSampler(self.workers[0]),
                prompt_length=self.config.prompt_length,
                response_length=self.config.response_length,
                seed=self.config.seed + self.replica_rank,
            )
        )
        await server.ping.remote()
        self.servers = [server]
        self._server_handle = server
        self._server_address = name


def register() -> None:
    """Make `rollout.name: hf` resolve to the classes above (idempotent)."""
    RolloutReplicaRegistry.register(ROLLOUT_NAME, lambda: HFReplica)
    verl_rollout_base._ROLLOUT_REGISTRY[(ROLLOUT_NAME, "async")] = f"{__name__}.HFServerAdapter"


register()
