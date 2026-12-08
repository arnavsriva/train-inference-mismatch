"""C0's sampler: token-by-token sampling from a Hugging Face causal LM (DECISIONS.md D-032).

Two pieces, neither of which needs verl or Ray to import:

  sample_batch        one batch of prompts through the model with a key-value cache, one
                      forward pass per new token. Returns each response's token ids and the
                      log-prob the model gave each sampled token.
  HFSamplingServer    collects the single-prompt requests verl's agent loop sends, groups
                      them into batches and hands each batch to a `sample` callable. In a
                      run that is the trainer's worker, which runs sample_batch on the FSDP
                      actor (src/mismatch_rl/hf_rollout.py).

Nothing shapes the logits except temperature: no top-p, no top-k, no repetition penalty. A
request that asks for one of those is refused, because the trainer's log-probs are of the
unshaped distribution (D-008). `model.generate()` is not used: it applies the model's own
generation_config (Qwen: top_p 0.8, top_k 20, repetition_penalty 1.05) unless every option
is overridden (D-004).

torch only at import; the server also imports asyncio.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

# Sequences sampled together in one batch. Memory is dominated by the cache: about 12 KB per
# token for Qwen2.5-0.5B, so 256 sequences of 1,500 tokens are under 5 GB.
BATCH_SIZE = 256
# In fp32 the cache takes twice that. On a GPU with less memory than this, an fp32 batch is
# sampled in two halves, one after the other (an L4 has 22 GiB, an A100 40 or 80).
FP32_FULL_BATCH_GPU_BYTES = 32 * 1024**3
# A batch is cut down to its unfinished sequences once this share of it has finished.
COMPACT_BELOW = 0.75
# The server starts a batch when no new request has arrived for this long (seconds).
SETTLE_S = 1.0


def rows_per_pass(autocast_dtype: torch.dtype | None, gpu_bytes: int | None, batch_size: int = BATCH_SIZE) -> int:
    """How many sequences to sample together: the batch size, or half of it for fp32 on a
    small GPU. It changes the memory used and the order of the random draws, not the
    distribution sampled from."""
    fp32 = autocast_dtype in (None, torch.float32)
    if fp32 and gpu_bytes is not None and gpu_bytes < FP32_FULL_BATCH_GPU_BYTES:
        return max(1, batch_size // 2)
    return batch_size


def left_pad(prompts: list[list[int]], pad_token_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """input_ids, attention_mask and position_ids for prompts of unequal length.

    Padding goes on the left so every prompt ends at the last column, where the next token
    is predicted. Each prompt's own tokens get positions 0, 1, 2, ... as they do in the
    trainer; without this a padded prompt would be numbered from its padding.
    """
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, prompt in enumerate(prompts):
        if not prompt:
            raise ValueError("empty prompt")
        ids[i, width - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
        mask[i, width - len(prompt) :] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), mask.to(device), positions.to(device)


def pick_tokens(logits: torch.Tensor, temperature: float, generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The next token of each row and its log-prob, from last-position logits.

    Temperature 0 is greedy. Otherwise the token is drawn from softmax(logits / temperature)
    and the log-prob is of that distribution (what vLLM calls processed log-probs). The
    log-softmax is taken in float32, whatever precision the model ran in.
    """
    logits = logits.float()
    if temperature <= 0:
        log_probs = torch.log_softmax(logits, dim=-1)
        tokens = log_probs.argmax(dim=-1)
    else:
        log_probs = torch.log_softmax(logits / temperature, dim=-1)
        tokens = torch.multinomial(log_probs.exp(), num_samples=1, generator=generator).squeeze(-1)
    return tokens, log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def _select_cache_rows(cache, keep: torch.Tensor):
    """Cut a key-value cache down to the rows in `keep`."""
    if hasattr(cache, "batch_select_indices"):
        cache.batch_select_indices(keep)  # transformers' Cache classes, in place
        return cache
    # The older tuple-of-tuples layout: (key, value) per layer, batch first.
    return tuple(tuple(t.index_select(0, keep) for t in layer) for layer in cache)


@torch.no_grad()
def sample_batch(
    model,
    prompts: list[list[int]],
    max_new_tokens: list[int],
    *,
    temperature: float,
    eos_token_ids: set[int],
    pad_token_id: int,
    generator: torch.Generator | None = None,
    autocast_dtype: torch.dtype | None = None,
    device=None,
    compact_below: float = COMPACT_BELOW,
) -> list[tuple[list[int], list[float]]]:
    """Sample one response per prompt. Returns (token ids, log-probs) per prompt, in order.

    A response ends with the first end-of-sequence token, which is kept (as vLLM keeps it),
    or after its `max_new_tokens`. `model` is called exactly as the trainer calls it, plus
    the cache: under autocast of `autocast_dtype` (None or float32: no autocast). The caller
    puts the model in eval mode.
    """
    if len(prompts) != len(max_new_tokens):
        raise ValueError("one max_new_tokens per prompt")
    if min(max_new_tokens) < 1:
        raise ValueError("max_new_tokens must be at least 1")
    device = device if device is not None else next(model.parameters()).device
    device_type = torch.device(device).type
    autocast = (
        nullcontext() if autocast_dtype in (None, torch.float32) else torch.autocast(device_type=device_type, dtype=autocast_dtype)
    )
    eos = torch.tensor(sorted(eos_token_ids), dtype=torch.long, device=device)

    ids, mask, positions = left_pad(prompts, pad_token_id, device)
    rows = torch.arange(len(prompts), device=device)  # which prompt each live row belongs to
    next_position = torch.tensor([len(p) for p in prompts], dtype=torch.long, device=device)
    budget = torch.tensor(max_new_tokens, dtype=torch.long, device=device)
    alive = torch.ones(len(prompts), dtype=torch.bool, device=device)
    tokens_out: list[list[int]] = [[] for _ in prompts]
    log_probs_out: list[list[float]] = [[] for _ in prompts]

    with autocast:
        out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
    cache, logits = out.past_key_values, out.logits[:, -1, :]

    while True:
        tokens, log_probs = pick_tokens(logits, temperature, generator)
        for row, live, token, log_prob in zip(rows.tolist(), alive.tolist(), tokens.tolist(), log_probs.tolist(), strict=True):
            if live:
                tokens_out[row].append(token)
                log_probs_out[row].append(log_prob)
        budget = budget - alive.long()
        alive = alive & ~torch.isin(tokens, eos) & (budget > 0)
        if not alive.any():
            break
        if alive.sum().item() <= compact_below * len(rows):
            keep = alive.nonzero().squeeze(-1)
            cache = _select_cache_rows(cache, keep)
            rows, mask, next_position, budget, tokens = rows[keep], mask[keep], next_position[keep], budget[keep], tokens[keep]
            alive = alive[keep]
        # Finished rows still in the batch are fed their last token; what comes back is ignored.
        mask = torch.cat([mask, torch.ones((len(rows), 1), dtype=mask.dtype, device=device)], dim=-1)
        with autocast:
            out = model(
                input_ids=tokens.unsqueeze(-1),
                attention_mask=mask,
                position_ids=next_position.unsqueeze(-1),
                past_key_values=cache,
                use_cache=True,
            )
        cache, logits = out.past_key_values, out.logits[:, -1, :]
        next_position = next_position + 1

    return list(zip(tokens_out, log_probs_out, strict=True))


def check_sampling_params(params: dict) -> None:
    """Refuse a request that would shape the logits (see the module docstring)."""
    top_p, top_k, penalty = params.get("top_p", 1.0), params.get("top_k", -1), params.get("repetition_penalty", 1.0)
    if top_p not in (1, 1.0) or top_k not in (-1, 0) or penalty not in (1, 1.0):
        raise ValueError(
            f"the HF sampler samples the unshaped distribution only; got top_p={top_p!r}, top_k={top_k!r}, "
            f"repetition_penalty={penalty!r}"
        )


def max_tokens_for(prompt_length: int, params: dict, *, config_prompt_length: int, config_response_length: int) -> int:
    """How many tokens a request may generate: verl's rule for its vLLM server."""
    limit = params.get("max_tokens", params.get("max_new_tokens"))
    if limit is None:
        limit = min(config_response_length, config_prompt_length + config_response_length - prompt_length)
    return max(1, int(limit))


@dataclass
class _Request:
    prompt: list[int]
    max_tokens: int
    temperature: float
    future: asyncio.Future = field(repr=False)


class HFSamplingServer:
    """Stands where verl's vLLM server stands, and forwards to the trainer's worker.

    verl's agent loop sends one `generate` call per response (512 per training step), all
    at once. This class waits until they have arrived, sorts them by prompt length, cuts
    them into batches and awaits `sample(prompts, max_tokens, temperature, seed)` for each
    batch, one at a time. It holds no model. Wrapped with `ray.remote` in
    src/mismatch_rl/hf_rollout.py; the other methods are the calls verl makes on a rollout
    server that have nothing to do here, because there is no second copy of the weights to
    move or to put to sleep.
    """

    def __init__(
        self,
        sample,
        *,
        prompt_length: int,
        response_length: int,
        seed: int,
        batch_size: int = BATCH_SIZE,
        settle_s: float = SETTLE_S,
        output_cls=None,
    ):
        self.sample = sample
        self.prompt_length, self.response_length = int(prompt_length), int(response_length)
        self.seed, self.batch_size, self.settle_s = int(seed), int(batch_size), float(settle_s)
        self._output_cls = output_cls
        self._pending: list[_Request] = []
        self._last_arrival = 0.0
        self._drain_task: asyncio.Task | None = None
        self._batches_sent = 0
        self._global_steps: int | None = None

    def ping(self) -> bool:
        return True

    async def generate(self, prompt_ids, sampling_params: dict, request_id: str, image_data=None, video_data=None, **_):
        if image_data is not None or video_data is not None:
            raise ValueError("the HF sampler takes text prompts only")
        params = dict(sampling_params)
        check_sampling_params(params)
        prompt = [int(t) for t in prompt_ids]
        loop = asyncio.get_running_loop()
        request = _Request(
            prompt=prompt,
            max_tokens=max_tokens_for(
                len(prompt), params, config_prompt_length=self.prompt_length, config_response_length=self.response_length
            ),
            temperature=float(params.get("temperature", 1.0)),
            future=loop.create_future(),
        )
        self._pending.append(request)
        self._last_arrival = loop.time()
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain())
        token_ids, log_probs = await request.future

        output_cls = self._output_cls
        if output_cls is None:
            from verl.workers.rollout.replica import TokenOutput as output_cls
        return output_cls(
            token_ids=token_ids,
            log_probs=log_probs if params.get("logprobs") else None,
            stop_reason="completed",
            num_preempted=0,
            extra_fields={"global_steps": self._global_steps},
        )

    async def _drain(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending:
            while loop.time() - self._last_arrival < self.settle_s:
                await asyncio.sleep(min(0.05, self.settle_s))
            waiting, self._pending = self._pending, []
            for temperature in sorted({r.temperature for r in waiting}):
                group = sorted((r for r in waiting if r.temperature == temperature), key=lambda r: len(r.prompt))
                for start in range(0, len(group), self.batch_size):
                    await self._run_batch(group[start : start + self.batch_size], temperature)

    async def _run_batch(self, batch: list[_Request], temperature: float) -> None:
        # A different seed for every batch of the run; a relaunch starts the count again,
        # as vLLM's seed does (the same seed does not reproduce a run either way, D-014).
        seed = self.seed * 1_000_003 + self._batches_sent
        self._batches_sent += 1
        try:
            results = await self.sample([r.prompt for r in batch], [r.max_tokens for r in batch], temperature, seed)
        except Exception as error:  # every waiting caller must hear about it
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(error)
            return
        for request, (token_ids, log_probs) in zip(batch, results, strict=True):
            request.future.set_result((list(token_ids), list(log_probs)))

    # --- calls verl makes on every rollout server ---

    async def set_global_steps(self, global_steps: int | None) -> None:
        self._global_steps = global_steps

    async def wake_up(self, *_, **__) -> None:
        return None

    async def sleep(self, *_, **__) -> None:
        return None

    async def clear_kv_cache(self, *_, **__) -> None:
        return None

    async def release_kv_cache(self, *_, **__) -> None:
        return None

    async def resume_kv_cache(self, *_, **__) -> None:
        return None

    async def abort_all_requests(self, *_, **__) -> dict:
        return {}

    async def resume_generation(self, *_, **__) -> None:
        return None

    async def start_profile(self, *_, **__) -> None:
        return None

    async def stop_profile(self, *_, **__) -> None:
        return None
