"""C0's sampler (DECISIONS.md D-032), on a tiny random Qwen2 model on the CPU."""

from __future__ import annotations

import asyncio

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mismatch_rl import hf_sampler as hs  # noqa: E402

VOCAB, EOS, PAD = 97, 3, 0


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256, eos_token_id=EOS, pad_token_id=PAD,
    )  # fmt: skip
    return transformers.AutoModelForCausalLM.from_config(config).eval()


PROMPTS = [[5, 6, 7, 8, 9, 10, 11], [12, 13], [14, 15, 16, 17], [18], [19, 20, 21, 22, 23]]


def teacher_forced_log_probs(model, prompt, response):
    """Log-probs of `response` after `prompt`, from one forward pass with no cache and no padding."""
    ids = torch.tensor([prompt + response])
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    return [log_probs[len(prompt) - 1 + i, token].item() for i, token in enumerate(response)]


def sample(model, prompts=PROMPTS, limits=None, temperature=1.0, seed=0, **kwargs):
    return hs.sample_batch(
        model, prompts, limits or [12] * len(prompts), temperature=temperature, eos_token_ids={EOS}, pad_token_id=PAD,
        generator=torch.Generator().manual_seed(seed), **kwargs,
    )  # fmt: skip


def test_left_pad_numbers_each_prompt_from_zero():
    ids, mask, positions = hs.left_pad([[5, 6, 7], [8]], PAD, "cpu")
    assert ids.tolist() == [[5, 6, 7], [PAD, PAD, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert positions.tolist() == [[0, 1, 2], [0, 0, 0]]


def test_sampled_log_probs_match_a_plain_forward_pass(model):
    """The cache, the padding and the batch must not change what the model says."""
    out = sample(model, seed=1)
    assert len(out) == len(PROMPTS)
    for prompt, (tokens, log_probs) in zip(PROMPTS, out, strict=True):
        assert 1 <= len(tokens) == len(log_probs) <= 12
        assert tokens[-1] == EOS or len(tokens) == 12
        assert EOS not in tokens[:-1]  # nothing is generated after the end token
        assert log_probs == pytest.approx(teacher_forced_log_probs(model, prompt, tokens), abs=2e-5)


def test_compaction_does_not_change_the_result(model):
    limits = [1, 9, 2, 12, 5]  # rows finish at different times, so the batch is cut down several times
    kept = sample(model, limits=limits, seed=2, compact_below=0.0)  # never cut down
    cut = sample(model, limits=limits, seed=2, compact_below=1.0)  # cut down as soon as a row finishes
    assert [len(t) for t, _ in kept] == [len(t) for t, _ in cut]
    for (tokens, _), limit in zip(cut, limits, strict=True):
        assert len(tokens) <= limit
    # Same seed, but the draws are made over batches of different size, so only the
    # log-probs of whatever was drawn are comparable: each must match the model.
    for prompt, (tokens, log_probs) in zip(PROMPTS, cut, strict=True):
        assert log_probs == pytest.approx(teacher_forced_log_probs(model, prompt, tokens), abs=2e-5)


def test_greedy_is_the_argmax_and_matches_generate(model):
    out = sample(model, temperature=0.0, limits=[8] * len(PROMPTS))
    for prompt, (tokens, log_probs) in zip(PROMPTS, out, strict=True):
        reference = model.generate(
            torch.tensor([prompt]), do_sample=False, max_new_tokens=8, eos_token_id=EOS, pad_token_id=PAD,
            repetition_penalty=1.0, num_beams=1,
        )[0, len(prompt) :].tolist()  # fmt: skip
        assert tokens == reference[: len(tokens)]
        assert log_probs == pytest.approx(teacher_forced_log_probs(model, prompt, tokens), abs=2e-5)


def test_temperature_scales_the_distribution(model):
    tokens, log_probs = sample(model, prompts=[[5, 6, 7]], limits=[1], temperature=0.5, seed=3)[0]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([[5, 6, 7]])).logits[0, -1].float()
    assert log_probs[0] == pytest.approx(torch.log_softmax(logits / 0.5, -1)[tokens[0]].item(), abs=2e-5)


def test_sampling_follows_the_model_distribution(model):
    """4,000 first tokens for one prompt: the empirical frequencies match softmax(logits)."""
    prompt = [5, 6, 7]
    out = sample(model, prompts=[prompt] * 4000, limits=[1] * 4000, seed=4)
    counts = torch.bincount(torch.tensor([t[0] for t, _ in out]), minlength=VOCAB).float()
    with torch.no_grad():
        probs = torch.softmax(model(input_ids=torch.tensor([prompt])).logits[0, -1].float(), -1)
    assert (counts / 4000 - probs).abs().max().item() < 0.03


def test_requests_that_shape_the_logits_are_refused():
    hs.check_sampling_params({"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "logprobs": True})
    for bad in ({"top_p": 0.9}, {"top_k": 20}, {"repetition_penalty": 1.05}):
        with pytest.raises(ValueError, match="unshaped"):
            hs.check_sampling_params(bad)


def test_token_budget_follows_verls_rule():
    rule = dict(config_prompt_length=512, config_response_length=1024)
    assert hs.max_tokens_for(100, {}, **rule) == 1024
    assert hs.max_tokens_for(600, {}, **rule) == 936  # a long prompt eats into the response
    assert hs.max_tokens_for(100, {"max_tokens": 7}, **rule) == 7


def test_fp32_batches_are_halved_on_a_small_gpu_only():
    gib = 1024**3
    assert hs.rows_per_pass(torch.float32, 22 * gib) == hs.BATCH_SIZE // 2  # an L4
    assert hs.rows_per_pass(None, 22 * gib) == hs.BATCH_SIZE // 2  # no autocast is fp32
    assert hs.rows_per_pass(torch.float32, 40 * gib) == hs.BATCH_SIZE  # an A100
    assert hs.rows_per_pass(torch.bfloat16, 22 * gib) == hs.BATCH_SIZE
    assert hs.rows_per_pass(torch.float16, 22 * gib) == hs.BATCH_SIZE
    assert hs.rows_per_pass(torch.float32, None) == hs.BATCH_SIZE  # no GPU: nothing to protect
    assert hs.rows_per_pass(torch.float32, 22 * gib, batch_size=1) == 1


# --- the server: batching of single-prompt requests ---


class FakeOutput:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class FakeWorker:
    """Records each batch and answers with the prompt reversed."""

    def __init__(self, fail=False):
        self.batches, self.fail = [], fail

    async def __call__(self, prompts, max_tokens, temperature, seed):
        self.batches.append({"prompts": prompts, "max_tokens": max_tokens, "temperature": temperature, "seed": seed})
        if self.fail:
            raise RuntimeError("out of memory")
        return [(list(reversed(p)), [-0.5] * len(p)) for p in prompts]


def run_server(worker, requests, **kwargs):
    async def go():
        server = hs.HFSamplingServer(
            worker, prompt_length=512, response_length=1024, seed=7, settle_s=0.05, output_cls=FakeOutput, **kwargs
        )
        await server.set_global_steps(3)
        calls = [server.generate(prompt, params, f"r{i}") for i, (prompt, params) in enumerate(requests)]
        return await asyncio.gather(*calls, return_exceptions=True)

    return asyncio.run(go())


TRAIN = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "logprobs": True}
GREEDY = {"temperature": 0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "logprobs": True}


def test_server_batches_requests_and_returns_each_its_own_answer():
    worker = FakeWorker()
    requests = [([i + 1] * (1 + i % 5), TRAIN) for i in range(10)]
    outputs = run_server(worker, requests, batch_size=4)
    assert [len(b["prompts"]) for b in worker.batches] == [4, 4, 2]
    lengths = [len(p) for b in worker.batches for p in b["prompts"]]
    assert lengths == sorted(lengths)  # sorted by prompt length, so little padding
    assert len({b["seed"] for b in worker.batches}) == 3  # a new seed for every batch
    for (prompt, _), out in zip(requests, outputs, strict=True):
        assert out.token_ids == list(reversed(prompt)) and out.log_probs == [-0.5] * len(prompt)
        assert out.stop_reason == "completed" and out.extra_fields == {"global_steps": 3}
    assert all(b["max_tokens"] == [1024] * len(b["prompts"]) for b in worker.batches)


def test_server_keeps_greedy_and_sampled_requests_apart():
    worker = FakeWorker()
    run_server(worker, [([1, 2], TRAIN), ([3], GREEDY), ([4, 5, 6], TRAIN), ([7], GREEDY)])
    assert [(b["temperature"], len(b["prompts"])) for b in worker.batches] == [(0.0, 2), (1.0, 2)]


def test_server_passes_a_worker_failure_to_every_caller_and_refuses_shaped_requests():
    outputs = run_server(FakeWorker(fail=True), [([1, 2], TRAIN), ([3], TRAIN)])
    assert all(isinstance(o, RuntimeError) for o in outputs)
    outputs = run_server(FakeWorker(), [([1, 2], TRAIN | {"top_p": 0.8})])
    assert isinstance(outputs[0], ValueError)


def test_server_returns_no_log_probs_when_none_were_asked_for():
    out = run_server(FakeWorker(), [([1, 2], TRAIN | {"logprobs": False})])[0]
    assert out.log_probs is None and out.token_ids == [2, 1]
