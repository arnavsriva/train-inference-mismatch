#!/usr/bin/env python
"""P0 environment check: prove the stack works and measure the vLLM-vs-HF gap.

Prints GPU, CUDA and library versions, then loads the same model in vLLM (the rollout
engine) and in HF transformers (the trainer's forward pass), greedy-generates on a few
prompts with each, and reports

  * the first token index where the two greedy continuations diverge, and
  * the mean absolute log-prob gap per token.

The gap is measured the way training sees it: vLLM's tokens are the rollout, and HF
re-scores those exact tokens in one teacher-forced forward pass (DECISIONS.md D-004).

The HF side runs at the precision of verl's FSDP trainer (DECISIONS.md D-005): fp32 master
weights, parameters cast to --dtype for the forward pass, forward under autocast(--dtype).

Usage (on a GPU machine with requirements.txt installed):
    python scripts/env_check.py
Writes results/env_report.json, and a copy to $RESULTS_DIR if that is set.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl.pins import installed_version, read_pins  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Open-ended prompts, so greedy decoding does not reach EOS within 64 tokens.
PROMPTS = [
    "Explain step by step why the sum of the first n odd numbers equals n squared.",
    "A train leaves at 3:15 pm and travels 210 miles at a steady 60 miles per hour. "
    "Walk through, in detail, how to work out when it arrives.",
    "Describe in detail how binary search finds a value in a sorted list, and why it is fast.",
]

# Recorded in addition to the pinned packages: they sit on the numerical path.
EXTRA_VERSIONS = ("numpy", "tokenizers", "huggingface-hub", "accelerate", "ray", "flashinfer-python", "triton")

DEFINITIONS = {
    "first_divergence_index": (
        "0-based index of the first generated token where vLLM's greedy continuation and HF's "
        "greedy continuation differ; null if they agree on every compared token."
    ),
    "mean_abs_logprob_gap_per_token": (
        "Mean over all generated tokens of all prompts of |logp_vllm(token) - logp_hf(token)|, "
        "where token is the one vLLM generated, logp_vllm is the log-prob vLLM reported for it, "
        "and logp_hf comes from one teacher-forced HF forward pass over prompt + vLLM tokens. "
        "This is the rollout-vs-trainer log-prob gap."
    ),
    "free_running": (
        "The same |gap|, but against HF's own greedy decode (incremental, with KV cache), over "
        "the tokens before the first divergence only."
    ),
    "n_argmax_flips": (
        "Positions where, given vLLM's exact context, HF's most likely token is not the token "
        "vLLM chose."
    ),
    "top2_margin": "log-prob of the most likely token minus that of the second most likely.",
    "hf_precision": (
        "HF mirrors verl's FSDP trainer defaults: weights loaded as float32, parameters cast to "
        "the forward dtype (buffers stay float32), forward pass under torch.autocast of that dtype. "
        "With float32 there is no cast and no autocast."
    ),
}


# --------------------------------------------------------------------------- environment


def sh(*cmd: str) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def gpu_info() -> list[dict]:
    """GPU facts from nvidia-smi. Deliberately avoids touching torch.cuda: CUDA must not be
    initialised in this process before vLLM starts its engine."""
    rows = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    if not rows:
        return []
    banner = sh("nvidia-smi") or ""
    m = re.search(r"CUDA Version:\s*([\d.]+)", banner)
    gpus = []
    for row in rows.splitlines():
        name, mem, driver = (x.strip() for x in row.split(","))
        gpus.append(
            {"name": name, "memory_total": mem, "driver_version": driver, "driver_max_cuda": m.group(1) if m else None}
        )
    return gpus


def git_info() -> dict:
    commit = sh("git", "rev-parse", "HEAD")
    status = sh("git", "status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if commit else None}


def library_versions() -> tuple[dict, list[dict]]:
    pins = read_pins()
    versions = {name: installed_version(name) for name in list(pins) + list(EXTRA_VERSIONS)}
    mismatches = [
        {"package": n, "pinned": v, "installed": versions[n]} for n, v in pins.items() if versions[n] != v
    ]
    return versions, mismatches


# --------------------------------------------------------------------------- engines


def run_vllm(prompt_ids: list[list[int]], args) -> tuple[list[dict], dict]:
    from vllm import LLM, SamplingParams

    engine_kwargs = dict(
        model=args.model,
        revision=args.revision,
        dtype=args.dtype,
        seed=args.seed,
        gpu_memory_utilization=args.vllm_gpu_fraction,
        max_model_len=args.max_model_len,
    )
    # Greedy with every logit-shaping option off. Set explicitly because the model's own
    # generation_config.json asks for repetition_penalty=1.05, top_p=0.8, top_k=20.
    sampling_kwargs = dict(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_tokens=args.max_new_tokens,
        logprobs=2,
        seed=args.seed,
    )
    llm = LLM(**engine_kwargs)
    # All prompts in one call, as rollouts are: vLLM batches them together.
    outputs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompt_ids], SamplingParams(**sampling_kwargs), use_tqdm=False
    )
    results = []
    for ids, out in zip(prompt_ids, outputs, strict=True):
        if list(out.prompt_token_ids) != ids:
            raise RuntimeError("vLLM changed the prompt token ids; the two engines would see different inputs")
        completion = out.outputs[0]
        tokens = [int(t) for t in completion.token_ids]
        logprobs, margins = [], []
        for token, position in zip(tokens, completion.logprobs, strict=True):
            logprobs.append(float(position[token].logprob))
            ranked = sorted((float(lp.logprob) for lp in position.values()), reverse=True)
            margins.append(ranked[0] - ranked[1] if len(ranked) > 1 else None)
        results.append(
            {
                "token_ids": tokens,
                "logprobs": logprobs,
                "top2_margin": margins,
                "finish_reason": completion.finish_reason,
            }
        )
    del llm
    gc.collect()
    return results, {"engine": engine_kwargs, "sampling": sampling_kwargs}


def load_hf_like_trainer(args):
    """Load the model at the precision verl's FSDP engine trains at (verl 0.9.1 defaults:
    model_dtype fp32, MixedPrecision param_dtype bf16, buffer_dtype fp32). FSDP keeps fp32
    master weights and casts parameters to param_dtype for the forward pass."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float32)
    forward_dtype = getattr(torch, args.dtype)
    if forward_dtype != torch.float32:
        for param in model.parameters():
            param.data = param.data.to(forward_dtype)
    return model.to("cuda").eval()


def trainer_autocast(model, dtype: str):
    """The autocast context verl's FSDP engine wraps its forward pass in (none for fp32)."""
    import contextlib

    import torch

    if dtype == "float32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=model.device.type, dtype=getattr(torch, dtype))


def hf_greedy(model, prompt_ids: list[int], max_new_tokens: int, eos_ids: set[int], dtype: str) -> dict:
    """Plain argmax decoding with a KV cache. Hand-rolled rather than model.generate(), so no
    logits processor from generation_config.json can touch the scores."""
    import torch

    with torch.inference_mode(), trainer_autocast(model, dtype):
        out = model(input_ids=torch.tensor([prompt_ids], device=model.device), use_cache=True)
        tokens, logprobs, margins = [], [], []
        finish_reason = "length"
        for step in range(max_new_tokens):
            top = torch.log_softmax(out.logits[0, -1].float(), dim=-1).topk(2)
            token = int(top.indices[0])
            tokens.append(token)
            logprobs.append(float(top.values[0]))
            margins.append(float(top.values[0] - top.values[1]))
            if token in eos_ids:
                finish_reason = "stop"
                break
            if step + 1 < max_new_tokens:
                out = model(
                    input_ids=torch.tensor([[token]], device=model.device),
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
    return {"token_ids": tokens, "logprobs": logprobs, "top2_margin": margins, "finish_reason": finish_reason}


def hf_score(model, prompt_ids: list[int], continuation: list[int], dtype: str) -> tuple[list[float], list[int]]:
    """Teacher-forced: one forward pass over prompt + continuation. Returns HF's log-prob of
    each continuation token and HF's argmax token at each of those positions."""
    import torch

    with torch.inference_mode(), trainer_autocast(model, dtype):
        logits = model(
            input_ids=torch.tensor([prompt_ids + continuation], device=model.device), use_cache=False
        ).logits[0]
        # logits[i] predicts token i+1, so the first continuation token is predicted at len(prompt)-1.
        start = len(prompt_ids) - 1
        logp = torch.log_softmax(logits[start : start + len(continuation)].float(), dim=-1)
        chosen = logp.gather(1, torch.tensor(continuation, device=logp.device)[:, None])[:, 0]
        return [float(x) for x in chosen], [int(x) for x in logp.argmax(dim=-1)]


# --------------------------------------------------------------------------- comparison


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def compare(vllm_out: dict, hf_out: dict, hf_tf_logprobs: list[float], hf_tf_argmax: list[int]) -> dict:
    v_tokens, h_tokens = vllm_out["token_ids"], hf_out["token_ids"]
    k = first_divergence(v_tokens, h_tokens)
    n_common = k if k is not None else min(len(v_tokens), len(h_tokens))

    tf_signed = [v - h for v, h in zip(vllm_out["logprobs"], hf_tf_logprobs, strict=True)]
    tf_abs = [abs(g) for g in tf_signed]
    fr_abs = [abs(v - h) for v, h in zip(vllm_out["logprobs"][:n_common], hf_out["logprobs"][:n_common])]

    return {
        "first_divergence_index": k,
        "length_mismatch": len(v_tokens) != len(h_tokens),
        "divergence": None
        if k is None
        else {
            "index": k,
            "vllm_token_id": v_tokens[k],
            "hf_token_id": h_tokens[k],
            "vllm_top2_margin": vllm_out["top2_margin"][k],
            "hf_top2_margin": hf_out["top2_margin"][k],
        },
        "teacher_forced": {
            "n_tokens": len(tf_abs),
            "hf_logprobs_of_vllm_tokens": hf_tf_logprobs,
            "abs_gap": tf_abs,
            "mean_abs_gap": mean(tf_abs),
            "max_abs_gap": max(tf_abs) if tf_abs else None,
            "mean_signed_gap_vllm_minus_hf": mean(tf_signed),
            "n_argmax_flips": sum(a != t for a, t in zip(hf_tf_argmax, v_tokens, strict=True)),
        },
        "free_running": {
            "n_common_prefix": n_common,
            "mean_abs_gap": mean(fr_abs),
            "max_abs_gap": max(fr_abs) if fr_abs else None,
        },
    }


# --------------------------------------------------------------------------- main


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=None, help="HF model revision (default: latest; resolved hash is recorded)")
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="vLLM weight dtype, and the trainer's forward (param + autocast) dtype on the HF side",
    )
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--vllm-gpu-fraction", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "env_report.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    gpus = gpu_info()
    versions, mismatches = library_versions()
    print("== GPU")
    for g in gpus:
        print(f"  {g['name']} | {g['memory_total']} | driver {g['driver_version']} | CUDA <= {g['driver_max_cuda']}")
    print("== Libraries")
    print(f"  python {platform.python_version()} on {platform.platform()}")
    for name, version in versions.items():
        print(f"  {name:<20} {version}")
    for m in mismatches:
        print(f"  WARNING {m['package']}: installed {m['installed']}, pinned {m['pinned']}")
    if not gpus:
        print("ERROR: nvidia-smi found no GPU. This check needs one (Colab: Runtime > Change runtime type).")
        return 1

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # One tokenisation, shared by both engines as token ids, so tokenisation cannot differ.
    prompt_ids = []
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        prompt_ids.append([int(t) for t in tokenizer(text, add_special_tokens=False)["input_ids"]])

    print(f"== vLLM: {args.model} ({args.dtype})")
    vllm_outs, vllm_settings = run_vllm(prompt_ids, args)

    import torch

    torch.cuda.empty_cache()
    print(f"== HF transformers: {args.model} (fp32 master weights, {args.dtype} forward, as verl's FSDP trainer)")
    model = load_hf_like_trainer(args)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}
    eos_ids.discard(None)

    per_prompt = []
    for prompt, ids, v in zip(PROMPTS, prompt_ids, vllm_outs, strict=True):
        h = hf_greedy(model, ids, args.max_new_tokens, eos_ids, args.dtype)
        tf_logprobs, tf_argmax = hf_score(model, ids, v["token_ids"], args.dtype)
        entry = {"prompt": prompt, "n_prompt_tokens": len(ids)}
        entry["vllm"] = {**v, "text": tokenizer.decode(v["token_ids"])}
        entry["hf"] = {**h, "text": tokenizer.decode(h["token_ids"])}
        entry.update(compare(v, h, tf_logprobs, tf_argmax))
        per_prompt.append(entry)

    all_gaps = [g for e in per_prompt for g in e["teacher_forced"]["abs_gap"]]
    fr_n = sum(e["free_running"]["n_common_prefix"] for e in per_prompt)
    fr_sum = sum((e["free_running"]["mean_abs_gap"] or 0.0) * e["free_running"]["n_common_prefix"] for e in per_prompt)
    summary = {
        "first_divergence_index": [e["first_divergence_index"] for e in per_prompt],
        "mean_abs_logprob_gap_per_token": mean(all_gaps),
        "max_abs_logprob_gap": max(all_gaps) if all_gaps else None,
        "mean_abs_logprob_gap_per_prompt": [e["teacher_forced"]["mean_abs_gap"] for e in per_prompt],
        "n_tokens_compared": len(all_gaps),
        "n_argmax_flips": sum(e["teacher_forced"]["n_argmax_flips"] for e in per_prompt),
        "free_running_mean_abs_logprob_gap": fr_sum / fr_n if fr_n else None,
        "free_running_n_tokens": fr_n,
        "gap_is_nonzero": bool(all_gaps) and max(all_gaps) > 0.0,
    }

    report = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git": git_info(),
        "platform": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "colab": "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules,
            "colab_release": os.environ.get("COLAB_RELEASE_TAG"),
        },
        "gpu": gpus,
        "cuda": {
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device_name": torch.cuda.get_device_name(0),
            "device_count": torch.cuda.device_count(),
        },
        "library_versions": versions,
        "pin_mismatches": mismatches,
        "settings": {
            "model": args.model,
            "model_revision": getattr(model.config, "_commit_hash", None) or args.revision,
            "dtype": args.dtype,
            "max_new_tokens": args.max_new_tokens,
            "vllm": vllm_settings,
            "hf": {
                "mirrors": "verl 0.9.1 FSDP engine defaults (model_dtype fp32, mixed precision)",
                "master_weights_dtype": "torch.float32",
                "forward_param_dtype": str(next(model.parameters()).dtype),
                "buffer_dtypes": sorted({str(b.dtype) for b in model.buffers() if b.is_floating_point()}),
                "autocast_dtype": None if args.dtype == "float32" else f"torch.{args.dtype}",
                "attn_implementation": getattr(model.config, "_attn_implementation", None),
                "logprobs_computed_in": "float32",
                "batch_size": 1,
            },
        },
        "definitions": DEFINITIONS,
        "summary": summary,
        "prompts": per_prompt,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    written = [args.out]
    results_dir = os.environ.get("RESULTS_DIR")
    if results_dir and Path(results_dir).resolve() != args.out.parent.resolve():
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        written.append(Path(shutil.copy2(args.out, Path(results_dir) / args.out.name)))

    print("== vLLM vs HF")
    for i, e in enumerate(per_prompt):
        tf = e["teacher_forced"]
        k = e["first_divergence_index"]
        print(
            f"  prompt {i}: {len(e['vllm']['token_ids'])} vLLM / {len(e['hf']['token_ids'])} HF tokens | "
            f"first divergence: {'none' if k is None else k} | "
            f"mean |gap| {tf['mean_abs_gap']:.3e} | max |gap| {tf['max_abs_gap']:.3e} | "
            f"argmax flips {tf['n_argmax_flips']}"
        )
        if len(e["vllm"]["token_ids"]) < args.max_new_tokens or e["length_mismatch"]:
            print(f"    NOTE: stopped before {args.max_new_tokens} tokens (vLLM: {e['vllm']['finish_reason']}, HF: {e['hf']['finish_reason']})")
    print(
        f"  mean |log-prob gap| per token: {summary['mean_abs_logprob_gap_per_token']:.3e} "
        f"over {summary['n_tokens_compared']} tokens (max {summary['max_abs_logprob_gap']:.3e})"
    )
    if not summary["gap_is_nonzero"]:
        print("  WARNING: the gap is exactly zero. That is unexpected; log it in OBSERVATIONS.md.")
    if mismatches:
        print(f"  WARNING: {len(mismatches)} package(s) differ from requirements.txt; this report is off-pin.")
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
