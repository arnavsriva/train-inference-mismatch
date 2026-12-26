"""P8: evaluate one merged checkpoint on the test sets (configs/eval.yaml, DECISIONS.md D-081).

The steps, each a function here so that everything but the engine runs on any machine:

  requests    one per response wanted: each problem once greedily and `samples` times at the
              sampling temperature, each sample its own request with its own seed. The
              prompt is the problem's chat messages under the checkpoint's own chat
              template, as token ids, which is how verl hands a prompt to vLLM in training.
  engine      VllmEngine: vLLM's offline engine at the pinned version, BF16, one GPU. The
              only part that needs a GPU; a test passes any object with `generate`.
  grading     mismatch_rl.reward.grade (math-verify): strict, flex and the first flex, as
              for the in-training validation. A response that ended at the token limit
              (vLLM's finish reason "length") is graded as truncated (D-057, D-058).
  results     per test set and mode: the mean over problems of the problem's mean score
              over its samples. For `sample` that is pass@1 averaged over the four samples.

The headline score is `acc_flex`, the primary metric of the study (D-023).
"""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path

from mismatch_rl import evalplan

SCORES = ("acc_strict", "acc_flex", "acc_flex_v1")
LENGTH = "length"  # vLLM's finish reason for a response that used all its tokens
SEED_STRIDE = 100_000  # seed of sample k of the problem in row i: seed + SEED_STRIDE * k + i


def build_requests(sets: dict[str, list[dict]], spec: dict, encode, limit: int | None = None) -> list[dict]:
    """One request per response. `encode` turns chat messages into prompt token ids.

    `limit` keeps the first problems of each set only: a smoke test, never a result.
    """
    sampling = spec["sampling"]
    requests = []
    for dataset in spec["datasets"]:
        for problem in sets[dataset][:limit]:
            prompt_ids = list(encode(problem["prompt"]))
            for mode, m in spec["modes"].items():
                for sample in range(m["samples"]):
                    requests.append({
                        "dataset": dataset, "row": problem["row"], "mode": mode, "sample": sample,
                        "ground_truth": problem["ground_truth"], "prompt_ids": prompt_ids,
                        "temperature": float(m["temperature"]),
                        "seed": int(sampling["seed"]) + SEED_STRIDE * sample + int(problem["row"]),
                    })  # fmt: skip
    return requests


def chat_encoder(tokenizer):
    """Chat messages -> prompt token ids, with the generation prompt, as verl builds a prompt."""

    def encode(messages: list[dict]) -> list[int]:
        ids = tokenizer.apply_chat_template([dict(m) for m in messages], add_generation_prompt=True, tokenize=True)
        return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)

    return encode


class VllmEngine:
    """vLLM's offline engine on one GPU: BF16 weights, no quantisation, the spec's sampling."""

    def __init__(self, model_dir: str, spec: dict, max_tokens: int):
        engine = spec["engine"]
        if engine["name"] != "vllm" or engine["dtype"] != "bfloat16" or engine.get("quantization") is not None:
            raise ValueError(f"the P8 evaluation is vLLM in BF16 without quantisation (D-066), not {engine}")
        from vllm import LLM

        self.spec, self.max_tokens = spec, max_tokens
        # generation_config="vllm": the sampling parameters are the spec's alone; the model's
        # generation_config.json (Qwen's top_k 20, top_p 0.8, repetition penalty 1.1) is not read.
        self.llm = LLM(
            model=str(model_dir), dtype=engine["dtype"], quantization=None, seed=int(spec["sampling"]["seed"]),
            gpu_memory_utilization=float(engine["gpu_memory_utilization"]), generation_config="vllm",
        )  # fmt: skip
        self.max_model_len = int(self.llm.model_config.max_model_len)

    def generate(self, requests: list[dict]) -> list[dict]:
        from vllm import SamplingParams

        longest = max(len(r["prompt_ids"]) for r in requests)
        if longest + self.max_tokens > self.max_model_len:
            raise ValueError(f"a prompt of {longest} tokens plus {self.max_tokens} response tokens does not fit the model's {self.max_model_len}")
        sampling = self.spec["sampling"]
        params = [
            SamplingParams(
                n=1, temperature=r["temperature"], top_p=float(sampling["top_p"]), top_k=int(sampling["top_k"]),
                repetition_penalty=float(sampling["repetition_penalty"]), max_tokens=self.max_tokens, seed=r["seed"],
            )
            for r in requests
        ]  # fmt: skip
        outputs = self.llm.generate([{"prompt_token_ids": r["prompt_ids"]} for r in requests], params, use_tqdm=True)
        if len(outputs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(requests)} requests")
        return [{"text": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason} for o in outputs]


def grade(requests: list[dict], generations: list[dict], workers: int = 8) -> list[dict]:
    """One row per response: the request's identity, the response and its three scores."""
    from mismatch_rl import regrade

    keys = [(g["text"], r["ground_truth"], g["finish_reason"] == LENGTH) for r, g in zip(requests, generations, strict=True)]
    graded = regrade.grade_pairs(keys, workers=workers)
    rows = []
    for request, generation, key in zip(requests, generations, keys, strict=True):
        strict, flex, flex_v1 = graded[key]
        rows.append({
            **{k: request[k] for k in ("dataset", "row", "mode", "sample", "seed", "ground_truth")},
            "prompt_tokens": len(request["prompt_ids"]), "response": generation["text"], "response_tokens": generation["tokens"],
            "finish_reason": generation["finish_reason"], "truncated": key[2],
            "acc_strict": strict, "acc_flex": flex, "acc_flex_v1": flex_v1,
        })  # fmt: skip
    return rows


def results(rows: list[dict], spec: dict) -> list[dict]:
    """Per (test set, mode): accuracy as the mean over problems of the problem's mean over its samples."""
    out = []
    for dataset, mode in evalplan.cells(spec):
        cell = [r for r in rows if r["dataset"] == dataset and r["mode"] == mode]
        problems = sorted({r["row"] for r in cell})
        if not problems:
            continue
        per_problem = {p: [r for r in cell if r["row"] == p] for p in problems}
        samples = {len(v) for v in per_problem.values()}
        if samples != {spec["modes"][mode]["samples"]}:
            raise ValueError(f"{dataset} {mode}: {sorted(samples)} responses a problem, not {spec['modes'][mode]['samples']}")
        entry = {"dataset": dataset, "mode": mode, "problems": len(problems), "samples": spec["modes"][mode]["samples"], "responses": len(cell)}
        for score in SCORES:
            entry[score] = statistics.fmean(statistics.fmean(r[score] for r in per_problem[p]) for p in problems)
        entry["truncated_frac"] = statistics.fmean(float(r["truncated"]) for r in cell)
        entry["response_tokens_mean"] = statistics.fmean(r["response_tokens"] for r in cell)
        out.append(entry)
    return out


def write_record(folder: Path, record: dict, rows: list[dict]) -> None:
    """The responses first, the record last: a folder with eval.json is a finished evaluation."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / evalplan.RECORD_FILE).unlink(missing_ok=True)
    tmp = folder / (evalplan.RESPONSES_FILE + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.rename(folder / evalplan.RESPONSES_FILE)
    tmp = folder / (evalplan.RECORD_FILE + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.rename(folder / evalplan.RECORD_FILE)


def read_responses(folder: Path) -> list[dict]:
    with gzip.open(Path(folder) / evalplan.RESPONSES_FILE, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
