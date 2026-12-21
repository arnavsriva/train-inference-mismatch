"""GPU utilisation of a run, sampled with nvidia-smi while it trains (DECISIONS.md D-071).

scripts/launch.py starts a `Sampler` beside the training process. Every few seconds it
appends one line to <run dir>/gpu_usage.jsonl:

    {"time": 1797672333.5, "gpus": [{"index": 0, "util": 97, "mem_mib": 40321}, ...]}

`util` is nvidia-smi's utilization.gpu: the percentage of the last sample period in which
a kernel was running on the GPU. It says whether the GPU was busy, not how well it was
used. The file is a measurement of the machine, not a result: nothing in the summary
reads it, and a run without it is complete.

Standard library only.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

USAGE_FILE = "gpu_usage.jsonl"
QUERY = ("nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits")


def parse(output: str) -> list[dict]:
    """nvidia-smi's rows as [{"index", "util", "mem_mib"}]; a row it could not read is left out."""
    gpus = []
    for row in output.splitlines():
        try:
            index, util, mem = (int(float(x)) for x in row.split(","))
        except ValueError:  # "[N/A]", or a line that is not a row
            continue
        gpus.append({"index": index, "util": util, "mem_mib": mem})
    return gpus


def read_once() -> list[dict]:
    try:
        out = subprocess.run(QUERY, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse(out.stdout) if out.returncode == 0 else []


class Sampler:
    """Appends a sample to `path` every `every` seconds until stopped. Never raises into the run."""

    def __init__(self, path: Path, every: float = 15.0, read=read_once):
        self.path, self.every, self.read = Path(path), every, read
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            try:
                if gpus := self.read():
                    with open(self.path, "a") as f:
                        f.write(json.dumps({"time": round(time.time(), 1), "gpus": gpus}) + "\n")
            except OSError:
                pass  # a full or unmounted disk must not end the run

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=60)


def read_samples(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(samples: list[dict], start: float | None = None, end: float | None = None) -> dict:
    """Per GPU: mean and median utilisation (%), the share of samples at 50% or more, and peak
    memory (MiB), over the samples taken between `start` and `end` (epoch seconds)."""
    kept = [s for s in samples if (start is None or s["time"] >= start) and (end is None or s["time"] <= end)]
    by_gpu: dict[int, list[dict]] = {}
    for sample in kept:
        for gpu in sample["gpus"]:
            by_gpu.setdefault(gpu["index"], []).append(gpu)
    return {
        "samples": len(kept),
        "gpus": {
            index: {
                "util_mean": statistics.fmean(g["util"] for g in rows),
                "util_median": statistics.median(g["util"] for g in rows),
                "busy_share": sum(g["util"] >= 50 for g in rows) / len(rows),
                "mem_peak_mib": max(g["mem_mib"] for g in rows),
            }
            for index, rows in sorted(by_gpu.items())
        },
    }
