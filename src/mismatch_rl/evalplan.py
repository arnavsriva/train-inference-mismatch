"""P8: which checkpoints are evaluated, and which of them are done (DECISIONS.md D-081).

The evaluation is specified by configs/eval.yaml. A checkpoint is evaluated once per
version of that file: every record carries the file's hash, and a record under another
hash does not count. The runs are the grid runs (`purpose: grid` in configs/runs/); for
each, every 100th step it kept a checkpoint of and its last checkpoint.

A record is the folder results/raw/<run_id>/evals/step_<N>/ with `eval.json` (written
last, so its presence means the evaluation finished) and `responses.jsonl.gz`.
results/evals.parquet is built from these folders by scripts/build_evals.py, its only
writer.

Standard library only, apart from PyYAML to read the configuration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_FILE = REPO_ROOT / "configs" / "eval.yaml"
RUNS_DIR = REPO_ROOT / "configs" / "runs"
EVALS_DIR = "evals"
RECORD_FILE = "eval.json"
RESPONSES_FILE = "responses.jsonl.gz"
GRID_PURPOSE = "grid"
JOBS_FILE = REPO_ROOT / "configs" / "eval_jobs.yaml"
JOB_KEYS = {"runs", "final_only", "limit"}


def load_spec(path: Path = SPEC_FILE) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def spec_hash(spec: dict) -> str:
    """What identifies an evaluation: every field of the spec, in a fixed order."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def cells(spec: dict) -> list[tuple[str, str]]:
    """Every (dataset, mode) an evaluation of one checkpoint reports."""
    return [(dataset, mode) for dataset in spec["datasets"] for mode in spec["modes"]]


def grid_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    """The run files with `purpose: grid`, by run id: the runs whose checkpoints are evaluated."""
    import yaml

    runs = [yaml.safe_load(path.read_text()) for path in sorted(Path(runs_dir).glob("*.yaml"))]
    return [run for run in runs if run.get("purpose") == GRID_PURPOSE]


def wanted_steps(steps: list[int], latest: int | None, every: int, final: bool = True) -> list[int]:
    """The checkpoints of one run to evaluate: every `every`-th step, and the last one.

    `steps` are the checkpoints the run kept and `latest` the newest complete one (verl's
    latest_checkpointed_iteration.txt). A folder newer than `latest` is a save that did
    not finish and is never evaluated. Without `latest` nothing is known to be complete.
    """
    if latest is None:
        return []
    done = [s for s in sorted(steps) if s <= latest]
    wanted = {s for s in done if every > 0 and s % every == 0}
    if final and done:
        wanted.add(done[-1])
    return sorted(wanted)


def record_dir(raw_dir: Path, run_id: str, step: int) -> Path:
    return Path(raw_dir) / run_id / EVALS_DIR / f"step_{step}"


def read_record(raw_dir: Path, run_id: str, step: int) -> dict | None:
    path = record_dir(raw_dir, run_id, step) / RECORD_FILE
    return json.loads(path.read_text()) if path.exists() else None


def record_problem(record: dict | None, spec: dict) -> str | None:
    """Why this record does not count as the checkpoint's evaluation; None if it does."""
    if record is None:
        return "not evaluated"
    if record.get("smoke"):
        return "a smoke test only"
    if record.get("spec_hash") != spec_hash(spec):
        return "evaluated under another configs/eval.yaml"
    have = {(r["dataset"], r["mode"]) for r in record.get("results", [])}
    if missing := [c for c in cells(spec) if c not in have]:
        return f"missing {missing}"
    return None


def records(raw_dir: Path) -> list[dict]:
    """Every evaluation record under results/raw/, by run id and step."""
    found = [json.loads(path.read_text()) for path in sorted(Path(raw_dir).glob(f"*/{EVALS_DIR}/step_*/{RECORD_FILE}"))]
    return sorted(found, key=lambda r: (r["run_id"], r["step"]))


def done_in_table(rows: list[dict], spec: dict) -> set[tuple[str, int]]:
    """(run id, step) of the checkpoints results/evals.parquet already covers under this spec.

    `rows` are the table's rows as dicts. A checkpoint is covered when the table has every
    (dataset, mode) of the spec for it, under the spec's hash.
    """
    wanted, current = set(cells(spec)), spec_hash(spec)
    have: dict[tuple[str, int], set] = {}
    for row in rows:
        if row.get("spec_hash") == current:
            have.setdefault((row["run_id"], int(row["step"])), set()).add((row["dataset"], row["mode"]))
    return {key for key, got in have.items() if wanted <= got}


def plan(checkpoints: dict[str, tuple[list[int], int | None]], spec: dict, raw_dir: Path, table_rows: list[dict] | None = None) -> list[dict]:
    """One entry per checkpoint to evaluate: run id, step, whether it is the run's last, and
    whether it is done (a record under results/raw/, or rows in results/evals.parquet).

    `checkpoints` maps each run id to (the steps it kept, its latest complete step).
    """
    in_table = done_in_table(table_rows or [], spec)
    entries = []
    for run_id in sorted(checkpoints):
        steps, latest = checkpoints[run_id]
        wanted = wanted_steps(steps, latest, spec["checkpoints"]["every"], spec["checkpoints"]["final"])
        for step in wanted:
            problem = record_problem(read_record(raw_dir, run_id, step), spec)
            done = problem is None or (run_id, step) in in_table
            entries.append({"run_id": run_id, "step": step, "final": step == wanted[-1], "done": done, "why_not": None if done else problem})
    return entries


def load_jobs(path: Path = JOBS_FILE) -> dict[str, dict]:
    """The evaluation jobs of configs/eval_jobs.yaml, checked."""
    import yaml

    jobs = (yaml.safe_load(Path(path).read_text()) or {}).get("jobs") or {}
    for name, job in jobs.items():
        if not isinstance(job, dict) or set(job) - JOB_KEYS or not job.get("runs"):
            raise ValueError(f"evaluation job {name!r} needs `runs` and may have only {sorted(JOB_KEYS)}")
        if job.get("limit") is not None and int(job["limit"]) < 1:
            raise ValueError(f"evaluation job {name!r}: limit must be at least 1")
    return jobs


def job_runs(job: dict, run_ids: list[str]) -> list[str]:
    """The grid runs a job covers. Every name or pattern of the job must match at least one."""
    import fnmatch

    chosen = []
    for pattern in job["runs"]:
        matched = [r for r in run_ids if fnmatch.fnmatchcase(r, pattern)]
        if not matched:
            raise ValueError(f"{pattern!r} matches no grid run")
        chosen += [r for r in matched if r not in chosen]
    return [r for r in run_ids if r in chosen]


def job_entries(job: dict, entries: list[dict]) -> list[dict]:
    """A job's part of the plan: its runs' checkpoints, or only their last ones."""
    return [e for e in entries if e["final"] or not job.get("final_only")]

