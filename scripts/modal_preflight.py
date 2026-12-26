#!/usr/bin/env python
"""Local checks before a Modal launch. Nothing is recorded, nothing is sent to Modal.

    python scripts/modal_preflight.py --config configs/runs/<run_id>.yaml --gpu H100 --max-hours 2.5 [--max-usd 12] [--sec-per-step 25]

scripts/modal_launch.py runs these same checks before it records an approval or calls
Modal, and stops at the first that fails. They are everything that can be known on this
machine, so that a launch does not start a container only to fail in it (OBSERVATIONS.md
O-058: a test that read the ledger failed inside the image, where the ledger is not):

  1. files     every file and folder modal/app.py sends to the image exists (the list is
               read from modal/app.py itself), and so do the launcher's own files;
  2. ledger    modal/ledger.jsonl is well formed and adds up inside both caps, and
               results/modal_ledger.csv is that ledger as a table;
  3. config    the run YAML is in configs/runs/, is named after its run_id, and resolves
               (condition, model, frozen base; the same check launch.py makes);
  4. modal     the Modal CLI of the pinned version can be run;
  5. tests     the tests the container will run pass here first, in a copy of exactly the
               files the image gets and nothing else. A test that needs a file the image
               does not have fails here, for nothing, and not in a container. Tests that
               need the GPU stack are skipped here as in any light environment, and still
               run in the container;
  6. budget    scripts/modal_budget.py approves the cost.

A check that needs files of the repository checkout belongs here, never in the image. In
tests/ such a check is marked `repo_files`; the container's own test run leaves those out
(`-m "not repo_files"`, modal/app.py) and this script is what runs them before a launch.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import modal_budget  # noqa: E402

APP_FILE = REPO_ROOT / "modal" / "app.py"
# What the launcher itself reads, besides what modal/app.py sends to the image.
LAUNCHER_FILES = ("modal/app.py", "modal/budget.yaml", "modal/ledger.jsonl", "scripts/launch.py", "scripts/modal_budget.py")
LEDGER_EVENTS = ("approved", "launched", "started", "settled", "estimated", "billed", "reconciled", "identified")
IN_IMAGE_TESTS = '"-m", "not repo_files"'  # how modal/app.py must call pytest


def image_paths(app_source: str | None = None) -> list[str]:
    """The repository paths modal/app.py sends to the image, read from its add_local_* calls."""
    source = APP_FILE.read_text() if app_source is None else app_source
    paths = []
    for call in re.findall(r"\.add_local_(?:file|dir)\(\s*REPO((?:\s*/\s*\"[^\"]+\")+)", source):
        paths.append("/".join(re.findall(r'"([^"]+)"', call)))
    return paths


def file_problems(root: Path | None = None) -> list[str]:
    root = root or REPO_ROOT
    if not (root / "modal" / "app.py").exists():
        return ["modal/app.py is missing"]
    source = (root / "modal" / "app.py").read_text()
    sent = image_paths(source)
    problems = [] if sent else ["could not read which files modal/app.py sends to the image"]
    problems += [f"{path} is missing ({'sent to the image' if path in sent else 'read by the launcher'})"
                 for path in dict.fromkeys([*sent, *LAUNCHER_FILES]) if not (root / path).exists()]  # fmt: skip
    if IN_IMAGE_TESTS not in source:
        problems.append('modal/app.py does not run the image\'s tests with -m "not repo_files": a test that needs the checkout would fail there')
    return problems


def ledger_problems(ledger_file: Path | None = None, csv_file: Path | None = None, budget: dict | None = None) -> list[str]:
    """Is the ledger well formed, inside its caps, and is the table in results/ that ledger?"""
    ledger_file, csv_file = ledger_file or modal_budget.REPO_LEDGER_FILE, csv_file or modal_budget.CSV_FILE
    try:
        ledger = modal_budget.read_ledger(ledger_file)
    except ValueError as e:
        return [f"{ledger_file.name} is not valid JSON lines: {e}"]
    problems = []
    approvals = {r["approval_id"] for r in ledger if r.get("event") == "approved"}
    for i, r in enumerate(ledger, 1):
        if r.get("event") not in LEDGER_EVENTS:
            problems.append(f"{ledger_file.name} line {i}: unknown event {r.get('event')!r}")
        elif r["event"] != "reconciled" and r.get("approval_id") not in approvals:
            problems.append(f"{ledger_file.name} line {i}: {r['event']} names no approval in the ledger")
    settled = [r["approval_id"] for r in ledger if r.get("event") == "settled"]
    if len(settled) != len(set(settled)):
        problems.append(f"{ledger_file.name}: a launch is settled more than once")
    if problems:
        return problems
    budget = modal_budget.load_budget() if budget is None else budget
    for line in (modal_budget.MAIN, modal_budget.FALLBACK):
        used, cap = modal_budget.committed(ledger, line), modal_budget.line_cap(budget, line)
        if not 0 <= used <= cap + 1e-9:
            problems.append(f"the {line} line has ${used:.2f} committed against a cap of ${cap:.2f}")
    if not csv_file.exists():
        return [*problems, f"{csv_file.name} is missing; write it with: python scripts/modal_budget.py --write-csv"]
    with open(csv_file, newline="") as f:
        table = list(csv.DictReader(f))
    rows = [{k: "" if v is None else str(v) for k, v in row.items()} for row in modal_budget.ledger_rows(ledger)]
    want = [{c: row.get(c, "") for c in modal_budget.CSV_COLUMNS} for row in rows]
    if table != want:
        problems.append(f"{csv_file.name} is not the ledger as a table; rewrite it with: python scripts/modal_budget.py --write-csv")
    return problems


def config_problems(run_path: Path) -> tuple[list[str], dict | None]:
    """Problems with a run YAML, and what it resolves to if it does."""
    from mismatch_rl import runconfig

    path = Path(run_path).resolve()
    if not path.exists():
        return [f"{run_path} does not exist"], None
    problems = []
    if path.parent != REPO_ROOT / "configs" / "runs":
        problems.append(f"{run_path} is not in configs/runs/ (CLAUDE.md: every run is one YAML there)")
    try:
        resolved = runconfig.resolve(path)
    except Exception as e:  # whatever the resolver refuses: a bad key, a missing condition, a changed base
        return [*problems, f"{path.name} does not resolve: {type(e).__name__}: {e}"], None
    run_id = resolved["run"]["run_id"]
    if path.stem != run_id:
        problems.append(f"{path.name} holds run_id {run_id!r}; the file must be named {run_id}.yaml")
    return problems, resolved


def modal_problems() -> list[str]:
    from modal_launch import modal_command

    try:
        modal_command()
    except SystemExit as e:
        return [str(e)]
    return []


def image_test_problems(root: Path | None = None) -> tuple[list[str], dict[str, str]]:
    """Run the container's test selection in a copy of exactly what the image gets.

    The container runs `pytest -m "not repo_files"` in /repo, which holds only the paths
    modal/app.py sends. The same command is run here in a temporary copy of those paths,
    so a test that reaches for anything else in the checkout fails now.

    Returns (problems, {test file: the package it needs that is not installed here}). A
    test file that cannot be imported here only because a third-party package of the
    pinned stack is missing is left to the container; any other failure is a problem.
    """
    root = root or REPO_ROOT
    try:
        import pytest  # noqa: F401
    except ImportError:
        return ["pytest is not installed in this environment, so the image's tests cannot be tried here first (with uv: add --with pytest)"], {}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not repo_files"]
    with tempfile.TemporaryDirectory(prefix="mismatch-image-") as tmp:
        for path in image_paths((root / "modal" / "app.py").read_text()):
            source, target = root / path, Path(tmp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
            elif source.exists():
                shutil.copy2(source, target)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "RESULTS_DIR", "DATA_DIR")}
        run = lambda *more: subprocess.run([*command, *more], cwd=tmp, env=env, capture_output=True, text=True)  # noqa: E731
        left_out = {}
        collected = run("--collect-only")
        if collected.returncode != 0:
            parts = re.split(r"_+ ERROR collecting (\S+) _+\n", collected.stdout)
            for file, body in zip(parts[1::2], parts[2::2]):
                missing = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", body)
                top = missing.group(1).split(".")[0] if missing else None
                # A module of this repository that the image does not get is a real failure.
                ours = top and any((root / d / f).exists() for d in (".", "src", "scripts", "tests", "modal") for f in (top, f"{top}.py"))
                if top and not ours:
                    left_out[file] = top
        out = run(*[f"--ignore={file}" for file in left_out])
    if out.returncode == 0:
        return [], left_out
    lines = [line for line in out.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))] or out.stdout.splitlines()[-5:]
    return [f"the image's tests fail in a copy of the image's files (exit code {out.returncode}):", *lines[:20]], left_out


def eval_job_problems(job: str) -> tuple[list[str], str]:
    """Problems with a P8 evaluation job (configs/eval_jobs.yaml), and its one-line description."""
    from mismatch_rl import evalplan

    try:
        spec, jobs = evalplan.load_spec(), evalplan.load_jobs()
        if job not in jobs:
            return [f"{job!r} is not an evaluation job of configs/eval_jobs.yaml"], ""
        runs = evalplan.job_runs(jobs[job], [r["run_id"] for r in evalplan.grid_runs()])
    except Exception as e:  # a missing or malformed file, a pattern that matches no run
        return [f"evaluation job {job}: {type(e).__name__}: {e}"], ""
    limit = f", the first {jobs[job]['limit']} problems of each set (a smoke test)" if jobs[job].get("limit") else ""
    which = "the last checkpoint" if jobs[job].get("final_only") else "the checkpoints"
    return [], f"evaluation job {job}: {which} of {len(runs)} grid run(s){limit}, configs/eval.yaml hash {evalplan.spec_hash(spec)[:12]}"


def preflight(run_path: Path | None, gpu: str, max_hours: float, **budget_options) -> tuple[bool, list[str]]:
    """Run every check in order. Returns (passed, the lines to print). Records nothing.

    The launch is a run (`run_path`) or, with the option `job`, a P8 evaluation job.
    """
    lines, passed = [], True

    def report(name: str, problems: list[str], ok: str) -> bool:
        nonlocal passed
        lines.extend([f"  {name:<7} FAILED: {p}" for p in problems] or [f"  {name:<7} ok: {ok}"])
        passed = passed and not problems
        return not problems

    files_ok = report("files", file_problems(), "everything modal/app.py sends to the image, and the launcher's own files")
    ledger_ok = report("ledger", ledger_problems(), "well formed, inside both caps, and results/modal_ledger.csv matches it")
    if budget_options.get("job"):
        problems, described = eval_job_problems(budget_options["job"])
    else:
        problems, resolved = config_problems(run_path)
        described = "" if resolved is None else f"{resolved['run']['run_id']}, {resolved['run']['total_steps']} steps, config hash {resolved['config_hash'][:12]}"
    config_ok = report("config", problems, described)
    report("modal", modal_problems(), "the pinned Modal CLI is available")
    if files_ok:
        problems, left_out = image_test_problems()
        needs = f"; left to the container, for want of {', '.join(sorted(set(left_out.values())))} here: {len(left_out)} test file(s)" if left_out else ""
        report("tests", problems, f"the container's tests pass in a copy of the image's files{needs}")
    else:
        lines.append("  tests   not run: files are missing")
    if not (ledger_ok and config_ok):
        lines.append("  budget  not checked: it needs a valid config and ledger")
        return False, lines
    try:
        record = modal_budget.evaluate(run_path, gpu, max_hours, **budget_options)
    except modal_budget.BudgetRefused as e:
        lines.append(f"  budget  REFUSED: {e}")
        return False, lines
    cost = f"worst-case bill ${record['worst_case_usd']:.2f}" + ("" if record["estimate_usd"] is None else f", estimated bill ${record['estimate_usd']:.2f}")
    left = record["cap_usd"] - record["committed_before_usd"]
    lines.append(f"  budget  ok: {record['n_gpus']} x {gpu} for at most {max_hours} h, {cost}; ${left:.2f} left on the {record['budget_line']} line")
    return passed, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--config", type=Path)
    what.add_argument("--eval-job", help="a P8 evaluation job of configs/eval_jobs.yaml")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--max-hours", required=True, type=float)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--sec-per-step", type=float)
    parser.add_argument("--attempt-hours", type=float)
    args = parser.parse_args()
    passed, lines = preflight(
        args.config, args.gpu, args.max_hours, max_usd=args.max_usd, attempt_hours=args.attempt_hours, sec_per_step=args.sec_per_step, job=args.eval_job
    )
    print("preflight (local; nothing recorded, nothing sent to Modal):")
    print("\n".join(lines))
    print("PREFLIGHT PASSED" if passed else "PREFLIGHT FAILED: nothing would be launched")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
