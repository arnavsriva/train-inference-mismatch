#!/usr/bin/env python
"""Re-grade every run's saved validation text with the current extractors (DECISIONS.md D-056).

    python scripts/regrade_validation.py [--raw-dir DIR] [--out results/validation_problems.parquet] [--all]

For every run under <raw-dir> that has validation/<step>.jsonl files, grades each saved
response with the strict scorer, the first flex extractor and the fixed flex extractor,
and writes one row per (run_id, step, problem): see src/mismatch_rl/regrade.py. Each
response is also counted in tokens of the run's model, to say whether it hit the token
limit (D-057, D-058); the model's tokenizer is read from the Hugging Face cache, or fetched. Every run
is re-graded, never a chosen few. A file already in the table is graded again only if the
file or the extractor version changed (--all grades everything again).

The text of a step is marked "resumed" where a later launch overwrote the original
launch's file (found the way scripts/build_resume_checks.py finds resumes, D-052/D-053).
scripts/build_summary.py reads the table; run this first.

Stops without writing if the re-grade does not reproduce a file's own strict and
first-version flex scores: the scorer here is then not the one the runs were graded with.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl import regrade, reward  # noqa: E402
from mismatch_rl.runlog import METRICS_FILE  # noqa: E402


def load_sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def overwritten_steps(run_dir: Path) -> set[int]:
    """Steps whose validation/<step>.jsonl holds a later launch's text, not the original launch's."""
    checks = load_sibling("build_resume_checks").run_resume_checks(run_dir)
    return {row["step"] for row in checks if str(row.get("per_problem_file") or "").startswith(f"{regrade.VALIDATION_DIR}/")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "validation_problems.parquet")
    parser.add_argument("--all", action="store_true", help="grade every file again, also those already in the table")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    old = pd.read_parquet(args.out) if args.out.exists() else pd.DataFrame(columns=regrade.PROBLEM_COLUMNS)
    old = old.reindex(columns=regrade.PROBLEM_COLUMNS)  # a table from before D-057 has no token counts
    current = {} if args.all else {
        (run_id, int(step)): part
        for (run_id, step), part in old.groupby(["run_id", "step"])
        if (part["flex_version"] == reward.FLEX_VERSION).all()
    }  # fmt: skip

    todo, kept_parts, runs, models = [], [], [], {}
    for run_dir in sorted(d for d in args.raw_dir.glob("*/") if (d / METRICS_FILE).exists()):
        files = regrade.validation_files(run_dir)
        if not files:
            continue
        run_id, resumed = run_dir.name, overwritten_steps(run_dir)
        runs.append(run_id)
        for step, path in files.items():
            source = regrade.TEXT_RESUMED if step in resumed else regrade.TEXT_ORIGINAL
            cached = current.get((run_id, step))
            if cached is not None and (cached["text_sha256"] == regrade.sha256(path)).all() and (cached["text_source"] == source).all():
                kept_parts.append(cached)
            else:
                models[run_id] = regrade.run_tokenizer_and_limit(run_dir)
                todo.append((run_id, step, path, source))
    if not runs:
        print(f"no runs with validation text under {args.raw_dir}")
        return 1

    # Token counts first: whether a response hit its run's limit decides how flex reads it.
    texts: dict[tuple, dict[str, None]] = {}
    for run_id, _, path, _ in todo:
        texts.setdefault(models[run_id][:2], {}).update(dict.fromkeys(p["output"] for p in regrade.read_problems(path)))
    tokens = {model: dict(zip(found, regrade.count_tokens(list(found), *model), strict=True)) for model, found in texts.items()}

    pairs = []
    for run_id, _, path, _ in todo:
        repo, revision, limit = models[run_id]
        counted = tokens[(repo, revision)]
        pairs += [(p["output"], p["gts"], regrade.is_truncated(counted[p["output"]], limit)) for p in regrade.read_problems(path)]
    print(f"{len(runs)} runs; grading {len(todo)} validation files ({len(pairs)} responses), {len(kept_parts)} files already in the table")
    graded = regrade.grade_pairs(pairs, workers=args.workers)

    rows, not_reproduced = [], []
    for run_id, step, path, source in todo:
        repo, revision, limit = models[run_id]
        file_rows, differing = regrade.problem_rows(run_id, step, path, source, graded, tokens[(repo, revision)], limit)
        rows.extend(file_rows)
        if differing:
            not_reproduced.append(f"{run_id} step {step}: {differing} of {len(file_rows)} rows")
    if not_reproduced:
        print("the re-grade does not reproduce the files' own strict and first-version flex scores; nothing written:")
        print("\n".join(f"  {line}" for line in not_reproduced))
        return 1

    elsewhere = old[~old["run_id"].isin(runs)]  # runs whose raw logs are not on this machine
    table = pd.concat([elsewhere, *kept_parts, pd.DataFrame(rows, columns=regrade.PROBLEM_COLUMNS)], ignore_index=True)
    for column in ("step", "row", "flex_version"):
        table[column] = table[column].astype(int)
    # Empty only for a run whose raw logs are elsewhere and whose rows predate D-057.
    table["response_tokens"] = table["response_tokens"].astype("Int64")
    table["truncated"], table["marks_answer"] = table["truncated"].astype("boolean"), table["marks_answer"].astype("boolean")
    table = table.sort_values(["run_id", "step", "row"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)

    steps = table.groupby(["run_id", "step"]).agg(text_source=("text_source", "first")).reset_index()
    resumed = steps[steps["text_source"] == regrade.TEXT_RESUMED]
    print(f"wrote {args.out}: {len(table)} rows, {table['run_id'].nunique()} runs, {len(steps)} validation steps, flex version {reward.FLEX_VERSION}")
    if len(elsewhere):
        print(f"  kept from the existing file: {sorted(elsewhere['run_id'].unique())}")
    print(f"  text from a later launch at {len(resumed)} run-steps: " + ", ".join(f"{r.run_id} step {r.step}" for r in resumed.itertuples()))
    cut = table["truncated"].fillna(False)
    print(f"  responses that hit the token limit: {int(cut.sum())} of {len(table)}; without a marked answer (flex 0): {int((cut & ~table['marks_answer'].fillna(True)).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
