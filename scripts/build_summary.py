#!/usr/bin/env python
"""Build results/summary.parquet from the raw per-run logs.

    python scripts/build_summary.py [--raw-dir DIR] [--out results/summary.parquet]

Reads every <raw-dir>/<run_id>/metrics.jsonl and run_meta.json and writes one row per
(run_id, step, kind), with the run's metadata repeated on each row. Figures are made from
this file only (CLAUDE.md), and this script is the only thing that writes it.

Runs already in the output file whose raw logs are not under --raw-dir are kept as they
are, so the summary can be extended from a machine that holds only the new runs.

One validation per (run_id, step): the original launch's (DECISIONS.md D-052). A validation
repeated by a later launch is a resume check; it lives in <run>/resume_checks.jsonl and
results/resume_checks.parquet (scripts/build_resume_checks.py) and never enters this file.

Four columns on the validation rows come from the re-grade of the saved validation text
(results/validation_problems.parquet, scripts/regrade_validation.py; D-055, D-056):

    val_acc_flex      the fixed flex extractor on the saved text of the step
    val_acc_flex_v1   the value the run logged with the first flex extractor
    val_text_source   "original", or "resumed" where a later launch overwrote the text
    val_truncated_frac  the share of the step's responses that hit the token limit (D-057)

Where the text is a later launch's, val_acc_flex is filled only if the strict accuracy of
that text is within 0.01 of the standing strict accuracy of the step; otherwise it is
empty. val_acc_strict and val_acc_flex_v1 are always the standing, first-launch values.
A run with no saved text keeps its logged value as val_acc_flex_v1 and has no val_acc_flex.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from mismatch_rl import regrade, reward  # noqa: E402
from mismatch_rl.runlog import METRICS_FILE, VAL_ACC_FLEX, read_metrics  # noqa: E402

VAL_ACC_STRICT, VAL_ACC_FLEX_V1, VAL_TEXT_SOURCE = "val_acc_strict", "val_acc_flex_v1", "val_text_source"
VAL_TRUNCATED_FRAC = "val_truncated_frac"
TEXT_COLUMNS = [VAL_TEXT_SOURCE]  # not numbers
META_COLUMNS = ["run_id", "phase", "purpose", "condition", "model", "seed", "total_steps", "config_hash", "git_commit", "git_dirty", "gpu", "platform"]
INDEX_COLUMNS = ["run_id", "step", "kind"]


def apply_regrade(rows: list[dict], run_dir: Path, problems: pd.DataFrame) -> list[str]:
    """Fill val_acc_flex, val_acc_flex_v1 and val_text_source on a run's validation rows.

    Returns what a reader should be told: each step whose text is a later launch's, with
    the strict comparison of D-055 and whether the fixed flex was filled. Stops if the
    table is not the re-grade of the files on disk, or if text marked "original" does not
    give the standing strict and first-version flex accuracies of its step.
    """
    told = []
    files = regrade.validation_files(run_dir)
    by_step = {int(step): part for step, part in problems.groupby("step")}
    for row in rows:
        if row.get(VAL_ACC_FLEX) is None:
            continue
        step, where = row["step"], f"{run_dir.name} step {row['step']}"
        # A run from before D-056 logged the first extractor's value under val_acc_flex.
        logged_fixed = row[VAL_ACC_FLEX] if VAL_ACC_FLEX_V1 in row else None
        row[VAL_ACC_FLEX_V1] = row.get(VAL_ACC_FLEX_V1, row[VAL_ACC_FLEX])
        row[VAL_ACC_FLEX], row[VAL_TEXT_SOURCE] = logged_fixed if logged_fixed is not None else float("nan"), None
        row[VAL_TRUNCATED_FRAC] = float("nan")
        if step not in files:
            continue  # no saved text: nothing to re-grade
        part = by_step.get(step)
        stale = part is None or (part["text_sha256"] != regrade.sha256(files[step])).any() or (part["flex_version"] != reward.FLEX_VERSION).any()
        if stale:
            raise SystemExit(f"{where}: results/validation_problems.parquet is not the re-grade of its saved text; run scripts/regrade_validation.py")
        source = part["text_source"].iloc[0]
        strict, flex_v1, flex = (float(part[c].mean()) for c in ("acc_strict", "acc_flex_v1", "acc_flex"))
        strict_diff = abs(strict - row[VAL_ACC_STRICT])
        row[VAL_TEXT_SOURCE], row[VAL_TRUNCATED_FRAC] = source, float(part["truncated"].mean())
        if source == regrade.TEXT_ORIGINAL:
            if strict_diff > 1e-9 or abs(flex_v1 - row[VAL_ACC_FLEX_V1]) > 1e-9:
                raise SystemExit(
                    f"{where}: the saved text gives strict {strict:.3f} and flex v1 {flex_v1:.3f}, the standing validation "
                    f"{row[VAL_ACC_STRICT]:.3f} and {row[VAL_ACC_FLEX_V1]:.3f}: the file is not the original launch's"
                )
            row[VAL_ACC_FLEX] = flex
        else:
            use = strict_diff <= regrade.RESUMED_TEXT_MAX_STRICT_DIFF + 1e-9
            row[VAL_ACC_FLEX] = flex if use else float("nan")
            told.append(
                f"{where}: text from a later launch; strict on it {strict:.3f}, standing {row[VAL_ACC_STRICT]:.3f}, "
                f"difference {strict_diff:.3f}: " + (f"used, val_acc_flex {flex:.3f}" if use else "above 0.01, val_acc_flex left EMPTY")
            )
    return told


def platform_of(launch: dict) -> str:
    """Where one launch ran, from what scripts/launch.py recorded: modal, colab or local."""
    platform = launch.get("platform") or {}
    return "modal" if platform.get("modal") else "colab" if platform.get("colab_release") else "local"


def run_rows(run_dir: Path) -> list[dict] | None:
    """One row per logged record of a run, as the run logged it; None if the run has no logs."""
    metrics_path, meta_path = run_dir / METRICS_FILE, run_dir / "run_meta.json"
    if not (metrics_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    first = meta["launches"][0]
    info = {
        "run_id": meta["run_id"],
        "phase": meta.get("phase"),
        "purpose": meta.get("purpose"),
        "condition": meta.get("condition"),
        "model": meta.get("model", {}).get("id"),
        "seed": meta.get("seed"),
        "total_steps": meta.get("total_steps"),  # the run's planned length: a run is finished when it logged this step
        "config_hash": meta.get("config_hash"),
        "git_commit": first["git"]["commit"],
        "git_dirty": any(launch["git"]["dirty"] for launch in meta["launches"]),
        # Every GPU the run used, in launch order: one name unless a relaunch landed on
        # other hardware. GPU type is on every row (DECISIONS.md D-019).
        "gpu": " + ".join(dict.fromkeys(g["name"] for launch in meta["launches"] for g in launch.get("gpu") or [])) or None,
        "platform": " + ".join(dict.fromkeys(platform_of(launch) for launch in meta["launches"])) or None,
    }
    rows = []
    for record in read_metrics(metrics_path):
        if record.get("kind") == "resume_check":
            continue  # never written to metrics.jsonl; refused here all the same (D-052)
        row = dict(info)
        row["step"], row["kind"] = record["step"], record.get("kind", "train")
        # Metric columns are numeric; anything else (a stray string) is left out.
        row.update({k: float(v) for k, v in record.items() if isinstance(v, int | float) and k not in ("step",)})
        rows.append(row)
    validated = [row["step"] for row in rows if row.get(VAL_ACC_FLEX) is not None]
    if len(validated) != len(set(validated)):
        raise SystemExit(f"{run_dir}: more than one validation row for a step: {sorted(s for s in set(validated) if validated.count(s) > 1)}")
    return rows or None


def load_run(run_dir: Path, problems: pd.DataFrame | None = None, told: list[str] | None = None) -> pd.DataFrame | None:
    """A run's rows. With `problems` (the run's part of the re-grade table, or an empty one),
    the validation rows get val_acc_flex, val_acc_flex_v1 and val_text_source; without it
    they are as the run logged them."""
    rows = run_rows(run_dir)
    if rows is None:
        return None
    if problems is not None:
        notes = apply_regrade(rows, run_dir, problems)
        if told is not None:
            told.extend(notes)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default_raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")) / "raw"
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "summary.parquet")
    parser.add_argument("--problems", type=Path, default=None, help="the re-grade table (default: validation_problems.parquet beside --out)")
    args = parser.parse_args()

    problems_path = args.problems or args.out.with_name("validation_problems.parquet")
    problems = pd.read_parquet(problems_path) if problems_path.exists() else pd.DataFrame(columns=regrade.PROBLEM_COLUMNS)
    by_run = {run_id: part for run_id, part in problems.groupby("run_id")}
    told: list[str] = []
    frames = [f for d in sorted(args.raw_dir.glob("*/")) if (f := load_run(d, by_run.get(d.name, problems.iloc[:0]), told)) is not None]
    if not frames:
        print(f"no runs with {METRICS_FILE} and run_meta.json under {args.raw_dir}")
        return 1
    fresh = pd.concat(frames, ignore_index=True)
    rebuilt = sorted(fresh["run_id"].unique())

    kept = []
    if args.out.exists():
        old = pd.read_parquet(args.out)
        old = old[~old["run_id"].isin(rebuilt)]
        if len(old) and VAL_ACC_FLEX_V1 not in old.columns:
            # A file from before D-056: its val_acc_flex is the first extractor's value.
            old = old.assign(**{VAL_ACC_FLEX_V1: old[VAL_ACC_FLEX], VAL_ACC_FLEX: float("nan"), VAL_TEXT_SOURCE: None, VAL_TRUNCATED_FRAC: float("nan")})
        if len(old):
            kept = sorted(old["run_id"].unique())
            fresh = pd.concat([old, fresh], ignore_index=True)

    metric_columns = sorted(c for c in fresh.columns if c not in META_COLUMNS + ["step", "kind"])
    fresh = fresh[META_COLUMNS[:1] + ["step", "kind"] + META_COLUMNS[1:] + metric_columns]
    fresh = fresh.sort_values(INDEX_COLUMNS).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(fresh)} rows, {len(metric_columns)} metric columns")
    validated = fresh[fresh[VAL_ACC_FLEX_V1].notna()] if VAL_ACC_FLEX_V1 in fresh.columns else fresh.iloc[:0]
    if len(validated):
        print(f"  validation rows: {len(validated)}; with the fixed flex: {int(validated[VAL_ACC_FLEX].notna().sum())}")
    for line in told:
        print(f"  {line}")
    print(f"  rebuilt from raw: {rebuilt}")
    if kept:
        print(f"  kept from the existing file: {kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
