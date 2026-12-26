#!/usr/bin/env python
"""Build results/evals.parquet from the P8 evaluation records, and the table of final accuracy.

    python scripts/build_evals.py            # rebuild results/evals.parquet, print coverage and the table
    python scripts/build_evals.py --table    # only print the table from the file as it is

The only writer of results/evals.parquet (as scripts/build_summary.py is of the summary).
It reads every record results/raw/<run_id>/evals/step_<N>/eval.json under RESULTS_DIR that
was made under the present configs/eval.yaml and is not a smoke test, and writes one row
per checkpoint, test set and decoding mode. The records are written on the Modal Volume
(scripts/eval_ckpt.py) and copied here by `scripts/modal_sync.py --evals`, which then
runs this script. Rows already in the file for checkpoints whose records are not on this
machine are kept; a record always replaces the rows of its own checkpoint. Rows made
under another configs/eval.yaml are dropped.

The table: for each model scale, condition, test set and mode, the mean and the standard
deviation (n - 1) over seeds of the accuracy at each run's last checkpoint. The score is
`acc_flex`, the study's primary metric (D-023); --metric acc_strict gives the other.
A run the stop rule ended is in the table at its last checkpoint, and the table says at
which steps the seeds were read. Written to results/tables/evals_final.md.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mismatch_rl import evalplan  # noqa: E402

OUT = REPO_ROOT / "results" / "evals.parquet"
TABLE = REPO_ROOT / "results" / "tables" / "evals_final.md"
KEY = ["run_id", "step", "dataset", "mode"]
COLUMNS = [
    *KEY, "final", "last_checkpoint_step", "problems", "samples", "responses", "acc_flex", "acc_strict", "acc_flex_v1",
    "truncated_frac", "response_tokens_mean", "group", "condition", "model", "scale", "seed", "total_steps", "config_hash",
    "max_tokens", "flex_version", "spec_version", "spec_hash", "engine", "engine_dtype", "engine_version", "torch_version",
    "transformers_version", "verl_version", "math_verify_version", "gpu", "platform", "git_commit", "git_dirty",
    "evaluated_utc",
]  # fmt: skip


def group_of(run_id: str) -> str:
    """The run's place in the grid, from its id: "c1" for q15b__c1__s0, "c1h100" for q05b__c1h100__s2."""
    parts = run_id.split("__")
    return parts[1] if len(parts) == 3 else run_id


def record_rows(record: dict) -> list[dict]:
    run, versions, git = record["run"], record["library_versions"], record.get("git") or {}
    shared = {
        "run_id": record["run_id"], "step": int(record["step"]), "final": bool(record["final"]),
        "last_checkpoint_step": record["last_checkpoint_step"], "group": group_of(record["run_id"]),
        "condition": run["condition"], "model": run["model"], "scale": str(run["scale"]), "seed": int(run["seed"]),
        "total_steps": int(run["total_steps"]), "config_hash": run["config_hash"], "max_tokens": int(record["max_tokens"]),
        "flex_version": record.get("flex_version"),
        "spec_version": int(record["spec_version"]), "spec_hash": record["spec_hash"],
        "engine": record["engine"]["name"], "engine_dtype": record["engine"]["dtype"], "engine_version": record["engine"]["version"],
        "torch_version": versions.get("torch"), "transformers_version": versions.get("transformers"),
        "verl_version": versions.get("verl"), "math_verify_version": versions.get("math-verify"),
        "gpu": record["gpu"][0]["name"] if record.get("gpu") else None,
        "platform": (record.get("platform") or {}).get("name"),
        "git_commit": git.get("commit"), "git_dirty": git.get("dirty"), "evaluated_utc": record["finished_utc"],
    }  # fmt: skip
    return [{**shared, **{k: r[k] for k in ("dataset", "mode", "problems", "samples", "responses", "acc_flex", "acc_strict", "acc_flex_v1", "truncated_frac", "response_tokens_mean")}} for r in record["results"]]


def build(raw_dir: Path, spec: dict, existing: list[dict]) -> tuple[list[dict], list[str]]:
    """The table's rows and notes on what was left out."""
    current, notes, rows = evalplan.spec_hash(spec), [], []
    covered: set[tuple[str, int]] = set()
    for record in evalplan.records(raw_dir):
        if problem := evalplan.record_problem(record, spec):
            if not record.get("smoke"):
                notes.append(f"{record['run_id']} step {record['step']}: record left out ({problem})")
            continue
        rows += record_rows(record)
        covered.add((record["run_id"], int(record["step"])))
    kept = [r for r in existing if r.get("spec_hash") == current and (r["run_id"], int(r["step"])) not in covered]
    if dropped := len([r for r in existing if r.get("spec_hash") != current]):
        notes.append(f"{dropped} rows of the old table were made under another configs/eval.yaml and are dropped")
    if kept:
        notes.append(f"{len(kept)} rows kept from the old table (their records are not on this machine)")
    rows = sorted(rows + kept, key=lambda r: tuple(r[k] for k in KEY))
    return rows, notes


def final_table(rows: list[dict], metric: str = "acc_flex") -> list[dict]:
    """Mean and standard deviation over seeds of `metric` at each run's last checkpoint."""
    final = [r for r in rows if r["final"]]
    cells: dict[tuple, list[dict]] = {}
    for r in final:
        cells.setdefault((r["scale"], r["group"], r["dataset"], r["mode"]), []).append(r)
    table = []
    for (scale, group, dataset, mode), cell in sorted(cells.items()):
        values = [r[metric] for r in sorted(cell, key=lambda r: r["seed"])]
        table.append({
            "scale": scale, "group": group, "condition": cell[0]["condition"], "dataset": dataset, "mode": mode, "seeds": len(values),
            "mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else float("nan"),
            "steps": sorted({int(r["step"]) for r in cell}),
        })  # fmt: skip
    return table


def table_markdown(table: list[dict], metric: str, datasets: list[str], modes: list[str]) -> str:
    """One line per scale and condition; one column per test set and mode: mean ± std (seeds)."""
    lines = [
        f"Final accuracy ({metric}), mean ± standard deviation over seeds, at each run's last checkpoint.",
        "Every checkpoint evaluated in vLLM BF16 on one GPU (configs/eval.yaml). Not the pre-registered analysis.",
        "",
        "| scale | condition | seeds | last checkpoint | " + " | ".join(f"{d} {m}" for d in datasets for m in modes) + " |",
        "|---|---|---|---|" + "---|" * (len(datasets) * len(modes)),
    ]
    for scale, group in sorted({(t["scale"], t["group"]) for t in table}):
        mine = {(t["dataset"], t["mode"]): t for t in table if (t["scale"], t["group"]) == (scale, group)}
        any_cell = next(iter(mine.values()))
        steps = sorted({s for t in mine.values() for s in t["steps"]})
        seeds = sorted({t["seeds"] for t in mine.values()})
        cells = []
        for d in datasets:
            for m in modes:
                t = mine.get((d, m))
                cells.append("" if t is None else f"{t['mean']:.3f} ± {t['std']:.3f}" if t["seeds"] > 1 else f"{t['mean']:.3f}")
        label = group if group == str(any_cell["condition"]).lower() else f"{group} ({any_cell['condition']})"
        lines.append(f"| {scale} | {label} | {'/'.join(map(str, seeds))} | step {', '.join(map(str, steps))} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def coverage(rows: list[dict], spec: dict) -> str:
    done = evalplan.done_in_table(rows, spec)
    runs = {run_id for run_id, _ in done}
    grid = [r["run_id"] for r in evalplan.grid_runs()]
    missing = [r for r in grid if r not in runs]
    without_final = [r for r in grid if r in runs and not any(row["final"] for row in rows if row["run_id"] == r)]
    text = f"{len(done)} checkpoints of {len(runs)} runs; {len(grid)} grid runs"
    if missing:
        text += f"; no evaluation yet: {missing}"
    if without_final:
        text += f"; last checkpoint not evaluated yet: {without_final}"
    # One engine for every condition includes its hardware and software (D-081, D-082).
    # Modal's A100-80GB is one of two cards of the same GPU (SXM4 or PCIe): named, not warned of.
    gpus = sorted({str(r.get("gpu")) for r in rows})
    text += f"; GPU: {', '.join(gpus)}"
    if any("A100" not in g or "80" not in g for g in gpus):
        text += " (WARNING: not all on an A100 80GB)"
    if len(versions := sorted({str(r.get("engine_version")) for r in rows})) > 1:
        text += f"; WARNING: the rows were evaluated with different vLLM versions: {versions}"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", action="store_true", help="do not rebuild; print the table from results/evals.parquet as it is")
    parser.add_argument("--metric", default="acc_flex", choices=["acc_flex", "acc_strict", "acc_flex_v1"])
    args = parser.parse_args()

    import pandas as pd

    spec = evalplan.load_spec()
    existing = pd.read_parquet(OUT).to_dict("records") if OUT.exists() else []
    if args.table:
        rows = existing
    else:
        raw = Path(os.environ.get("RESULTS_DIR", REPO_ROOT / "results")).resolve() / "raw"
        rows, notes = build(raw, spec, existing)
        for note in notes:
            print(f"  note: {note}")
        if not rows:
            print(f"no evaluation records under {raw} and no rows in {OUT}: nothing written")
            return 1
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=COLUMNS).to_parquet(OUT, index=False)
        print(f"wrote {OUT}: {len(rows)} rows")
    if not rows:
        print(f"{OUT} does not exist or is empty")
        return 1
    print(f"  covers {coverage(rows, spec)}")
    text = table_markdown(final_table(rows, args.metric), args.metric, list(spec["datasets"]), list(spec["modes"]))
    print(text)
    if not args.table and args.metric == "acc_flex":
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(text)
        print(f"wrote {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
