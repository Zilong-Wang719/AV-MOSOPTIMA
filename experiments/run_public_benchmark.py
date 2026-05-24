"""Run AV-MO-SOPTIMA on a public-data arm-objective table.

The input is a compact CSV produced by `public_preprocessors.py`, with columns
`arm_id,<objective_1>,...,<objective_D>`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from avmo_experiments import AlgoConfig, pareto_set, run_replicates, write_csv


def read_means(path: Path) -> tuple[np.ndarray, list[str]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "arm_id" not in reader.fieldnames:
            raise ValueError("Expected columns: arm_id,<objective_1>,...,<objective_D>")
        objectives = [col for col in reader.fieldnames if col != "arm_id"]
        rows = sorted(reader, key=lambda row: int(row["arm_id"]))
    means = np.array([[float(row[obj]) for obj in objectives] for row in rows], dtype=float)
    return means, objectives


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="KuaiRec")
    parser.add_argument("--means", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("Result/public"))
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--mde", type=float, default=0.02)
    args = parser.parse_args()

    means, objectives = read_means(args.means)
    g = np.full(means.shape[1], args.mde)
    cfg = AlgoConfig(
        "AV-MO-SOPTIMA",
        interval="cs",
        warmup_batches=5,
        confirmation_batches=3,
        uncertainty_allocation=True,
    )
    summary = run_replicates(
        args.seed,
        args.runs,
        cfg,
        lambda: (lambda _t: means, means, g),
        "beta",
        0.05,
        args.max_batches,
        args.batch_size,
        sigma=0.12,
    )
    true_set = pareto_set(means, g)
    row: Dict[str, object] = {
        "dataset": args.dataset,
        "arms": means.shape[0],
        "objectives": len(objectives),
        "objective_names": ";".join(objectives),
        "true_pareto_size": len(true_set),
        "true_pareto_arms": ";".join(str(i) for i in true_set),
        "power": summary["power"],
        "precision": summary["precision"],
        "recall": summary["recall"],
        "false_elim": summary["false_suspension"],
        "sample_size": summary["avg_samples"],
        "stop_rate": summary["stop_rate"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / f"{args.dataset.lower()}_avmo_result.csv"
    write_csv(out_csv, [row])
    row_tex = (
        f"{args.dataset} & {means.shape[0]} & {means.shape[1]} & {len(true_set)} & "
        f"{pct(summary['power'])} & {pct(summary['precision'])} & {pct(summary['recall'])} & "
        f"{summary['avg_samples']:.0f} & {pct(summary['false_suspension'])} & {pct(summary['stop_rate'])} \\\\\n"
    )
    (args.out_dir / f"{args.dataset.lower()}_avmo_row.tex").write_text(row_tex)
    print(f"Wrote {out_csv}")
    print(row_tex, end="")


if __name__ == "__main__":
    main()
