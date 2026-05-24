"""Run a strength sweep for transient non-stationarity stress tests."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from avmo_experiments import AlgoConfig, run_replicates, synthetic_means, write_csv


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def stress_factory(kind: str, strength: float, horizon: int):
    base = synthetic_means(k=4, d=3, pareto_size=2, gap=0.18, base=0.50)

    def means_at(batch: int) -> np.ndarray:
        means = base.copy()
        phase = batch / max(1, horizon)
        if kind == "novelty":
            means[2] += strength * math.exp(-8.0 * phase)
        elif kind == "delayed":
            means[1] -= strength * max(0.0, 1.0 - 3.0 * phase)
        elif kind == "drift":
            means[0] -= 0.5 * strength * phase
            means[1] += 0.35 * strength * phase
        else:
            raise ValueError(f"Unknown stress kind: {kind}")
        return np.clip(means, 0.02, 0.98)

    return means_at, base, np.full(3, 0.03)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=120)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260512)
    args = parser.parse_args()

    configs = [
        AlgoConfig("SPRT", interval="naive", warmup_batches=0, confirmation_batches=1, radius_scale=0.12),
        AlgoConfig("AV", interval="cs", warmup_batches=0, confirmation_batches=1),
        AlgoConfig("Delayed", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    labels = {"novelty": "Novelty boost", "delayed": "Delayed effect", "drift": "Piecewise drift"}
    rows: List[Dict[str, float]] = []
    for env_idx, kind in enumerate(["novelty", "delayed", "drift"]):
        for strength in [0.02, 0.05, 0.10, 0.20]:
            row: Dict[str, float] = {"environment": labels[kind], "strength": strength}
            for cfg_idx, cfg in enumerate(configs):
                summary = run_replicates(
                    args.seed + 1000 * env_idx + int(strength * 1000) + cfg_idx,
                    args.runs,
                    cfg,
                    lambda kind=kind, strength=strength: stress_factory(kind, strength, args.max_batches),
                    "gaussian",
                    0.05,
                    args.max_batches,
                    args.batch_size,
                    sigma=0.10,
                )
                key = cfg.name.lower()
                row[f"{key}_wrong_elim"] = summary["false_suspension"]
                row[f"{key}_power"] = summary["power"]
                row[f"{key}_samples"] = summary["avg_samples"]
            rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "nonstationarity_sweep.csv"
    write_csv(out_csv, rows)
    lines = []
    for row in rows:
        lines.append(
            f"{row['environment']} & {row['strength']:.2f} & {pct(row['sprt_wrong_elim'])} & "
            f"{pct(row['av_wrong_elim'])} & {pct(row['delayed_wrong_elim'])} & "
            f"{row['delayed_samples']:.0f} \\\\"
        )
    (args.out_dir / "table_nonstationarity_sweep_rows.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_csv}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
