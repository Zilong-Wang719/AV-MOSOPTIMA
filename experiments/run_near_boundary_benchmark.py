"""Run a near-boundary benchmark for the AV-MO-SOPTIMA paper.

The separated synthetic benchmark is intentionally easy and often saturates at
100% power. This script creates dominated arms whose decisive dominance margin
is only slightly above the vector MDE, producing a harder power curve.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from avmo_experiments import AlgoConfig, run_replicates, write_csv
from run_main_synthetic_benchmark import run_fixed_horizon


def near_boundary_means(
    k: int,
    d: int,
    pareto_size: int,
    g: np.ndarray,
    eta_ratio: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    means = np.zeros((k, d), dtype=float)

    if d == 2:
        grid = np.linspace(0.0, 1.0, pareto_size)
        for idx, x in enumerate(grid):
            means[idx] = np.array([0.30 + 0.35 * x, 0.65 - 0.35 * x])
    else:
        for idx in range(pareto_size):
            v = np.full(d, 0.45)
            v[idx % d] = 0.66
            v[(idx + 1) % d] = 0.58
            v[(idx + 2) % d] = 0.50
            means[idx] = v

    eta = eta_ratio * float(np.mean(g))
    for arm in range(pareto_size, k):
        parent = arm % pareto_size
        # Each dominated arm is just beyond the vector-MDE boundary. This keeps
        # the instance hard without making no-worse certification impossible.
        loss = g + eta
        means[arm] = means[parent] - loss

    return np.clip(means, 0.02, 0.98)


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def run_margin(
    eta_ratio: float,
    runs: int,
    seed: int,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> List[Dict[str, float]]:
    k, d, s = 20, 5, 4
    g = np.full(d, 0.05)
    means = near_boundary_means(k, d, s, g, eta_ratio, seed)
    delta = 0.05
    reward_model = "gaussian"

    rows: List[Dict[str, float]] = []
    rows.append(
        run_fixed_horizon(
            seed + 1,
            runs,
            "A/B-Bonferroni",
            k * (k - 1) * d,
            means,
            g,
            reward_model,
            delta,
            max_batches,
            batch_size,
            sigma,
        )
    )
    rows.append(
        run_fixed_horizon(
            seed + 2,
            runs,
            "A/B-Holm",
            k * d,
            means,
            g,
            reward_model,
            delta,
            max_batches,
            batch_size,
            sigma,
        )
    )

    configs = [
        AlgoConfig("PSI", interval="pairwise", warmup_batches=0, confirmation_batches=2),
        AlgoConfig("Pareto-UCB", interval="naive", warmup_batches=0, confirmation_batches=2, uncertainty_allocation=True, radius_scale=0.25),
        AlgoConfig("AV-Hoeffding", interval="cs", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
        AlgoConfig("AV-EB", interval="eb", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
    ]
    for idx, cfg in enumerate(configs):
        rows.append(
            run_replicates(
                seed + 100 + idx,
                runs,
                cfg,
                lambda means=means, g=g: (lambda _t: means, means, g),
                reward_model,
                delta,
                max_batches,
                batch_size,
                sigma=sigma,
            )
        )

    for row in rows:
        row["eta_ratio"] = eta_ratio
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--sigma", type=float, default=0.05)
    args = parser.parse_args()

    rows: List[Dict[str, float]] = []
    for idx, eta_ratio in enumerate([0.85, 0.90, 0.925, 0.95, 1.00]):
        rows.extend(
            run_margin(
                eta_ratio,
                args.runs,
                args.seed + idx * 1000,
                args.max_batches,
                args.batch_size,
                args.sigma,
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "near_boundary_benchmark.csv", rows)

    margins = [0.85, 0.90, 0.925, 0.95, 1.00]
    by_margin = {eta: [r for r in rows if r["eta_ratio"] == eta] for eta in margins}
    methods = ["A/B-Bonferroni", "PSI", "Pareto-UCB", "AV-Hoeffding", "AV-EB"]
    lines = []
    for eta, eta_rows in by_margin.items():
        lookup = {r["method"]: r for r in eta_rows}
        cells = [f"{eta:.2f}"]
        for method in methods:
            cells.append(pct(lookup[method]["power"]))
        cells.append(f"{lookup['AV-EB']['avg_samples']:.0f}")
        cells.append(pct(lookup["AV-EB"]["fwer"]))
        lines.append(" & ".join(cells) + r" \\")
    (args.out_dir / "table_near_boundary_rows.tex").write_text("\n".join(lines) + "\n")

    detail_methods = ["A/B-Holm", "PSI", "Pareto-UCB", "AV-Hoeffding", "AV-EB"]
    detail_margins = [0.85, 0.90, 1.00]
    detail_lines = []
    for eta in detail_margins:
        lookup = {r["method"]: r for r in by_margin[eta]}
        for method in detail_methods:
            row = lookup[method]
            detail_lines.append(
                f"{eta:.2f} & {method} & {pct(row['power'])} & {pct(row['stop_rate'])} & "
                f"{pct(row['power'])} & {row['returned_size']:.1f} & {pct(row['false_include'])} & "
                f"{row['over_retain']:.1f} & {pct(row['fwer'])} & {pct(row['false_suspension'])} & "
                f"{row['avg_samples']:.0f} \\\\"
            )
    (args.out_dir / "table_near_boundary_detail_rows.tex").write_text("\n".join(detail_lines) + "\n")


if __name__ == "__main__":
    main()
