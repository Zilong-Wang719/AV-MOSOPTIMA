"""Generate the main cross-method synthetic benchmark table.

The broader experiment runner produces many stress-test CSVs. This script keeps
the paper's main horizontal comparison separate so the table is easy to rerun
and audit.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from avmo_experiments import (
    AlgoConfig,
    TrialResult,
    certificates,
    dominates,
    draw_rewards,
    fixed_radius,
    intervals,
    pareto_regret_by_arm,
    pareto_set,
    run_replicates,
    run_trial,
    summarize,
    synthetic_means,
    update_by_arm,
    write_csv,
)


def read_means(path: Path) -> np.ndarray:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        objectives = [name for name in (reader.fieldnames or []) if name != "arm_id"]
        rows = sorted(reader, key=lambda row: int(row["arm_id"]))
    return np.array([[float(row[obj]) for obj in objectives] for row in rows], dtype=float)


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def fixed_horizon_trial(
    rng: np.random.Generator,
    means: np.ndarray,
    g: np.ndarray,
    method: str,
    alpha_divisor: float,
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> TrialResult:
    k, d = means.shape
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    true_set = pareto_set(means, g)
    regret_by_arm = pareto_regret_by_arm(means, true_set)
    total_regret = 0.0
    bad_exposure = 0
    total_samples = 0

    for _batch in range(max_batches):
        arms = rng.choice(k, size=batch_size)
        rewards = draw_rewards(rng, means, arms, reward_model, sigma=sigma)
        update_by_arm(k, d, arms, rewards, counts, sums)
        total_regret += float(regret_by_arm[arms].sum())
        bad_exposure += int(sum(arm not in true_set for arm in arms))
        total_samples += batch_size

    empirical = np.divide(sums, np.maximum(counts[:, None], 1), out=np.zeros_like(sums), where=counts[:, None] > 0)
    rad = fixed_radius(counts.astype(float), alpha=delta / alpha_divisor, scale=1.0)
    lower = np.clip(empirical - rad[:, None], 0.0, 1.0)
    upper = np.clip(empirical + rad[:, None], 0.0, 1.0)
    dom, nodom = certificates(lower, upper, g)
    dominated = dom.any(axis=0)
    returned_set = tuple(np.where(~dominated)[0].tolist())
    false_certificate = False
    for i, j in zip(*np.where(dom)):
        if i != j and not dominates(means[i], means[j], g):
            false_certificate = True
            break
    false_suspension = any(j in true_set for j in np.where(dominated)[0])
    return TrialResult(
        method=method,
        returned_set=returned_set,
        true_set=true_set,
        stopped=True,
        total_samples=total_samples,
        false_suspension=false_suspension,
        false_launch=returned_set != true_set,
        false_certificate=false_certificate,
        bad_arm_exposure=bad_exposure / max(1, total_samples),
        pareto_regret=total_regret / max(1, total_samples),
        active_pair_final=int((~(dom | nodom)).sum() - k),
    )


def run_fixed_horizon(
    seed: int,
    runs: int,
    method: str,
    alpha_divisor: float,
    means: np.ndarray,
    g: np.ndarray,
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> Dict[str, float]:
    root = np.random.default_rng(seed)
    results: List[TrialResult] = []
    started = time.perf_counter()
    for _ in range(runs):
        rng = np.random.default_rng(int(root.integers(0, 2**32 - 1)))
        results.append(
            fixed_horizon_trial(
                rng,
                means,
                g,
                method,
                alpha_divisor,
                reward_model,
                delta,
                max_batches,
                batch_size,
                sigma,
            )
        )
    row = summarize(results)
    row["method"] = method
    row["runtime_ms"] = (time.perf_counter() - started) * 1000.0
    return row


def run_sequential(
    seed: int,
    runs: int,
    cfg: AlgoConfig,
    means: np.ndarray,
    g: np.ndarray,
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> Dict[str, float]:
    return run_replicates(
        seed,
        runs,
        cfg,
        lambda: (lambda _t: means, means, g),
        reward_model,
        delta,
        max_batches,
        batch_size,
        sigma=sigma,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=160)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--gap", type=float, default=0.18)
    parser.add_argument("--reward-model", default="beta")
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--means", type=Path, default=None)
    parser.add_argument("--mde", type=float, default=0.03)
    args = parser.parse_args()

    if args.means is None:
        k, d, pareto_size = 12, 5, 3
        means = synthetic_means(k, d, pareto_size=pareto_size, gap=args.gap, base=0.52)
    else:
        means = read_means(args.means)
        k, d = means.shape
    g = np.full(d, args.mde)
    delta = 0.05
    reward_model = args.reward_model
    sigma = args.sigma

    rows: List[Dict[str, float]] = []
    rows.append(
        run_fixed_horizon(
            args.seed,
            args.runs,
            "A/B-Bonferroni",
            k * (k - 1) * d,
            means,
            g,
            reward_model,
            delta,
            args.max_batches,
            args.batch_size,
            sigma,
        )
    )
    rows.append(
        run_fixed_horizon(
            args.seed + 11,
            args.runs,
            "A/B-Holm",
            k * d,
            means,
            g,
            reward_model,
            delta,
            args.max_batches,
            args.batch_size,
            sigma,
        )
    )
    configs = [
        AlgoConfig("PSI", interval="pairwise", warmup_batches=0, confirmation_batches=2),
        AlgoConfig("Pareto-UCB", interval="naive", warmup_batches=0, confirmation_batches=2, uncertainty_allocation=True, radius_scale=0.25),
        AlgoConfig("SPRT-MO-SOPTIMA", interval="naive", warmup_batches=0, confirmation_batches=1, radius_scale=0.04),
        AlgoConfig("AV-Hoeffding", interval="cs", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
        AlgoConfig("AV-EB", interval="eb", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
        AlgoConfig("AV-EB-Delayed", interval="eb", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    for idx, cfg in enumerate(configs):
        rows.append(
            run_sequential(
                args.seed + 100 + idx,
                args.runs,
                cfg,
                means,
                g,
                reward_model,
                delta,
                args.max_batches,
                args.batch_size,
                sigma,
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "main_synthetic_benchmark.csv"
    write_csv(out_csv, rows)
    latex_lines = []
    for row in rows:
        latex_lines.append(
            f"{row['method']} & {pct(row['power'])} & {pct(row['precision'])} & "
            f"{pct(row['recall'])} & {row['avg_samples']:.0f} & "
            f"{pct(row['false_suspension'])} & {pct(row['fwer'])} & {row['pareto_regret']:.3f} & "
            f"{row['runtime_ms']:.0f} ms \\\\"
        )
    (args.out_dir / "table_main_synthetic_rows.tex").write_text("\n".join(latex_lines) + "\n")
    print(f"Wrote {out_csv}")
    print("\n".join(latex_lines))


if __name__ == "__main__":
    main()
