"""Near-null optional-stopping benchmark for fixed-horizon peeking.

This script isolates the inferential issue behind repeated monitoring. All
arms have the same mean, so every arm belongs to the vector-MDE Pareto set.
Fixed-horizon normal intervals are either evaluated once at the final horizon
or repeatedly after every batch without alpha spending over looks.
"""

from __future__ import annotations

import argparse
import statistics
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
    pareto_set,
    run_replicates,
    update_by_arm,
    update_squares_by_arm,
    write_csv,
)


NORMAL = statistics.NormalDist()


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def normal_intervals(sums: np.ndarray, sumsq: np.ndarray, counts: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    means = np.divide(sums, np.maximum(counts[:, None], 1), out=np.zeros_like(sums), where=counts[:, None] > 0)
    var = (sumsq - counts[:, None] * np.square(means)) / np.maximum(counts[:, None] - 1, 1)
    var = np.clip(var, 1e-6, 0.25)
    z = NORMAL.inv_cdf(1.0 - alpha / 2.0)
    rad = z * np.sqrt(var / np.maximum(counts[:, None], 1))
    rad[counts <= 1] = 1.0
    return np.clip(means - rad, 0.0, 1.0), np.clip(means + rad, 0.0, 1.0)


def peeking_trial(
    rng: np.random.Generator,
    method: str,
    means: np.ndarray,
    g: np.ndarray,
    alpha_divisor: float,
    repeated: bool,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> TrialResult:
    k, d = means.shape
    true_set = pareto_set(means, g)
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    sumsq = np.zeros((k, d), dtype=float)
    total_samples = 0
    stopped = False
    false_certificate = False
    false_suspension = False
    returned_set = true_set
    active_pair_final = k * (k - 1)

    for batch in range(1, max_batches + 1):
        arms = rng.choice(k, size=batch_size)
        rewards = draw_rewards(rng, means, arms, "gaussian", sigma=sigma)
        update_by_arm(k, d, arms, rewards, counts, sums)
        update_squares_by_arm(k, arms, rewards, sumsq)
        total_samples += batch_size

        if repeated or batch == max_batches:
            lower, upper = normal_intervals(sums, sumsq, counts, alpha=0.05 / alpha_divisor)
            dom, nodom = certificates(lower, upper, g)
            active_pair_final = int((~(dom | nodom)).sum() - k)
            if dom.any():
                stopped = True
                dominated = dom.any(axis=0)
                returned_set = tuple(np.where(~dominated)[0].tolist())
                false_suspension = any(j in true_set for j in np.where(dominated)[0])
                false_certificate = any(
                    i != j and not dominates(means[i], means[j], g)
                    for i, j in zip(*np.where(dom))
                )
                break

    return TrialResult(
        method=method,
        returned_set=returned_set,
        true_set=true_set,
        stopped=stopped,
        total_samples=total_samples,
        false_suspension=false_suspension,
        false_launch=returned_set != true_set,
        false_certificate=false_certificate,
        bad_arm_exposure=0.0,
        pareto_regret=0.0,
        active_pair_final=active_pair_final,
    )


def summarize_trials(results: List[TrialResult], runtime_ms: float) -> Dict[str, float]:
    n = len(results)
    return {
        "method": results[0].method,
        "runs": n,
        "fwer": float(np.mean([r.false_certificate for r in results])),
        "false_suspension": float(np.mean([r.false_suspension for r in results])),
        "stop_rate": float(np.mean([r.stopped for r in results])),
        "avg_samples": float(np.mean([r.total_samples for r in results])),
        "runtime_ms": runtime_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=800)
    parser.add_argument("--max-batches", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260513)
    args = parser.parse_args()

    k, d = 8, 1
    means = np.full((k, d), 0.50)
    g = np.full(d, 0.005)
    sigma = 0.30
    root = np.random.default_rng(args.seed)
    rows: List[Dict[str, float]] = []

    peeking_methods = [
        ("Final-only nominal z-test", 1.0, False),
        ("Repeated nominal z-test", 1.0, True),
        ("Repeated Bonferroni z-test", float(k * (k - 1) * d), True),
        ("PSI-final pairwise test", float(k * (k - 1) * d), False),
        ("PSI-peeking pairwise test", float(k * (k - 1) * d), True),
        ("PSI-nominal peeking test", 1.0, True),
    ]
    for method, alpha_divisor, repeated in peeking_methods:
        started = time.perf_counter()
        results = []
        for _ in range(args.runs):
            rng = np.random.default_rng(int(root.integers(0, 2**32 - 1)))
            results.append(peeking_trial(rng, method, means, g, alpha_divisor, repeated, args.max_batches, args.batch_size, sigma))
        rows.append(summarize_trials(results, (time.perf_counter() - started) * 1000.0))

    for idx, cfg in enumerate(
        [
            AlgoConfig("AV-Hoeffding", interval="cs", warmup_batches=3, confirmation_batches=2),
            AlgoConfig("AV-EB", interval="eb", warmup_batches=3, confirmation_batches=2),
        ]
    ):
        row = run_replicates(
            args.seed + 100 + idx,
            args.runs,
            cfg,
            lambda: (lambda _t: means, means, g),
            "gaussian",
            0.05,
            args.max_batches,
            args.batch_size,
            sigma=sigma,
        )
        rows.append(
            {
                "method": cfg.name,
                "runs": args.runs,
                "fwer": row["fwer"],
                "false_suspension": row["false_suspension"],
                "stop_rate": row["stop_rate"],
                "avg_samples": row["avg_samples"],
                "runtime_ms": row["runtime_ms"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "peeking_benchmark.csv", rows)
    lines = [
        f"{row['method']} & {pct(row['fwer'])} & {pct(row['false_suspension'])} & "
        f"{pct(row['stop_rate'])} & {row['avg_samples']:.0f} \\\\"
        for row in rows
    ]
    (args.out_dir / "table_peeking_rows.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
