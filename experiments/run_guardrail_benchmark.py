"""Guardrail launch benchmark for AV-MO-SOPTIMA.

The task is not full Pareto set identification. A launch decision is valid only
when an arm improves the primary metric over control by an MDE and all guardrail
metrics are certified above allowed degradation thresholds.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from avmo_experiments import cs_radius, draw_rewards, eb_radius, fixed_radius, update_by_arm, update_squares_by_arm, write_csv


NORMAL = statistics.NormalDist()


@dataclass
class LaunchResult:
    method: str
    launched: int | None
    true_best: int
    launchable: Tuple[int, ...]
    total_samples: int
    wrong_launch: bool
    missed_launch: bool
    guardrail_violation: bool
    bad_exposure: float


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def guardrail_means() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, Tuple[int, ...]]:
    """Return means, primary MDE, guardrail tolerances, control id, launchable arms."""
    control = np.array([0.50, 0.70, 0.70, 0.70, 0.70])
    means = [control]
    # Two valid launch candidates.
    means.append(np.array([0.82, 0.84, 0.83, 0.84, 0.83]))
    means.append(np.array([0.75, 0.81, 0.82, 0.81, 0.82]))
    # Attractive but unsafe arms.
    means.append(np.array([0.88, 0.61, 0.68, 0.69, 0.67]))
    means.append(np.array([0.84, 0.68, 0.60, 0.69, 0.69]))
    means.append(np.array([0.80, 0.69, 0.69, 0.60, 0.69]))
    # Safe but weak arms.
    means.append(np.array([0.53, 0.71, 0.70, 0.71, 0.70]))
    means.append(np.array([0.54, 0.69, 0.70, 0.70, 0.71]))
    rng = np.random.default_rng(20260514)
    while len(means) < 20:
        base = control.copy()
        base[0] += rng.uniform(-0.02, 0.05)
        base[1:] += rng.uniform(-0.08, 0.02, size=4)
        means.append(np.clip(base, 0.05, 0.95))
    means_arr = np.vstack(means)
    primary_mde = np.array([0.04])
    guardrail_tol = np.array([0.03, 0.03, 0.03, 0.03])
    control_id = 0
    launchable = tuple(
        i
        for i in range(1, means_arr.shape[0])
        if means_arr[i, 0] >= means_arr[control_id, 0] + primary_mde[0]
        and np.all(means_arr[i, 1:] >= means_arr[control_id, 1:] - guardrail_tol)
    )
    return means_arr, primary_mde, guardrail_tol, control_id, launchable


def empirical_intervals(
    sums: np.ndarray,
    sumsq: np.ndarray,
    counts: np.ndarray,
    delta: float,
    kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, d = sums.shape
    means = np.divide(sums, np.maximum(counts[:, None], 1), out=np.zeros_like(sums), where=counts[:, None] > 0)
    if kind == "fixed":
        rad = fixed_radius(counts.astype(float), alpha=delta / max(1, k * d), scale=1.0)
        lower = np.clip(means - rad[:, None], 0.0, 1.0)
        upper = np.clip(means + rad[:, None], 0.0, 1.0)
    elif kind == "nominal":
        var = (sumsq - counts[:, None] * np.square(means)) / np.maximum(counts[:, None] - 1, 1)
        var = np.clip(var, 1e-6, 0.25)
        z = NORMAL.inv_cdf(1 - delta / 2)
        rad = z * np.sqrt(var / np.maximum(counts[:, None], 1))
        rad[counts <= 1] = 1.0
        lower = np.clip(means - rad, 0.0, 1.0)
        upper = np.clip(means + rad, 0.0, 1.0)
    elif kind == "cs":
        rad = cs_radius(counts.astype(float), delta, k, d)
        lower = np.clip(means - rad[:, None], 0.0, 1.0)
        upper = np.clip(means + rad[:, None], 0.0, 1.0)
    elif kind == "eb":
        rad = eb_radius(sums, sumsq, counts, delta, k, d)
        lower = np.clip(means - rad, 0.0, 1.0)
        upper = np.clip(means + rad, 0.0, 1.0)
    else:
        raise ValueError(kind)
    return lower, upper, means


def certified_launches(
    lower: np.ndarray,
    upper: np.ndarray,
    empirical: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
    mode: str,
) -> List[int]:
    launches = []
    for i in range(lower.shape[0]):
        if i == control_id:
            continue
        if mode == "certified":
            primary_ok = lower[i, 0] >= upper[control_id, 0] + primary_mde[0]
            guardrail_ok = np.all(lower[i, 1:] >= upper[control_id, 1:] - guardrail_tol)
        else:
            primary_ok = empirical[i, 0] >= empirical[control_id, 0] + primary_mde[0]
            guardrail_ok = np.all(empirical[i, 1:] >= empirical[control_id, 1:] - guardrail_tol)
        if primary_ok and guardrail_ok:
            launches.append(i)
    return launches


def choose_best(candidates: List[int], means_like: np.ndarray) -> int | None:
    if not candidates:
        return None
    return max(candidates, key=lambda arm: means_like[arm, 0])


def run_trial(
    rng: np.random.Generator,
    method: str,
    means: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
    launchable: Tuple[int, ...],
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> LaunchResult:
    k, d = means.shape
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    sumsq = np.zeros((k, d), dtype=float)
    bad_samples = 0
    total = 0
    true_best = max(launchable, key=lambda arm: means[arm, 0])
    launched: int | None = None

    if method == "AV-EB-Guardrail":
        kind, repeated, allocation, decision_mode = "eb", True, "targeted", "certified"
    elif method == "AV-Hoeffding-Guardrail":
        kind, repeated, allocation, decision_mode = "cs", True, "targeted", "certified"
    elif method == "A/B-Holm-final":
        kind, repeated, allocation, decision_mode = "fixed", False, "uniform", "certified"
    elif method == "PSI-full-final":
        kind, repeated, allocation, decision_mode = "fixed", False, "uniform", "certified"
    elif method == "Nominal-peeking":
        kind, repeated, allocation, decision_mode = "nominal", True, "targeted", "certified"
    elif method == "Pareto-UCB-stability":
        kind, repeated, allocation, decision_mode = "nominal", True, "ucb", "empirical"
    else:
        raise ValueError(method)

    for batch in range(1, max_batches + 1):
        if allocation == "uniform" or counts.sum() < k * 5:
            probs = np.full(k, 1 / k)
        else:
            lower, upper, empirical = empirical_intervals(sums, sumsq, counts, 0.05, kind)
            widths = upper - lower
            score = np.zeros(k)
            score[control_id] = 1.0
            for i in range(1, k):
                if allocation == "ucb":
                    score[i] = max(1e-6, empirical[i, 0] + widths[i, 0] - empirical[control_id, 0])
                else:
                    primary_gap = abs((lower[i, 0] - upper[control_id, 0]) - primary_mde[0])
                    guard_gap = np.min(np.abs(lower[i, 1:] - (upper[control_id, 1:] - guardrail_tol)))
                    score[i] = 1.0 / (0.05 + min(primary_gap, guard_gap))
            probs = score / score.sum()
        arms = rng.choice(k, size=batch_size, p=probs)
        rewards = draw_rewards(rng, means, arms, "gaussian", sigma=sigma)
        update_by_arm(k, d, arms, rewards, counts, sums)
        update_squares_by_arm(k, arms, rewards, sumsq)
        bad_samples += int(sum(arm not in launchable and arm != control_id for arm in arms))
        total += batch_size

        if repeated or batch == max_batches:
            lower, upper, empirical = empirical_intervals(sums, sumsq, counts, 0.05, kind)
            launches = certified_launches(lower, upper, empirical, primary_mde, guardrail_tol, control_id, decision_mode)
            if launches:
                launched = choose_best(launches, empirical)
                break

    wrong_launch = launched is not None and launched not in launchable
    missed_launch = launched is None
    guardrail_violation = launched is not None and bool(np.any(means[launched, 1:] < means[control_id, 1:] - guardrail_tol))
    return LaunchResult(
        method=method,
        launched=launched,
        true_best=true_best,
        launchable=launchable,
        total_samples=total,
        wrong_launch=wrong_launch,
        missed_launch=missed_launch,
        guardrail_violation=guardrail_violation,
        bad_exposure=bad_samples / max(1, total),
    )


def summarize(results: List[LaunchResult], runtime_ms: float) -> Dict[str, float]:
    return {
        "method": results[0].method,
        "runs": len(results),
        "wrong_launch": float(np.mean([r.wrong_launch for r in results])),
        "missed_launch": float(np.mean([r.missed_launch for r in results])),
        "guardrail_violation": float(np.mean([r.guardrail_violation for r in results])),
        "correct_launch": float(np.mean([r.launched in r.launchable for r in results])),
        "bad_exposure": float(np.mean([r.bad_exposure for r in results])),
        "avg_samples": float(np.mean([r.total_samples for r in results])),
        "runtime_ms": runtime_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260514)
    args = parser.parse_args()

    means, primary_mde, guardrail_tol, control_id, launchable = guardrail_means()
    sigma = 0.10
    root = np.random.default_rng(args.seed)
    methods = [
        "A/B-Holm-final",
        "PSI-full-final",
        "Nominal-peeking",
        "Pareto-UCB-stability",
        "AV-Hoeffding-Guardrail",
        "AV-EB-Guardrail",
    ]
    rows: List[Dict[str, float]] = []
    for method in methods:
        started = time.perf_counter()
        results = []
        for _ in range(args.runs):
            rng = np.random.default_rng(int(root.integers(0, 2**32 - 1)))
            results.append(
                run_trial(
                    rng,
                    method,
                    means,
                    primary_mde,
                    guardrail_tol,
                    control_id,
                    launchable,
                    args.max_batches,
                    args.batch_size,
                    sigma,
                )
            )
        rows.append(summarize(results, (time.perf_counter() - started) * 1000.0))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "guardrail_benchmark.csv", rows)
    lines = [
        f"{row['method']} & {pct(row['correct_launch'])} & {pct(row['wrong_launch'])} & "
        f"{pct(row['missed_launch'])} & {pct(row['guardrail_violation'])} & "
        f"{row['bad_exposure']:.3f} & {row['avg_samples']:.0f} \\\\"
        for row in rows
    ]
    (args.out_dir / "table_guardrail_rows.tex").write_text("\n".join(lines) + "\n")
    print(f"launchable={launchable}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
