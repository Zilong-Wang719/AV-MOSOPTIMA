"""Full-Pareto AV-MO-SOPTIMA++ component rows.

The guardrail ablation shows the product-decision mode.  This script adds a
conservative full-Pareto counterpart: all ordered pairs are activated at time
zero, so contrast intervals use prospective samples without post-selection.
The rows are intended to make the main full-Pareto tables match the algorithmic
story, not to claim that full-Pareto AV++ dominates fixed-confidence PSI.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from avmo_experiments import (
    dominates,
    draw_rewards,
    pareto_regret_by_arm,
    pareto_set,
    synthetic_means,
    update_by_arm,
    update_squares_by_arm,
    write_csv,
)
from run_near_boundary_benchmark import near_boundary_means


@dataclass(frozen=True)
class Variant:
    name: str
    graph: bool
    allocation: str  # width or bottleneck
    confirmation_batches: int = 1
    eta: float = 0.10


@dataclass
class Result:
    method: str
    returned_set: Tuple[int, ...]
    true_set: Tuple[int, ...]
    stopped: bool
    total_samples: int
    false_suspension: bool
    false_certificate: bool
    bad_arm_exposure: float
    pareto_regret: float
    active_pairs: int

    @property
    def power(self) -> bool:
        return self.returned_set == self.true_set

    @property
    def precision(self) -> float:
        if not self.returned_set:
            return 0.0
        return len(set(self.returned_set) & set(self.true_set)) / len(self.returned_set)

    @property
    def recall(self) -> float:
        if not self.true_set:
            return 1.0
        return len(set(self.returned_set) & set(self.true_set)) / len(self.true_set)


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def read_means(path: Path) -> np.ndarray:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        objectives = [name for name in (reader.fieldnames or []) if name != "arm_id"]
        rows = sorted(reader, key=lambda row: int(row["arm_id"]))
    return np.array([[float(row[obj]) for obj in objectives] for row in rows], dtype=float)


def mean_and_var(sums: np.ndarray, sumsq: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.divide(
        sums,
        np.maximum(counts[:, None], 1),
        out=np.zeros_like(sums),
        where=counts[:, None] > 0,
    )
    raw_var = (sumsq - counts[:, None] * np.square(means)) / np.maximum(counts[:, None] - 1, 1)
    var = np.clip(raw_var, 1e-6, 0.25)
    var[counts <= 1] = 0.25
    return means, var


def contrast_intervals(
    sums: np.ndarray,
    sumsq: np.ndarray,
    counts: np.ndarray,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise treatment-treatment contrast intervals for all ordered pairs."""
    k, d = sums.shape
    means, var = mean_and_var(sums, sumsq, counts)
    diff = means[:, None, :] - means[None, :, :]
    lower = np.full((k, k, d), -1.0)
    upper = np.full((k, k, d), 1.0)
    for i in range(k):
        for j in range(k):
            if i == j:
                lower[i, j] = 0.0
                upper[i, j] = 0.0
                continue
            ni = int(counts[i])
            nj = int(counts[j])
            if ni <= 1 or nj <= 1:
                continue
            n_eff = min(ni, nj)
            # All ordered pairs are activated at t=0. Split alpha over pairs
            # and objectives, with a time-uniform n^2 term.
            log_term = math.log(4 * k * max(1, k - 1) * d * (math.pi**2) * (n_eff**2) / (3 * delta))
            second = 7.0 * log_term / 3.0 * (1.0 / max(1, ni - 1) + 1.0 / max(1, nj - 1))
            rad = np.sqrt(2.0 * (var[i] / ni + var[j] / nj) * log_term) + second
            lower[i, j] = np.clip(diff[i, j] - rad, -1.0, 1.0)
            upper[i, j] = np.clip(diff[i, j] + rad, -1.0, 1.0)
    return lower, upper, diff


def contrast_certificates(lower: np.ndarray, upper: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dom = (lower >= 0.0).all(axis=2) & (lower >= g).any(axis=2)
    nodom = (upper < 0.0).any(axis=2) | (upper < g).all(axis=2)
    np.fill_diagonal(dom, False)
    np.fill_diagonal(nodom, False)
    return dom, nodom


def transitive_closure(adj: np.ndarray) -> np.ndarray:
    closure = adj.copy()
    k = closure.shape[0]
    for m in range(k):
        closure |= closure[:, [m]] & closure[[m], :]
    np.fill_diagonal(closure, False)
    return closure


def source_set(edges: np.ndarray) -> np.ndarray:
    return ~edges.any(axis=0)


def full_pareto_stop(edges: np.ndarray, nodom: np.ndarray) -> bool:
    src = np.where(source_set(edges))[0]
    for a in src:
        for b in src:
            if a != b and not nodom[a, b]:
                return False
    return True


def allocation_probs(
    variant: Variant,
    active: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    diff: np.ndarray,
    dom_edges: np.ndarray,
    nodom: np.ndarray,
    g: np.ndarray,
) -> np.ndarray:
    k = active.size
    if not active.any():
        return np.full(k, 1.0 / k)
    unresolved = ~(dom_edges | nodom)
    np.fill_diagonal(unresolved, False)
    unresolved &= active[:, None] & active[None, :]
    if not unresolved.any():
        probs = np.zeros(k)
        probs[active] = 1.0 / active.sum()
        return probs

    score = np.zeros(k)
    if variant.allocation == "width":
        width = np.max(upper - lower, axis=2)
        for i, j in zip(*np.where(unresolved)):
            score[i] += width[i, j]
            score[j] += width[i, j]
    else:
        for i, j in zip(*np.where(unresolved)):
            no_worse_def = float(np.sum(np.maximum(0.0, -lower[i, j])))
            mde_def = float(max(0.0, np.min(g - lower[i, j])))
            dom_deficit = no_worse_def + mde_def
            nodom_deficit = min(
                float(np.min(np.maximum(0.0, upper[i, j]))),
                float(np.sum(np.maximum(0.0, g - upper[i, j]))),
            )
            cert_deficit = min(dom_deficit, nodom_deficit)
            empirical_strength = float(np.max(np.abs(diff[i, j])))
            pair_score = (0.02 + empirical_strength) / ((0.04 + cert_deficit) ** 2)
            score[i] += pair_score
            score[j] += pair_score
    score = np.where(active, np.maximum(score, 0.0), 0.0)
    if score.sum() <= 0:
        directed = np.zeros(k)
        directed[active] = 1.0 / active.sum()
    else:
        directed = score / score.sum()
    floor = np.zeros(k)
    floor[active] = 1.0 / active.sum()
    return variant.eta * floor + (1.0 - variant.eta) * directed


def run_trial(
    rng: np.random.Generator,
    variant: Variant,
    means: np.ndarray,
    g: np.ndarray,
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float,
) -> Result:
    k, d = means.shape
    true_set = pareto_set(means, g)
    regret_by_arm = pareto_regret_by_arm(means, true_set)
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    sumsq = np.zeros((k, d), dtype=float)
    active = np.ones(k, dtype=bool)
    confirmation = np.zeros(k, dtype=int)
    total_samples = 0
    total_regret = 0.0
    bad_samples = 0
    false_suspension = False
    false_certificate = False
    stopped = False
    lower = np.full((k, k, d), -1.0)
    upper = np.full((k, k, d), 1.0)
    diff = np.zeros((k, k, d))
    dom = np.zeros((k, k), dtype=bool)
    nodom = np.zeros((k, k), dtype=bool)
    edges = np.zeros((k, k), dtype=bool)

    for _batch in range(1, max_batches + 1):
        probs = allocation_probs(variant, active, lower, upper, diff, edges, nodom, g)
        arms = rng.choice(k, size=batch_size, p=probs)
        rewards = draw_rewards(rng, means, arms, reward_model, sigma=sigma)
        update_by_arm(k, d, arms, rewards, counts, sums)
        update_squares_by_arm(k, arms, rewards, sumsq)
        total_samples += batch_size
        total_regret += float(regret_by_arm[arms].sum())
        bad_samples += int(sum(arm not in true_set for arm in arms))

        lower, upper, diff = contrast_intervals(sums, sumsq, counts, delta)
        dom, nodom = contrast_certificates(lower, upper, g)
        for i, j in zip(*np.where(dom)):
            if not dominates(means[i], means[j], g):
                false_certificate = True
                break
        direct_edges = dom.copy()
        edges = transitive_closure(direct_edges) if variant.graph else direct_edges

        src = source_set(edges)
        for j in np.where(active)[0]:
            if not src[j] and _batch > 3:
                confirmation[j] += 1
            else:
                confirmation[j] = 0
            if confirmation[j] >= variant.confirmation_batches:
                active[j] = False
                if j in true_set:
                    false_suspension = True

        if full_pareto_stop(edges, nodom):
            stopped = True
            break

    returned = tuple(np.where(source_set(edges))[0].tolist()) if variant.graph else tuple(np.where(~dom.any(axis=0))[0].tolist())
    active_pairs = int((~(edges | nodom)).sum() - k)
    return Result(
        method=variant.name,
        returned_set=returned,
        true_set=true_set,
        stopped=stopped,
        total_samples=total_samples,
        false_suspension=false_suspension,
        false_certificate=false_certificate,
        bad_arm_exposure=bad_samples / max(1, total_samples),
        pareto_regret=total_regret / max(1, total_samples),
        active_pairs=max(0, active_pairs),
    )


def summarize(results: List[Result], elapsed_ms: float) -> Dict[str, float | str]:
    return {
        "method": results[0].method,
        "runs": len(results),
        "power": float(np.mean([r.power for r in results])),
        "precision": float(np.mean([r.precision for r in results])),
        "recall": float(np.mean([r.recall for r in results])),
        "false_include": float(np.mean([bool(set(r.returned_set) - set(r.true_set)) for r in results])),
        "over_retain": float(np.mean([len(set(r.returned_set) - set(r.true_set)) for r in results])),
        "false_suspension": float(np.mean([r.false_suspension for r in results])),
        "fwer": float(np.mean([r.false_certificate for r in results])),
        "avg_samples": float(np.mean([r.total_samples for r in results])),
        "returned_size": float(np.mean([len(r.returned_set) for r in results])),
        "bad_arm_exposure": float(np.mean([r.bad_arm_exposure for r in results])),
        "pareto_regret": float(np.mean([r.pareto_regret for r in results])),
        "active_pairs": float(np.mean([r.active_pairs for r in results])),
        "stop_rate": float(np.mean([r.stopped for r in results])),
        "runtime_ms": elapsed_ms,
    }


def run_variants(
    means: np.ndarray,
    g: np.ndarray,
    runs: int,
    seed: int,
    max_batches: int,
    batch_size: int,
    reward_model: str,
    sigma: float,
) -> List[Dict[str, float | str]]:
    variants = [
        Variant("AV-Contrast-Full", graph=False, allocation="width"),
        Variant("AV-Contrast+Graph-Full", graph=True, allocation="width"),
        Variant("AV-MO-SOPTIMA++-Full", graph=True, allocation="bottleneck", confirmation_batches=3),
    ]
    root = np.random.default_rng(seed)
    rows: List[Dict[str, float | str]] = []
    for variant in variants:
        started = time.perf_counter()
        results = []
        for _ in range(runs):
            rng = np.random.default_rng(int(root.integers(0, 2**32 - 1)))
            results.append(run_trial(rng, variant, means, g, reward_model, 0.05, max_batches, batch_size, sigma))
        rows.append(summarize(results, (time.perf_counter() - started) * 1000.0))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--max-batches", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--mode", choices=["main", "near"], default="main")
    parser.add_argument("--means", type=Path, default=None)
    parser.add_argument("--reward-model", default="beta")
    parser.add_argument("--sigma", type=float, default=0.12)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "main":
        if args.means is None:
            means = synthetic_means(12, 5, pareto_size=3, gap=0.18, base=0.52)
        else:
            means = read_means(args.means)
        g = np.full(means.shape[1], 0.03)
        rows = run_variants(means, g, args.runs, args.seed, args.max_batches, args.batch_size, args.reward_model, args.sigma)
        write_csv(args.out_dir / "avpp_full_pareto_main.csv", rows)
        lines = []
        for row in rows:
            lines.append(
                f"{row['method']} & {pct(float(row['power']))} & {pct(float(row['precision']))} & "
                f"{pct(float(row['recall']))} & {pct(float(row['false_suspension']))} & "
                f"{pct(float(row['fwer']))} & {float(row['avg_samples']):.0f} & "
                f"{float(row['pareto_regret']):.3f} & {float(row['runtime_ms']):.0f} ms \\\\"
            )
        (args.out_dir / "table_avpp_full_pareto_main_rows.tex").write_text("\n".join(lines) + "\n")
    else:
        k, d, s = 20, 5, 4
        g = np.full(d, 0.05)
        all_rows: List[Dict[str, float | str]] = []
        detail_lines = []
        for idx, eta_ratio in enumerate([0.85, 0.90, 1.00]):
            means = near_boundary_means(k, d, s, g, eta_ratio, args.seed + idx * 1000)
            rows = run_variants(
                means,
                g,
                args.runs,
                args.seed + idx * 1000,
                args.max_batches,
                args.batch_size,
                "gaussian",
                args.sigma,
            )
            for row in rows:
                row["eta_ratio"] = eta_ratio
                all_rows.append(row)
                detail_lines.append(
                    f"{eta_ratio:.2f} & {row['method']} & {pct(float(row['power']))} & "
                    f"{pct(float(row['stop_rate']))} & {pct(float(row['power']))} & "
                    f"{float(row['returned_size']):.1f} & {pct(float(row['false_include']))} & "
                    f"{float(row['over_retain']):.1f} & {pct(float(row['fwer']))} & "
                    f"{pct(float(row['false_suspension']))} & {float(row['avg_samples']):.0f} \\\\"
                )
        write_csv(args.out_dir / "avpp_full_pareto_near.csv", all_rows)
        (args.out_dir / "table_avpp_full_pareto_near_rows.tex").write_text("\n".join(detail_lines) + "\n")


if __name__ == "__main__":
    main()
