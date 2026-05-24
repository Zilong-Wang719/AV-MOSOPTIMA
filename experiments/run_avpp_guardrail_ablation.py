"""Component ablation for AV-MO-SOPTIMA++ guardrail launch.

This benchmark isolates the main AV++ ingredients in the product-facing
any-safe launch mode:

* arm-level confidence sequences;
* activated two-sample contrast certificates;
* bottleneck-aware allocation;
* delayed confirmation.

All contrast pairs are decision-relevant from the beginning in this guardrail
task, so the script activates every treatment-control contrast at time zero.
This is the simplest prospective activation case and avoids post-selection
reuse of screening data.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from avmo_experiments import draw_rewards, update_by_arm, update_squares_by_arm, write_csv
from run_guardrail_benchmark import guardrail_means


NORMAL = statistics.NormalDist()


@dataclass(frozen=True)
class Variant:
    name: str
    certificate: str  # arm or contrast
    allocation: str  # uniform, width, bottleneck
    confirmation_batches: int = 1
    eta: float = 0.10


@dataclass
class LaunchResult:
    method: str
    launched: int | None
    launchable: Tuple[int, ...]
    total_samples: int
    wrong_launch: bool
    missed_launch: bool
    guardrail_violation: bool
    bad_exposure: float


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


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


def arm_eb_intervals(
    sums: np.ndarray,
    sumsq: np.ndarray,
    counts: np.ndarray,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, d = sums.shape
    means, var = mean_and_var(sums, sumsq, counts)
    n = counts.astype(float)
    n_safe = np.maximum(n, 2.0)
    log_term = np.log(2 * k * d * (math.pi**2) * (n_safe**2) / (3 * delta))
    rad = np.sqrt(2.0 * var * log_term[:, None] / n_safe[:, None])
    rad += 7.0 * log_term[:, None] / (3.0 * (n_safe[:, None] - 1.0))
    rad[counts <= 1] = 1.0
    return np.clip(means - rad, 0.0, 1.0), np.clip(means + rad, 0.0, 1.0), means


def contrast_eb_intervals(
    sums: np.ndarray,
    sumsq: np.ndarray,
    counts: np.ndarray,
    control_id: int,
    delta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return lower/upper/estimate for treatment-control contrasts.

    The returned arrays have shape (K, D), with row control_id set to zero.
    """
    k, d = sums.shape
    means, var = mean_and_var(sums, sumsq, counts)
    diff = means - means[control_id]
    lower = np.full((k, d), -1.0)
    upper = np.full((k, d), 1.0)
    n0 = max(int(counts[control_id]), 0)
    for i in range(k):
        if i == control_id:
            lower[i] = 0.0
            upper[i] = 0.0
            continue
        ni = max(int(counts[i]), 0)
        if ni <= 1 or n0 <= 1:
            continue
        n_eff = min(ni, n0)
        log_term = math.log(4 * max(1, k - 1) * d * (math.pi**2) * (n_eff**2) / (3 * delta))
        second_order = 7.0 * log_term / 3.0 * (1.0 / max(1, ni - 1) + 1.0 / max(1, n0 - 1))
        rad = np.sqrt(2.0 * (var[i] / ni + var[control_id] / n0) * log_term) + second_order
        lower[i] = np.clip(diff[i] - rad, -1.0, 1.0)
        upper[i] = np.clip(diff[i] + rad, -1.0, 1.0)
    return lower, upper, diff


def certified_launches_from_arm(
    lower: np.ndarray,
    upper: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
) -> List[int]:
    launches: List[int] = []
    for i in range(lower.shape[0]):
        if i == control_id:
            continue
        primary_ok = lower[i, 0] >= upper[control_id, 0] + primary_mde[0]
        guardrail_ok = np.all(lower[i, 1:] >= upper[control_id, 1:] - guardrail_tol)
        if primary_ok and guardrail_ok:
            launches.append(i)
    return launches


def certified_launches_from_contrast(
    lower: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
) -> List[int]:
    launches: List[int] = []
    for i in range(lower.shape[0]):
        if i == control_id:
            continue
        primary_ok = lower[i, 0] >= primary_mde[0]
        guardrail_ok = np.all(lower[i, 1:] >= -guardrail_tol)
        if primary_ok and guardrail_ok:
            launches.append(i)
    return launches


def choose_best(candidates: List[int], means_like: np.ndarray) -> int | None:
    if not candidates:
        return None
    return max(candidates, key=lambda arm: means_like[arm, 0])


def allocation_probs(
    variant: Variant,
    counts: np.ndarray,
    sums: np.ndarray,
    sumsq: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
    delta: float,
) -> np.ndarray:
    k, _d = sums.shape
    if counts.sum() < k * 5 or variant.allocation == "uniform":
        return np.full(k, 1.0 / k)

    if variant.certificate == "arm":
        lower, upper, empirical = arm_eb_intervals(sums, sumsq, counts, delta)
        widths = upper - lower
        score = np.zeros(k)
        score[control_id] = 1.0
        for i in range(k):
            if i == control_id:
                continue
            primary_gap = abs((lower[i, 0] - upper[control_id, 0]) - primary_mde[0])
            guard_gap = float(np.min(np.abs(lower[i, 1:] - (upper[control_id, 1:] - guardrail_tol))))
            score[i] = 1.0 / (0.03 + min(primary_gap, guard_gap)) + 0.5 * float(np.max(widths[i]))
        return score / score.sum()

    lower, upper, diff = contrast_eb_intervals(sums, sumsq, counts, control_id, delta)
    score = np.zeros(k)
    if variant.allocation == "width":
        widths = upper - lower
        score[control_id] = 1.0
        score[1:] = np.maximum(np.max(widths[1:], axis=1), 1e-6)
        return score / score.sum()

    # Bottleneck allocation: sample arms whose launch certificates are closest
    # to being satisfied.  We score the remaining certificate deficit using the
    # lower confidence bound, which avoids spending too much traffic on arms
    # that merely look good empirically but are still far from a valid launch.
    for i in range(k):
        if i == control_id:
            continue
        n_i = max(1, int(counts[i]))
        n_0 = max(1, int(counts[control_id]))
        _, var = mean_and_var(sums, sumsq, counts)
        variance_pressure = float(np.max(var[i] / n_i + var[control_id] / n_0))
        primary_deficit = max(0.0, float(primary_mde[0] - lower[i, 0]))
        guard_deficit = float(np.sum(np.maximum(0.0, -guardrail_tol - lower[i, 1:])))
        cert_deficit = primary_deficit + guard_deficit
        empirical_primary_bonus = max(0.0, float(diff[i, 0]))
        empirical_guard_penalty = float(np.sum(np.maximum(0.0, -guardrail_tol - diff[i, 1:])))
        feasibility = max(0.05, 1.0 + empirical_primary_bonus - 2.0 * empirical_guard_penalty)
        score[i] = feasibility * (0.01 + variance_pressure) / ((0.04 + cert_deficit) ** 2)
    score[control_id] = max(1.0, 0.45 * float(score.sum()))
    if score.sum() <= 0:
        directed = np.full(k, 1.0 / k)
    else:
        directed = score / score.sum()
    floor = np.full(k, 1.0 / k)
    return variant.eta * floor + (1.0 - variant.eta) * directed


def run_trial(
    rng: np.random.Generator,
    variant: Variant,
    means: np.ndarray,
    primary_mde: np.ndarray,
    guardrail_tol: np.ndarray,
    control_id: int,
    launchable: Tuple[int, ...],
    max_batches: int,
    batch_size: int,
    sigma: float,
    delta: float,
) -> LaunchResult:
    k, d = means.shape
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    sumsq = np.zeros((k, d), dtype=float)
    bad_samples = 0
    total = 0
    launched: int | None = None
    confirmations: Dict[int, int] = {}

    for _batch in range(1, max_batches + 1):
        probs = allocation_probs(
            variant,
            counts,
            sums,
            sumsq,
            primary_mde,
            guardrail_tol,
            control_id,
            delta,
        )
        arms = rng.choice(k, size=batch_size, p=probs)
        rewards = draw_rewards(rng, means, arms, "gaussian", sigma=sigma)
        update_by_arm(k, d, arms, rewards, counts, sums)
        update_squares_by_arm(k, arms, rewards, sumsq)
        bad_samples += int(sum(arm not in launchable and arm != control_id for arm in arms))
        total += batch_size

        if variant.certificate == "arm":
            lower, upper, empirical = arm_eb_intervals(sums, sumsq, counts, delta)
            launches = certified_launches_from_arm(lower, upper, primary_mde, guardrail_tol, control_id)
        else:
            lower, _upper, empirical = contrast_eb_intervals(sums, sumsq, counts, control_id, delta)
            launches = certified_launches_from_contrast(lower, primary_mde, guardrail_tol, control_id)

        next_confirmations: Dict[int, int] = {}
        for arm in launches:
            next_confirmations[arm] = confirmations.get(arm, 0) + 1
        confirmations = next_confirmations
        confirmed = [arm for arm, count in confirmations.items() if count >= variant.confirmation_batches]
        if confirmed:
            launched = choose_best(confirmed, empirical)
            break

    wrong_launch = launched is not None and launched not in launchable
    guardrail_violation = launched is not None and bool(
        np.any(means[launched, 1:] < means[control_id, 1:] - guardrail_tol)
    )
    return LaunchResult(
        method=variant.name,
        launched=launched,
        launchable=launchable,
        total_samples=total,
        wrong_launch=wrong_launch,
        missed_launch=launched is None,
        guardrail_violation=guardrail_violation,
        bad_exposure=bad_samples / max(1, total),
    )


def summarize(results: List[LaunchResult]) -> Dict[str, float | str]:
    return {
        "method": results[0].method,
        "runs": len(results),
        "correct_launch": float(np.mean([r.launched in r.launchable for r in results])),
        "wrong_launch": float(np.mean([r.wrong_launch for r in results])),
        "missed_launch": float(np.mean([r.missed_launch for r in results])),
        "guardrail_violation": float(np.mean([r.guardrail_violation for r in results])),
        "bad_exposure": float(np.mean([r.bad_exposure for r in results])),
        "avg_samples": float(np.mean([r.total_samples for r in results])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--max-batches", type=int, default=135)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--sigma", type=float, default=0.12)
    args = parser.parse_args()

    means, primary_mde, guardrail_tol, control_id, launchable = guardrail_means()
    variants = [
        Variant("AV-EB-Arm", certificate="arm", allocation="width"),
        Variant("AV-Contrast", certificate="contrast", allocation="width"),
        Variant("AV-Contrast+Bottleneck", certificate="contrast", allocation="bottleneck", eta=0.10),
        Variant("AV-MO-SOPTIMA++", certificate="contrast", allocation="bottleneck", confirmation_batches=3, eta=0.10),
    ]

    root = np.random.default_rng(args.seed)
    rows: List[Dict[str, float | str]] = []
    for variant in variants:
        started = time.perf_counter()
        results: List[LaunchResult] = []
        for _ in range(args.runs):
            rng = np.random.default_rng(int(root.integers(0, 2**32 - 1)))
            results.append(
                run_trial(
                    rng,
                    variant,
                    means,
                    primary_mde,
                    guardrail_tol,
                    control_id,
                    launchable,
                    args.max_batches,
                    args.batch_size,
                    args.sigma,
                    0.05,
                )
            )
        row = summarize(results)
        row["runtime_ms"] = (time.perf_counter() - started) * 1000.0
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "avpp_guardrail_ablation.csv", rows)
    lines = []
    flags = {
        "AV-EB-Arm": ("--", "--", "--"),
        "AV-Contrast": ("yes", "--", "--"),
        "AV-Contrast+Bottleneck": ("yes", "--", "yes"),
        "AV-MO-SOPTIMA++": ("yes", "yes", "yes"),
    }
    for row in rows:
        contrast, delayed, bottleneck = flags[str(row["method"])]
        lines.append(
            f"{row['method']} & {contrast} & {delayed} & {bottleneck} & "
            f"{pct(float(row['correct_launch']))} & {pct(float(row['wrong_launch']))} & "
            f"{pct(float(row['missed_launch']))} & {pct(float(row['guardrail_violation']))} & "
            f"{float(row['bad_exposure']):.3f} & {float(row['avg_samples']):.0f} \\\\"
        )
    (args.out_dir / "table_avpp_guardrail_ablation_rows.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
