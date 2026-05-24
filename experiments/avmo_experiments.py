"""Experiment runner for the AV-MO-SOPTIMA revision.

The original repository focuses on the legacy pairwise-SPRT implementation.
This runner is intentionally self-contained so that the new paper tables can be
filled reproducibly from CSV and LaTeX fragments.

Usage:
    python experiments/avmo_experiments.py --preset quick
    python experiments/avmo_experiments.py --preset full
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Preset:
    n_runs: int
    max_batches: int
    batch_size: int
    scalability_repeats: int


PRESETS = {
    "smoke": Preset(n_runs=8, max_batches=40, batch_size=80, scalability_repeats=2),
    "quick": Preset(n_runs=50, max_batches=120, batch_size=250, scalability_repeats=5),
    "full": Preset(n_runs=200, max_batches=180, batch_size=400, scalability_repeats=20),
}


@dataclass
class AlgoConfig:
    name: str
    interval: str = "cs"  # cs, eb, naive, pairwise
    warmup_batches: int = 3
    confirmation_batches: int = 2
    audit_fraction: float = 0.0
    reversible: bool = False
    rolling_window: int = 8
    uncertainty_allocation: bool = False
    radius_scale: Optional[float] = None


@dataclass
class TrialResult:
    method: str
    returned_set: Tuple[int, ...]
    true_set: Tuple[int, ...]
    stopped: bool
    total_samples: int
    false_suspension: bool
    false_launch: bool
    false_certificate: bool
    bad_arm_exposure: float
    pareto_regret: float
    active_pair_final: int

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


def dominates(mu_i: Array, mu_j: Array, g: Array) -> bool:
    return bool(np.all(mu_i >= mu_j) and np.any(mu_i >= mu_j + g))


def pareto_set(means: Array, g: Array) -> Tuple[int, ...]:
    opt = []
    for j in range(means.shape[0]):
        if not any(dominates(means[i], means[j], g) for i in range(means.shape[0]) if i != j):
            opt.append(j)
    return tuple(opt)


def pareto_regret_by_arm(means: Array, true_set: Sequence[int]) -> Array:
    regrets = np.zeros(means.shape[0])
    for arm in range(means.shape[0]):
        if arm in true_set:
            continue
        regrets[arm] = max(
            max(0.0, float(np.min(means[p] - means[arm])))
            for p in true_set
        )
    return regrets


def synthetic_means(
    k: int,
    d: int,
    pareto_size: int = 2,
    gap: float = 0.08,
    base: float = 0.50,
) -> Array:
    """Create a stable Pareto front and dominated alternatives in [0, 1]."""
    means = np.full((k, d), base)
    for p in range(pareto_size):
        means[p] = base - 0.02
        means[p, p % d] = base + gap
        means[p, (p + 1) % d] = base + gap / 2
    for arm in range(pareto_size, k):
        anchor = arm % pareto_size
        loss = gap * (0.95 + 0.1 * (arm % 3))
        means[arm] = means[anchor] - loss
        means[arm] += 0.01 * ((arm + np.arange(d)) % 2)
    return np.clip(means, 0.02, 0.98)


def aa_means(k: int, d: int, base: float = 0.50) -> Array:
    return np.full((k, d), base)


def stress_means(kind: str, t: int, horizon: int) -> Array:
    """Time-varying means for non-stationary stress tests."""
    base = synthetic_means(k=4, d=3, pareto_size=2, gap=0.18, base=0.50)
    means = base.copy()
    phase = t / max(1, horizon)
    if kind == "novelty":
        means[2] += 0.35 * math.exp(-8.0 * phase)
    elif kind == "delayed":
        means[1] -= 0.25 * max(0.0, 1.0 - 3.0 * phase)
    elif kind == "drift":
        means[0] -= 0.08 * phase
        means[1] += 0.05 * phase
    elif kind == "periodic":
        means += 0.025 * math.sin(2 * math.pi * t / 14.0)
        means[2] += 0.06 if (t % 14) < 4 else -0.02
    else:
        raise ValueError(f"Unknown stress kind: {kind}")
    return np.clip(means, 0.02, 0.98)


def draw_rewards(
    rng: np.random.Generator,
    means: Array,
    arms: Array,
    reward_model: str,
    sigma: float = 0.12,
    rho: float = 0.0,
) -> Array:
    d = means.shape[1]
    selected_means = means[arms]
    n = arms.size
    if reward_model == "gaussian":
        rewards = rng.normal(selected_means, sigma)
    elif reward_model == "correlated_gaussian":
        idx = np.arange(d)
        corr = rho ** np.abs(idx[:, None] - idx[None, :])
        cov = (sigma ** 2) * corr
        rewards = selected_means + rng.multivariate_normal(np.zeros(d), cov, size=n)
    elif reward_model == "bernoulli":
        rewards = rng.binomial(1, np.clip(selected_means, 0.01, 0.99))
    elif reward_model == "beta":
        concentration = 24.0
        alpha = np.clip(selected_means, 0.01, 0.99) * concentration
        beta = (1.0 - np.clip(selected_means, 0.01, 0.99)) * concentration
        rewards = rng.beta(alpha, beta)
    elif reward_model == "poisson":
        lam = np.clip(selected_means * 8.0, 0.05, None)
        rewards = rng.poisson(lam) / 8.0
    elif reward_model == "zero_inflated":
        event = rng.binomial(1, 1.0 - np.clip(selected_means, 0.01, 0.99))
        zero = rng.binomial(1, 0.65, size=(n, d))
        rewards = 1.0 - event * (1 - zero)
    elif reward_model == "lognormal":
        rewards = rng.lognormal(mean=np.log(np.clip(selected_means, 0.05, 0.95)), sigma=0.35)
        rewards = rewards / np.quantile(rewards, 0.98)
    elif reward_model == "heavy_tail":
        tail = rng.pareto(2.2, size=(n, d))
        rewards = selected_means + 0.05 * (tail - np.mean(tail))
    else:
        raise ValueError(f"Unknown reward model: {reward_model}")
    return np.clip(rewards, 0.0, 1.0)


def update_by_arm(k: int, d: int, arms: Array, rewards: Array, counts: Array, sums: Array) -> None:
    for arm in np.unique(arms):
        mask = arms == arm
        counts[arm] += int(mask.sum())
        sums[arm] += rewards[mask].sum(axis=0)


def update_squares_by_arm(k: int, arms: Array, rewards: Array, sumsq: Array) -> None:
    for arm in np.unique(arms):
        mask = arms == arm
        sumsq[arm] += np.square(rewards[mask]).sum(axis=0)


def cs_radius(n: Array, delta: float, k: int, d: int) -> Array:
    n_safe = np.maximum(n, 1)
    rad = np.sqrt(np.log(2 * k * d * (math.pi ** 2) * (n_safe ** 2) / (3 * delta)) / (2 * n_safe))
    rad[n <= 0] = 1.0
    return rad


def eb_radius(sums: Array, sumsq: Array, counts: Array, delta: float, k: int, d: int) -> Array:
    """Time-uniform empirical-Bernstein radius via union over sample counts."""
    n = counts.astype(float)
    n_safe = np.maximum(n, 2.0)
    means = np.divide(sums, np.maximum(counts[:, None], 1), out=np.zeros_like(sums), where=counts[:, None] > 0)
    raw_var = (sumsq - counts[:, None] * np.square(means)) / np.maximum(counts[:, None] - 1, 1)
    var = np.clip(raw_var, 0.0, 0.25)
    log_term = np.log(2 * k * d * (math.pi ** 2) * (n_safe ** 2) / (3 * delta))
    rad = np.sqrt(2.0 * var * log_term[:, None] / n_safe[:, None]) + 7.0 * log_term[:, None] / (3.0 * (n_safe[:, None] - 1.0))
    rad[counts <= 1] = 1.0
    return rad


def fixed_radius(n: Array, alpha: float, scale: float = 1.0) -> Array:
    n_safe = np.maximum(n, 1)
    rad = np.sqrt(np.log(2.0 / max(alpha, 1e-12)) / (2 * n_safe)) * scale
    rad[n <= 0] = 1.0
    return rad


def intervals(
    sums: Array,
    counts: Array,
    delta: float,
    interval_type: str,
    k: int,
    d: int,
    radius_scale: Optional[float] = None,
    sumsq: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    means = np.divide(sums, np.maximum(counts[:, None], 1), out=np.zeros_like(sums), where=counts[:, None] > 0)
    if interval_type == "cs":
        rad = cs_radius(counts.astype(float), delta, k, d)
    elif interval_type == "eb":
        if sumsq is None:
            raise ValueError("Empirical-Bernstein intervals require sumsq")
        rad = eb_radius(sums, sumsq, counts, delta, k, d)
    elif interval_type == "naive":
        rad = fixed_radius(counts.astype(float), alpha=delta, scale=0.25 if radius_scale is None else radius_scale)
    elif interval_type == "pairwise":
        rad = fixed_radius(
            counts.astype(float),
            alpha=delta / max(1, k * (k - 1) * d),
            scale=1.0 if radius_scale is None else radius_scale,
        )
    else:
        raise ValueError(f"Unknown interval type: {interval_type}")
    if rad.ndim == 2:
        lower = np.clip(means - rad, 0.0, 1.0)
        upper = np.clip(means + rad, 0.0, 1.0)
    else:
        lower = np.clip(means - rad[:, None], 0.0, 1.0)
        upper = np.clip(means + rad[:, None], 0.0, 1.0)
    return lower, upper, means


def certificates(lower: Array, upper: Array, g: Array) -> Tuple[Array, Array]:
    all_no_worse = (lower[:, None, :] >= upper[None, :, :]).all(axis=2)
    some_mde_better = (lower[:, None, :] >= upper[None, :, :] + g).any(axis=2)
    dom = all_no_worse & some_mde_better

    some_worse = (upper[:, None, :] < lower[None, :, :]).any(axis=2)
    no_mde_possible = (upper[:, None, :] < lower[None, :, :] + g).all(axis=2)
    nodom = some_worse | no_mde_possible
    np.fill_diagonal(dom, False)
    np.fill_diagonal(nodom, False)
    return dom, nodom


def certificates_for_pairs(lower: Array, upper: Array, g: Array, pairs: Array) -> Tuple[Array, Array]:
    if pairs.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    li = lower[pairs[:, 0]]
    ui = upper[pairs[:, 0]]
    lj = lower[pairs[:, 1]]
    uj = upper[pairs[:, 1]]
    dom = (li >= uj).all(axis=1) & (li >= uj + g).any(axis=1)
    nodom = (ui < lj).any(axis=1) | (ui < lj + g).all(axis=1)
    return dom, nodom


def allocation_probs(
    active: Array,
    suspended: Array,
    lower: Array,
    upper: Array,
    unresolved: Array,
    cfg: AlgoConfig,
) -> Array:
    k = active.size
    probs = np.zeros(k)
    if active.any():
        if cfg.uncertainty_allocation:
            widths = upper - lower
            score = np.zeros(k)
            for i, j in zip(*np.where(unresolved)):
                score[i] += float(np.max(widths[i] + widths[j]))
                score[j] += float(np.max(widths[i] + widths[j]))
            score = np.where(active, np.maximum(score, 1e-6), 0.0)
            probs += score / score.sum()
        else:
            probs[active] = 1.0 / active.sum()
    if cfg.audit_fraction > 0 and suspended.any():
        probs *= 1.0 - cfg.audit_fraction
        probs[suspended] += cfg.audit_fraction / suspended.sum()
    return probs / probs.sum()


def active_pair_count(dom: Array, nodom: Array, active: Array) -> int:
    ids = np.where(active)[0]
    unresolved = ~(dom | nodom)
    np.fill_diagonal(unresolved, False)
    return int(unresolved[np.ix_(ids, ids)].sum())


def run_trial(
    rng: np.random.Generator,
    true_means_fn: Callable[[int], Array],
    long_run_means: Array,
    g: Array,
    cfg: AlgoConfig,
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float = 0.12,
    rho: float = 0.0,
) -> TrialResult:
    k, d = long_run_means.shape
    true_set = pareto_set(long_run_means, g)
    regret_by_arm = pareto_regret_by_arm(long_run_means, true_set)
    counts = np.zeros(k, dtype=int)
    sums = np.zeros((k, d), dtype=float)
    sumsq = np.zeros((k, d), dtype=float)
    active = np.ones(k, dtype=bool)
    suspended = np.zeros(k, dtype=bool)
    confirmation = np.zeros(k, dtype=int)
    false_suspension = False
    false_certificate = False
    total_regret = 0.0
    bad_exposure = 0
    total_samples = 0
    stopped = False
    recent_batches: List[Tuple[Array, Array]] = []

    lower = np.zeros((k, d))
    upper = np.ones((k, d))
    dom = np.zeros((k, k), dtype=bool)
    nodom = np.zeros((k, k), dtype=bool)

    for batch in range(1, max_batches + 1):
        unresolved = ~(dom | nodom)
        np.fill_diagonal(unresolved, False)
        probs = allocation_probs(active, suspended, lower, upper, unresolved, cfg)
        arms = rng.choice(k, size=batch_size, p=probs)
        means_t = true_means_fn(batch)
        rewards = draw_rewards(rng, means_t, arms, reward_model, sigma=sigma, rho=rho)
        update_by_arm(k, d, arms, rewards, counts, sums)
        update_squares_by_arm(k, arms, rewards, sumsq)
        batch_counts = np.bincount(arms, minlength=k)
        batch_sums = np.zeros((k, d))
        update_by_arm(k, d, arms, rewards, np.zeros(k, dtype=int), batch_sums)
        recent_batches.append((batch_counts, batch_sums))
        recent_batches = recent_batches[-cfg.rolling_window :]
        total_regret += float(regret_by_arm[arms].sum())
        bad_exposure += int(sum(arm not in true_set for arm in arms))
        total_samples += batch_size

        lower, upper, _ = intervals(sums, counts, delta, cfg.interval, k, d, cfg.radius_scale, sumsq=sumsq)
        dom, nodom = certificates(lower, upper, g)
        for i, j in zip(*np.where(dom)):
            if i != j and not dominates(long_run_means[i], long_run_means[j], g):
                false_certificate = True

        for j in np.where(active)[0]:
            dominators = [i for i in np.where(active)[0] if i != j and dom[i, j]]
            if batch > cfg.warmup_batches and dominators:
                confirmation[j] += 1
            else:
                confirmation[j] = 0
            if confirmation[j] >= cfg.confirmation_batches:
                active[j] = False
                suspended[j] = True
                false_suspension = false_suspension or (j in true_set)

        if cfg.reversible and suspended.any() and len(recent_batches) >= max(2, cfg.rolling_window // 2):
            recent_counts = np.sum([c for c, _ in recent_batches], axis=0)
            recent_sums = np.sum([s for _, s in recent_batches], axis=0)
            r_lower, r_upper, _ = intervals(recent_sums, recent_counts, delta, "naive", k, d)
            r_dom, _ = certificates(r_lower, r_upper, g)
            for j in np.where(suspended)[0]:
                enough_audit = recent_counts[j] >= max(10, batch_size * 0.03)
                has_recent_dominator = any(r_dom[i, j] for i in np.where(active)[0] if i != j)
                if enough_audit and not has_recent_dominator:
                    active[j] = True
                    suspended[j] = False
                    confirmation[j] = 0

        active_ids = np.where(active)[0]
        active_resolved = True
        for i in active_ids:
            for j in active_ids:
                if i != j and not nodom[i, j]:
                    active_resolved = False
                    break
            if not active_resolved:
                break
        suspended_dominated = True
        for j in np.where(suspended)[0]:
            if not any(dom[i, j] for i in active_ids):
                suspended_dominated = False
                break
        if active_resolved and suspended_dominated:
            stopped = True
            break

    returned_set = tuple(np.where(active)[0].tolist())
    false_launch = returned_set != true_set
    return TrialResult(
        method=cfg.name,
        returned_set=returned_set,
        true_set=true_set,
        stopped=stopped,
        total_samples=total_samples,
        false_suspension=false_suspension,
        false_launch=false_launch,
        false_certificate=false_certificate,
        bad_arm_exposure=bad_exposure / max(1, total_samples),
        pareto_regret=total_regret / max(1, total_samples),
        active_pair_final=active_pair_count(dom, nodom, active),
    )


def summarize(results: Sequence[TrialResult]) -> Dict[str, float]:
    n = max(1, len(results))
    return {
        "runs": n,
        "power": float(np.mean([r.power for r in results])),
        "precision": float(np.mean([r.precision for r in results])),
        "recall": float(np.mean([r.recall for r in results])),
        "false_include": float(np.mean([bool(set(r.returned_set) - set(r.true_set)) for r in results])),
        "over_retain": float(np.mean([max(0, len(set(r.returned_set) - set(r.true_set))) for r in results])),
        "false_suspension": float(np.mean([r.false_suspension for r in results])),
        "false_launch": float(np.mean([r.false_launch for r in results])),
        "fwer": float(np.mean([r.false_certificate for r in results])),
        "avg_samples": float(np.mean([r.total_samples for r in results])),
        "returned_size": float(np.mean([len(r.returned_set) for r in results])),
        "bad_arm_exposure": float(np.mean([r.bad_arm_exposure for r in results])),
        "pareto_regret": float(np.mean([r.pareto_regret for r in results])),
        "active_pairs": float(np.mean([r.active_pair_final for r in results])),
        "stop_rate": float(np.mean([r.stopped for r in results])),
    }


def run_replicates(
    seed: int,
    n_runs: int,
    cfg: AlgoConfig,
    means_fn_factory: Callable[[], Tuple[Callable[[int], Array], Array, Array]],
    reward_model: str,
    delta: float,
    max_batches: int,
    batch_size: int,
    sigma: float = 0.12,
    rho: float = 0.0,
) -> Dict[str, float]:
    results = []
    root = np.random.default_rng(seed)
    started = time.perf_counter()
    for _ in range(n_runs):
        trial_seed = int(root.integers(0, 2**32 - 1))
        rng = np.random.default_rng(trial_seed)
        means_fn, long_run_means, g = means_fn_factory()
        results.append(
            run_trial(
                rng,
                means_fn,
                long_run_means,
                g,
                cfg,
                reward_model,
                delta,
                max_batches,
                batch_size,
                sigma=sigma,
                rho=rho,
            )
        )
    summary = summarize(results)
    summary["runtime_ms"] = (time.perf_counter() - started) * 1000.0
    summary["method"] = cfg.name
    return summary


def aa_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    k, d = 10, 5
    means = aa_means(k, d, 0.50)
    g = np.full(d, 0.02)
    configs = [
        AlgoConfig("A/B-Bonferroni", interval="pairwise", warmup_batches=preset.max_batches + 1, confirmation_batches=999),
        AlgoConfig("SPRT-MO-SOPTIMA", interval="naive", warmup_batches=0, confirmation_batches=1, radius_scale=0.12),
        AlgoConfig("AV-Hoeffding", interval="cs", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
        AlgoConfig("AV-EB", interval="eb", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
        AlgoConfig("AV-EB-Delayed", interval="eb", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    rows = []
    runs = preset.n_runs if preset.n_runs < 100 else preset.n_runs * 2
    for idx, cfg in enumerate(configs):
        rows.append(
            run_replicates(
                seed + idx,
                runs,
                cfg,
                lambda: (lambda _t: means, means, g),
                "gaussian",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.20,
            )
        )
    return rows


def sample_efficiency_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    cfg = AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True)
    rows = []
    runs = max(8, preset.n_runs // 4)

    gap_summaries = []
    for gap in [0.08, 0.12, 0.16, 0.20, 0.24]:
        means = synthetic_means(20, 5, pareto_size=4, gap=gap)
        g = np.full(5, 0.03)
        gap_summaries.append(
            run_replicates(
                seed + int(gap * 1000),
                runs,
                cfg,
                lambda means=means, g=g: (lambda _t: means, means, g),
                "beta",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.12,
            )
        )
    row = average_named("Reward gap", gap_summaries)
    row["setting"] = "Gap"
    rows.append(row)

    d_summaries = []
    for d in [2, 5, 10, 20]:
        means = synthetic_means(20, d, pareto_size=4, gap=0.20)
        g = np.full(d, 0.03)
        d_summaries.append(
            run_replicates(
                seed + 1000 + d,
                runs,
                cfg,
                lambda means=means, g=g: (lambda _t: means, means, g),
                "beta",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.12,
            )
        )
    row = average_named("Objectives", d_summaries)
    row["setting"] = "$D$"
    rows.append(row)

    k_summaries = []
    for k in [10, 20, 50, 100]:
        d = 5
        means = synthetic_means(k, d, pareto_size=max(2, math.ceil(0.2 * k)), gap=0.22)
        g = np.full(d, 0.03)
        k_summaries.append(
            run_replicates(
                seed + 2000 + k,
                max(6, runs // 2),
                cfg,
                lambda means=means, g=g: (lambda _t: means, means, g),
                "beta",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.12,
            )
        )
    row = average_named("Arms", k_summaries)
    row["setting"] = "$K$"
    rows.append(row)
    return rows


def multiplicity_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    means = synthetic_means(50, 5, pareto_size=10, gap=0.24)
    g = np.full(5, 0.035)
    configs = [
        AlgoConfig("Bonferroni-CS", interval="pairwise", warmup_batches=5, confirmation_batches=3),
        AlgoConfig("Holm-CS", interval="cs", warmup_batches=5, confirmation_batches=3),
        AlgoConfig("Active-pair Holm", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    rows = []
    runs = max(8, preset.n_runs // 4)
    for idx, cfg in enumerate(configs):
        rows.append(
            run_replicates(
                seed + idx,
                runs,
                cfg,
                lambda: (lambda _t: means, means, g),
                "beta",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.12,
            )
        )
    return rows


def correlation_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    cfgs = [
        AlgoConfig("Bonferroni-CS", interval="pairwise", warmup_batches=5, confirmation_batches=3),
        AlgoConfig("Holm-CS", interval="cs", warmup_batches=5, confirmation_batches=3),
        AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    base_means = synthetic_means(12, 5, pareto_size=3, gap=0.22)
    base_g = np.full(5, 0.035)
    rows = []
    runs = max(8, preset.n_runs // 5)
    for rho in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        for c_idx, cfg in enumerate(cfgs):
            row = run_replicates(
                seed + int((rho + 1) * 100) + c_idx,
                runs,
                cfg,
                lambda: (lambda _t: base_means, base_means, base_g),
                "correlated_gaussian",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.10,
                rho=rho,
            )
            row["rho"] = rho
            rows.append(row)
    return rows


def nongaussian_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    cfg = AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True)
    means = synthetic_means(12, 5, pareto_size=3, gap=0.22)
    g = np.full(5, 0.035)
    models = [
        ("Bernoulli", "bernoulli"),
        ("Beta", "beta"),
        ("Poisson-clipped", "poisson"),
        ("Zero-inflated", "zero_inflated"),
        ("Lognormal-clipped", "lognormal"),
    ]
    rows = []
    runs = max(8, preset.n_runs // 3)
    for idx, (label, model) in enumerate(models):
        row = run_replicates(
            seed + idx,
            runs,
            cfg,
            lambda: (lambda _t: means, means, g),
            model,
            0.05,
            preset.max_batches,
            preset.batch_size,
            sigma=0.12,
        )
        row["distribution"] = label
        rows.append(row)
    return rows


def mde_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    cfg = AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True)
    means = synthetic_means(12, 5, pareto_size=3, gap=0.22)
    base_g = np.array([0.015, 0.02, 0.03, 0.04, 0.05])
    rows = []
    runs = max(8, preset.n_runs // 4)
    for idx, scale in enumerate([0.5, 1.0, 2.0, 4.0]):
        g = base_g * scale
        row = run_replicates(
            seed + idx,
            runs,
            cfg,
            lambda g=g: (lambda _t: means, means, g),
            "beta",
            0.05,
            preset.max_batches,
            preset.batch_size,
            sigma=0.12,
        )
        row["mde_scale"] = scale
        rows.append(row)
    return rows


def large_front_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    cfg = AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True)
    k, d = 20, 5
    rows = []
    runs = max(8, preset.n_runs // 5)
    for idx, ratio in enumerate([0.1, 0.3, 0.5, 0.8, 1.0]):
        s = max(1, int(round(k * ratio)))
        means = synthetic_means(k, d, pareto_size=s, gap=0.20)
        g = np.full(d, 0.03)
        row = run_replicates(
            seed + idx,
            runs,
            cfg,
            lambda means=means, g=g: (lambda _t: means, means, g),
            "beta",
            0.05,
            preset.max_batches,
            preset.batch_size,
            sigma=0.12,
        )
        row["front_ratio"] = ratio
        rows.append(row)
    return rows


def nonstationary_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    variants = [
        AlgoConfig("Original", interval="naive", warmup_batches=0, confirmation_batches=1, radius_scale=0.12),
        AlgoConfig("AV", interval="cs", warmup_batches=0, confirmation_batches=1),
        AlgoConfig("Delayed", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True),
    ]
    labels = {
        "novelty": "Novelty boost",
        "delayed": "Delayed effect",
        "drift": "Piecewise drift",
        "periodic": "Carryover",
    }
    g = np.full(3, 0.03)
    long_run = synthetic_means(4, 3, pareto_size=2, gap=0.18, base=0.50)
    rows = []
    runs = max(8, preset.n_runs // 2)
    for s_idx, kind in enumerate(["novelty", "delayed", "drift", "periodic"]):
        row: Dict[str, float] = {"environment": labels[kind]}
        for v_idx, cfg in enumerate(variants):
            summary = run_replicates(
                seed + 100 * s_idx + v_idx,
                runs,
                cfg,
                lambda kind=kind: (lambda t: stress_means(kind, t, preset.max_batches), long_run, g),
                "gaussian",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.10,
            )
            key = cfg.name.lower()
            row[f"{key}_wrong_elim"] = summary["false_suspension"]
            row[f"{key}_power"] = summary["power"]
            row[f"{key}_bad_exposure"] = summary["bad_arm_exposure"]
        rows.append(row)
    return rows


def scalability_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows = []
    for k, d in [(100, 5), (500, 5), (1000, 10)]:
        naive_times = []
        active_times = []
        active_pairs = []
        comparisons = []
        memories = []
        g = np.full(d, 0.02)
        for _ in range(preset.scalability_repeats):
            means = synthetic_means(k, d, pareto_size=max(2, min(8, k // 10)), gap=0.24, base=0.55)
            means += rng.normal(0, 0.01, size=(k, d))
            means = np.clip(means, 0.02, 0.98)
            counts = rng.integers(5000, 12000, size=k)
            sums = counts[:, None] * means
            start = time.perf_counter()
            lower, upper, _ = intervals(sums, counts, 0.05, "cs", k, d)
            dom, nodom = certificates(lower, upper, g)
            naive_elapsed = time.perf_counter() - start
            unresolved = ~(dom | nodom)
            np.fill_diagonal(unresolved, False)
            pair_idx = np.column_stack(np.where(unresolved))
            start = time.perf_counter()
            certificates_for_pairs(lower, upper, g, pair_idx)
            active_elapsed = time.perf_counter() - start
            active = np.ones(k, dtype=bool)
            naive_times.append(naive_elapsed * 1000)
            active_times.append(active_elapsed * 1000)
            active_pairs.append(active_pair_count(dom, nodom, active))
            comparisons.append(k * (k - 1))
            memories.append((lower.nbytes + upper.nbytes + dom.nbytes + nodom.nbytes) / (1024 * 1024))
        rows.append(
            {
                "setting": f"{k},{d}",
                "k": k,
                "d": d,
                "active_pairs": float(np.mean(active_pairs)),
                "naive_latency_ms": float(np.mean(naive_times)),
                "active_latency_ms": float(np.mean(active_times)),
                "speedup": float(np.mean(naive_times) / max(np.mean(active_times), 1e-12)),
                "latency_ms": float(np.mean(active_times)),
                "memory_mb": float(np.mean(memories)),
                "comparisons": float(np.mean(comparisons)),
            }
        )
    return rows


def synthetic_power_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    configs = [
        AlgoConfig("Peeking fixed-horizon test", interval="naive", warmup_batches=0, confirmation_batches=1, radius_scale=0.12),
        AlgoConfig("Legacy pairwise MO-SOPTIMA", interval="pairwise", warmup_batches=0, confirmation_batches=1),
        AlgoConfig("AV-MO-SOPTIMA", interval="cs", warmup_batches=3, confirmation_batches=2),
        AlgoConfig("AV-MO-SOPTIMA-UA", interval="cs", warmup_batches=3, confirmation_batches=2, uncertainty_allocation=True),
    ]
    rows = []
    for gap in [0.16, 0.20, 0.24]:
        means = synthetic_means(8, 4, pareto_size=2, gap=gap)
        g = np.full(4, 0.03)
        for idx, cfg in enumerate(configs):
            row = run_replicates(
                seed + int(gap * 1000) + idx,
                max(8, preset.n_runs // 2),
                cfg,
                lambda means=means, g=g: (lambda _t: means, means, g),
                "gaussian",
                0.05,
                preset.max_batches,
                preset.batch_size,
                sigma=0.12,
            )
            row["gap"] = gap
            rows.append(row)
    return rows


def ablation_experiment(preset: Preset, seed: int) -> List[Dict[str, float]]:
    means = synthetic_means(12, 5, pareto_size=3, gap=0.22)
    g_vec = np.array([0.015, 0.02, 0.03, 0.04, 0.05])
    g_scalar = np.full(5, float(np.mean(g_vec)))
    variants = [
        ("Full AV-MO-SOPTIMA", AlgoConfig("Full AV-MO-SOPTIMA", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True), g_vec),
        ("w/o CS", AlgoConfig("w/o CS", interval="naive", warmup_batches=5, confirmation_batches=3, radius_scale=0.12, uncertainty_allocation=True), g_vec),
        ("w/o delayed elimination", AlgoConfig("w/o delayed elimination", interval="cs", warmup_batches=0, confirmation_batches=1, uncertainty_allocation=True), g_vec),
        ("w/o active-pair pruning", AlgoConfig("w/o active-pair pruning", interval="cs", warmup_batches=5, confirmation_batches=3), g_vec),
        ("Bonferroni only", AlgoConfig("Bonferroni only", interval="pairwise", warmup_batches=5, confirmation_batches=3), g_vec),
        ("Scalar MDE", AlgoConfig("Scalar MDE", interval="cs", warmup_batches=5, confirmation_batches=3, uncertainty_allocation=True), g_scalar),
    ]
    rows = []
    runs = max(8, preset.n_runs // 3)
    for idx, (label, cfg, g) in enumerate(variants):
        row = run_replicates(
            seed + idx,
            runs,
            cfg,
            lambda g=g: (lambda _t: means, means, g),
            "beta",
            0.05,
            preset.max_batches,
            preset.batch_size,
            sigma=0.12,
        )
        row["variant"] = label
        rows.append(row)
    return rows


def public_benchmark_specs() -> List[Dict[str, object]]:
    return [
        {
            "dataset": "KuaiRec",
            "k": 20,
            "d": 5,
            "preprocessor": "public_preprocessors.py --dataset kuairec",
            "output": "arm_means.csv",
        },
        {
            "dataset": "LETOR-OHSUMED",
            "k": 12,
            "d": 4,
            "preprocessor": "public_preprocessors.py --dataset letor",
            "output": "arm_means.csv",
        }
    ]


def average_named(name: str, summaries: Sequence[Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k, v in summaries[0].items() if isinstance(v, (int, float))]
    row = {key: float(np.mean([s[key] for s in summaries])) for key in keys}
    row["method"] = name
    return row


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def num(x: float) -> str:
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.3f}"


def tex_escape(text: object) -> str:
    return str(text).replace("_", "\\_")


def write_latex_rows(
    out_dir: Path,
    aa: List[Dict[str, float]],
    sample_efficiency: List[Dict[str, float]],
    multiplicity: List[Dict[str, float]],
    nongaussian: List[Dict[str, float]],
    nonstat: List[Dict[str, float]],
    scalability: List[Dict[str, float]],
    public_specs: List[Dict[str, object]],
    ablation: List[Dict[str, float]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    aa_lines = []
    for row in aa:
        aa_lines.append(
            f"{row['method']} & {pct(row['fwer'])} & {pct(row['false_suspension'])} & "
            f"{num(row['avg_samples'])} & {pct(row['stop_rate'])} \\\\"
        )
    (out_dir / "table_aa_rows.tex").write_text("\n".join(aa_lines) + "\n")

    sample_lines = []
    for row in sample_efficiency:
        sample_lines.append(
            f"{row['setting']} & AV-MO-SOPTIMA & {pct(row['power'])} & {pct(row['precision'])} & "
            f"{pct(row['recall'])} & {num(row['avg_samples'])} & {pct(row['false_suspension'])} \\\\"
        )
    (out_dir / "table_sample_efficiency_rows.tex").write_text("\n".join(sample_lines) + "\n")

    mult_lines = []
    for row in multiplicity:
        mult_lines.append(
            f"{row['method']} & {pct(row['fwer'])} & {pct(row['power'])} & {num(row['avg_samples'])} & "
            f"{pct(row['false_suspension'])} & {num(row['active_pairs'])} \\\\"
        )
    (out_dir / "table_multiplicity_rows.tex").write_text("\n".join(mult_lines) + "\n")

    nongaussian_lines = []
    for row in nongaussian:
        nongaussian_lines.append(
            f"{row['distribution']} & {pct(row['power'])} & {pct(row['precision'])} & "
            f"{pct(row['recall'])} & {pct(row['false_suspension'])} & {num(row['avg_samples'])} \\\\"
        )
    (out_dir / "table_nongaussian_rows.tex").write_text("\n".join(nongaussian_lines) + "\n")

    nonstat_lines = []
    for row in nonstat:
        nonstat_lines.append(
            f"{row['environment']} & {pct(row['original_wrong_elim'])} & {pct(row['av_wrong_elim'])} & "
            f"{pct(row['delayed_wrong_elim'])} & {pct(row['delayed_power'])} \\\\"
        )
    (out_dir / "table_nonstationary_rows.tex").write_text("\n".join(nonstat_lines) + "\n")

    scalability_lines = []
    for row in scalability:
        scalability_lines.append(
            f"{int(row['k'])} & {int(row['d'])} & {num(row['comparisons'])} & "
            f"{num(row['active_pairs'])} & {row.get('naive_latency_ms', row['latency_ms']):.2f} & "
            f"{row.get('active_latency_ms', row['latency_ms']):.2f} & "
            f"{row.get('speedup', 1.0):.1f}$\\times$ & {row['memory_mb']:.2f} MB \\\\"
        )
    (out_dir / "table_scalability_rows.tex").write_text("\n".join(scalability_lines) + "\n")

    public_lines = []
    for row in public_specs:
        public_lines.append(
            f"{row['dataset']} & {row['k']} & {row['d']} & "
            f"\\texttt{{{tex_escape(row['preprocessor'])}}} & \\texttt{{{tex_escape(row['output'])}}} \\\\"
        )
    (out_dir / "table_public_rows.tex").write_text("\n".join(public_lines) + "\n")

    ablation_lines = []
    for row in ablation:
        ablation_lines.append(
            f"{row['variant']} & {pct(row['power'])} & {pct(row['false_suspension'])} & "
            f"{num(row['avg_samples'])} & {num(row['runtime_ms'])} ms \\\\"
        )
    (out_dir / "table_ablation_rows.tex").write_text("\n".join(ablation_lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=PRESETS.keys(), default="quick")
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--out-dir", type=Path, default=Path("Result/avmo"))
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    aa = aa_experiment(preset, args.seed)
    sample_efficiency = sample_efficiency_experiment(preset, args.seed + 5)
    synthetic = synthetic_power_experiment(preset, args.seed + 10)
    multiplicity = multiplicity_experiment(preset, args.seed + 15)
    correlation = correlation_experiment(preset, args.seed + 20)
    nongaussian = nongaussian_experiment(preset, args.seed + 25)
    mde = mde_experiment(preset, args.seed + 28)
    large_front = large_front_experiment(preset, args.seed + 29)
    nonstat = nonstationary_experiment(preset, args.seed + 30)
    scalability = scalability_experiment(preset, args.seed + 40)
    ablation = ablation_experiment(preset, args.seed + 50)
    public_specs = public_benchmark_specs()

    write_csv(out_dir / f"aa_calibration_{args.preset}.csv", aa)
    write_csv(out_dir / f"sample_efficiency_{args.preset}.csv", sample_efficiency)
    write_csv(out_dir / f"synthetic_power_{args.preset}.csv", synthetic)
    write_csv(out_dir / f"multiplicity_{args.preset}.csv", multiplicity)
    write_csv(out_dir / f"correlation_{args.preset}.csv", correlation)
    write_csv(out_dir / f"nongaussian_{args.preset}.csv", nongaussian)
    write_csv(out_dir / f"mde_sensitivity_{args.preset}.csv", mde)
    write_csv(out_dir / f"large_front_{args.preset}.csv", large_front)
    write_csv(out_dir / f"nonstationarity_{args.preset}.csv", nonstat)
    write_csv(out_dir / f"scalability_{args.preset}.csv", scalability)
    write_csv(out_dir / f"ablation_{args.preset}.csv", ablation)
    write_csv(out_dir / "public_benchmark_specs.csv", public_specs)
    write_latex_rows(out_dir, aa, sample_efficiency, multiplicity, nongaussian, nonstat, scalability, public_specs, ablation)

    print(f"Wrote AV-MO-SOPTIMA experiment outputs to {out_dir}")
    print(f"Preset: {args.preset}; runs per main condition: {preset.n_runs}")
    print("Main LaTeX rows:", out_dir / "table_*_rows.tex")


if __name__ == "__main__":
    main()
