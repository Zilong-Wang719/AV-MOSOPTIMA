"""Create a non-trivial public-data-derived Pareto benchmark.

Public-data policy or ranker generators can produce an all-Pareto front because
objectives trade off strongly. For the paper's public benchmark we keep several
public-data-derived means as Pareto parents and add dominated variants obtained
by uniformly degrading those parents. This preserves public-data objective
scales while creating a benchmark with a decision-relevant Pareto set.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_means(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        objectives = [name for name in (reader.fieldnames or []) if name != "arm_id"]
        rows = sorted(reader, key=lambda row: int(row["arm_id"]))
    return objectives, np.array([[float(row[obj]) for obj in objectives] for row in rows], dtype=float)


def write_means(path: Path, objectives: list[str], means: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm_id", *objectives])
        for arm, row in enumerate(means):
            writer.writerow([arm, *[f"{x:.8f}" for x in row]])


def dominates(a: np.ndarray, b: np.ndarray, g: np.ndarray) -> bool:
    return bool(np.all(a >= b) and np.any(a >= b + g))


def pareto_set(means: np.ndarray, g: np.ndarray) -> tuple[int, ...]:
    keep = []
    for i in range(means.shape[0]):
        if not any(j != i and dominates(means[j], means[i], g) for j in range(means.shape[0])):
            keep.append(i)
    return tuple(keep)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("Result/public/kuairec/arm_means.csv"))
    parser.add_argument("--output", type=Path, default=Path("Result/public/kuairec_nontrivial/arm_means.csv"))
    parser.add_argument("--parents", type=int, default=6)
    parser.add_argument("--arms", type=int, default=20)
    parser.add_argument("--mde", type=float, default=0.02)
    parser.add_argument("--loss-min", type=float, default=0.22)
    parser.add_argument("--loss-max", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=20260512)
    args = parser.parse_args()

    objectives, raw = read_means(args.input)
    rng = np.random.default_rng(args.seed)
    g = np.full(raw.shape[1], args.mde)
    pareto_ids = list(pareto_set(raw, g))
    if len(pareto_ids) >= args.parents:
        scores = raw[pareto_ids].mean(axis=1)
        parent_ids = np.array(pareto_ids, dtype=int)[np.argsort(scores)[::-1][: args.parents]]
    else:
        scores = raw.mean(axis=1)
        parent_ids = np.argsort(scores)[::-1][: args.parents]
    parents = raw[parent_ids]
    rows = [*parents]
    while len(rows) < args.arms:
        parent = parents[len(rows) % args.parents]
        loss = rng.uniform(args.loss_min, args.loss_max, size=parent.size)
        rows.append(np.clip(parent - loss, 0.0, 1.0))
    means = np.vstack(rows)
    write_means(args.output, objectives, means)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
