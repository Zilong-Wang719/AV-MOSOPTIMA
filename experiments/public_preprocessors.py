"""Public-data preprocessors for AV-MO-SOPTIMA benchmarks.

The paper's public-data experiments use datasets that are downloaded outside
the repository. This script converts local copies into compact arm-objective
tables consumed by the experiment runner.

Examples:
    python experiments/public_preprocessors.py --dataset mslr \
        --input /path/to/MSLR-WEB30K/Fold1/test.txt --out-dir Result/public/mslr

    python experiments/public_preprocessors.py --dataset letor \
        --input /path/to/LETOR/OHSUMED/Data/Fold1/testset.txt \
        --out-dir Result/public/letor_ohsumed

    python experiments/public_preprocessors.py --dataset kuairec \
        --input /path/to/KuaiRec/big_matrix.csv --out-dir Result/public/kuairec

    python experiments/public_preprocessors.py --dataset kuairand \
        --input /path/to/KuaiRand/random_exposure.csv --out-dir Result/public/kuairand
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


OBJECTIVES = ["engagement", "watch", "completion", "popularity_safety", "diversity"]


def first_existing(columns: Sequence[str], aliases: Sequence[str]) -> str | None:
    lowered = {c.lower(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def resolve_csv_path(path: Path) -> Path:
    if path.is_dir():
        candidates = sorted(path.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No CSV file found under {path}")
        return candidates[0]
    return path


def csv_columns(path: Path) -> List[str]:
    path = resolve_csv_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or []


def iter_csv_rows(path: Path) -> Iterable[Dict[str, str]]:
    path = resolve_csv_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def as_float(row: Dict[str, str], column: str | None, default: float = 0.0) -> float:
    if column is None:
        return default
    try:
        val = row.get(column, "")
        if val == "":
            return default
        return float(val)
    except ValueError:
        return default


def parse_category_tokens(value: str) -> List[str]:
    if value == "":
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return [value]
    if isinstance(parsed, (list, tuple)):
        return [str(x) for x in parsed]
    return [str(parsed)]


def load_item_categories(path: Path | None) -> Dict[str, str]:
    if path is None:
        return {}
    path = resolve_csv_path(path)
    columns = csv_columns(path)
    item_col = first_existing(columns, ["video_id", "photo_id", "item_id", "item", "vid"])
    cat_col = first_existing(columns, ["feat", "category", "category_id", "tag", "video_type"])
    if item_col is None or cat_col is None:
        raise ValueError("Expected item metadata columns such as video_id and feat/category.")
    item_to_category: Dict[str, str] = {}
    for row in iter_csv_rows(path):
        tokens = parse_category_tokens(row.get(cat_col, ""))
        item_to_category[row[item_col]] = "|".join(tokens) if tokens else row.get(cat_col, "")
    return item_to_category


def normalize(values: np.ndarray) -> np.ndarray:
    lo = np.nanmin(values)
    hi = np.nanmax(values)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def write_arm_means(out_dir: Path, filename: str, means: np.ndarray, objectives: Sequence[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm_id", *objectives])
        for arm_id, row in enumerate(means):
            writer.writerow([arm_id, *[f"{x:.8f}" for x in row]])


def policy_weights(k: int, d: int) -> np.ndarray:
    rng = np.random.default_rng(20260512)
    base = np.eye(d)
    weights = [base[i % d] for i in range(min(k, d))]
    while len(weights) < k:
        w = rng.dirichlet(np.ones(d))
        weights.append(w)
    return np.asarray(weights[:k])


def preprocess_recommender_csv(
    dataset: str,
    input_path: Path,
    out_dir: Path,
    k: int,
    item_meta_path: Path | None = None,
) -> None:
    input_path = resolve_csv_path(input_path)
    columns = csv_columns(input_path)
    if not columns:
        raise ValueError(f"{input_path} is empty")

    user_col = first_existing(columns, ["user_id", "userid", "user", "uid"])
    item_col = first_existing(columns, ["video_id", "photo_id", "item_id", "item", "vid"])
    click_col = first_existing(columns, ["click", "is_click", "clicked", "is_click_video"])
    duration_col = first_existing(columns, ["video_duration", "duration_ms", "duration"])
    watch_col = first_existing(columns, ["watch_ratio", "play_ratio", "watch", "play_duration", "duration"])
    like_col = first_existing(columns, ["like", "is_like", "liked"])
    neg_col = first_existing(columns, ["negative", "dislike", "hate", "is_dislike", "not_interested"])
    cat_col = first_existing(columns, ["category", "category_id", "tag", "video_type"])
    item_to_category = load_item_categories(item_meta_path)
    if user_col is None or item_col is None:
        raise ValueError("Expected user and item/video columns; pass a CSV with user_id and video_id/item_id fields.")

    item_counts: Dict[str, int] = defaultdict(int)
    cat_counts: Dict[str, int] = defaultdict(int)
    watch_min, watch_max = float("inf"), float("-inf")
    n_rows = 0
    for row in iter_csv_rows(input_path):
        n_rows += 1
        item = row[item_col]
        item_counts[item] += 1
        category = row[cat_col] if cat_col else item_to_category.get(item)
        if category is not None:
            cat_counts[category] += 1
        raw_watch = as_float(row, watch_col, 0.0)
        raw_duration = max(as_float(row, duration_col, 0.0), 1.0)
        watch = raw_watch / raw_duration if watch_col and duration_col and raw_watch > 1.0 else raw_watch
        watch_min = min(watch_min, watch)
        watch_max = max(watch_max, watch)
    if n_rows == 0:
        raise ValueError(f"{input_path} is empty")

    item_pop_values = np.array(list(item_counts.values()), dtype=float)
    item_pop_norm = normalize(item_pop_values)
    item_to_penalty = {item: item_pop_norm[idx] for idx, item in enumerate(item_counts.keys())}

    if cat_col or item_to_category:
        raw_div = np.array([1.0 / math.sqrt(max(1, count)) for count in cat_counts.values()], dtype=float)
        norm_div = normalize(raw_div)
        cat_to_diversity = {cat: norm_div[idx] for idx, cat in enumerate(cat_counts.keys())}
    else:
        raw_div = np.array([1.0 / math.sqrt(max(1, count)) for count in item_counts.values()], dtype=float)
        norm_div = normalize(raw_div)
        item_to_diversity = {item: norm_div[idx] for idx, item in enumerate(item_counts.keys())}

    weights = policy_weights(k, len(OBJECTIVES))
    best_scores: Dict[str, np.ndarray] = {}
    best_rewards: Dict[str, np.ndarray] = {}
    denom = max(watch_max - watch_min, 1e-12)

    for row in iter_csv_rows(input_path):
        user = row[user_col]
        item = row[item_col]
        raw_watch = as_float(row, watch_col, 0.0)
        raw_duration = max(as_float(row, duration_col, 0.0), 1.0)
        watch = raw_watch / raw_duration if watch_col and duration_col and raw_watch > 1.0 else raw_watch
        watch_nonneg = max(0.0, watch)
        watch_score = min(1.0, watch_nonneg)
        engagement = as_float(row, click_col, min(1.0, math.log1p(watch_nonneg) / math.log1p(5.0)))
        completion = as_float(row, like_col, min(1.0, max(0.0, (watch_nonneg - 0.5) / 1.5)))
        popularity_safety = 1.0 - as_float(row, neg_col, item_to_penalty.get(item, 0.0))
        category = row[cat_col] if cat_col else item_to_category.get(item)
        if category is not None:
            diversity = cat_to_diversity.get(category, 0.0)
        else:
            diversity = item_to_diversity.get(item, 0.0)
        reward = np.array([
            engagement,
            watch_score if watch_max > 1.0 else (watch - watch_min) / denom,
            completion,
            popularity_safety,
            diversity,
        ], dtype=float)
        reward = np.clip(reward, 0.0, 1.0)
        scores = weights @ reward - 0.05 * item_to_penalty.get(item, 0.0)
        if user not in best_scores:
            best_scores[user] = np.full(k, -np.inf)
            best_rewards[user] = np.zeros((k, len(OBJECTIVES)))
        improved = scores > best_scores[user]
        if np.any(improved):
            best_scores[user][improved] = scores[improved]
            best_rewards[user][improved] = reward

    contexts = len(best_rewards)
    totals = np.zeros((k, len(OBJECTIVES)))
    for rewards in best_rewards.values():
        totals += rewards

    means = totals / max(1, contexts)
    output = "arm_means.csv" if dataset == "kuairec" else "logged_policy_rewards.csv"
    write_arm_means(out_dir, output, means, OBJECTIVES)
    write_arm_means(out_dir, "arm_means.csv", means, OBJECTIVES)


def parse_letor(path: Path, max_queries: int | None = None) -> Dict[str, List[Tuple[int, Dict[int, float]]]]:
    groups: Dict[str, List[Tuple[int, Dict[int, float]]]] = defaultdict(list)
    seen_qids: set[str] = set()
    with path.open() as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            rel = int(float(parts[0]))
            qid = parts[1].split(":", 1)[1]
            if max_queries is not None and qid not in seen_qids and len(seen_qids) >= max_queries:
                break
            seen_qids.add(qid)
            feats: Dict[int, float] = {}
            for token in parts[2:]:
                idx, value = token.split(":", 1)
                feats[int(idx) - 1] = float(value)
            groups[qid].append((rel, feats))
    return groups


def dcg(rels: np.ndarray, k: int = 10) -> float:
    rels = rels[:k]
    denom = np.log2(np.arange(2, rels.size + 2))
    return float(np.sum((2**rels - 1) / denom))


def ndcg_at_k(rels: np.ndarray, k: int = 10) -> float:
    ideal = np.sort(rels)[::-1]
    denom = dcg(ideal, k)
    return 0.0 if denom == 0 else dcg(rels, k) / denom


def err_at_k(rels: np.ndarray, k: int = 10, max_rel: int = 4) -> float:
    err = 0.0
    p_continue = 1.0
    for rank, rel in enumerate(rels[:k], start=1):
        gain = (2**rel - 1) / (2**max_rel)
        err += p_continue * gain / rank
        p_continue *= 1.0 - gain
    return float(err)


def preprocess_mslr(input_path: Path, out_dir: Path, k: int, max_queries: int | None) -> None:
    if input_path.is_dir():
        candidates = sorted(input_path.glob("**/test.txt")) or sorted(input_path.glob("**/vali.txt")) or sorted(input_path.glob("**/*.txt"))
        if not candidates:
            raise FileNotFoundError(f"No LETOR text file found under {input_path}")
        input_path = candidates[0]

    groups = parse_letor(input_path, max_queries=max_queries)
    if not groups:
        raise ValueError(f"No query groups parsed from {input_path}")
    feature_dim = 1 + max(
        idx
        for docs in groups.values()
        for _, feat_dict in docs
        for idx in feat_dict.keys()
    )
    max_rel = max(rel for docs in groups.values() for rel, _ in docs)

    rng = np.random.default_rng(20260512)
    ranker_weights = []
    first = np.zeros(feature_dim)
    first[0] = 1.0
    ranker_weights.append(first)
    early = np.zeros(feature_dim)
    early[: min(10, feature_dim)] = 1.0 / min(10, feature_dim)
    ranker_weights.append(early)
    middle = np.zeros(feature_dim)
    lo, hi = min(10, feature_dim), min(30, feature_dim)
    if hi > lo:
        middle[lo:hi] = 1.0 / (hi - lo)
    else:
        middle[:] = 1.0 / feature_dim
    ranker_weights.append(middle)
    while len(ranker_weights) < k:
        mask = rng.choice(feature_dim, size=min(16, feature_dim), replace=False)
        w = np.zeros(feature_dim)
        w[mask] = rng.normal(0, 1, size=mask.size)
        ranker_weights.append(w)
    ranker_weights = np.vstack(ranker_weights[:k])

    totals = np.zeros((k, 4))
    for docs in groups.values():
        rels = np.array([rel for rel, _ in docs], dtype=float)
        feats = np.zeros((len(docs), feature_dim), dtype=float)
        for row_idx, (_, feat_dict) in enumerate(docs):
            for col_idx, value in feat_dict.items():
                feats[row_idx, col_idx] = value
        feat_norm = np.nan_to_num((feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6))
        tail = 1.0 if rels.max(initial=0) <= 1 else 0.0
        for arm in range(k):
            scores = feat_norm @ ranker_weights[arm]
            order = np.argsort(scores)[::-1]
            ranked_rels = rels[order]
            top_feats = feat_norm[order[:10], :5]
            diversity = float(np.mean(np.std(top_feats, axis=0))) if top_feats.size else 0.0
            latency = 1.0 - min(1.0, np.count_nonzero(ranker_weights[arm]) / max(1, feature_dim))
            totals[arm] += np.array([
                ndcg_at_k(ranked_rels, 10),
                err_at_k(ranked_rels, 10, max_rel=max(1, int(max_rel))),
                diversity,
                max(ndcg_at_k(ranked_rels, 10), latency) if tail else latency,
            ])

    means = totals / max(1, len(groups))
    means[:, 2] = normalize(means[:, 2])
    clipped = np.clip(means, 0.0, 1.0)
    objectives = ["ndcg10", "err10", "diversity10", "tail_or_latency"]
    write_arm_means(out_dir, "ranker_objectives.csv", clipped, objectives)
    write_arm_means(out_dir, "arm_means.csv", clipped, objectives)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["kuairec", "kuairand", "letor", "mslr"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--item-meta", type=Path, default=None)
    args = parser.parse_args()

    if args.dataset in {"letor", "mslr"}:
        preprocess_mslr(args.input, args.out_dir, args.k or 10, args.max_queries)
    else:
        preprocess_recommender_csv(args.dataset, args.input, args.out_dir, args.k or 20, args.item_meta)
    print(f"Wrote {args.dataset} benchmark files to {args.out_dir}")


if __name__ == "__main__":
    main()
