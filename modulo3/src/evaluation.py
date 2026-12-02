from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def rank_for_user(model, user_id: int, candidates: list[int]) -> list[tuple[int, float]]:
    scores = model.score(user_id, candidates)
    ranking = sorted(zip(candidates, scores), key=lambda x: (-float(x[1]), int(x[0])))
    return [(int(item), float(score)) for item, score in ranking]


def precision_recall_ndcg(
    model,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    destination_ids: list[int],
    k_values: list[int],
    positive_threshold: float = 4.0,
    cold_threshold: int = 2,
) -> tuple[dict, pd.DataFrame, dict]:
    seen = defaultdict(set)
    for frame in (train, val):
        for row in frame.itertuples(index=False):
            seen[row.UserID].add(row.DestinationID)
    relevant = defaultdict(set)
    for row in test.itertuples(index=False):
        if row.rating >= positive_threshold:
            relevant[row.UserID].add(row.DestinationID)

    max_k = max(k_values)
    rows = []
    cold_rows = []
    warm_rows = []
    all_recommendations: dict[int, list[int]] = {}
    train_counts = train.groupby("UserID").size().to_dict()

    for user_id in sorted(relevant):
        candidates = [item for item in destination_ids if item not in seen[user_id]]
        ranking = rank_for_user(model, user_id, candidates)[:max_k]
        all_recommendations[user_id] = [item for item, _ in ranking]
        target = relevant[user_id]
        for k in k_values:
            top_items = [item for item, _ in ranking[:k]]
            precision = len(target.intersection(top_items)) / k
            recall = len(target.intersection(top_items)) / len(target) if target else 0.0
            dcg = sum(
                1.0 / np.log2(pos + 2)
                for pos, item in enumerate(top_items)
                if item in target
            )
            ideal_count = min(len(target), k)
            idcg = sum(1.0 / np.log2(pos + 2) for pos in range(ideal_count))
            ndcg = dcg / idcg if idcg else 0.0
            row = {
                "user_id": user_id,
                "K": k,
                "precision": precision,
                "recall": recall,
                "ndcg": ndcg,
                "train_interactions": train_counts.get(user_id, 0),
            }
            rows.append(row)
            if train_counts.get(user_id, 0) <= cold_threshold:
                cold_rows.append(row)
            else:
                warm_rows.append(row)

    per_user = pd.DataFrame(rows)
    metrics = {}
    for k in k_values:
        subset = per_user[per_user["K"] == k]
        metrics[int(k)] = {
            "precision": float(subset["precision"].mean()),
            "recall": float(subset["recall"].mean()),
            "ndcg": float(subset["ndcg"].mean()),
            "users_evaluated": int(subset["user_id"].nunique()),
        }

    cold = _aggregate_segment(cold_rows)
    warm = _aggregate_segment(warm_rows)
    return metrics, per_user, {"cold": cold, "warm": warm}


def _aggregate_segment(rows: list[dict]) -> dict:
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    result = {}
    for k in sorted(frame["K"].unique()):
        subset = frame[frame["K"] == k]
        result[int(k)] = {
            "precision": float(subset["precision"].mean()),
            "recall": float(subset["recall"].mean()),
            "ndcg": float(subset["ndcg"].mean()),
            "users": int(subset["user_id"].nunique()),
        }
    return result


def catalog_metrics(
    recommendations: dict[int, list[int]],
    destination_ids: list[int],
    k: int,
) -> dict:
    counts = defaultdict(int)
    for items in recommendations.values():
        for item in items[:k]:
            counts[item] += 1
    recommended = sum(count > 0 for count in counts.values())
    coverage = recommended / len(destination_ids)
    values = np.asarray([counts[item] for item in destination_ids], dtype=float)
    total = values.sum()
    top10_share = float(
        np.sort(values)[-min(10, len(values)):].sum() / total
    ) if total else 0.0

    sorted_values = np.sort(values)
    cumulative = np.cumsum(sorted_values)
    gini = float(
        (2 * np.sum((np.arange(1, len(sorted_values) + 1) * sorted_values))) /
        (len(sorted_values) * cumulative[-1])
        - (len(sorted_values) + 1) / len(sorted_values)
    ) if total else 0.0
    return {
        "catalog_coverage": coverage,
        "top10_destination_share": top10_share,
        "gini": gini,
        "unique_destinations_recommended": recommended,
    }

