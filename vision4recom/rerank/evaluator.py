"""Standard ranking metrics for MIND impression predictions."""

from __future__ import annotations

import math
from statistics import mean
from typing import Any


def evaluate_ranking(ranking: list[str], labels: dict[str, int]) -> dict[str, float]:
    ordered_labels = [int(labels.get(news_id, 0)) for news_id in ranking]
    positives = sum(ordered_labels)
    negatives = len(ordered_labels) - positives
    positive_ranks = [index + 1 for index, label in enumerate(ordered_labels) if label == 1]
    metrics = {
        "mrr": 1.0 / min(positive_ranks) if positive_ranks else 0.0,
        "ndcg_5": _ndcg(ordered_labels, 5),
        "ndcg_10": _ndcg(ordered_labels, 10),
        "hit_1": float(bool(ordered_labels and ordered_labels[0] == 1)),
        "mean_positive_rank": mean(positive_ranks) if positive_ranks else float(len(ranking) + 1),
    }
    metrics["auc"] = _auc_from_order(ordered_labels) if positives and negatives else float("nan")
    return metrics


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = ("auc", "mrr", "ndcg_5", "ndcg_10", "hit_1", "mean_positive_rank")
    summary: dict[str, Any] = {"num_impressions": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows if name in row and math.isfinite(float(row[name]))]
        summary[name] = mean(values) if values else None
    statuses: dict[str, int] = {}
    for row in rows:
        status = str(row.get("parse_status", "unknown"))
        statuses[status] = statuses.get(status, 0) + 1
    summary["parse_status_counts"] = statuses
    summary["avg_latency_seconds"] = mean(
        [float(row.get("latency_seconds", 0.0)) for row in rows]
    ) if rows else 0.0
    summary["total_prompt_tokens"] = sum(int(row.get("prompt_tokens", 0)) for row in rows)
    summary["total_completion_tokens"] = sum(int(row.get("completion_tokens", 0)) for row in rows)
    return summary


def _dcg(labels: list[int], k: int) -> float:
    return sum((2**label - 1) / math.log2(index + 2) for index, label in enumerate(labels[:k]))


def _ndcg(labels: list[int], k: int) -> float:
    ideal = sorted(labels, reverse=True)
    ideal_dcg = _dcg(ideal, k)
    return _dcg(labels, k) / ideal_dcg if ideal_dcg else 0.0


def _auc_from_order(labels: list[int]) -> float:
    """Pairwise AUC where earlier positions have higher scores."""
    positives = [index for index, label in enumerate(labels) if label == 1]
    negatives = [index for index, label in enumerate(labels) if label == 0]
    wins = sum(1 for positive in positives for negative in negatives if positive < negative)
    return wins / (len(positives) * len(negatives))
