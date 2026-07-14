#!/usr/bin/env python3
"""Evaluate saved MIND rankings without exposing labels to the reranker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision4recom.rerank import evaluate_ranking, summarize_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate listwise MIND reranking outputs.")
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--rankings", default="data/rerank/llm_rankings.jsonl")
    parser.add_argument("--out", default="data/rerank/evaluation.json")
    parser.add_argument("--per-impression-out", default="data/rerank/per_impression_metrics.jsonl")
    return parser.parse_args()


def load_labels(path: Path, wanted: set[str]) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
    labels: dict[str, dict[str, int]] = {}
    original_orders: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            data = json.loads(line)
            impression_id = str(data.get("impression_id", "") or "")
            if impression_id not in wanted:
                continue
            row_labels: dict[str, int] = {}
            order: list[str] = []
            for item in data.get("impressions", []):
                if not isinstance(item, dict):
                    continue
                news_id = str(item.get("news_id", "") or "")
                label = item.get("label")
                if news_id and label in (0, 1):
                    order.append(news_id)
                    row_labels[news_id] = int(label)
            labels[impression_id] = row_labels
            original_orders[impression_id] = order
    return labels, original_orders


def load_rankings(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("impression_id") and isinstance(data.get("ranking"), list):
                rows.append(data)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    args = parse_args()
    ranking_rows = load_rankings(Path(args.rankings).expanduser().resolve())
    wanted = {str(row["impression_id"]) for row in ranking_rows}
    labels, original_orders = load_labels(Path(args.behaviors).expanduser().resolve(), wanted)
    llm_metrics: list[dict[str, Any]] = []
    input_metrics: list[dict[str, Any]] = []
    original_metrics: list[dict[str, Any]] = []
    per_impression: list[dict[str, Any]] = []

    for row in ranking_rows:
        impression_id = str(row["impression_id"])
        row_labels = labels.get(impression_id)
        if not row_labels:
            continue
        ranking = [str(item) for item in row["ranking"] if str(item) in row_labels]
        input_order = [str(item) for item in row.get("input_order", []) if str(item) in row_labels]
        original_order = original_orders[impression_id]
        if set(ranking) != set(row_labels):
            continue
        llm = evaluate_ranking(ranking, row_labels)
        shuffled = evaluate_ranking(input_order, row_labels)
        original = evaluate_ranking(original_order, row_labels)
        usage = row.get("usage", {}) if isinstance(row.get("usage"), dict) else {}
        common = {
            "parse_status": row.get("parse_status", "unknown"),
            "latency_seconds": row.get("latency_seconds", 0.0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        llm_metrics.append({**llm, **common})
        input_metrics.append(shuffled)
        original_metrics.append(original)
        per_impression.append({
            "impression_id": impression_id,
            "candidate_count": len(ranking),
            "positive_count": sum(row_labels.values()),
            "parse_status": common["parse_status"],
            "llm": llm,
            "shuffled_input_baseline": shuffled,
            "original_order_baseline": original,
        })

    payload = {
        "llm_reranker": summarize_metrics(llm_metrics),
        "shuffled_input_baseline": summarize_metrics(input_metrics),
        "original_order_baseline": summarize_metrics(original_metrics),
    }
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(Path(args.per_impression_out).expanduser().resolve(), per_impression)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
