"""Strict-but-resilient parsing of LLM listwise rankings."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedRanking:
    ranking: list[str]
    scores: dict[str, float]
    reasons: dict[str, str]
    status: str
    error: str | None = None


def parse_ranking(content: str | None, candidate_ids: list[str]) -> ParsedRanking:
    allowed = set(candidate_ids)
    try:
        payload = _extract_json(content or "")
        raw_ranking = payload.get("ranking") if isinstance(payload, dict) else payload
        if not isinstance(raw_ranking, list):
            raise ValueError("ranking is not a list")
        ranking: list[str] = []
        scores: dict[str, float] = {}
        reasons: dict[str, str] = {}
        for item in raw_ranking:
            if isinstance(item, str):
                news_id = item.strip()
                score = None
                reason = ""
            elif isinstance(item, dict):
                news_id = str(item.get("news_id", "") or "").strip()
                score = _valid_score(item.get("score"))
                reason = str(item.get("reason", "") or "").strip()
            else:
                continue
            if news_id not in allowed or news_id in ranking:
                continue
            ranking.append(news_id)
            if score is not None:
                scores[news_id] = score
            if reason:
                reasons[news_id] = reason
        if not ranking:
            raise ValueError("no valid candidate IDs in ranking")
        missing = [news_id for news_id in candidate_ids if news_id not in ranking]
        ranking.extend(missing)
        status = "ok" if not missing and len(raw_ranking) == len(candidate_ids) else "repaired"
        return ParsedRanking(ranking, _complete_scores(ranking, scores), reasons, status)
    except (ValueError, json.JSONDecodeError) as exc:
        return ParsedRanking(
            ranking=list(candidate_ids),
            scores=_complete_scores(candidate_ids, {}),
            reasons={},
            status="fallback",
            error=str(exc),
        )


def parse_index_ranking(content: str | None, candidate_ids: list[str]) -> ParsedRanking:
    """Parse a one-based candidate-index ranking and map it back to news IDs."""
    size = len(candidate_ids)
    try:
        payload = _extract_json(content or "")
        raw_ranking = payload.get("ranking") if isinstance(payload, dict) else payload
        if not isinstance(raw_ranking, list):
            raise ValueError("ranking is not a list")

        indices: list[int] = []
        duplicate_indices: list[int] = []
        out_of_range: list[Any] = []
        invalid_items: list[Any] = []
        for item in raw_ranking:
            if isinstance(item, bool):
                invalid_items.append(item)
                continue
            if isinstance(item, int):
                index = item
            elif isinstance(item, str) and item.strip().isdigit():
                index = int(item.strip())
            else:
                invalid_items.append(item)
                continue
            if not 1 <= index <= size:
                out_of_range.append(item)
                continue
            if index in indices:
                duplicate_indices.append(index)
                continue
            indices.append(index)

        if not indices:
            raise ValueError("no valid candidate indices in ranking")
        missing_indices = [index for index in range(1, size + 1) if index not in indices]
        indices.extend(missing_indices)
        ranking = [candidate_ids[index - 1] for index in indices]
        repaired = bool(
            duplicate_indices
            or out_of_range
            or invalid_items
            or missing_indices
            or len(raw_ranking) != size
        )
        diagnostics: list[str] = []
        if duplicate_indices:
            diagnostics.append(f"duplicates={duplicate_indices}")
        if out_of_range:
            diagnostics.append(f"out_of_range={out_of_range}")
        if invalid_items:
            diagnostics.append(f"invalid_items={invalid_items}")
        if missing_indices:
            diagnostics.append(f"missing={missing_indices}")
        return ParsedRanking(
            ranking=ranking,
            scores={},
            reasons={},
            status="repaired" if repaired else "ok",
            error="; ".join(diagnostics) or None,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return ParsedRanking(
            ranking=list(candidate_ids),
            scores={},
            reasons={},
            status="fallback",
            error=str(exc),
        )


def _extract_json(content: str) -> Any:
    text = content.strip()
    if not text:
        raise ValueError("empty response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1).strip())
    start = min((pos for pos in (text.find("{"), text.find("[")) if pos >= 0), default=-1)
    end = max(text.rfind("}"), text.rfind("]"))
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("no JSON object found")


def _valid_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return min(1.0, max(0.0, score))


def _complete_scores(ranking: list[str], supplied: dict[str, float]) -> dict[str, float]:
    """Use order-based scores to guarantee strict comparability for metric computation."""
    size = max(len(ranking), 1)
    scores: dict[str, float] = {}
    previous = 1.0
    for index, news_id in enumerate(ranking):
        default = (size - index) / size
        score = min(previous, supplied.get(news_id, default))
        scores[news_id] = score
        previous = max(0.0, score - 1e-9)
    return scores
