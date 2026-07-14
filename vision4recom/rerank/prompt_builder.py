"""Prompt construction for listwise MIND reranking."""

from __future__ import annotations

import json


def build_rerank_messages(
    impression_id: str,
    user_profile: str,
    candidates: list[dict[str, str]],
) -> list[dict[str, str]]:
    candidate_ids = [item["news_id"] for item in candidates]
    system_prompt = """You are a listwise news recommendation reranker.

Rank every candidate by how likely the profiled user is to click it at the current impression.
Use only the supplied user profile and candidate profiles. Candidate labels and outcomes are unavailable.

Ranking principles:
- Match durable and recent interests, topics, entities, audience intent, and content style.
- Respect uncertainty in sparse or mixed user profiles.
- Compare candidates against each other; do not favor their input positions.
- Do not omit, duplicate, rename, or invent candidate IDs.

Return JSON only in this exact shape:
{"ranking":[{"news_id":"ID","score":0.0,"reason":"short reason"}]}

The ranking array must contain every supplied ID exactly once, best first. Scores must be finite numbers
between 0 and 1 and should be non-increasing. Reasons must not mention hidden labels or click outcomes.
"""
    user_payload = {
        "impression_id": impression_id,
        "user_profile": user_profile,
        "candidate_ids": candidate_ids,
        "candidates": candidates,
    }
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]
