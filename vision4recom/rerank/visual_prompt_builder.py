"""Multimodal prompt construction for visual MIND reranking."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any


def image_data_url(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".") or "png"
    if suffix == "jpg":
        suffix = "jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{suffix};base64,{encoded}"


def build_visual_rerank_messages(
    impression_id: str,
    user_profile: str,
    candidates: list[dict[str, str]],
    board_path: str | Path,
    *,
    image_detail: str = "high",
    ranking_protocol: str = "indices",
) -> list[dict[str, Any]]:
    candidate_count = len(candidates)
    common = """You are a listwise news recommendation reranker.

Rank every candidate by how likely the profiled user is to click it at the current impression.
The candidate profiles are shown in one image and numbered with one-based indices such as [1], [2], and [3].
Candidate labels and outcomes are unavailable. Do not favor image position or input order.
"""
    if ranking_protocol == "indices":
        output_instruction = """

Return JSON only in this exact shape:
{"ranking":[1,2,3]}

Return only the candidate indices, best first. Include every integer from 1 through the supplied
candidate count exactly once. Do not return news IDs, scores, reasons, explanations, or Markdown.
"""
    elif ranking_protocol == "news_ids":
        output_instruction = """

Return JSON only in this exact shape:
{"ranking":[{"news_id":"ID","score":0.0,"reason":"short reason"}]}

Include every supplied news ID exactly once, best first. Scores must be finite numbers between 0
and 1 and should be non-increasing. Do not invent IDs or mention hidden click outcomes.
"""
    else:
        raise ValueError(f"unsupported ranking protocol: {ranking_protocol}")
    system_prompt = common + output_instruction
    protocol_request = (
        f"Return each integer from 1 to {candidate_count} exactly once."
        if ranking_protocol == "indices"
        else "Return every visible news ID exactly once with a score and short reason."
    )
    text = (
        f"Impression: {impression_id}\n"
        f"User profile: {user_profile}\n"
        f"Candidate count: {candidate_count}\n\n"
        f"Rank the candidate news shown in the attached board. {protocol_request}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url(board_path),
                        "detail": image_detail,
                    },
                },
            ],
        },
    ]
