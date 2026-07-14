"""GPT-4o-compatible visual listwise reranker."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .candidate_board import CandidateBoard
from .llm_reranker import RerankProviderProtocol
from .output_parser import parse_index_ranking, parse_ranking
from .visual_prompt_builder import build_visual_rerank_messages


@dataclass
class VisualRerankResult:
    impression_id: str
    ranking: list[str]
    scores: dict[str, float]
    reasons: dict[str, str]
    input_order: list[str]
    parse_status: str
    board_path: str
    board_size: list[int]
    parse_error: str | None = None
    raw_response: str = ""
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0


class VisualLLMReranker:
    def __init__(
        self,
        provider: RerankProviderProtocol,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        image_detail: str = "high",
        ranking_protocol: str = "indices",
    ) -> None:
        self.provider = provider
        self.model = model or provider.get_default_model()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.image_detail = image_detail
        if ranking_protocol not in {"indices", "news_ids"}:
            raise ValueError(f"unsupported ranking protocol: {ranking_protocol}")
        self.ranking_protocol = ranking_protocol

    async def rerank(
        self,
        impression_id: str,
        user_profile: str,
        candidates: list[dict[str, str]],
        board: CandidateBoard,
    ) -> VisualRerankResult:
        input_order = [item["news_id"] for item in candidates]
        if len(input_order) != len(set(input_order)):
            raise ValueError("candidate news IDs must be unique")
        if len(input_order) < 2:
            raise ValueError("reranking requires at least two candidates")
        if board.candidate_count != len(candidates):
            raise ValueError("candidate board count does not match candidate payload")
        messages = build_visual_rerank_messages(
            impression_id,
            user_profile,
            candidates,
            Path(board.path),
            image_detail=self.image_detail,
            ranking_protocol=self.ranking_protocol,
        )
        started = time.perf_counter()
        response = await self.provider.chat_with_retry(
            messages=messages,
            tools=None,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            tool_choice=None,
        )
        latency = time.perf_counter() - started
        raw_response = str(getattr(response, "content", "") or "")
        parser = parse_index_ranking if self.ranking_protocol == "indices" else parse_ranking
        parsed = parser(raw_response, input_order)
        if getattr(response, "finish_reason", "") == "error":
            parsed = parser(None, input_order)
            parse_error = raw_response or "LLM provider error"
        else:
            parse_error = parsed.error
        return VisualRerankResult(
            impression_id=impression_id,
            ranking=parsed.ranking,
            scores=parsed.scores,
            reasons=parsed.reasons,
            input_order=input_order,
            parse_status=parsed.status,
            parse_error=parse_error,
            raw_response=raw_response,
            model=self.model,
            usage=dict(getattr(response, "usage", {}) or {}),
            latency_seconds=latency,
            board_path=str(board.path),
            board_size=[board.width, board.height],
        )
