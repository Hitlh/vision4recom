"""Listwise LLM reranker for one MIND impression."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .output_parser import parse_ranking
from .prompt_builder import build_rerank_messages


class RerankProviderProtocol(Protocol):
    def get_default_model(self) -> str: ...

    async def chat_with_retry(self, **kwargs: Any) -> Any: ...


@dataclass
class RerankResult:
    impression_id: str
    ranking: list[str]
    scores: dict[str, float]
    reasons: dict[str, str]
    input_order: list[str]
    parse_status: str
    parse_error: str | None = None
    raw_response: str = ""
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    latency_seconds: float = 0.0


class LLMReranker:
    def __init__(
        self,
        provider: RerankProviderProtocol,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> None:
        self.provider = provider
        self.model = model or provider.get_default_model()
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def rerank(
        self,
        impression_id: str,
        user_profile: str,
        candidates: list[dict[str, str]],
    ) -> RerankResult:
        input_order = [item["news_id"] for item in candidates]
        if len(input_order) != len(set(input_order)):
            raise ValueError("candidate news IDs must be unique")
        if len(input_order) < 2:
            raise ValueError("reranking requires at least two candidates")
        messages = build_rerank_messages(impression_id, user_profile, candidates)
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
        parsed = parse_ranking(raw_response, input_order)
        if getattr(response, "finish_reason", "") == "error":
            parsed = parse_ranking(None, input_order)
            parse_error = raw_response or "LLM provider error"
        else:
            parse_error = parsed.error
        return RerankResult(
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
        )
