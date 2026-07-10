"""ReAct-style tool-calling item agent for MIND news profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from vision4recom.data import MindNewsStore
from vision4recom.tools import NewsInfoTool, RelatedByCategoryTool, RelatedByEntityTool, ToolRegistry


class LLMProviderProtocol(Protocol):
    def get_default_model(self) -> str:
        ...

    async def chat_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Any:
        ...


@dataclass
class ItemAgentResult:
    """Result for one item profile generation."""

    news_id: str
    item_profile: str
    tools_used: list[str] = field(default_factory=list)
    iterations: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


class ItemAgent:
    """Generate natural-language MIND news profiles with tool-calling ReAct."""

    def __init__(
        self,
        provider: LLMProviderProtocol,
        store: MindNewsStore,
        model: str | None = None,
        max_iterations: int = 4,
        max_tool_calls: int = 4,
        temperature: float = 0.2,
        max_tokens: int = 512,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.provider = provider
        self.store = store
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = tools or self._default_tools(store)

    @staticmethod
    def _default_tools(store: MindNewsStore) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(NewsInfoTool(store))
        registry.register(RelatedByEntityTool(store))
        registry.register(RelatedByCategoryTool(store))
        return registry

    async def profile_item(self, news_id: str) -> ItemAgentResult:
        if self.store.get(news_id) is None:
            raise KeyError(f"news_id not found: {news_id}")

        messages = self._initial_messages(news_id)
        tools_used: list[str] = []
        tool_calls_count = 0
        saw_news_info = False

        for iteration in range(1, self.max_iterations + 1):
            response = await self.provider.chat_with_retry(
                messages=messages,
                tools=self.tools.schemas(),
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                tool_choice="auto",
            )

            if getattr(response, "finish_reason", "") == "error":
                return ItemAgentResult(
                    news_id=news_id,
                    item_profile=str(getattr(response, "content", "") or "LLM returned an error."),
                    tools_used=tools_used,
                    iterations=iteration,
                    messages=messages,
                    model=self.model,
                )

            tool_calls = list(getattr(response, "tool_calls", []) or [])
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": getattr(response, "content", None),
                        "tool_calls": [tc.to_openai_tool_call() for tc in tool_calls],
                    }
                )

                for tool_call in tool_calls:
                    tool_calls_count += 1
                    tools_used.append(tool_call.name)
                    if tool_call.name == "news_info":
                        saw_news_info = True
                    if tool_calls_count > self.max_tool_calls:
                        return ItemAgentResult(
                            news_id=news_id,
                            item_profile=(
                                "Reached max tool call budget before producing an item profile."
                            ),
                            tools_used=tools_used,
                            iterations=iteration,
                            messages=messages,
                            model=self.model,
                        )

                    result = await self.tools.execute(tool_call.name, tool_call.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_call.name,
                            "content": result,
                        }
                    )
                continue

            content = str(getattr(response, "content", "") or "").strip()
            if not saw_news_info:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You must call the news_info tool for the target news item before "
                            "producing the final item profile."
                        ),
                    }
                )
                continue

            messages.append({"role": "assistant", "content": content})
            return ItemAgentResult(
                news_id=news_id,
                item_profile=content,
                tools_used=tools_used,
                iterations=iteration,
                messages=messages,
                model=self.model,
            )

        return ItemAgentResult(
            news_id=news_id,
            item_profile=f"Reached max iterations ({self.max_iterations}) without an item profile.",
            tools_used=tools_used,
            iterations=self.max_iterations,
            messages=messages,
            model=self.model,
        )

    @staticmethod
    def _initial_messages(news_id: str) -> list[dict[str, Any]]:
        system_prompt = """You are an item analyst for news recommendation.

Your task is to analyze one MIND news item and produce a concise natural-language item profile for downstream recommendation.

Tool policy:
- Always call `news_info` for the target news item before the final answer.
- Use `related_by_entity` when named entities are important or the item needs entity context.
- Use `related_by_category` when the title/abstract is short or category context would help.
- Do not call tools after evidence is sufficient.

Answer policy:
- The final answer must be one natural-language paragraph, not JSON and not bullet points.
- Write 2-4 sentences, roughly 60-120 words.
- Focus on recommendation-relevant features: topic, entities, audience interest, intent, tone, and whether it is event-driven or evergreen.
- Do not predict clicks, rank users, cite URLs, or invent facts unavailable from tool observations.
"""
        user_prompt = f"Analyze MIND news item {news_id} and finish with its item profile."
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
