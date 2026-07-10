"""ReAct-style tool-calling user agent for MIND preference profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from vision4recom.agents.item_agent import LLMProviderProtocol
from vision4recom.data import MindUserStore
from vision4recom.tools import ItemProfileTool, ToolRegistry, UserHistoryTool, UserInterestStatsTool


@dataclass
class UserAgentResult:
    """Result for one user profile generation."""

    user_id: str
    user_profile: str
    tools_used: list[str] = field(default_factory=list)
    iterations: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


class UserAgent:
    """Generate natural-language MIND user preference profiles."""

    def __init__(
        self,
        provider: LLMProviderProtocol,
        store: MindUserStore,
        model: str | None = None,
        max_iterations: int = 5,
        max_tool_calls: int = 6,
        history_k: int = 30,
        temperature: float = 0.2,
        max_tokens: int = 768,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.provider = provider
        self.store = store
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.history_k = history_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = tools or self._default_tools(store, history_k=history_k)

    @staticmethod
    def _default_tools(store: MindUserStore, history_k: int) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(UserHistoryTool(store, default_k=history_k))
        registry.register(UserInterestStatsTool(store))
        registry.register(ItemProfileTool(store))
        return registry

    async def profile_user(self, user_id: str) -> UserAgentResult:
        if self.store.get(user_id) is None:
            raise KeyError(f"user_id not found: {user_id}")

        messages = self._initial_messages(user_id=user_id, history_k=self.history_k)
        tools_used: list[str] = []
        tool_calls_count = 0
        saw_user_history = False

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
                return UserAgentResult(
                    user_id=user_id,
                    user_profile=str(getattr(response, "content", "") or "LLM returned an error."),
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
                    if tool_call.name == "user_history":
                        saw_user_history = True
                    if tool_calls_count > self.max_tool_calls:
                        return UserAgentResult(
                            user_id=user_id,
                            user_profile=(
                                "Reached max tool call budget before producing a user profile."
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
            if not saw_user_history:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You must call the user_history tool for the target user before "
                            "producing the final user profile."
                        ),
                    }
                )
                continue

            messages.append({"role": "assistant", "content": content})
            return UserAgentResult(
                user_id=user_id,
                user_profile=content,
                tools_used=tools_used,
                iterations=iteration,
                messages=messages,
                model=self.model,
            )

        return UserAgentResult(
            user_id=user_id,
            user_profile=f"Reached max iterations ({self.max_iterations}) without a user profile.",
            tools_used=tools_used,
            iterations=self.max_iterations,
            messages=messages,
            model=self.model,
        )

    @staticmethod
    def _initial_messages(user_id: str, history_k: int) -> list[dict[str, Any]]:
        system_prompt = """You are a user analyst for news recommendation.

Your task is to analyze one MIND user's reading history and produce a concise natural-language user preference profile for downstream recommendation.

Tool policy:
- Always call `user_history` for the target user before the final answer.
- Prefer also calling `user_interest_stats` to understand long-term category/entity patterns.
- Use `item_profile` only when a specific history item needs closer inspection.
- Do not call tools after evidence is sufficient.
- Do not use impression labels or future/candidate click outcomes.

Answer policy:
- The final answer must be one natural-language paragraph, not JSON and not bullet points.
- Write 3-5 sentences, roughly 80-160 words.
- Summarize durable interests, recent interests, recurring categories/entities, and uncertainty when history is sparse or mixed.
- Distinguish evidence-backed preference from speculation.
- Do not recommend specific candidate items or predict clicks in the profile.
"""
        user_prompt = (
            f"Analyze MIND user {user_id}. Start by retrieving up to {history_k} recent history "
            "items and finish with this user's preference profile."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
