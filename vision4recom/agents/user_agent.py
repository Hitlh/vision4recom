"""ReAct-style tool-calling user agent for MIND preference profiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from vision4recom.agents.item_agent import LLMProviderProtocol
from vision4recom.data import MindBehaviorStore, MindUserStore
from vision4recom.tools import (
    CurrentHistoryItemTool,
    CurrentHistoryTool,
    CurrentInterestStatsTool,
    ItemProfileTool,
    ToolRegistry,
    UserHistoryTool,
    UserInterestStatsTool,
)


@dataclass
class UserAgentResult:
    """Result for one user profile generation."""

    user_id: str
    user_profile: str
    impression_id: str | None = None
    history_hash: str | None = None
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
        store: MindUserStore | None = None,
        behavior_store: MindBehaviorStore | None = None,
        model: str | None = None,
        max_iterations: int = 5,
        max_tool_calls: int = 6,
        history_k: int = 30,
        temperature: float = 0.2,
        max_tokens: int = 768,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.provider = provider
        if store is None and behavior_store is None:
            raise ValueError("Either store or behavior_store is required.")
        self.store = store
        self.behavior_store = behavior_store
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.history_k = history_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = tools or (self._default_tools(store, history_k=history_k) if store else None)

    @staticmethod
    def _default_tools(store: MindUserStore, history_k: int) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(UserHistoryTool(store, default_k=history_k))
        registry.register(UserInterestStatsTool(store))
        registry.register(ItemProfileTool(store))
        return registry

    async def profile_user(self, user_id: str) -> UserAgentResult:
        if self.store is None or self.tools is None:
            raise RuntimeError("profile_user requires a MindUserStore.")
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

    async def profile_impression(self, impression_id: str) -> UserAgentResult:
        """Profile the user state visible at exactly one MIND impression."""
        if self.behavior_store is None:
            raise RuntimeError("profile_impression requires a MindBehaviorStore.")
        behavior = self.behavior_store.require(impression_id)
        tools = self._impression_tools(self.behavior_store, impression_id, self.history_k)
        messages = self._impression_initial_messages(behavior.user_id, impression_id, self.history_k)
        tools_used: list[str] = []
        tool_calls_count = 0
        saw_history = False

        for iteration in range(1, self.max_iterations + 1):
            response = await self.provider.chat_with_retry(
                messages=messages,
                tools=tools.schemas(),
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                tool_choice="auto",
            )
            if getattr(response, "finish_reason", "") == "error":
                content = str(getattr(response, "content", "") or "LLM returned an error.")
                return self._impression_result(behavior, content, tools_used, iteration, messages)
            tool_calls = list(getattr(response, "tool_calls", []) or [])
            if tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": getattr(response, "content", None),
                    "tool_calls": [tc.to_openai_tool_call() for tc in tool_calls],
                })
                for tool_call in tool_calls:
                    tool_calls_count += 1
                    tools_used.append(tool_call.name)
                    saw_history = saw_history or tool_call.name == "current_history"
                    if tool_calls_count > self.max_tool_calls:
                        return self._impression_result(
                            behavior,
                            "Reached max tool call budget before producing a user profile.",
                            tools_used,
                            iteration,
                            messages,
                        )
                    result = await tools.execute(tool_call.name, tool_call.arguments)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": result,
                    })
                continue
            content = str(getattr(response, "content", "") or "").strip()
            if not saw_history:
                messages.append({
                    "role": "user",
                    "content": "You must call current_history before producing the final profile.",
                })
                continue
            messages.append({"role": "assistant", "content": content})
            return self._impression_result(behavior, content, tools_used, iteration, messages)

        return self._impression_result(
            behavior,
            f"Reached max iterations ({self.max_iterations}) without a user profile.",
            tools_used,
            self.max_iterations,
            messages,
        )

    @staticmethod
    def _impression_tools(store: MindBehaviorStore, impression_id: str, history_k: int) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(CurrentHistoryTool(store, impression_id, default_k=history_k))
        registry.register(CurrentInterestStatsTool(store, impression_id))
        registry.register(CurrentHistoryItemTool(store, impression_id))
        return registry

    def _impression_result(self, behavior: Any, profile: str, tools_used: list[str], iterations: int, messages: list[dict[str, Any]]) -> UserAgentResult:
        return UserAgentResult(
            user_id=behavior.user_id,
            impression_id=behavior.impression_id,
            history_hash=behavior.history_hash(),
            user_profile=profile,
            tools_used=tools_used,
            iterations=iterations,
            messages=messages,
            model=self.model,
        )

    @staticmethod
    def _impression_initial_messages(user_id: str, impression_id: str, history_k: int) -> list[dict[str, Any]]:
        system_prompt = """You are a user analyst for leakage-free news recommendation.

Analyze the user state at one specific MIND impression using only its historical clicks.

Tool policy:
- Always call `current_history` before the final answer.
- Prefer `current_interest_stats` for long-term category/entity patterns.
- Use `current_history_item` only for an item returned by `current_history`.
- The tools are bound to the current impression. Do not request candidates, labels, other impressions, or future activity.

Answer policy:
- Return one natural-language paragraph, not JSON or bullets.
- Write 3-5 sentences, roughly 80-160 words.
- Summarize durable and recent interests and state uncertainty for sparse or mixed histories.
- Do not recommend candidates or predict clicks in the profile.
"""
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Analyze user {user_id} at impression {impression_id}. Retrieve up to "
                    f"{history_k} current history items and produce the preference profile."
                ),
            },
        ]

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
