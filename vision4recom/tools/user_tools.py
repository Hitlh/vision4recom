"""Tools used by the MIND user agent."""

from __future__ import annotations

from typing import Any

from vision4recom.data import MindBehaviorStore, MindUserStore

from .item_tools import AgentTool, _bounded_k


class UserHistoryTool(AgentTool):
    """Return recent history items with item profiles when available."""

    def __init__(self, store: MindUserStore, default_k: int = 30, max_k: int = 80) -> None:
        self.store = store
        self.default_k = default_k
        self.max_k = max_k

    @property
    def name(self) -> str:
        return "user_history"

    @property
    def description(self) -> str:
        return (
            "Return a user's recent MIND news reading history. "
            "Uses generated item profiles when available and falls back to raw news metadata."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "MIND user ID, e.g. U134050."},
                "k": {"type": "integer", "description": "Number of recent history items to return."},
            },
            "required": ["user_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        user_id = str(kwargs.get("user_id", "") or "").strip()
        k = _bounded_k(kwargs.get("k"), default=self.default_k, max_k=self.max_k)
        return self.store.format_recent_history(user_id, k=k)


class UserInterestStatsTool(AgentTool):
    """Return deterministic interest statistics from all user history."""

    def __init__(self, store: MindUserStore, default_top_n: int = 8, max_top_n: int = 20) -> None:
        self.store = store
        self.default_top_n = default_top_n
        self.max_top_n = max_top_n

    @property
    def name(self) -> str:
        return "user_interest_stats"

    @property
    def description(self) -> str:
        return "Return category, subcategory, and entity counts from a user's full history."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "MIND user ID, e.g. U134050."},
                "top_n": {"type": "integer", "description": "Number of top stats to return."},
            },
            "required": ["user_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        user_id = str(kwargs.get("user_id", "") or "").strip()
        top_n = _bounded_k(kwargs.get("top_n"), default=self.default_top_n, max_k=self.max_top_n)
        return self.store.format_interest_stats(user_id, top_n=top_n)


class ItemProfileTool(AgentTool):
    """Return one generated item profile or raw-news fallback for a history item."""

    def __init__(self, store: MindUserStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "item_profile"

    @property
    def description(self) -> str:
        return (
            "Look up a generated item profile for a MIND news item. "
            "If unavailable, return raw news fallback information."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "news_id": {"type": "string", "description": "MIND news ID, e.g. N88753."}
            },
            "required": ["news_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        news_id = str(kwargs.get("news_id", "") or "").strip()
        record = self.store.news_store.get(news_id)
        if record is None:
            return f"News item not found: {news_id}"
        return self.store.item_profiles.format_item(record)


class CurrentHistoryTool(AgentTool):
    """Return history only for the impression bound at construction time."""

    def __init__(self, store: MindBehaviorStore, impression_id: str, default_k: int = 30, max_k: int = 80) -> None:
        self.store = store
        self.impression_id = impression_id
        self.default_k = default_k
        self.max_k = max_k

    @property
    def name(self) -> str:
        return "current_history"

    @property
    def description(self) -> str:
        return "Return recent reading history for the current impression only."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"k": {"type": "integer", "description": "Number of recent items."}},
        }

    async def execute(self, **kwargs: Any) -> str:
        k = _bounded_k(kwargs.get("k"), default=self.default_k, max_k=self.max_k)
        return self.store.format_recent_history(self.impression_id, k=k)


class CurrentInterestStatsTool(AgentTool):
    """Return statistics computed only from the current impression history."""

    def __init__(self, store: MindBehaviorStore, impression_id: str, default_top_n: int = 8, max_top_n: int = 20) -> None:
        self.store = store
        self.impression_id = impression_id
        self.default_top_n = default_top_n
        self.max_top_n = max_top_n

    @property
    def name(self) -> str:
        return "current_interest_stats"

    @property
    def description(self) -> str:
        return "Return category, subcategory, and entity counts from the current impression history only."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"top_n": {"type": "integer", "description": "Number of top stats."}},
        }

    async def execute(self, **kwargs: Any) -> str:
        top_n = _bounded_k(kwargs.get("top_n"), default=self.default_top_n, max_k=self.max_top_n)
        return self.store.format_interest_stats(self.impression_id, top_n=top_n)


class CurrentHistoryItemTool(AgentTool):
    """Inspect an item only if it belongs to the current impression history."""

    def __init__(self, store: MindBehaviorStore, impression_id: str) -> None:
        self.store = store
        self.impression_id = impression_id

    @property
    def name(self) -> str:
        return "current_history_item"

    @property
    def description(self) -> str:
        return "Inspect one news item from the current impression history. Other items are denied."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"news_id": {"type": "string", "description": "A news ID from current_history."}},
            "required": ["news_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        news_id = str(kwargs.get("news_id", "") or "").strip()
        return self.store.format_history_item(self.impression_id, news_id)
