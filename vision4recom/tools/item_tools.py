"""Tools used by the MIND item agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vision4recom.data import MindNewsRecord, MindNewsStore


class AgentTool(ABC):
    """Minimal OpenAI-compatible tool abstraction."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def description(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        raise NotImplementedError

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Register and execute item-agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any] | None) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Tool not found: {name}"
        try:
            return await tool.execute(**(arguments or {}))
        except Exception as exc:
            return f"Tool execution failed: {name}: {exc}"


class NewsInfoTool(AgentTool):
    """Return metadata for one MIND news item."""

    def __init__(self, store: MindNewsStore) -> None:
        self.store = store

    @property
    def name(self) -> str:
        return "news_info"

    @property
    def description(self) -> str:
        return "Return category, title, abstract, and entities for one MIND news item."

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
        record = self.store.get(news_id)
        if record is None:
            return f"News item not found: {news_id}"
        return _format_news_info(record)


class RelatedByEntityTool(AgentTool):
    """Return news that share named entities with a target item."""

    def __init__(self, store: MindNewsStore, default_k: int = 5, max_k: int = 10) -> None:
        self.store = store
        self.default_k = default_k
        self.max_k = max_k

    @property
    def name(self) -> str:
        return "related_by_entity"

    @property
    def description(self) -> str:
        return "Find news items sharing title or abstract entities with the target news item."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "news_id": {"type": "string", "description": "MIND news ID, e.g. N88753."},
                "k": {"type": "integer", "description": "Maximum number of related items."},
            },
            "required": ["news_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        news_id = str(kwargs.get("news_id", "") or "").strip()
        k = _bounded_k(kwargs.get("k"), default=self.default_k, max_k=self.max_k)
        related = self.store.related_by_entity(news_id, k=k)
        if not related:
            return f"No related news found by shared entities for {news_id}."

        lines = [f"Related news by shared entities for {news_id}:"]
        for record, shared_labels in related:
            shared = ", ".join(shared_labels) if shared_labels else "unknown"
            lines.append(
                f"- {record.news_id} | {record.category}/{record.subcategory} | "
                f"{record.title} | shared entities: {shared}"
            )
        return "\n".join(lines)


class RelatedByCategoryTool(AgentTool):
    """Return news from the same category/subcategory."""

    def __init__(self, store: MindNewsStore, default_k: int = 5, max_k: int = 10) -> None:
        self.store = store
        self.default_k = default_k
        self.max_k = max_k

    @property
    def name(self) -> str:
        return "related_by_category"

    @property
    def description(self) -> str:
        return "Find news items from the same MIND category and subcategory."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "news_id": {"type": "string", "description": "MIND news ID, e.g. N88753."},
                "k": {"type": "integer", "description": "Maximum number of related items."},
            },
            "required": ["news_id"],
        }

    async def execute(self, **kwargs: Any) -> str:
        news_id = str(kwargs.get("news_id", "") or "").strip()
        k = _bounded_k(kwargs.get("k"), default=self.default_k, max_k=self.max_k)
        target = self.store.require(news_id)
        related = self.store.related_by_category(news_id, k=k)
        if not related:
            return (
                f"No related news found in category "
                f"{target.category}/{target.subcategory} for {news_id}."
            )

        lines = [f"Related news in category {target.category}/{target.subcategory}:"]
        for record in related:
            abstract = f" | abstract: {record.abstract}" if record.abstract else ""
            lines.append(f"- {record.news_id} | {record.title}{abstract}")
        return "\n".join(lines)


def _format_news_info(record: MindNewsRecord) -> str:
    title_entities = _format_entity_labels(record.title_entities)
    abstract_entities = _format_entity_labels(record.abstract_entities)
    abstract = record.abstract if record.abstract else "None"
    return "\n".join(
        [
            f"News ID: {record.news_id}",
            f"Category: {record.category}",
            f"Subcategory: {record.subcategory}",
            f"Title: {record.title}",
            f"Abstract: {abstract}",
            f"Title Entities: {title_entities}",
            f"Abstract Entities: {abstract_entities}",
        ]
    )


def _format_entity_labels(entities: list[dict[str, Any]]) -> str:
    labels: list[str] = []
    seen: set[str] = set()
    for entity in entities:
        label = str(entity.get("Label", "") or "").strip()
        if label and label.lower() not in seen:
            labels.append(label)
            seen.add(label.lower())
    return "; ".join(labels) if labels else "None"


def _bounded_k(value: Any, default: int, max_k: int) -> int:
    try:
        k = int(value)
    except (TypeError, ValueError):
        k = default
    return max(0, min(k, max_k))

