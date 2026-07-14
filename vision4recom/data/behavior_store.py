"""Impression-scoped MIND behavior evidence for leakage-free user profiling."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .mind_store import MindNewsRecord, MindNewsStore
from .user_store import ItemProfileStore, _format_counter


@dataclass(frozen=True)
class MindBehaviorRecord:
    """One exposure event from processed MIND behaviors.jsonl."""

    impression_id: str
    user_id: str
    time: str | None
    history: list[str]

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "MindBehaviorRecord":
        return cls(
            impression_id=str(data.get("impression_id", "") or "").strip(),
            user_id=str(data.get("user_id", "") or "").strip(),
            time=data.get("time") if isinstance(data.get("time"), str) else None,
            history=[str(item) for item in data.get("history", []) if str(item)],
        )

    def history_hash(self) -> str:
        payload = json.dumps(
            {"user_id": self.user_id, "history": self.history},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MindBehaviorStore:
    """Load behaviors and expose evidence restricted to one impression at a time."""

    def __init__(
        self,
        behaviors_path: str | Path,
        news_store: MindNewsStore,
        item_profiles: ItemProfileStore | None = None,
    ) -> None:
        self.behaviors_path = Path(behaviors_path).expanduser().resolve()
        self.news_store = news_store
        self.item_profiles = item_profiles or ItemProfileStore()
        self.records: dict[str, MindBehaviorRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.behaviors_path.exists():
            raise FileNotFoundError(f"behaviors file not found: {self.behaviors_path}")
        with self.behaviors_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = MindBehaviorRecord.from_json(json.loads(line))
                if record.impression_id:
                    self.records[record.impression_id] = record

    def get(self, impression_id: str) -> MindBehaviorRecord | None:
        return self.records.get(impression_id)

    def require(self, impression_id: str) -> MindBehaviorRecord:
        record = self.get(impression_id)
        if record is None:
            raise KeyError(f"impression_id not found: {impression_id}")
        return record

    def recent_history_records(self, impression_id: str, k: int = 30) -> list[MindNewsRecord]:
        behavior = self.require(impression_id)
        history = behavior.history[-max(k, 0) :] if k > 0 else []
        return [self.news_store.records[item] for item in history if item in self.news_store.records]

    def format_recent_history(self, impression_id: str, k: int = 30) -> str:
        behavior = self.require(impression_id)
        records = self.recent_history_records(impression_id, k=k)
        prefix = f"Impression {impression_id} for user {behavior.user_id}"
        if not behavior.history:
            return f"{prefix} has no history clicks."
        if not records:
            return f"{prefix} has {len(behavior.history)} history clicks, but none matched news records."
        lines = [
            f"{prefix} has {len(behavior.history)} history clicks. Showing the most recent {len(records)}:"
        ]
        for idx, record in enumerate(records, start=1):
            lines.append(f"{idx}. {self.item_profiles.format_item(record)}")
        return "\n".join(lines)

    def interest_stats(self, impression_id: str, top_n: int = 8) -> dict[str, Any]:
        behavior = self.require(impression_id)
        category_counts: Counter[str] = Counter()
        subcategory_counts: Counter[str] = Counter()
        entity_counts: Counter[str] = Counter()
        missing_news = 0
        for news_id in behavior.history:
            record = self.news_store.get(news_id)
            if record is None:
                missing_news += 1
                continue
            if record.category:
                category_counts[record.category] += 1
            if record.subcategory:
                subcategory_counts[f"{record.category}/{record.subcategory}"] += 1
            entity_counts.update(record.entity_labels)
        return {
            "impression_id": behavior.impression_id,
            "user_id": behavior.user_id,
            "time": behavior.time,
            "history_count": len(behavior.history),
            "matched_history_count": len(behavior.history) - missing_news,
            "missing_news_count": missing_news,
            "top_categories": category_counts.most_common(top_n),
            "top_subcategories": subcategory_counts.most_common(top_n),
            "top_entities": entity_counts.most_common(top_n),
        }

    def format_interest_stats(self, impression_id: str, top_n: int = 8) -> str:
        stats = self.interest_stats(impression_id, top_n=top_n)
        return "\n".join(
            [
                f"Impression ID: {stats['impression_id']}",
                f"User ID: {stats['user_id']}",
                f"Time: {stats['time'] or 'unknown'}",
                f"History count: {stats['history_count']}",
                f"Matched news count: {stats['matched_history_count']}",
                f"Missing news count: {stats['missing_news_count']}",
                f"Top categories: {_format_counter(stats['top_categories'])}",
                f"Top subcategories: {_format_counter(stats['top_subcategories'])}",
                f"Top entities: {_format_counter(stats['top_entities'])}",
            ]
        )

    def format_history_item(self, impression_id: str, news_id: str) -> str:
        behavior = self.require(impression_id)
        if news_id not in behavior.history:
            return f"Access denied: {news_id} is not in the current impression history."
        record = self.news_store.get(news_id)
        if record is None:
            return f"History news item not found: {news_id}"
        return self.item_profiles.format_item(record)
