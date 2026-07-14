"""User history and item profile stores for MIND user profiling."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .mind_store import MindNewsRecord, MindNewsStore


@dataclass(frozen=True)
class MindUserRecord:
    """One user from processed MIND users.jsonl."""

    user_id: str
    history: list[str]
    history_count: int
    first_seen: str | None = None
    last_seen: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "MindUserRecord":
        history = [str(item) for item in data.get("history", []) if str(item)]
        return cls(
            user_id=str(data.get("user_id", "") or ""),
            history=history,
            history_count=int(data.get("history_count", len(history)) or 0),
            first_seen=data.get("first_seen") if isinstance(data.get("first_seen"), str) else None,
            last_seen=data.get("last_seen") if isinstance(data.get("last_seen"), str) else None,
        )

    def input_hash(self) -> str:
        payload = json.dumps(
            {
                "user_id": self.user_id,
                "history": self.history,
                "first_seen": self.first_seen,
                "last_seen": self.last_seen,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.md5(payload.encode("utf-8")).hexdigest()


class ItemProfileStore:
    """Lookup generated item profiles with fallback to raw news metadata."""

    def __init__(self, profile_path: str | Path | None = None) -> None:
        self.profile_path = Path(profile_path).expanduser().resolve() if profile_path else None
        self.profiles: dict[str, str] = {}
        if self.profile_path and self.profile_path.exists():
            self._load()

    def _load(self) -> None:
        assert self.profile_path is not None
        with self.profile_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                news_id = str(data.get("news_id", "") or "").strip()
                profile = str(data.get("item_profile", "") or "").strip()
                if news_id and profile:
                    self.profiles[news_id] = profile

    def get(self, news_id: str) -> str | None:
        profile = self.profiles.get(news_id)
        return profile if profile else None

    def format_item(self, record: MindNewsRecord, include_abstract: bool = True) -> str:
        profile = self.get(record.news_id)
        if profile:
            return f"{record.news_id} | item_profile: {profile}"

        parts = [
            f"category: {record.category}/{record.subcategory}",
            f"title: {record.title}",
        ]
        if include_abstract and record.abstract:
            parts.append(f"abstract: {record.abstract}")
        if record.entity_labels:
            parts.append(f"entities: {'; '.join(record.entity_labels[:8])}")
        return f"{record.news_id} | fallback_news_info: " + "; ".join(parts)


class MindUserStore:
    """Load users and provide MIND-specific user profiling evidence."""

    def __init__(
        self,
        users_path: str | Path,
        news_store: MindNewsStore,
        item_profiles: ItemProfileStore | None = None,
    ) -> None:
        self.users_path = Path(users_path).expanduser().resolve()
        self.news_store = news_store
        self.item_profiles = item_profiles or ItemProfileStore()
        self.records: dict[str, MindUserRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.users_path.exists():
            raise FileNotFoundError(f"users file not found: {self.users_path}")

        with self.users_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = MindUserRecord.from_json(json.loads(line))
                if record.user_id:
                    self.records[record.user_id] = record

    def get(self, user_id: str) -> MindUserRecord | None:
        return self.records.get(user_id)

    def require(self, user_id: str) -> MindUserRecord:
        record = self.get(user_id)
        if record is None:
            raise KeyError(f"user_id not found: {user_id}")
        return record

    def recent_history_records(self, user_id: str, k: int = 30) -> list[MindNewsRecord]:
        user = self.require(user_id)
        history = user.history[-max(k, 0) :] if k > 0 else []
        return [self.news_store.records[item] for item in history if item in self.news_store.records]

    def format_recent_history(self, user_id: str, k: int = 30) -> str:
        user = self.require(user_id)
        records = self.recent_history_records(user_id, k=k)
        if not user.history:
            return f"User {user_id} has no history clicks."
        if not records:
            return f"User {user_id} has {len(user.history)} history clicks, but none matched news records."

        shown = len(records)
        lines = [
            (
                f"User {user_id} has {len(user.history)} deduplicated history clicks. "
                f"Showing the most recent {shown}:"
            )
        ]
        for idx, record in enumerate(records, start=1):
            lines.append(f"{idx}. {self.item_profiles.format_item(record)}")
        return "\n".join(lines)

    def interest_stats(self, user_id: str, top_n: int = 8) -> dict[str, Any]:
        user = self.require(user_id)
        category_counts: Counter[str] = Counter()
        subcategory_counts: Counter[str] = Counter()
        entity_counts: Counter[str] = Counter()
        missing_news = 0

        for news_id in user.history:
            record = self.news_store.get(news_id)
            if record is None:
                missing_news += 1
                continue
            if record.category:
                category_counts[record.category] += 1
            if record.subcategory:
                subcategory_counts[f"{record.category}/{record.subcategory}"] += 1
            for label in record.entity_labels:
                entity_counts[label] += 1

        return {
            "user_id": user.user_id,
            "history_count": len(user.history),
            "matched_history_count": len(user.history) - missing_news,
            "missing_news_count": missing_news,
            "first_seen": user.first_seen,
            "last_seen": user.last_seen,
            "top_categories": category_counts.most_common(top_n),
            "top_subcategories": subcategory_counts.most_common(top_n),
            "top_entities": entity_counts.most_common(top_n),
        }

    def format_interest_stats(self, user_id: str, top_n: int = 8) -> str:
        stats = self.interest_stats(user_id, top_n=top_n)
        return "\n".join(
            [
                f"User ID: {stats['user_id']}",
                f"History count: {stats['history_count']}",
                f"Matched news count: {stats['matched_history_count']}",
                f"Missing news count: {stats['missing_news_count']}",
                f"First seen: {stats['first_seen'] or 'unknown'}",
                f"Last seen: {stats['last_seen'] or 'unknown'}",
                f"Top categories: {_format_counter(stats['top_categories'])}",
                f"Top subcategories: {_format_counter(stats['top_subcategories'])}",
                f"Top entities: {_format_counter(stats['top_entities'])}",
            ]
        )


def _format_counter(items: list[tuple[str, int]]) -> str:
    if not items:
        return "None"
    return ", ".join(f"{name} ({count})" for name, count in items)
