"""In-memory store and indexes for processed MIND news data."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MindNewsRecord:
    """One news item from processed MIND news.jsonl."""

    news_id: str
    category: str
    subcategory: str
    title: str
    abstract: str
    url: str
    title_entities: list[dict[str, Any]]
    abstract_entities: list[dict[str, Any]]
    line_no: int | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "MindNewsRecord":
        return cls(
            news_id=str(data.get("news_id", "") or ""),
            category=str(data.get("category", "") or ""),
            subcategory=str(data.get("subcategory", "") or ""),
            title=str(data.get("title", "") or ""),
            abstract=str(data.get("abstract", "") or ""),
            url=str(data.get("url", "") or ""),
            title_entities=list(data.get("title_entities") or []),
            abstract_entities=list(data.get("abstract_entities") or []),
            line_no=data.get("line_no") if isinstance(data.get("line_no"), int) else None,
        )

    @property
    def entities(self) -> list[dict[str, Any]]:
        return [*self.title_entities, *self.abstract_entities]

    @property
    def entity_labels(self) -> list[str]:
        labels: list[str] = []
        seen: set[str] = set()
        for entity in self.entities:
            label = str(entity.get("Label", "") or "").strip()
            if label and label.lower() not in seen:
                labels.append(label)
                seen.add(label.lower())
        return labels

    @property
    def category_key(self) -> tuple[str, str]:
        return (self.category, self.subcategory)


class MindNewsStore:
    """Load MIND news records and provide simple retrieval indexes."""

    def __init__(self, news_path: str | Path) -> None:
        self.news_path = Path(news_path).expanduser().resolve()
        self.records: dict[str, MindNewsRecord] = {}
        self._entity_index: dict[str, list[str]] = defaultdict(list)
        self._category_index: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._load()

    def _load(self) -> None:
        if not self.news_path.exists():
            raise FileNotFoundError(f"news file not found: {self.news_path}")

        with self.news_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = MindNewsRecord.from_json(json.loads(line))
                if not record.news_id:
                    continue
                self.records[record.news_id] = record

        for record in self.records.values():
            self._category_index[record.category_key].append(record.news_id)
            for entity_key in self._entity_keys(record):
                self._entity_index[entity_key].append(record.news_id)

    def get(self, news_id: str) -> MindNewsRecord | None:
        return self.records.get(news_id)

    def require(self, news_id: str) -> MindNewsRecord:
        record = self.get(news_id)
        if record is None:
            raise KeyError(f"news_id not found: {news_id}")
        return record

    def related_by_category(self, news_id: str, k: int = 5) -> list[MindNewsRecord]:
        record = self.require(news_id)
        ids = self._category_index.get(record.category_key, [])
        result: list[MindNewsRecord] = []
        for candidate_id in ids:
            if candidate_id == news_id:
                continue
            result.append(self.records[candidate_id])
            if len(result) >= max(k, 0):
                break
        return result

    def related_by_entity(self, news_id: str, k: int = 5) -> list[tuple[MindNewsRecord, list[str]]]:
        record = self.require(news_id)
        target_keys = self._entity_keys(record)
        if not target_keys:
            return []

        scores: dict[str, set[str]] = defaultdict(set)
        key_to_label = self._entity_key_to_label(record)
        for entity_key in target_keys:
            for candidate_id in self._entity_index.get(entity_key, []):
                if candidate_id != news_id:
                    scores[candidate_id].add(entity_key)

        ranked = sorted(scores.items(), key=lambda item: (-len(item[1]), item[0]))
        result: list[tuple[MindNewsRecord, list[str]]] = []
        for candidate_id, shared_keys in ranked[: max(k, 0)]:
            shared_labels = [key_to_label.get(key, key) for key in sorted(shared_keys)]
            result.append((self.records[candidate_id], shared_labels))
        return result

    @staticmethod
    def _entity_keys(record: MindNewsRecord) -> set[str]:
        keys: set[str] = set()
        for entity in record.entities:
            wikidata_id = str(entity.get("WikidataId", "") or "").strip()
            label = str(entity.get("Label", "") or "").strip()
            if wikidata_id:
                keys.add(f"wikidata:{wikidata_id}")
            elif label:
                keys.add(f"label:{label.lower()}")
        return keys

    @staticmethod
    def _entity_key_to_label(record: MindNewsRecord) -> dict[str, str]:
        result: dict[str, str] = {}
        for entity in record.entities:
            label = str(entity.get("Label", "") or "").strip()
            wikidata_id = str(entity.get("WikidataId", "") or "").strip()
            if wikidata_id and label:
                result[f"wikidata:{wikidata_id}"] = label
            elif label:
                result[f"label:{label.lower()}"] = label
        return result

