"""Data assembly for leakage-free MIND reranking."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from vision4recom.data import ItemProfileStore, MindNewsStore


@dataclass(frozen=True)
class RerankExample:
    """One impression with labels retained only for downstream evaluation."""

    impression_id: str
    user_id: str
    user_profile: str
    candidate_ids: list[str]
    labels: dict[str, int]


class MindRerankStore:
    """Join behaviors, impression user profiles, news, and item profiles."""

    def __init__(
        self,
        behaviors_path: str | Path,
        user_profiles_path: str | Path,
        news_store: MindNewsStore,
        item_profiles: ItemProfileStore | None = None,
    ) -> None:
        self.behaviors_path = Path(behaviors_path).expanduser().resolve()
        self.user_profiles_path = Path(user_profiles_path).expanduser().resolve()
        self.news_store = news_store
        self.item_profiles = item_profiles or ItemProfileStore()
        self.user_profiles = self._load_user_profiles()

    def _load_user_profiles(self) -> dict[str, str]:
        if not self.user_profiles_path.exists():
            raise FileNotFoundError(f"impression user profiles not found: {self.user_profiles_path}")
        profiles: dict[str, str] = {}
        with self.user_profiles_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                impression_id = str(data.get("impression_id", "") or "").strip()
                profile = str(data.get("user_profile", "") or "").strip()
                if impression_id and profile and not data.get("error"):
                    profiles[impression_id] = profile
        return profiles

    def iter_examples(
        self,
        min_candidates: int = 2,
        max_candidates: int = 40,
        require_positive: bool = True,
        require_negative: bool = True,
        impression_ids: set[str] | None = None,
    ) -> Iterable[RerankExample]:
        if not self.behaviors_path.exists():
            raise FileNotFoundError(f"behaviors file not found: {self.behaviors_path}")
        with self.behaviors_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                impression_id = str(data.get("impression_id", "") or "").strip()
                if impression_ids is not None and impression_id not in impression_ids:
                    continue
                user_profile = self.user_profiles.get(impression_id)
                if not impression_id or not user_profile:
                    continue
                candidates = data.get("impressions", [])
                if not isinstance(candidates, list):
                    continue
                labels: dict[str, int] = {}
                candidate_ids: list[str] = []
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    news_id = str(item.get("news_id", "") or "").strip()
                    label = item.get("label")
                    if news_id and label in (0, 1) and news_id not in labels:
                        candidate_ids.append(news_id)
                        labels[news_id] = int(label)
                if not min_candidates <= len(candidate_ids) <= max_candidates:
                    continue
                positives = sum(labels.values())
                negatives = len(labels) - positives
                if require_positive and positives == 0:
                    continue
                if require_negative and negatives == 0:
                    continue
                yield RerankExample(
                    impression_id=impression_id,
                    user_id=str(data.get("user_id", "") or ""),
                    user_profile=user_profile,
                    candidate_ids=candidate_ids,
                    labels=labels,
                )

    def shuffled_candidates(self, example: RerankExample, seed: int) -> list[str]:
        """Return a reproducible order without exposing labels to the shuffle."""
        digest = hashlib.sha256(f"{seed}:{example.impression_id}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        candidate_ids = list(example.candidate_ids)
        rng.shuffle(candidate_ids)
        return candidate_ids

    def candidate_profile(self, news_id: str) -> str:
        record = self.news_store.get(news_id)
        if record is None:
            return "News metadata unavailable."
        profile = self.item_profiles.get(news_id)
        if profile:
            return profile
        parts = [
            f"category={record.category}/{record.subcategory}",
            f"title={record.title}",
        ]
        if record.abstract:
            parts.append(f"abstract={record.abstract}")
        if record.entity_labels:
            parts.append(f"entities={'; '.join(record.entity_labels[:8])}")
        return "; ".join(parts)

    def prompt_candidates(self, candidate_ids: list[str]) -> list[dict[str, str]]:
        """Build label-free candidate payloads for the reranker."""
        return [
            {"news_id": news_id, "profile": self.candidate_profile(news_id)}
            for news_id in candidate_ids
        ]
