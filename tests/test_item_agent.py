from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision4recom.agents import ItemAgent
from vision4recom.data import MindNewsStore
from vision4recom.tools import NewsInfoTool, RelatedByCategoryTool, RelatedByEntityTool


def write_news_jsonl(path: Path) -> None:
    rows = [
        {
            "news_id": "N1",
            "category": "sports",
            "subcategory": "basketball_nba",
            "title": "Lakers win close game",
            "abstract": "LeBron James leads Los Angeles in a tight NBA matchup.",
            "url": "https://example.com/1",
            "title_entities": [{"Label": "Los Angeles Lakers", "WikidataId": "Q121783"}],
            "abstract_entities": [{"Label": "LeBron James", "WikidataId": "Q36159"}],
            "line_no": 1,
        },
        {
            "news_id": "N2",
            "category": "sports",
            "subcategory": "basketball_nba",
            "title": "LeBron prepares for next matchup",
            "abstract": "The Lakers star discusses another NBA game.",
            "url": "https://example.com/2",
            "title_entities": [{"Label": "LeBron James", "WikidataId": "Q36159"}],
            "abstract_entities": [],
            "line_no": 2,
        },
        {
            "news_id": "N3",
            "category": "sports",
            "subcategory": "basketball_nba",
            "title": "Warriors injury update",
            "abstract": "Golden State reviews its roster before the game.",
            "url": "https://example.com/3",
            "title_entities": [],
            "abstract_entities": [],
            "line_no": 3,
        },
        {
            "news_id": "N4",
            "category": "finance",
            "subcategory": "markets",
            "title": "Stocks close higher",
            "abstract": "Technology shares led broad market gains.",
            "url": "https://example.com/4",
            "title_entities": [],
            "abstract_entities": [],
            "line_no": 4,
        },
    ]
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


@dataclass
class FakeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai_tool_call(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass
class FakeResponse:
    content: str | None
    tool_calls: list[FakeToolCall]
    finish_reason: str = "stop"

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class FakeProvider:
    def __init__(self) -> None:
        self.calls = 0

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat_with_retry(self, **kwargs: Any) -> FakeResponse:
        self.calls += 1
        if self.calls == 1:
            return FakeResponse(
                content=None,
                tool_calls=[
                    FakeToolCall("call-1", "news_info", {"news_id": "N1"}),
                    FakeToolCall("call-2", "related_by_entity", {"news_id": "N1", "k": 2}),
                ],
            )
        return FakeResponse(
            content=(
                "This sports news item focuses on an NBA game involving the Los Angeles "
                "Lakers and LeBron James. It should appeal to basketball readers who follow "
                "star players, close matchups, and team performance narratives."
            ),
            tool_calls=[],
        )


class ItemAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.news_path = Path(self.tmp.name) / "news.jsonl"
        write_news_jsonl(self.news_path)
        self.store = MindNewsStore(self.news_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_store_related_indexes(self) -> None:
        entity_related = self.store.related_by_entity("N1", k=5)
        self.assertEqual([record.news_id for record, _ in entity_related], ["N2"])
        self.assertEqual(entity_related[0][1], ["LeBron James"])

        category_related = self.store.related_by_category("N1", k=5)
        self.assertEqual([record.news_id for record in category_related], ["N2", "N3"])

    async def test_news_info_tool(self) -> None:
        output = await NewsInfoTool(self.store).execute(news_id="N1")
        self.assertIn("Category: sports", output)
        self.assertIn("Title: Lakers win close game", output)
        self.assertIn("Title Entities: Los Angeles Lakers", output)
        self.assertIn("Abstract Entities: LeBron James", output)

    async def test_related_tools(self) -> None:
        by_entity = await RelatedByEntityTool(self.store).execute(news_id="N1", k=3)
        self.assertIn("N2", by_entity)
        self.assertIn("shared entities: LeBron James", by_entity)

        by_category = await RelatedByCategoryTool(self.store).execute(news_id="N1", k=3)
        self.assertIn("N2", by_category)
        self.assertIn("N3", by_category)
        self.assertNotIn("N4", by_category)

    async def test_item_agent_fake_provider(self) -> None:
        provider = FakeProvider()
        agent = ItemAgent(provider=provider, store=self.store, model="fake-model")
        result = await agent.profile_item("N1")

        self.assertEqual(result.news_id, "N1")
        self.assertIn("NBA", result.item_profile)
        self.assertEqual(result.tools_used, ["news_info", "related_by_entity"])
        self.assertEqual(result.iterations, 2)
        self.assertEqual(provider.calls, 2)


if __name__ == "__main__":
    unittest.main()
