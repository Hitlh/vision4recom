from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision4recom.agents import UserAgent
from vision4recom.data import ItemProfileStore, MindBehaviorStore, MindNewsStore, MindUserStore
from vision4recom.tools import (
    CurrentHistoryItemTool,
    CurrentHistoryTool,
    CurrentInterestStatsTool,
    ItemProfileTool,
    UserHistoryTool,
    UserInterestStatsTool,
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_fixtures(tmp: Path) -> tuple[Path, Path, Path, Path]:
    news_path = tmp / "news.jsonl"
    users_path = tmp / "users.jsonl"
    profiles_path = tmp / "item_profiles.jsonl"
    behaviors_path = tmp / "behaviors.jsonl"

    write_jsonl(
        news_path,
        [
            {
                "news_id": "N1",
                "category": "sports",
                "subcategory": "basketball_nba",
                "title": "Lakers win close game",
                "abstract": "LeBron James leads Los Angeles in a tight NBA matchup.",
                "url": "",
                "title_entities": [{"Label": "Los Angeles Lakers", "WikidataId": "Q121783"}],
                "abstract_entities": [{"Label": "LeBron James", "WikidataId": "Q36159"}],
            },
            {
                "news_id": "N2",
                "category": "sports",
                "subcategory": "basketball_nba",
                "title": "Warriors injury update",
                "abstract": "Golden State reviews its roster before the game.",
                "url": "",
                "title_entities": [{"Label": "Golden State Warriors", "WikidataId": "Q157376"}],
                "abstract_entities": [],
            },
            {
                "news_id": "N3",
                "category": "health",
                "subcategory": "weightloss",
                "title": "Habits that affect belly fat",
                "abstract": "Several daily routines can slow weight loss progress.",
                "url": "",
                "title_entities": [{"Label": "Adipose tissue", "WikidataId": "Q193583"}],
                "abstract_entities": [],
            },
        ],
    )
    write_jsonl(
        users_path,
        [
            {
                "user_id": "U1",
                "history": ["N1", "N2", "N3"],
                "history_count": 3,
                "first_seen": "2019-11-15T08:00:00",
                "last_seen": "2019-11-15T09:00:00",
            }
        ],
    )
    write_jsonl(
        profiles_path,
        [
            {
                "news_id": "N1",
                "item_profile": "A basketball news item about the Lakers and LeBron James.",
            },
            {
                "news_id": "N3",
                "item_profile": "A health advice item about weight loss and belly fat habits.",
            },
        ],
    )
    write_jsonl(
        behaviors_path,
        [
            {
                "impression_id": "I1",
                "user_id": "U1",
                "time": "2019-11-15T08:00:00",
                "history": ["N1"],
                "impressions": [{"news_id": "N3", "label": 1}],
            },
            {
                "impression_id": "I2",
                "user_id": "U1",
                "time": "2019-11-15T09:00:00",
                "history": ["N1", "N2"],
                "impressions": [{"news_id": "N3", "label": 0}],
            },
        ],
    )
    return news_path, users_path, profiles_path, behaviors_path


@dataclass
class FakeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai_tool_call(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(self.arguments)},
        }


@dataclass
class FakeResponse:
    content: str | None
    tool_calls: list[FakeToolCall]
    finish_reason: str = "stop"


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
                    FakeToolCall("call-1", "user_history", {"user_id": "U1", "k": 3}),
                    FakeToolCall("call-2", "user_interest_stats", {"user_id": "U1", "top_n": 5}),
                ],
            )
        return FakeResponse(
            content=(
                "This user shows a mixed but sports-leaning news preference, especially around "
                "NBA basketball teams and star-player updates. Their history also includes health "
                "and weight-loss advice, so the profile should retain uncertainty rather than "
                "treating sports as the only durable interest."
            ),
            tool_calls=[],
        )


class FakeImpressionProvider(FakeProvider):
    async def chat_with_retry(self, **kwargs: Any) -> FakeResponse:
        self.calls += 1
        if self.calls == 1:
            return FakeResponse(
                content=None,
                tool_calls=[
                    FakeToolCall("call-1", "current_history", {"k": 5}),
                    FakeToolCall("call-2", "current_interest_stats", {"top_n": 5}),
                ],
            )
        return FakeResponse(content="The current history shows a focused NBA interest.", tool_calls=[])


class UserAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        news_path, users_path, profiles_path, behaviors_path = write_fixtures(Path(self.tmp.name))
        self.news_store = MindNewsStore(news_path)
        self.profile_store = ItemProfileStore(profiles_path)
        self.user_store = MindUserStore(users_path, self.news_store, self.profile_store)
        self.behavior_store = MindBehaviorStore(behaviors_path, self.news_store, self.profile_store)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_user_store_history_and_stats(self) -> None:
        history_text = self.user_store.format_recent_history("U1", k=3)
        self.assertIn("A basketball news item", history_text)
        self.assertIn("fallback_news_info", history_text)
        self.assertIn("A health advice item", history_text)

        stats = self.user_store.interest_stats("U1", top_n=3)
        self.assertEqual(stats["history_count"], 3)
        self.assertEqual(stats["top_categories"][0], ("sports", 2))
        self.assertIn(("sports/basketball_nba", 2), stats["top_subcategories"])

    async def test_user_tools(self) -> None:
        history = await UserHistoryTool(self.user_store, default_k=3).execute(user_id="U1")
        self.assertIn("Showing the most recent 3", history)
        self.assertIn("fallback_news_info", history)

        stats = await UserInterestStatsTool(self.user_store).execute(user_id="U1", top_n=5)
        self.assertIn("Top categories: sports (2), health (1)", stats)
        self.assertIn("Top entities:", stats)

        item = await ItemProfileTool(self.user_store).execute(news_id="N2")
        self.assertIn("fallback_news_info", item)
        self.assertIn("Warriors injury update", item)

    async def test_user_agent_fake_provider(self) -> None:
        provider = FakeProvider()
        agent = UserAgent(provider=provider, store=self.user_store, model="fake-model", history_k=3)
        result = await agent.profile_user("U1")

        self.assertEqual(result.user_id, "U1")
        self.assertIn("sports-leaning", result.user_profile)
        self.assertEqual(result.tools_used, ["user_history", "user_interest_stats"])
        self.assertEqual(result.iterations, 2)
        self.assertEqual(provider.calls, 2)

    async def test_impression_tools_are_scoped(self) -> None:
        history = await CurrentHistoryTool(self.behavior_store, "I1", default_k=5).execute()
        self.assertIn("1 history clicks", history)
        self.assertIn("N1", history)
        self.assertNotIn("N2", history)

        stats = await CurrentInterestStatsTool(self.behavior_store, "I1").execute()
        self.assertIn("Top categories: sports (1)", stats)
        self.assertNotIn("health", stats)

        allowed = await CurrentHistoryItemTool(self.behavior_store, "I1").execute(news_id="N1")
        denied = await CurrentHistoryItemTool(self.behavior_store, "I1").execute(news_id="N3")
        self.assertIn("basketball", allowed)
        self.assertIn("Access denied", denied)

    async def test_impression_agent_uses_only_bound_history(self) -> None:
        provider = FakeImpressionProvider()
        agent = UserAgent(provider=provider, behavior_store=self.behavior_store, model="fake-model")
        result = await agent.profile_impression("I1")

        self.assertEqual(result.impression_id, "I1")
        self.assertEqual(result.user_id, "U1")
        self.assertEqual(result.history_hash, self.behavior_store.require("I1").history_hash())
        self.assertEqual(result.tools_used, ["current_history", "current_interest_stats"])
        schemas = provider.calls
        self.assertEqual(schemas, 2)


if __name__ == "__main__":
    unittest.main()
