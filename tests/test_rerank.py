from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision4recom.data import ItemProfileStore, MindNewsStore
from vision4recom.rerank import (
    LLMReranker,
    MindRerankStore,
    VisualLLMReranker,
    evaluate_ranking,
    render_candidate_board,
)
from vision4recom.rerank.output_parser import parse_index_ranking, parse_ranking
from scripts.build_rerank_item_profiles import collect_candidate_ids
from scripts.build_fixed_candidate_eval import sample_impression


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


@dataclass
class FakeResponse:
    content: str
    finish_reason: str = "stop"
    usage: dict[str, int] | None = None


class FakeProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.last_messages: list[dict[str, Any]] = []

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat_with_retry(self, **kwargs: Any) -> FakeResponse:
        self.last_messages = kwargs["messages"]
        return FakeResponse(self.content, usage={"prompt_tokens": 10, "completion_tokens": 5})


class RerankTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.news = root / "news.jsonl"
        self.behaviors = root / "behaviors.jsonl"
        self.user_profiles = root / "user_profiles.jsonl"
        self.item_profiles = root / "item_profiles.jsonl"
        write_jsonl(self.news, [
            {"news_id": "N1", "category": "sports", "subcategory": "nba", "title": "NBA", "abstract": "Game", "title_entities": [], "abstract_entities": []},
            {"news_id": "N2", "category": "health", "subcategory": "diet", "title": "Diet", "abstract": "Food", "title_entities": [], "abstract_entities": []},
            {"news_id": "N3", "category": "sports", "subcategory": "nfl", "title": "NFL", "abstract": "Game", "title_entities": [], "abstract_entities": []},
        ])
        write_jsonl(self.behaviors, [{
            "impression_id": "I1", "user_id": "U1", "history": ["N1"],
            "impressions": [
                {"news_id": "N1", "label": 1},
                {"news_id": "N2", "label": 0},
                {"news_id": "N3", "label": 0},
            ],
        }])
        write_jsonl(self.user_profiles, [{
            "impression_id": "I1", "user_id": "U1", "user_profile": "Likes NBA news."
        }])
        write_jsonl(self.item_profiles, [{"news_id": "N1", "item_profile": "NBA sports news"}])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_store_separates_prompt_candidates_from_labels(self) -> None:
        news_store = MindNewsStore(self.news)
        store = MindRerankStore(
            self.behaviors, self.user_profiles, news_store, ItemProfileStore(self.item_profiles)
        )
        example = next(iter(store.iter_examples()))
        candidates = store.prompt_candidates(example.candidate_ids)
        self.assertEqual(example.labels["N1"], 1)
        self.assertNotIn("label", candidates[0])
        self.assertIn("NBA sports news", candidates[0]["profile"])

    def test_collect_rerank_candidate_ids(self) -> None:
        candidate_ids, impressions = collect_candidate_ids(
            behaviors_path=self.behaviors,
            valid_profile_ids={"I1"},
            requested_ids=None,
            min_candidates=2,
            max_candidates=40,
            limit_impressions=200,
        )
        self.assertEqual(impressions, 1)
        self.assertEqual(candidate_ids, ["N1", "N2", "N3"])

    def test_parser_repairs_duplicates_unknowns_and_missing(self) -> None:
        content = json.dumps({"ranking": [
            {"news_id": "N2", "score": 0.8},
            {"news_id": "UNKNOWN", "score": 0.7},
            {"news_id": "N2", "score": 0.6},
        ]})
        parsed = parse_ranking(content, ["N1", "N2", "N3"])
        self.assertEqual(parsed.ranking, ["N2", "N1", "N3"])
        self.assertEqual(parsed.status, "repaired")

    def test_index_parser_maps_and_reports_repairs(self) -> None:
        parsed = parse_index_ranking('{"ranking":[3,1,1,9]}', ["N1", "N2", "N3"])
        self.assertEqual(parsed.ranking, ["N3", "N1", "N2"])
        self.assertEqual(parsed.status, "repaired")
        self.assertIn("duplicates=[1]", parsed.error or "")
        self.assertIn("out_of_range=[9]", parsed.error or "")
        self.assertIn("missing=[2]", parsed.error or "")

    def test_metrics(self) -> None:
        best = evaluate_ranking(["N1", "N2", "N3"], {"N1": 1, "N2": 0, "N3": 0})
        worst = evaluate_ranking(["N2", "N3", "N1"], {"N1": 1, "N2": 0, "N3": 0})
        self.assertEqual(best["auc"], 1.0)
        self.assertEqual(best["mrr"], 1.0)
        self.assertEqual(worst["auc"], 0.0)
        self.assertAlmostEqual(worst["mrr"], 1 / 3)

    def test_fixed_candidate_sampling_is_deterministic(self) -> None:
        row = {
            "impression_id": "I-fixed",
            "impressions": [
                {"news_id": "P1", "label": 1},
                {"news_id": "P2", "label": 1},
                *[{"news_id": f"N{i}", "label": 0} for i in range(25)],
            ],
        }
        first, meta = sample_impression(row, negatives=20, seed=2027)
        second, _ = sample_impression(row, negatives=20, seed=2027)
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(first, second)
        labels = [item["label"] for item in first["impressions"]]
        self.assertEqual(labels.count(1), 1)
        self.assertEqual(labels.count(0), 20)

    def test_fixed_candidate_sampling_rejects_too_few_negatives(self) -> None:
        sampled, meta = sample_impression(
            {
                "impression_id": "I-short",
                "impressions": [
                    {"news_id": "P", "label": 1},
                    *[{"news_id": f"N{i}", "label": 0} for i in range(8)],
                ],
            },
            negatives=20,
        )
        self.assertIsNone(sampled)
        self.assertEqual(meta["status"], "insufficient_negatives")

    async def test_reranker_prompt_has_no_labels(self) -> None:
        provider = FakeProvider(json.dumps({"ranking": [
            {"news_id": "N1", "score": 0.9, "reason": "match"},
            {"news_id": "N3", "score": 0.5, "reason": "sports"},
            {"news_id": "N2", "score": 0.2, "reason": "weak"},
        ]}))
        reranker = LLMReranker(provider)
        result = await reranker.rerank("I1", "Likes NBA", [
            {"news_id": "N1", "profile": "NBA"},
            {"news_id": "N2", "profile": "Diet"},
            {"news_id": "N3", "profile": "NFL"},
        ])
        self.assertEqual(result.ranking, ["N1", "N3", "N2"])
        self.assertEqual(result.parse_status, "ok")
        serialized_prompt = json.dumps(provider.last_messages)
        self.assertNotIn('"label"', serialized_prompt)
        self.assertNotIn('"labels"', serialized_prompt)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    async def test_visual_reranker_uses_image_board_without_labels(self) -> None:
        candidates = [
            {"news_id": "N1", "profile": "NBA sports news"},
            {"news_id": "N2", "profile": "Diet and health news"},
            {"news_id": "N3", "profile": "NFL sports news"},
        ]
        board = render_candidate_board("I1", candidates, Path(self.tmp.name) / "board.png")
        self.assertTrue(board.path.exists())
        self.assertGreater(board.height, 0)

        provider = FakeProvider(json.dumps({"ranking": [1, 3, 2]}))
        result = await VisualLLMReranker(provider).rerank("I1", "Likes NBA", candidates, board)
        self.assertEqual(result.ranking, ["N1", "N3", "N2"])
        content = provider.last_messages[1]["content"]
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        serialized_prompt = json.dumps(provider.last_messages)
        self.assertNotIn('"label"', serialized_prompt)
        self.assertNotIn('"labels"', serialized_prompt)
        self.assertNotIn("Candidate IDs", serialized_prompt)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    async def test_visual_reranker_supports_news_id_protocol(self) -> None:
        candidates = [
            {"news_id": "N1", "profile": "NBA sports news"},
            {"news_id": "N2", "profile": "Diet and health news"},
        ]
        board = render_candidate_board("I2", candidates, Path(self.tmp.name) / "board_ids.png")
        provider = FakeProvider(json.dumps({"ranking": [
            {"news_id": "N2", "score": 0.8, "reason": "match"},
            {"news_id": "N1", "score": 0.2, "reason": "weak"},
        ]}))
        result = await VisualLLMReranker(provider, ranking_protocol="news_ids").rerank(
            "I2", "Likes health", candidates, board
        )
        self.assertEqual(result.ranking, ["N2", "N1"])
        self.assertEqual(result.parse_status, "ok")
        self.assertIn("news_id", json.dumps(provider.last_messages))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")
    def test_balanced_board_reduces_row_alignment_waste(self) -> None:
        candidates = [
            {"news_id": "N1", "profile": "long profile " * 90},
            {"news_id": "N2", "profile": "short"},
            {"news_id": "N3", "profile": "medium profile " * 35},
            {"news_id": "N4", "profile": "tiny"},
            {"news_id": "N5", "profile": "another long profile " * 75},
        ]
        root = Path(self.tmp.name)
        grid = render_candidate_board(
            "I-grid", candidates, root / "grid.png", width=1400, columns=2,
            max_profile_lines=14, layout="grid",
        )
        balanced = render_candidate_board(
            "I-balanced", candidates, root / "balanced.png", width=1400, columns=2,
            max_profile_lines=14, layout="balanced_columns", adaptive_width=True,
            min_width=1000,
        )
        self.assertEqual(balanced.layout, "balanced_columns")
        self.assertEqual(len(balanced.column_splits), 1)
        self.assertEqual(len(balanced.column_heights), 2)
        self.assertLess(balanced.unused_area_ratio, grid.unused_area_ratio)
        self.assertLessEqual(balanced.width, 1400)


if __name__ == "__main__":
    unittest.main()
