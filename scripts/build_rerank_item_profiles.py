#!/usr/bin/env python3
"""Generate ItemAgent profiles only for candidates used by a rerank experiment."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_item_profiles import (
    load_completed_ids,
    load_env_file,
    load_provider,
    record_hash,
    write_jsonl,
)
from vision4recom.agents import ItemAgent
from vision4recom.data import MindNewsStore


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Generate item profiles for candidates in selected MIND impressions."
    )
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--news", default="data/processed/news.jsonl")
    parser.add_argument(
        "--user-profiles",
        default="data/agent/impression_user_profiles.jsonl",
        help="Only impressions with a valid generated user profile are selected.",
    )
    parser.add_argument("--out", default="data/agent/item_profiles.jsonl")
    parser.add_argument("--trace-out", default="data/agent/item_profile_traces.jsonl")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_ITEM_MODEL", "gpt-4o"),
    )
    parser.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument(
        "--limit-impressions",
        type=int,
        default=200,
        help="Maximum eligible impressions whose candidates are collected; 0 means all.",
    )
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--impression-id", action="append", default=[])
    parser.add_argument("--impression-ids-file", default="")
    parser.add_argument(
        "--limit-items",
        type=int,
        default=0,
        help="Maximum unique candidate items to profile after filtering; 0 means all.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selection statistics without calling the LLM or writing profiles.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--max-tool-calls", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    return parser.parse_args()


def load_valid_profile_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"impression user profiles not found: {path}")
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            impression_id = str(data.get("impression_id", "") or "").strip()
            profile = str(data.get("user_profile", "") or "").strip()
            if impression_id and profile and not data.get("error"):
                result.add(impression_id)
    return result


def requested_impression_ids(args: argparse.Namespace) -> set[str] | None:
    ids = list(args.impression_id or [])
    if args.impression_ids_file:
        with Path(args.impression_ids_file).expanduser().open("r", encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    return set(ids) if ids else None


def collect_candidate_ids(
    behaviors_path: Path,
    valid_profile_ids: set[str],
    requested_ids: set[str] | None,
    min_candidates: int,
    max_candidates: int,
    limit_impressions: int,
) -> tuple[list[str], int]:
    """Collect unique candidates in behavior-file order without reading labels into prompts."""
    candidate_ids: list[str] = []
    seen_items: set[str] = set()
    selected_impressions = 0
    with behaviors_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            data = json.loads(line)
            impression_id = str(data.get("impression_id", "") or "").strip()
            if impression_id not in valid_profile_ids:
                continue
            if requested_ids is not None and impression_id not in requested_ids:
                continue
            items = data.get("impressions", [])
            if not isinstance(items, list):
                continue
            current = [
                str(item.get("news_id", "") or "").strip()
                for item in items
                if isinstance(item, dict) and str(item.get("news_id", "") or "").strip()
            ]
            current = list(dict.fromkeys(current))
            if not min_candidates <= len(current) <= max_candidates:
                continue
            if not any(isinstance(item, dict) and item.get("label") == 1 for item in items):
                continue
            if not any(isinstance(item, dict) and item.get("label") == 0 for item in items):
                continue
            selected_impressions += 1
            for news_id in current:
                if news_id not in seen_items:
                    seen_items.add(news_id)
                    candidate_ids.append(news_id)
            if limit_impressions > 0 and selected_impressions >= limit_impressions:
                break
    return candidate_ids, selected_impressions


async def amain() -> int:
    args = parse_args()
    behaviors_path = Path(args.behaviors).expanduser().resolve()
    news_path = Path(args.news).expanduser().resolve()
    user_profiles_path = Path(args.user_profiles).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()

    news_store = MindNewsStore(news_path)
    valid_profile_ids = load_valid_profile_ids(user_profiles_path)
    candidate_ids, impression_count = collect_candidate_ids(
        behaviors_path=behaviors_path,
        valid_profile_ids=valid_profile_ids,
        requested_ids=requested_impression_ids(args),
        min_candidates=args.min_candidates,
        max_candidates=args.max_candidates,
        limit_impressions=args.limit_impressions,
    )
    missing_news = [news_id for news_id in candidate_ids if news_store.get(news_id) is None]
    if missing_news:
        raise RuntimeError(f"{len(missing_news)} candidate IDs are missing from news.jsonl")
    if args.resume:
        completed = load_completed_ids(out_path)
        candidate_ids = [news_id for news_id in candidate_ids if news_id not in completed]
    if args.limit_items > 0:
        candidate_ids = candidate_ids[: args.limit_items]

    print(
        f"Selected {impression_count} impression(s); "
        f"profiling {len(candidate_ids)} unique missing candidate item(s)."
    )
    if args.dry_run:
        print("Dry run: no LLM calls were made and no profiles were written.")
        return 0
    if not candidate_ids:
        print(f"Nothing to do. Output: {out_path}")
        return 0

    provider = load_provider(args.api_key, args.api_base, args.model)
    agent = ItemAgent(
        provider=provider,
        store=news_store,
        model=args.model,
        max_iterations=args.max_iterations,
        max_tool_calls=args.max_tool_calls,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    total = len(candidate_ids)
    for index, news_id in enumerate(candidate_ids, start=1):
        record = news_store.require(news_id)
        try:
            result = await agent.profile_item(news_id)
            write_jsonl(out_path, {
                "news_id": result.news_id,
                "item_profile": result.item_profile,
                "model": result.model,
                "created_at": result.created_at,
                "input_hash": record_hash(record),
                "tools_used": result.tools_used,
                "iterations": result.iterations,
                "source": {
                    "category": record.category,
                    "subcategory": record.subcategory,
                    "title": record.title,
                    "abstract": record.abstract,
                },
            })
            if args.save_trace:
                write_jsonl(trace_path, {
                    "news_id": result.news_id,
                    "model": result.model,
                    "tools_used": result.tools_used,
                    "iterations": result.iterations,
                    "messages": result.messages,
                })
            print(f"[{index}/{total}] {news_id}: ok")
        except Exception as exc:
            write_jsonl(out_path, {
                "news_id": news_id,
                "item_profile": "",
                "model": args.model,
                "error": str(exc),
                "input_hash": record_hash(record),
            })
            print(f"[{index}/{total}] {news_id}: failed: {exc}", file=sys.stderr)
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
