#!/usr/bin/env python3
"""Build leakage-free user profiles for individual MIND impressions."""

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

from scripts.build_item_profiles import load_env_file, write_jsonl
from scripts.build_user_profiles import load_provider
from vision4recom.agents import UserAgent
from vision4recom.data import ItemProfileStore, MindBehaviorStore, MindNewsStore


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Generate impression-scoped MIND user profiles.")
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--news", default="data/processed/news.jsonl")
    parser.add_argument("--item-profiles", default="data/agent/item_profiles.jsonl")
    parser.add_argument("--out", default="data/agent/impression_user_profiles.jsonl")
    parser.add_argument("--trace-out", default="data/agent/impression_user_profile_traces.jsonl")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_USER_MODEL", os.getenv("VISION4RECOM_ITEM_MODEL", "gpt-4o")),
    )
    parser.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--impression-id", action="append", default=[])
    parser.add_argument("--impression-ids-file", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--history-k", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--max-tool-calls", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=768)
    return parser.parse_args()


def requested_ids(args: argparse.Namespace, store: MindBehaviorStore) -> list[str]:
    ids = list(args.impression_id or [])
    if args.impression_ids_file:
        with Path(args.impression_ids_file).expanduser().open("r", encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    if not ids:
        ids = list(store.records)
    ids = list(dict.fromkeys(ids))
    return ids[: args.limit] if args.limit > 0 else ids


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                value = json.loads(line).get("impression_id")
            except json.JSONDecodeError:
                continue
            if isinstance(value, str) and value:
                completed.add(value)
    return completed


async def amain() -> int:
    args = parse_args()
    news_store = MindNewsStore(Path(args.news).expanduser().resolve())
    item_profiles = ItemProfileStore(Path(args.item_profiles).expanduser().resolve())
    behavior_store = MindBehaviorStore(
        Path(args.behaviors).expanduser().resolve(), news_store, item_profiles
    )
    provider = load_provider(args.api_key, args.api_base, args.model)
    agent = UserAgent(
        provider=provider,
        behavior_store=behavior_store,
        model=args.model,
        max_iterations=args.max_iterations,
        max_tool_calls=args.max_tool_calls,
        history_k=args.history_k,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()
    ids = requested_ids(args, behavior_store)
    if args.resume:
        done = completed_ids(out_path)
        ids = [item for item in ids if item not in done]

    print(f"Processing {len(ids)} impression(s). Output: {out_path}")
    for idx, impression_id in enumerate(ids, start=1):
        record = behavior_store.require(impression_id)
        try:
            result = await agent.profile_impression(impression_id)
            write_jsonl(out_path, {
                "impression_id": result.impression_id,
                "user_id": result.user_id,
                "time": record.time,
                "history_count": len(record.history),
                "history_hash": result.history_hash,
                "user_profile": result.user_profile,
                "model": result.model,
                "created_at": result.created_at,
                "tools_used": result.tools_used,
                "iterations": result.iterations,
            })
            if args.save_trace:
                write_jsonl(trace_path, {
                    "impression_id": result.impression_id,
                    "user_id": result.user_id,
                    "history_hash": result.history_hash,
                    "model": result.model,
                    "tools_used": result.tools_used,
                    "iterations": result.iterations,
                    "messages": result.messages,
                })
            print(f"[{idx}/{len(ids)}] {impression_id}: ok")
        except Exception as exc:
            write_jsonl(out_path, {
                "impression_id": impression_id,
                "user_id": record.user_id,
                "history_count": len(record.history),
                "history_hash": record.history_hash(),
                "user_profile": "",
                "model": args.model,
                "error": str(exc),
            })
            print(f"[{idx}/{len(ids)}] {impression_id}: failed: {exc}", file=sys.stderr)
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
