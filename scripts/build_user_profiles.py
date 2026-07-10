#!/usr/bin/env python3
"""Build natural-language MIND user profiles with UserAgent."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_item_profiles import load_env_file, write_jsonl
from vision4recom.agents import UserAgent
from vision4recom.data import ItemProfileStore, MindNewsStore, MindUserStore
from vision4recom.llm import OpenAIProvider


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Generate MIND user profiles with an LLM agent.")
    parser.add_argument("--users", default="data/processed/users.jsonl", help="Processed users.jsonl path.")
    parser.add_argument("--news", default="data/processed/news.jsonl", help="Processed news.jsonl path.")
    parser.add_argument(
        "--item-profiles",
        default="data/agent/item_profiles.jsonl",
        help="Generated item_profiles.jsonl path. Missing file is allowed.",
    )
    parser.add_argument("--out", default="data/agent/user_profiles.jsonl", help="Output JSONL path.")
    parser.add_argument("--trace-out", default="data/agent/user_profile_traces.jsonl", help="Trace JSONL path.")
    parser.add_argument("--save-trace", action="store_true", help="Save full agent message traces.")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_USER_MODEL", os.getenv("VISION4RECOM_ITEM_MODEL", "gpt-4o")),
        help="LLM model name. Defaults to VISION4RECOM_USER_MODEL, VISION4RECOM_ITEM_MODEL, or gpt-4o.",
    )
    parser.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE", ""), help="Optional OpenAI API base URL.")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""), help="OpenAI API key.")
    parser.add_argument("--limit", type=int, default=0, help="Max number of users to process; 0 means all.")
    parser.add_argument("--user-id", action="append", default=[], help="Specific user ID to process. Repeatable.")
    parser.add_argument("--user-ids-file", default="", help="Optional file containing one user ID per line.")
    parser.add_argument("--resume", action="store_true", help="Skip IDs already present in output.")
    parser.add_argument("--history-k", type=int, default=30, help="Recent history items returned by user_history.")
    parser.add_argument("--temperature", type=float, default=0.2, help="LLM sampling temperature.")
    parser.add_argument("--max-iterations", type=int, default=5, help="Max ReAct iterations per user.")
    parser.add_argument("--max-tool-calls", type=int, default=6, help="Max tool calls per user.")
    parser.add_argument("--max-tokens", type=int, default=768, help="Max output tokens per LLM call.")
    return parser.parse_args()


def load_provider(api_key: str, api_base: str, model: str) -> OpenAIProvider:
    if not api_key:
        raise RuntimeError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")
    return OpenAIProvider(api_key=api_key, api_base=api_base or None, default_model=model)


def read_requested_ids(args: argparse.Namespace, store: MindUserStore) -> list[str]:
    ids: list[str] = []
    ids.extend(args.user_id or [])
    if args.user_ids_file:
        path = Path(args.user_ids_file).expanduser()
        with path.open("r", encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    if not ids:
        ids = list(store.records.keys())

    deduped: list[str] = []
    seen: set[str] = set()
    for user_id in ids:
        if user_id in seen:
            continue
        seen.add(user_id)
        deduped.append(user_id)
    if args.limit and args.limit > 0:
        deduped = deduped[: args.limit]
    return deduped


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            user_id = data.get("user_id")
            if isinstance(user_id, str) and user_id:
                completed.add(user_id)
    return completed


async def amain() -> int:
    args = parse_args()
    users_path = Path(args.users).expanduser().resolve()
    news_path = Path(args.news).expanduser().resolve()
    item_profiles_path = Path(args.item_profiles).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()

    news_store = MindNewsStore(news_path)
    item_profiles = ItemProfileStore(item_profiles_path)
    user_store = MindUserStore(users_path, news_store=news_store, item_profiles=item_profiles)
    provider = load_provider(api_key=args.api_key, api_base=args.api_base, model=args.model)
    agent = UserAgent(
        provider=provider,
        store=user_store,
        model=args.model,
        max_iterations=args.max_iterations,
        max_tool_calls=args.max_tool_calls,
        history_k=args.history_k,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    ids = read_requested_ids(args, user_store)
    if args.resume:
        completed = load_completed_ids(out_path)
        ids = [user_id for user_id in ids if user_id not in completed]

    total = len(ids)
    print(f"Processing {total} user(s). Output: {out_path}")
    for idx, user_id in enumerate(ids, start=1):
        record = user_store.require(user_id)
        try:
            result = await agent.profile_user(user_id)
            write_jsonl(
                out_path,
                {
                    "user_id": result.user_id,
                    "user_profile": result.user_profile,
                    "history_count": len(record.history),
                    "first_seen": record.first_seen,
                    "last_seen": record.last_seen,
                    "model": result.model,
                    "created_at": result.created_at,
                    "input_hash": record.input_hash(),
                    "tools_used": result.tools_used,
                    "iterations": result.iterations,
                },
            )
            if args.save_trace:
                write_jsonl(
                    trace_path,
                    {
                        "user_id": result.user_id,
                        "model": result.model,
                        "tools_used": result.tools_used,
                        "iterations": result.iterations,
                        "messages": result.messages,
                    },
                )
            print(f"[{idx}/{total}] {user_id}: ok")
        except Exception as exc:
            write_jsonl(
                out_path,
                {
                    "user_id": user_id,
                    "user_profile": "",
                    "history_count": len(record.history),
                    "model": args.model,
                    "error": str(exc),
                    "input_hash": record.input_hash(),
                },
            )
            print(f"[{idx}/{total}] {user_id}: failed: {exc}", file=sys.stderr)

    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
