#!/usr/bin/env python3
"""Build natural-language MIND item profiles with ItemAgent."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision4recom.agents import ItemAgent
from vision4recom.data import MindNewsRecord, MindNewsStore
from vision4recom.llm import OpenAIProvider


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE lines into os.environ without overriding shell values."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Generate MIND item profiles with an LLM agent.")
    parser.add_argument("--news", default="data/processed/news.jsonl", help="Processed news.jsonl path.")
    parser.add_argument("--out", default="data/agent/item_profiles.jsonl", help="Output JSONL path.")
    parser.add_argument("--trace-out", default="data/agent/item_profile_traces.jsonl", help="Trace JSONL path.")
    parser.add_argument("--save-trace", action="store_true", help="Save full agent message traces.")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_ITEM_MODEL", "gpt-4o"),
        help="LLM model name. Defaults to VISION4RECOM_ITEM_MODEL or gpt-4o.",
    )
    parser.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE", ""), help="Optional OpenAI API base URL.")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""), help="OpenAI API key.")
    parser.add_argument("--limit", type=int, default=0, help="Max number of items to process; 0 means all.")
    parser.add_argument("--news-id", action="append", default=[], help="Specific news ID to process. Repeatable.")
    parser.add_argument("--news-ids-file", default="", help="Optional file containing one news ID per line.")
    parser.add_argument("--resume", action="store_true", help="Skip IDs already present in output.")
    parser.add_argument("--temperature", type=float, default=0.2, help="LLM sampling temperature.")
    parser.add_argument("--max-iterations", type=int, default=4, help="Max ReAct iterations per item.")
    parser.add_argument("--max-tool-calls", type=int, default=4, help="Max tool calls per item.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max output tokens per LLM call.")
    return parser.parse_args()


def load_provider(api_key: str, api_base: str, model: str):
    if not api_key:
        raise RuntimeError("Missing API key. Set OPENAI_API_KEY or pass --api-key.")
    return OpenAIProvider(api_key=api_key, api_base=api_base or None, default_model=model)


def read_requested_ids(args: argparse.Namespace, store: MindNewsStore) -> list[str]:
    ids: list[str] = []
    ids.extend(args.news_id or [])
    if args.news_ids_file:
        path = Path(args.news_ids_file).expanduser()
        with path.open("r", encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    if not ids:
        ids = list(store.records.keys())

    deduped: list[str] = []
    seen: set[str] = set()
    for news_id in ids:
        if news_id in seen:
            continue
        seen.add(news_id)
        deduped.append(news_id)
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
            news_id = data.get("news_id")
            if isinstance(news_id, str) and news_id:
                completed.add(news_id)
    return completed


def record_hash(record: MindNewsRecord) -> str:
    payload = json.dumps(
        {
            "news_id": record.news_id,
            "category": record.category,
            "subcategory": record.subcategory,
            "title": record.title,
            "abstract": record.abstract,
            "title_entities": record.title_entities,
            "abstract_entities": record.abstract_entities,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


async def amain() -> int:
    args = parse_args()
    news_path = Path(args.news).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()

    store = MindNewsStore(news_path)
    provider = load_provider(api_key=args.api_key, api_base=args.api_base, model=args.model)
    agent = ItemAgent(
        provider=provider,
        store=store,
        model=args.model,
        max_iterations=args.max_iterations,
        max_tool_calls=args.max_tool_calls,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    ids = read_requested_ids(args, store)
    if args.resume:
        completed = load_completed_ids(out_path)
        ids = [news_id for news_id in ids if news_id not in completed]

    total = len(ids)
    print(f"Processing {total} item(s). Output: {out_path}")
    for idx, news_id in enumerate(ids, start=1):
        record = store.require(news_id)
        try:
            result = await agent.profile_item(news_id)
            write_jsonl(
                out_path,
                {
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
                },
            )
            if args.save_trace:
                write_jsonl(
                    trace_path,
                    {
                        "news_id": result.news_id,
                        "model": result.model,
                        "tools_used": result.tools_used,
                        "iterations": result.iterations,
                        "messages": result.messages,
                    },
                )
            print(f"[{idx}/{total}] {news_id}: ok")
        except Exception as exc:
            write_jsonl(
                out_path,
                {
                    "news_id": news_id,
                    "item_profile": "",
                    "model": args.model,
                    "error": str(exc),
                    "input_hash": record_hash(record),
                },
            )
            print(f"[{idx}/{total}] {news_id}: failed: {exc}", file=sys.stderr)

    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
