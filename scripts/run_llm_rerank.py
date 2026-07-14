#!/usr/bin/env python3
"""Run leakage-free listwise LLM reranking on MIND impressions."""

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
from vision4recom.data import ItemProfileStore, MindNewsStore
from vision4recom.rerank import LLMReranker, MindRerankStore


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Listwise LLM reranking for MIND impressions.")
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--news", default="data/processed/news.jsonl")
    parser.add_argument("--item-profiles", default="data/agent/item_profiles.jsonl")
    parser.add_argument("--user-profiles", default="data/agent/impression_user_profiles.jsonl")
    parser.add_argument("--out", default="data/rerank/llm_rankings.jsonl")
    parser.add_argument("--trace-out", default="data/rerank/llm_ranking_traces.jsonl")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_RERANK_MODEL", os.getenv("VISION4RECOM_USER_MODEL", "gpt-4o")),
    )
    parser.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--impression-id", action="append", default=[])
    parser.add_argument("--impression-ids-file", default="")
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def requested_ids(args: argparse.Namespace) -> set[str] | None:
    ids = list(args.impression_id or [])
    if args.impression_ids_file:
        with Path(args.impression_ids_file).expanduser().open("r", encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    return set(ids) if ids else None


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                impression_id = json.loads(line).get("impression_id")
            except json.JSONDecodeError:
                continue
            if isinstance(impression_id, str) and impression_id:
                result.add(impression_id)
    return result


async def amain() -> int:
    args = parse_args()
    news_store = MindNewsStore(Path(args.news).expanduser().resolve())
    item_profiles = ItemProfileStore(Path(args.item_profiles).expanduser().resolve())
    store = MindRerankStore(
        args.behaviors,
        args.user_profiles,
        news_store,
        item_profiles,
    )
    provider = load_provider(args.api_key, args.api_base, args.model)
    reranker = LLMReranker(
        provider=provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()
    done = completed_ids(out_path) if args.resume else set()
    examples = store.iter_examples(
        min_candidates=args.min_candidates,
        max_candidates=args.max_candidates,
        require_positive=True,
        require_negative=True,
        impression_ids=requested_ids(args),
    )

    processed = 0
    for example in examples:
        if example.impression_id in done:
            continue
        if args.limit > 0 and processed >= args.limit:
            break
        processed += 1
        input_order = store.shuffled_candidates(example, args.seed)
        candidates = store.prompt_candidates(input_order)
        try:
            result = await reranker.rerank(
                impression_id=example.impression_id,
                user_profile=example.user_profile,
                candidates=candidates,
            )
            usage = result.usage
            write_jsonl(out_path, {
                "impression_id": result.impression_id,
                "user_id": example.user_id,
                "candidate_count": len(result.ranking),
                "input_order": result.input_order,
                "ranking": result.ranking,
                "scores": result.scores,
                "reasons": result.reasons,
                "parse_status": result.parse_status,
                "parse_error": result.parse_error,
                "model": result.model,
                "seed": args.seed,
                "latency_seconds": result.latency_seconds,
                "usage": usage,
            })
            if args.save_trace:
                write_jsonl(trace_path, {
                    "impression_id": result.impression_id,
                    "input_order": result.input_order,
                    "raw_response": result.raw_response,
                    "parse_status": result.parse_status,
                    "parse_error": result.parse_error,
                    "model": result.model,
                    "usage": usage,
                })
            print(
                f"[{processed}] {example.impression_id}: {result.parse_status}, "
                f"{len(result.ranking)} candidates, {result.latency_seconds:.2f}s"
            )
        except Exception as exc:
            write_jsonl(out_path, {
                "impression_id": example.impression_id,
                "user_id": example.user_id,
                "candidate_count": len(input_order),
                "input_order": input_order,
                "ranking": input_order,
                "scores": {},
                "reasons": {},
                "parse_status": "error_fallback",
                "parse_error": str(exc),
                "model": args.model,
                "seed": args.seed,
            })
            print(f"[{processed}] {example.impression_id}: failed: {exc}", file=sys.stderr)
    print(f"Finished {processed} impression(s). Output: {out_path}")
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
