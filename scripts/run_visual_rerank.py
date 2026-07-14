#!/usr/bin/env python3
"""Run GPT-4o visual listwise reranking on dense candidate boards."""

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
from scripts.run_llm_rerank import completed_ids, requested_ids
from vision4recom.data import ItemProfileStore, MindNewsStore
from vision4recom.rerank import MindRerankStore, VisualLLMReranker, render_candidate_board


def parse_args() -> argparse.Namespace:
    load_env_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Visual listwise reranking for MIND impressions.")
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--news", default="data/processed/news.jsonl")
    parser.add_argument("--item-profiles", default="data/agent/item_profiles.jsonl")
    parser.add_argument("--user-profiles", default="data/agent/impression_user_profiles.jsonl")
    parser.add_argument("--out", default="data/rerank/visual_rankings.jsonl")
    parser.add_argument("--trace-out", default="data/rerank/visual_ranking_traces.jsonl")
    parser.add_argument("--board-dir", default="data/rerank/candidate_boards")
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument(
        "--model",
        default=os.getenv("VISION4RECOM_RERANK_MODEL", "gpt-4o"),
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
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--board-width", type=int, default=1400)
    parser.add_argument("--font-size", type=int, default=16)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--max-profile-lines", type=int, default=14)
    parser.add_argument(
        "--board-layout",
        choices=("grid", "balanced_columns"),
        default="grid",
        help="Grid keeps row alignment; balanced_columns independently flows two balanced columns.",
    )
    parser.add_argument(
        "--adaptive-board-width",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Choose a lower-area width while preserving at least 98% of visible text.",
    )
    parser.add_argument("--min-board-width", type=int, default=1000)
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="high")
    parser.add_argument(
        "--ranking-protocol",
        choices=("indices", "news_ids"),
        default="indices",
        help="Model output protocol: compact one-based indices or news IDs with scores/reasons.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing ranking and trace outputs for this experiment.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render candidate boards without making API calls.",
    )
    return parser.parse_args()


async def amain() -> int:
    args = parse_args()
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together")
    news_store = MindNewsStore(Path(args.news).expanduser().resolve())
    item_profiles = ItemProfileStore(Path(args.item_profiles).expanduser().resolve())
    store = MindRerankStore(args.behaviors, args.user_profiles, news_store, item_profiles)
    reranker = None
    if not args.render_only:
        provider = load_provider(args.api_key, args.api_base, args.model)
        reranker = VisualLLMReranker(
            provider=provider,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            image_detail=args.image_detail,
            ranking_protocol=args.ranking_protocol,
        )

    out_path = Path(args.out).expanduser().resolve()
    trace_path = Path(args.trace_out).expanduser().resolve()
    board_dir = Path(args.board_dir).expanduser().resolve()
    if not args.render_only:
        existing = [path for path in (out_path, trace_path if args.save_trace else None) if path and path.exists()]
        if existing and args.overwrite:
            for path in existing:
                path.unlink()
        elif existing and not args.resume:
            names = ", ".join(str(path) for path in existing)
            raise FileExistsError(
                f"experiment output already exists: {names}; use --resume to continue the same "
                "configuration, --overwrite to replace it, or choose new output paths"
            )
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
        board = render_candidate_board(
            example.impression_id,
            candidates,
            board_dir / f"{example.impression_id}.png",
            width=args.board_width,
            font_size=args.font_size,
            columns=args.columns,
            max_profile_lines=args.max_profile_lines,
            layout=args.board_layout,
            adaptive_width=args.adaptive_board_width,
            min_width=args.min_board_width,
        )
        if args.render_only:
            print(
                f"[{processed}] {example.impression_id}: rendered "
                f"{board.width}x{board.height}, {board.candidate_count} candidates, "
                f"layout={board.layout}, unused={board.unused_area_ratio:.3f}, "
                f"text_util={board.text_width_utilization:.3f}"
            )
            continue

        assert reranker is not None
        try:
            result = await reranker.rerank(
                impression_id=example.impression_id,
                user_profile=example.user_profile,
                candidates=candidates,
                board=board,
            )
            common = {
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
                "usage": result.usage,
                "board_path": result.board_path,
                "board_size": result.board_size,
                "render_config": {
                    "ranking_protocol": args.ranking_protocol,
                    "board_width": board.width,
                    "font_size": board.font_size,
                    "columns": board.columns,
                    "board_layout": board.layout,
                    "adaptive_board_width": args.adaptive_board_width,
                    "min_board_width": args.min_board_width,
                    "column_splits": board.column_splits,
                    "column_heights": board.column_heights,
                    "unused_area_ratio": board.unused_area_ratio,
                    "text_width_utilization": board.text_width_utilization,
                    "max_profile_lines": args.max_profile_lines,
                    "image_detail": args.image_detail,
                },
            }
            write_jsonl(out_path, common)
            if args.save_trace:
                write_jsonl(trace_path, {**common, "raw_response": result.raw_response})
            print(
                f"[{processed}] {example.impression_id}: {result.parse_status}, "
                f"{len(result.ranking)} candidates, {result.latency_seconds:.2f}s, "
                f"board={board.width}x{board.height}"
            )
        except Exception as exc:
            write_jsonl(
                out_path,
                {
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
                    "board_path": str(board.path),
                    "board_size": [board.width, board.height],
                },
            )
            print(f"[{processed}] {example.impression_id}: failed: {exc}", file=sys.stderr)
    action = "Rendered" if args.render_only else "Finished"
    print(f"{action} {processed} impression(s). Boards: {board_dir}")
    return 0


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
