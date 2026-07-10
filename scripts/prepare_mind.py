#!/usr/bin/env python3
"""Preprocess MIND data into JSONL files for vision4recom agents."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO


NEWS_COLUMNS = (
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
)

BEHAVIOR_COLUMNS = (
    "impression_id",
    "user_id",
    "time",
    "history",
    "impressions",
)

MIND_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


@dataclass
class UserState:
    """In-memory aggregate for one user's leakage-free click history."""

    history: OrderedDict[str, None] = field(default_factory=OrderedDict)
    first_seen: str | None = None
    last_seen: str | None = None

    def add_seen_time(self, value: str | None) -> None:
        if not value:
            return
        if self.first_seen is None or value < self.first_seen:
            self.first_seen = value
        if self.last_seen is None or value > self.last_seen:
            self.last_seen = value

    def add_history(self, news_ids: list[str]) -> int:
        added = 0
        for news_id in news_ids:
            if news_id not in self.history:
                self.history[news_id] = None
                added += 1
        return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MIND news.tsv and behaviors.tsv into JSONL files.",
    )
    parser.add_argument(
        "--zip",
        default="MINDlarge_dev.zip",
        help="Path to a MIND zip file. Defaults to MINDlarge_dev.zip in cwd.",
    )
    parser.add_argument(
        "--out",
        default="data/processed",
        help="Output directory for processed JSONL files.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help=(
            "Optional zip-internal split directory, e.g. MINDlarge_dev. "
            "If omitted, it is inferred from zip contents."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def json_dumps(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(handle: TextIO, data: dict[str, Any]) -> None:
    handle.write(json_dumps(data) + "\n")


def parse_entity_json(raw: str, stats: dict[str, int], field_name: str) -> list[dict[str, Any]]:
    value = (raw or "").strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        stats["entity_parse_errors"] += 1
        stats[f"{field_name}_parse_errors"] += 1
        return []
    if not isinstance(parsed, list):
        stats["entity_parse_errors"] += 1
        stats[f"{field_name}_parse_errors"] += 1
        return []
    return [item for item in parsed if isinstance(item, dict)]


def parse_time(raw: str, stats: dict[str, int]) -> tuple[str | None, str]:
    value = (raw or "").strip()
    if not value:
        stats["time_parse_errors"] += 1
        return None, value
    try:
        return datetime.strptime(value, MIND_TIME_FORMAT).isoformat(), value
    except ValueError:
        stats["time_parse_errors"] += 1
        return None, value


def parse_history(raw: str) -> list[str]:
    value = (raw or "").strip()
    if not value:
        return []
    return [item for item in value.split() if item]


def parse_impressions(raw: str, stats: dict[str, int]) -> list[dict[str, Any]]:
    value = (raw or "").strip()
    if not value:
        return []

    impressions: list[dict[str, Any]] = []
    for token in value.split():
        if "-" not in token:
            stats["bad_impression_tokens"] += 1
            continue
        news_id, label_raw = token.rsplit("-", 1)
        if not news_id:
            stats["bad_impression_tokens"] += 1
            continue
        try:
            label = int(label_raw)
        except ValueError:
            stats["bad_impression_tokens"] += 1
            continue
        if label not in (0, 1):
            stats["bad_impression_tokens"] += 1
            continue
        impressions.append({"news_id": news_id, "label": label})
    return impressions


def infer_split_dir(zf: zipfile.ZipFile, requested: str | None) -> str:
    if requested:
        return requested.strip("/")

    candidates: set[str] = set()
    for name in zf.namelist():
        parts = name.split("/")
        if len(parts) >= 2 and parts[1] in {"news.tsv", "behaviors.tsv"}:
            candidates.add(parts[0])

    if len(candidates) == 1:
        return next(iter(candidates))
    if not candidates:
        raise FileNotFoundError("Could not find news.tsv and behaviors.tsv in zip.")
    raise ValueError(f"Multiple candidate split directories found: {sorted(candidates)}")


def open_zip_text(zf: zipfile.ZipFile, member: str) -> TextIO:
    try:
        raw = zf.open(member, "r")
    except KeyError as exc:
        raise FileNotFoundError(f"Missing {member} in zip.") from exc
    return raw  # type: ignore[return-value]


def iter_text_lines(zf: zipfile.ZipFile, member: str):
    with open_zip_text(zf, member) as raw:
        for binary_line in raw:
            yield binary_line.decode("utf-8").rstrip("\n")


def ensure_outputs(out_dir: Path, overwrite: bool) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "news": out_dir / "news.jsonl",
        "behaviors": out_dir / "behaviors.jsonl",
        "users": out_dir / "users.jsonl",
        "clicks": out_dir / "clicks.jsonl",
        "impressions": out_dir / "impressions.jsonl",
        "stats": out_dir / "stats.json",
    }

    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            "Output files already exist. Pass --overwrite to replace them:\n" + formatted
        )
    return outputs


def process_news(
    zf: zipfile.ZipFile,
    member: str,
    out_path: Path,
    stats: dict[str, int],
) -> set[str]:
    news_ids: set[str] = set()
    with out_path.open("w", encoding="utf-8") as out:
        for line_no, line in enumerate(iter_text_lines(zf, member), start=1):
            parts = line.split("\t")
            if len(parts) != len(NEWS_COLUMNS):
                stats["bad_news_rows"] += 1
                continue

            row = dict(zip(NEWS_COLUMNS, parts))
            news_id = row["news_id"].strip()
            if not news_id:
                stats["bad_news_rows"] += 1
                continue
            if news_id in news_ids:
                stats["duplicate_news_ids"] += 1
            news_ids.add(news_id)

            record = {
                "news_id": news_id,
                "category": row["category"],
                "subcategory": row["subcategory"],
                "title": row["title"],
                "abstract": row["abstract"],
                "url": row["url"],
                "title_entities": parse_entity_json(row["title_entities"], stats, "title_entities"),
                "abstract_entities": parse_entity_json(
                    row["abstract_entities"],
                    stats,
                    "abstract_entities",
                ),
                "line_no": line_no,
            }
            write_jsonl(out, record)
            stats["num_news"] += 1
    return news_ids


def process_behaviors(
    zf: zipfile.ZipFile,
    member: str,
    output_paths: dict[str, Path],
    known_news_ids: set[str],
    stats: dict[str, int],
) -> dict[str, UserState]:
    users: dict[str, UserState] = {}

    with (
        output_paths["behaviors"].open("w", encoding="utf-8") as behaviors_out,
        output_paths["clicks"].open("w", encoding="utf-8") as clicks_out,
        output_paths["impressions"].open("w", encoding="utf-8") as impressions_out,
    ):
        for line_no, line in enumerate(iter_text_lines(zf, member), start=1):
            parts = line.split("\t")
            if len(parts) != len(BEHAVIOR_COLUMNS):
                stats["bad_behavior_rows"] += 1
                continue

            impression_id, user_id, time_raw, history_raw, impressions_raw = parts
            user_id = user_id.strip()
            impression_id = impression_id.strip()
            if not user_id or not impression_id:
                stats["bad_behavior_rows"] += 1
                continue

            time_iso, original_time = parse_time(time_raw, stats)
            history = parse_history(history_raw)
            impressions = parse_impressions(impressions_raw, stats)

            user_state = users.setdefault(user_id, UserState())
            user_state.add_seen_time(time_iso)
            added_clicks = user_state.add_history(history)

            for news_id in history:
                if news_id not in known_news_ids:
                    stats["missing_news_in_history"] += 1
            for item in impressions:
                if item["news_id"] not in known_news_ids:
                    stats["missing_news_in_impressions"] += 1

            for news_id in history:
                write_jsonl(
                    clicks_out,
                    {
                        "user_id": user_id,
                        "news_id": news_id,
                        "source": "history",
                        "behavior_impression_id": impression_id,
                    },
                )

            behavior_record = {
                "impression_id": impression_id,
                "user_id": user_id,
                "time": time_iso,
                "time_raw": original_time,
                "history": history,
                "impressions": impressions,
                "line_no": line_no,
            }
            write_jsonl(behaviors_out, behavior_record)
            write_jsonl(
                impressions_out,
                {
                    "impression_id": impression_id,
                    "user_id": user_id,
                    "time": time_iso,
                    "time_raw": original_time,
                    "candidates": impressions,
                },
            )

            stats["num_behaviors"] += 1
            stats["num_history_clicks"] += len(history)
            stats["num_unique_history_clicks_added"] += added_clicks
            stats["num_impression_candidates"] += len(impressions)
            stats["num_positive_impressions"] += sum(
                1 for item in impressions if item["label"] == 1
            )

    return users


def write_users(users: dict[str, UserState], out_path: Path, stats: dict[str, int]) -> None:
    with out_path.open("w", encoding="utf-8") as out:
        for user_id in sorted(users):
            state = users[user_id]
            history = list(state.history.keys())
            write_jsonl(
                out,
                {
                    "user_id": user_id,
                    "history": history,
                    "history_count": len(history),
                    "first_seen": state.first_seen,
                    "last_seen": state.last_seen,
                },
            )
    stats["num_users"] = len(users)


def build_initial_stats() -> dict[str, int]:
    return {
        "num_news": 0,
        "num_behaviors": 0,
        "num_users": 0,
        "num_history_clicks": 0,
        "num_unique_history_clicks_added": 0,
        "num_impression_candidates": 0,
        "num_positive_impressions": 0,
        "missing_news_in_history": 0,
        "missing_news_in_impressions": 0,
        "entity_parse_errors": 0,
        "title_entities_parse_errors": 0,
        "abstract_entities_parse_errors": 0,
        "time_parse_errors": 0,
        "bad_news_rows": 0,
        "bad_behavior_rows": 0,
        "bad_impression_tokens": 0,
        "duplicate_news_ids": 0,
    }


def main() -> int:
    args = parse_args()
    zip_path = Path(args.zip).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not zip_path.exists():
        print(f"Input zip not found: {zip_path}", file=sys.stderr)
        return 2

    try:
        output_paths = ensure_outputs(out_dir, overwrite=args.overwrite)
        stats = build_initial_stats()

        with zipfile.ZipFile(zip_path) as zf:
            split_dir = infer_split_dir(zf, args.split)
            news_member = f"{split_dir}/news.tsv"
            behaviors_member = f"{split_dir}/behaviors.tsv"

            known_news_ids = process_news(zf, news_member, output_paths["news"], stats)
            users = process_behaviors(
                zf,
                behaviors_member,
                output_paths,
                known_news_ids,
                stats,
            )
            write_users(users, output_paths["users"], stats)

        stats_payload: dict[str, Any] = {
            **stats,
            "source_zip": str(zip_path),
            "output_dir": str(out_dir),
        }
        output_paths["stats"].write_text(
            json.dumps(stats_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print(f"Wrote processed MIND files to {out_dir}")
        print(json.dumps(stats_payload, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"prepare_mind failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
