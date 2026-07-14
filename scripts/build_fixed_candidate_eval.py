#!/usr/bin/env python3
"""Build deterministic MIND evaluation rows with one positive and N negatives."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a fixed 1-positive + N-negative candidate set per MIND impression."
    )
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--out", default="data/processed/behaviors_fixed_1pos_20neg.jsonl")
    parser.add_argument("--manifest-out", default="data/processed/fixed_1pos_20neg_manifest.json")
    parser.add_argument("--impression-id", action="append", default=[])
    parser.add_argument("--impression-ids-file", default="")
    parser.add_argument("--negatives", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--skip-ineligible",
        action="store_true",
        help="Skip requested impressions without enough positives/negatives instead of failing.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def requested_ids(values: Iterable[str], ids_file: str = "") -> list[str]:
    ids = [str(value).strip() for value in values if str(value).strip()]
    if ids_file:
        with Path(ids_file).expanduser().open(encoding="utf-8") as handle:
            ids.extend(line.strip() for line in handle if line.strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for impression_id in ids:
        if impression_id not in seen:
            seen.add(impression_id)
            deduped.append(impression_id)
    if not deduped:
        raise ValueError("provide at least one --impression-id or --impression-ids-file")
    return deduped


def _rng(seed: int, impression_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{impression_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sample_impression(
    row: dict[str, Any],
    *,
    negatives: int = 20,
    seed: int = 2027,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return a shuffled 1+N row and label-free sampling metadata."""
    impression_id = str(row.get("impression_id", "") or "").strip()
    positives: list[dict[str, Any]] = []
    negative_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in row.get("impressions", []):
        if not isinstance(item, dict):
            continue
        news_id = str(item.get("news_id", "") or "").strip()
        label = item.get("label")
        if not news_id or news_id in seen or label not in (0, 1):
            continue
        seen.add(news_id)
        normalized = {**item, "news_id": news_id, "label": int(label)}
        (positives if label == 1 else negative_items).append(normalized)

    status = "ok"
    if not positives:
        status = "no_positive"
    elif len(negative_items) < negatives:
        status = "insufficient_negatives"
    metadata = {
        "impression_id": impression_id,
        "status": status,
        "available_positives": len(positives),
        "available_negatives": len(negative_items),
        "sampled_positive_count": 1 if status == "ok" else 0,
        "sampled_negative_count": negatives if status == "ok" else 0,
    }
    if status != "ok":
        return None, metadata

    rng = _rng(seed, impression_id)
    positive = rng.choice(positives)
    sampled_negatives = rng.sample(negative_items, negatives)
    candidates = [positive, *sampled_negatives]
    rng.shuffle(candidates)
    sampled = {
        **row,
        "impressions": candidates,
        "fixed_candidate_sampling": {
            "strategy": "one_positive_n_negatives",
            "negative_count": negatives,
            "seed": seed,
        },
    }
    return sampled, metadata


def load_rows(path: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            impression_id = str(row.get("impression_id", "") or "").strip()
            if impression_id in wanted:
                rows[impression_id] = row
                if len(rows) == len(wanted):
                    break
    return rows


def main() -> int:
    args = parse_args()
    if args.negatives < 1:
        raise ValueError("--negatives must be positive")
    ids = requested_ids(args.impression_id, args.impression_ids_file)
    input_path = Path(args.behaviors).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    manifest_path = Path(args.manifest_out).expanduser().resolve()
    for path in (out_path, manifest_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"output already exists: {path}; pass --overwrite to replace it")

    source_rows = load_rows(input_path, set(ids))
    sampled_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for impression_id in ids:
        row = source_rows.get(impression_id)
        if row is None:
            metadata = {"impression_id": impression_id, "status": "not_found"}
            sampled = None
        else:
            sampled, metadata = sample_impression(
                row,
                negatives=args.negatives,
                seed=args.seed,
            )
        records.append(metadata)
        if sampled is None:
            failures.append(metadata)
        else:
            sampled_rows.append(sampled)

    if failures and not args.skip_ineligible:
        details = ", ".join(
            f"{item['impression_id']}={item['status']}"
            + (
                f"(pos={item.get('available_positives')},neg={item.get('available_negatives')})"
                if "available_positives" in item
                else ""
            )
            for item in failures
        )
        raise ValueError(f"requested impressions are not all eligible: {details}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in sampled_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "source": str(input_path),
        "output": str(out_path),
        "seed": args.seed,
        "negative_count": args.negatives,
        "requested_count": len(ids),
        "written_count": len(sampled_rows),
        "skipped_count": len(failures),
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
