#!/usr/bin/env python3
"""Prepare a reproducible fixed-candidate MIND evaluation experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from build_fixed_candidate_eval import sample_impression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select eligible impressions and materialize a fixed 1-positive + N-negative experiment."
    )
    parser.add_argument("--behaviors", default="data/processed/behaviors.jsonl")
    parser.add_argument("--item-profiles", default="data/agent/item_profiles.jsonl")
    parser.add_argument("--user-profiles", default="data/agent/impression_user_profiles.jsonl")
    parser.add_argument("--output-dir", default="data/experiments/fixed_1pos10neg_100")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--negatives", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_lines(path: Path, values: Iterable[str]) -> None:
    path.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_profile_ids(path: Path, id_field: str, profile_field: str) -> set[str]:
    valid: set[str] = set()
    if not path.exists():
        return valid
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = str(row.get(id_field, "") or "").strip()
            profile = str(row.get(profile_field, "") or "").strip()
            if record_id and profile and not row.get("error"):
                valid.add(record_id)
    return valid


def collect_eligible_rows(path: Path, negatives: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    eligible: list[dict[str, Any]] = []
    counts = {
        "total_rows": 0,
        "no_positive": 0,
        "insufficient_negatives": 0,
        "eligible_rows": 0,
    }
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            counts["total_rows"] += 1
            row = json.loads(line)
            labels: dict[str, int] = {}
            for item in row.get("impressions", []):
                if not isinstance(item, dict):
                    continue
                news_id = str(item.get("news_id", "") or "").strip()
                label = item.get("label")
                if news_id and label in (0, 1) and news_id not in labels:
                    labels[news_id] = int(label)
            positives = sum(labels.values())
            negative_count = len(labels) - positives
            if positives < 1:
                counts["no_positive"] += 1
            elif negative_count < negatives:
                counts["insufficient_negatives"] += 1
            else:
                eligible.append(row)
                counts["eligible_rows"] += 1
    return eligible, counts


def prepare_experiment(
    *,
    behaviors_path: Path,
    item_profiles_path: Path,
    user_profiles_path: Path,
    output_dir: Path,
    sample_size: int,
    negatives: int,
    seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if negatives < 1:
        raise ValueError("negatives must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "behaviors": output_dir / f"behaviors_fixed_1pos_{negatives}neg.jsonl",
        "impression_ids": output_dir / "impression_ids.txt",
        "candidate_ids": output_dir / "candidate_news_ids.txt",
        "history_ids": output_dir / "history_news_ids.txt",
        "all_required_item_ids": output_dir / "all_required_item_news_ids.txt",
        "missing_candidate_profiles": output_dir / "missing_candidate_item_profiles.txt",
        "missing_history_profiles": output_dir / "missing_history_item_profiles.txt",
        "missing_all_item_profiles": output_dir / "missing_all_item_profiles.txt",
        "missing_user_profiles": output_dir / "missing_impression_user_profiles.txt",
        "manifest": output_dir / "manifest.json",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"experiment outputs already exist under {output_dir}; pass --overwrite to replace them"
        )

    eligible, selection_counts = collect_eligible_rows(behaviors_path, negatives)
    if len(eligible) < sample_size:
        raise ValueError(f"only {len(eligible)} eligible impressions for requested sample size {sample_size}")
    rng = random.Random(seed)
    selected = rng.sample(eligible, sample_size)
    selected.sort(key=lambda row: str(row.get("impression_id", "")))

    sampled_rows: list[dict[str, Any]] = []
    sampling_records: list[dict[str, Any]] = []
    for row in selected:
        sampled, metadata = sample_impression(row, negatives=negatives, seed=seed)
        if sampled is None:
            raise RuntimeError(f"eligible impression became unsampleable: {metadata}")
        sampled_rows.append(sampled)
        sampling_records.append(metadata)

    impression_ids = [str(row["impression_id"]) for row in sampled_rows]
    candidate_ids = sorted(
        {
            str(item["news_id"])
            for row in sampled_rows
            for item in row.get("impressions", [])
            if isinstance(item, dict) and item.get("news_id")
        }
    )
    history_ids = sorted(
        {
            str(news_id)
            for row in sampled_rows
            for news_id in row.get("history", [])
            if str(news_id).strip()
        }
    )
    all_required_item_ids = sorted(set(candidate_ids) | set(history_ids))
    existing_item_profiles = load_profile_ids(item_profiles_path, "news_id", "item_profile")
    existing_user_profiles = load_profile_ids(user_profiles_path, "impression_id", "user_profile")
    missing_candidate = sorted(set(candidate_ids) - existing_item_profiles)
    missing_history = sorted(set(history_ids) - existing_item_profiles)
    missing_all = sorted(set(all_required_item_ids) - existing_item_profiles)
    missing_users = sorted(set(impression_ids) - existing_user_profiles)

    write_jsonl(outputs["behaviors"], sampled_rows)
    write_lines(outputs["impression_ids"], impression_ids)
    write_lines(outputs["candidate_ids"], candidate_ids)
    write_lines(outputs["history_ids"], history_ids)
    write_lines(outputs["all_required_item_ids"], all_required_item_ids)
    write_lines(outputs["missing_candidate_profiles"], missing_candidate)
    write_lines(outputs["missing_history_profiles"], missing_history)
    write_lines(outputs["missing_all_item_profiles"], missing_all)
    write_lines(outputs["missing_user_profiles"], missing_users)

    manifest: dict[str, Any] = {
        "experiment": "fixed_candidate_mind_evaluation",
        "seed": seed,
        "sample_size": sample_size,
        "positive_count_per_impression": 1,
        "negative_count_per_impression": negatives,
        "candidate_count_per_impression": negatives + 1,
        "selection_counts": selection_counts,
        "coverage": {
            "impression_count": len(impression_ids),
            "candidate_occurrences": sum(len(row.get("impressions", [])) for row in sampled_rows),
            "unique_candidate_items": len(candidate_ids),
            "unique_history_items": len(history_ids),
            "unique_all_required_items": len(all_required_item_ids),
            "existing_candidate_item_profiles": len(set(candidate_ids) & existing_item_profiles),
            "missing_candidate_item_profiles": len(missing_candidate),
            "existing_history_item_profiles": len(set(history_ids) & existing_item_profiles),
            "missing_history_item_profiles": len(missing_history),
            "missing_all_item_profiles": len(missing_all),
            "existing_impression_user_profiles": len(set(impression_ids) & existing_user_profiles),
            "missing_impression_user_profiles": len(missing_users),
        },
        "sources": {
            "behaviors": str(behaviors_path),
            "behaviors_sha256": sha256(behaviors_path),
            "item_profiles": str(item_profiles_path),
            "item_profiles_sha256": sha256(item_profiles_path) if item_profiles_path.exists() else None,
            "user_profiles": str(user_profiles_path),
            "user_profiles_sha256": sha256(user_profiles_path) if user_profiles_path.exists() else None,
        },
        "outputs": {name: str(path) for name, path in outputs.items()},
        "sampling_records": sampling_records,
    }
    outputs["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["output_hashes"] = {
        name: sha256(path)
        for name, path in outputs.items()
        if name != "manifest" and path.exists()
    }
    outputs["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    args = parse_args()
    manifest = prepare_experiment(
        behaviors_path=Path(args.behaviors).expanduser().resolve(),
        item_profiles_path=Path(args.item_profiles).expanduser().resolve(),
        user_profiles_path=Path(args.user_profiles).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        sample_size=args.sample_size,
        negatives=args.negatives,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "sample_size": manifest["sample_size"],
        "coverage": manifest["coverage"],
        "manifest": manifest["outputs"]["manifest"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
