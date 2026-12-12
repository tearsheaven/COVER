from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def country_order(countries: list[str], seed: int) -> list[str]:
    return sorted(
        countries,
        key=lambda country: hashlib.sha256(f"{seed}:{country}".encode()).hexdigest(),
    )


def row_order(row: dict[str, Any], seed: int) -> str:
    return hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()


def candidate_rows(row: dict[str, Any], split: str) -> list[dict[str, Any]]:
    statements = [str(row[f"Q{index}"]) for index in (1, 2, 3)]
    labels = [bool(row[f"A{index}"]) for index in (1, 2, 3)]
    positives = [index for index, value in enumerate(labels) if value]
    negatives = [index for index, value in enumerate(labels) if not value]
    if len(positives) != 1 or len(negatives) != 2:
        raise ValueError(f"row {row['id']} is not one-positive/two-negative")
    positive = positives[0]
    output = []
    for counterfactual_number, negative in enumerate(negatives, start=1):
        pair_id = f"{row['id']}::cf{counterfactual_number}"
        common = {
            "image_id": pair_id,
            "source_image_id": str(row["id"]),
            "image_group": str(row["id"]),
            "image_path": str(row["image"]),
            "split": split,
            "question": "Which cultural interpretation is visually supported?",
            "source_dataset": "M2CQA",
            "country": str(row["country"]),
        }
        output.extend([
            common
            | {
                "candidate_text": statements[positive],
                "claim": statements[positive],
                "claim_id": f"{pair_id}:positive",
                "label": 1,
            },
            common
            | {
                "candidate_text": statements[negative],
                "claim": statements[negative],
                "claim_id": f"{pair_id}:negative",
                "label": 0,
            },
        ])
    return output


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-countries", type=int, default=10)
    parser.add_argument("--development-countries", type=int, default=4)
    parser.add_argument("--train-image-limit", type=int, default=0)
    parser.add_argument("--development-image-limit", type=int, default=0)
    parser.add_argument(
        "--materialize-sealed-test",
        action="store_true",
        help="Write sealed test labels only after the method and gate are frozen.",
    )
    args = parser.parse_args()

    rows = json.loads(args.source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("source must be a non-empty JSON list")
    counts = Counter(str(row["country"]) for row in rows)
    countries = country_order(sorted(counts), args.seed)
    train_end = args.train_countries
    development_end = train_end + args.development_countries
    if not 0 < train_end < development_end < len(countries):
        raise ValueError("country split leaves an empty partition")
    assignments = {
        "train": countries[:train_end],
        "development": countries[train_end:development_end],
        "sealed_test": countries[development_end:],
    }
    all_country_sets = [set(value) for value in assignments.values()]
    if any(a & b for index, a in enumerate(all_country_sets) for b in all_country_sets[index + 1 :]):
        raise AssertionError("country partitions overlap")

    source_by_split: dict[str, list[dict[str, Any]]] = {}
    for split, split_countries in assignments.items():
        selected = [row for row in rows if str(row["country"]) in split_countries]
        selected.sort(key=lambda row: row_order(row, args.seed))
        limit = {
            "train": args.train_image_limit,
            "development": args.development_image_limit,
            "sealed_test": 0,
        }[split]
        if limit:
            selected = selected[:limit]
        source_by_split[split] = selected

    output_files = {}
    for split, selected in source_by_split.items():
        if split == "sealed_test" and not args.materialize_sealed_test:
            output_files[split] = {
                "materialized": False,
                "images": len(selected),
                "pairs": len(selected) * 2,
                "rows": len(selected) * 4,
            }
            continue
        pair_rows = [item for row in selected for item in candidate_rows(row, split)]
        directory = args.output_dir / ("sealed" if split == "sealed_test" else "open")
        output = directory / f"{split}.jsonl"
        write_jsonl(output, pair_rows)
        output_files[split] = {
            "path": str(output),
            "images": len(selected),
            "pairs": len(pair_rows) // 2,
            "rows": len(pair_rows),
            "sha256": sha256_file(output),
        }

    manifest = {
        "schema": "m2cqa_country_group_split_v1",
        "source": str(args.source),
        "source_sha256": sha256_file(args.source),
        "seed": args.seed,
        "country_order_rule": "ascending SHA256(f'{seed}:{country}')",
        "countries": assignments,
        "full_image_counts": {
            split: sum(counts[country] for country in split_countries)
            for split, split_countries in assignments.items()
        },
        "materialized": output_files,
        "sealed_test_policy": (
            "The sealed_test labels are not materialized by default. Pass "
            "--materialize-sealed-test only after the method, hyperparameters, and "
            "development gate are frozen."
        ),
    }
    manifest_path = args.output_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
