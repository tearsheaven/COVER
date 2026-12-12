#!/usr/bin/env python3
"""Convert a flattened Winoground parquet mirror into the FORCE protocol."""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


CHOICE_PATTERN = re.compile(r"^\s*0\.\s*(.*?)\s*\n\s*1\.\s*(.*?)\s*$", re.DOTALL)


def parse_choices(value: str) -> tuple[str, str]:
    match = CHOICE_PATTERN.match(value)
    if match is None:
        raise ValueError(f"cannot parse Winoground choices: {value!r}")
    return match.group(1).strip(), match.group(2).strip()


def image_from_cell(value: Any) -> Any:
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value))).convert("RGB")
    if isinstance(value, str) and Path(value).exists():
        return Image.open(value).convert("RGB")
    raise TypeError(f"unsupported image cell: {type(value)!r}")


def canonical_pair(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], tuple[str, str]]:
    if len(rows) != 2:
        raise ValueError(f"Winoground item requires two image rows, got {len(rows)}")
    first_choices = parse_choices(str(rows[0]["choices"]))
    second_choices = parse_choices(str(rows[1]["choices"]))
    if second_choices != first_choices[::-1]:
        raise ValueError(
            "paired Winoground rows must reverse the two captions: "
            f"{first_choices!r} versus {second_choices!r}"
        )
    return rows[0], rows[1], first_choices


def prepare(parquet: Path, output_dir: Path) -> dict[str, Any]:
    import pandas as pd

    table = pd.read_parquet(parquet)
    required = {"id", "image", "choices"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Winoground parquet misses columns: {sorted(missing)}")

    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_ids: list[str] = []
    image_paths: list[str] = []
    countries: list[str] = []
    question_types: list[str] = []
    true_indices: list[int] = []
    candidate_indices: list[list[int]] = []
    statements: list[str] = []
    statement_to_index: dict[str, int] = {}
    witnesses: list[dict[str, Any]] = []

    grouped = sorted(table.groupby("id", sort=True), key=lambda item: int(item[0]))
    for item_id, frame in grouped:
        rows = frame.to_dict(orient="records")
        row0, row1, captions = canonical_pair(rows)
        caption_rows = []
        for caption in captions:
            if caption not in statement_to_index:
                statement_to_index[caption] = len(statements)
                statements.append(caption)
            caption_rows.append(statement_to_index[caption])

        tag = str(row0.get("collapsed_tag") or row0.get("tag") or "all")
        fine_tag = str(row0.get("tag") or tag)
        pair_image_ids = []
        for image_index, row in enumerate((row0, row1)):
            image_id = f"winoground_{int(item_id):04d}_{image_index}"
            relative_path = Path("images") / f"{image_id}.png"
            image = image_from_cell(row["image"])
            image.save(output_dir / relative_path, format="PNG")
            image_ids.append(image_id)
            image_paths.append(str(relative_path))
            countries.append(tag)
            question_types.append(fine_tag)
            true_indices.append(image_index)
            candidate_indices.append(caption_rows)
            pair_image_ids.append(image_id)

        witnesses.append(
            {
                "source_image_id": pair_image_ids[0],
                "witness_image_id": pair_image_ids[1],
                "candidate_text": captions[0],
                "witness_true_candidate": captions[1],
                "country": tag,
                "question_type": fine_tag,
                "supervision": "official Winoground reciprocal image-caption pair",
                "winoground_id": int(item_id),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = output_dir / "protocol.npz"
    np.savez_compressed(
        protocol,
        image_ids=np.asarray(image_ids),
        image_paths=np.asarray(image_paths),
        countries=np.asarray(countries),
        question_types=np.asarray(question_types),
        partitions=np.asarray(["development"] * len(image_ids)),
        true_indices=np.asarray(true_indices, dtype=np.int64),
        statements=np.asarray(statements),
        candidate_indices=np.asarray(candidate_indices, dtype=np.int64),
        sealed_test_opened=np.asarray(False),
        source=np.asarray("Winoground public mirror; publication requires official license access"),
    )
    witness_path = output_dir / "witnesses.jsonl"
    witness_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in witnesses),
        encoding="utf-8",
    )
    report = {
        "parquet": str(parquet),
        "protocol": str(protocol),
        "witnesses": str(witness_path),
        "pairs": len(witnesses),
        "images": len(image_ids),
        "statements": len(statements),
        "tags": sorted(set(countries)),
        "license_note": "Reproduce publication results from the official gated Winoground release.",
    }
    (output_dir / "preparation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parquet, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
