from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def batched(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def normalize(vectors: Any) -> Any:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def text_prompts(statement: str) -> tuple[str, str]:
    return (
        statement,
        f"A photograph with visible evidence that {statement.rstrip('.').lower()}.",
    )


def selected_rows(
    metadata: list[dict[str, Any]],
    split_manifest: dict[str, Any],
    partition_scope: str = "open",
) -> list[dict[str, Any]]:
    partitions = (
        ("sealed_test",) if partition_scope == "sealed_test" else ("train", "development")
    )
    country_to_partition = {
        str(country): partition
        for partition in partitions
        for country in split_manifest["countries"][partition]
    }
    sealed = set(map(str, split_manifest["countries"]["sealed_test"]))
    if partition_scope == "open" and set(country_to_partition) & sealed:
        raise ValueError("open and sealed countries overlap")
    rows = []
    for row in metadata:
        country = str(row["country"])
        if country not in country_to_partition:
            continue
        labels = [int(bool(row[f"A{index}"])) for index in (1, 2, 3)]
        if sum(labels) != 1:
            raise ValueError(f"record {row['id']} does not have exactly one true statement")
        rows.append(
            {
                "image_id": str(row["id"]),
                "image_path": str(row["image"]),
                "country": country,
                "partition": country_to_partition[country],
                "statements": [str(row[f"Q{index}"]) for index in (1, 2, 3)],
                "true_index": labels.index(1),
            }
        )
    return sorted(rows, key=lambda row: row["image_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--partition-scope", choices=("open", "sealed_test"), default="open"
    )
    parser.add_argument(
        "--materialize-sealed-test",
        action="store_true",
        help="Required together with --partition-scope sealed_test.",
    )
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    opening_sealed = args.partition_scope == "sealed_test"
    if opening_sealed != args.materialize_sealed_test:
        raise ValueError(
            "sealed_test requires --materialize-sealed-test, and that flag is "
            "invalid for open encoding"
        )
    rows = selected_rows(metadata, manifest, args.partition_scope)
    statements = sorted({statement for row in rows for statement in row["statements"]})
    statement_index = {statement: index for index, statement in enumerate(statements)}
    local_only = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModel.from_pretrained(args.model, local_files_only=local_only).to("cuda").eval()
    started = time.time()

    text_chunks = []
    with torch.inference_mode():
        for statement_batch in batched(statements, args.batch_size):
            prompts = [prompt for statement in statement_batch for prompt in text_prompts(statement)]
            inputs = processor(
                text=prompts,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(model.device)
            vectors = normalize(model.get_text_features(**inputs)).reshape(len(statement_batch), 2, -1)
            text_chunks.append(normalize(vectors.mean(dim=1)).cpu().float().numpy())
    text_embeddings = np.concatenate(text_chunks)

    image_chunks = []
    with torch.inference_mode():
        for batch_index, row_batch in enumerate(batched(rows, args.batch_size), start=1):
            images = []
            for row in row_batch:
                with Image.open(args.image_root / row["image_path"]) as handle:
                    images.append(handle.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(model.device)
            image_chunks.append(normalize(model.get_image_features(**inputs)).cpu().float().numpy())
            if batch_index % 20 == 0:
                print(
                    json.dumps(
                        {
                            "encoded_images": min(batch_index * args.batch_size, len(rows)),
                            "total_images": len(rows),
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )
    image_embeddings = np.concatenate(image_chunks)
    candidate_indices = np.asarray(
        [[statement_index[statement] for statement in row["statements"]] for row in rows],
        dtype=np.int32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        image_ids=np.asarray([row["image_id"] for row in rows]),
        image_paths=np.asarray([row["image_path"] for row in rows]),
        countries=np.asarray([row["country"] for row in rows]),
        partitions=np.asarray([row["partition"] for row in rows]),
        true_indices=np.asarray([row["true_index"] for row in rows], dtype=np.int8),
        statements=np.asarray(statements),
        candidate_indices=candidate_indices,
        image_embeddings=image_embeddings.astype(np.float32),
        text_embeddings=text_embeddings.astype(np.float32),
        model=np.asarray(str(args.model)),
        sealed_test_opened=np.asarray(opening_sealed),
    )
    print(
        json.dumps(
            {
                "images": len(rows),
                "train_images": sum(row["partition"] == "train" for row in rows),
                "development_images": sum(row["partition"] == "development" for row in rows),
                "unique_statements": len(statements),
                "embedding_dimension": int(image_embeddings.shape[1]),
                "elapsed_seconds": time.time() - started,
                "sealed_test_opened": opening_sealed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
