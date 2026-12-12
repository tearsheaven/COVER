from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_cii_bench_force import (
    batched,
    candidate_statements,
    grid_group_indices,
    image_from_row,
    normalize,
    parse_truth,
)


def content_id(image: Any) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb.width}x{rgb.height}:RGB:".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-embeddings", type=Path, required=True)
    parser.add_argument("--output-regions", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--region-grid", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=0)
    args = parser.parse_args()

    import pandas as pd
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    frame = pd.read_parquet(args.parquet)
    if args.max_items:
        frame = frame.iloc[: args.max_items].copy()
    rows = [row for _, row in frame.iterrows()]
    image_ids = np.asarray(frame["id"].astype(str).tolist(), dtype=str)
    if len(set(image_ids.tolist())) != len(image_ids):
        raise ValueError("CII item ids must be unique")

    args.image_root.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []
    source_image_ids: list[str] = []
    for image_id, row in zip(image_ids, rows):
        payload = row["image"]
        if not isinstance(payload, dict) or payload.get("bytes") is None:
            raise ValueError(f"CII row {image_id} has no embedded image bytes")
        image = image_from_row(row)
        source_image_ids.append(content_id(image))
        relative = f"{image_id}.png"
        image.save(args.image_root / relative, format="PNG")
        image_paths.append(relative)

    statements_by_row = [candidate_statements(row) for row in rows]
    flat_statements = np.asarray(
        [statement for candidates in statements_by_row for statement in candidates],
        dtype=str,
    )
    candidate_indices = np.arange(len(flat_statements), dtype=np.int32).reshape(
        len(rows), 6
    )
    truth = np.asarray([parse_truth(row["answer"]) for row in rows], dtype=np.int8)

    local = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local)
    model = AutoModel.from_pretrained(
        args.model, local_files_only=local, dtype=torch.float16
    ).to("cuda").eval()
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    text_chunks = []
    with torch.inference_mode():
        for statement_batch in batched(flat_statements.tolist(), args.batch_size * 2):
            prompts = [
                prompt
                for statement in statement_batch
                for prompt in (statement, f"图像中有可见证据表明：{statement}")
            ]
            inputs = processor(
                text=prompts,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(model.device)
            values = normalize(model.get_text_features(**inputs)).reshape(
                len(statement_batch), 2, -1
            )
            text_chunks.append(normalize(values.mean(dim=1)).float().cpu())
    text_embeddings = torch.cat(text_chunks).numpy()

    global_chunks = []
    region_chunks = []
    group_indices = None
    with torch.inference_mode():
        for path_batch in batched(image_paths, args.batch_size):
            images = []
            for relative in path_batch:
                with Image.open(args.image_root / relative) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model.vision_model(**inputs, return_dict=True)
                hidden = output.last_hidden_state
                if group_indices is None:
                    groups = grid_group_indices(hidden.shape[1], args.region_grid)
                    group_indices = torch.as_tensor(groups, device=model.device)
                grouped = hidden[:, group_indices, :].reshape(
                    len(path_batch) * args.region_grid * args.region_grid,
                    group_indices.shape[1],
                    hidden.shape[-1],
                )
                regions = normalize(model.vision_model.head(grouped)).reshape(
                    len(path_batch), args.region_grid * args.region_grid, -1
                )
                global_values = normalize(output.pooler_output)
            global_chunks.append(global_values.float().cpu())
            region_chunks.append(regions.float().cpu())
    image_embeddings = torch.cat(global_chunks).numpy()
    region_embeddings = torch.cat(region_chunks).numpy()

    countries = np.asarray(frame["domain"].astype(str).tolist(), dtype=str)
    partitions = np.asarray(["development"] * len(rows), dtype=str)
    common = {
        "image_ids": image_ids,
        "image_paths": np.asarray(image_paths, dtype=str),
        "source_image_ids": np.asarray(source_image_ids, dtype=str),
        "countries": countries,
        "partitions": partitions,
        "model": np.asarray(args.model),
        "sealed_test_opened": np.asarray(False),
    }
    args.output_embeddings.parent.mkdir(parents=True, exist_ok=True)
    args.output_regions.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_embeddings,
        **common,
        true_indices=truth,
        statements=flat_statements,
        candidate_indices=candidate_indices,
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
    )
    np.savez_compressed(
        args.output_regions,
        **common,
        region_grid=np.asarray(args.region_grid),
        region_embeddings=region_embeddings,
    )
    print(
        {
            "items": len(rows),
            "unique_source_images": len(set(source_image_ids)),
            "statements": len(flat_statements),
            "embedding_dim": int(image_embeddings.shape[1]),
            "region_grid": args.region_grid,
        }
    )


if __name__ == "__main__":
    main()
