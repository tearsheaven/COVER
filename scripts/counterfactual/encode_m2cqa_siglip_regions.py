from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scripts.counterfactual.path_utils import resolve_stored_path
except ModuleNotFoundError:  # Direct execution from a copied experiment directory.
    from path_utils import resolve_stored_path


def batched(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def grid_group_indices(patch_count: int, region_grid: int) -> np.ndarray:
    patch_side = math.isqrt(patch_count)
    if patch_side * patch_side != patch_count:
        raise ValueError(f"patch count {patch_count} is not a square grid")
    if patch_side % region_grid:
        raise ValueError(
            f"patch side {patch_side} is not divisible by region grid {region_grid}"
        )
    tile = patch_side // region_grid
    indices = np.arange(patch_count).reshape(patch_side, patch_side)
    groups = (
        indices.reshape(region_grid, tile, region_grid, tile)
        .transpose(0, 2, 1, 3)
        .reshape(region_grid * region_grid, tile * tile)
    )
    if len(np.unique(groups)) != patch_count:
        raise AssertionError("region groups must partition every patch exactly once")
    return groups


def normalize(vectors: Any) -> Any:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-cache", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--region-grid", type=int, default=4)
    parser.add_argument(
        "--materialize-sealed-test",
        action="store_true",
        help="Required when the input cache is the sealed test cache.",
    )
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    if args.region_grid < 1:
        raise ValueError("region grid must be positive")
    cache = np.load(args.embedding_cache, allow_pickle=False)
    opening_sealed = bool(cache["sealed_test_opened"].item())
    if opening_sealed != args.materialize_sealed_test:
        raise ValueError(
            "sealed input requires --materialize-sealed-test, and that flag is "
            "invalid for an open cache"
        )
    partitions = cache["partitions"].astype(str)
    expected_partitions = {"sealed_test"} if opening_sealed else {"train", "development"}
    if set(partitions) - expected_partitions:
        raise ValueError("cache contains an unexpected partition")
    image_ids = cache["image_ids"].astype(str)
    image_paths = cache["image_paths"].astype(str)
    if len(image_ids) != len(image_paths):
        raise ValueError("image id and path arrays have different lengths")

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    local_only = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModel.from_pretrained(
        args.model,
        local_files_only=local_only,
        dtype=torch.float16,
    ).to("cuda").eval()
    rows = list(range(len(image_ids)))
    started = time.time()
    region_chunks: list[np.ndarray] = []
    global_chunks: list[np.ndarray] = []
    patch_count: int | None = None
    group_indices: Any | None = None

    with torch.inference_mode():
        for batch_index, row_batch in enumerate(batched(rows, args.batch_size), start=1):
            images = []
            for row_index in row_batch:
                path = resolve_stored_path(args.image_root, image_paths[row_index])
                with Image.open(path) as handle:
                    images.append(handle.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model.vision_model(**inputs, return_dict=True)
                hidden = output.last_hidden_state
                if patch_count is None:
                    patch_count = int(hidden.shape[1])
                    groups = grid_group_indices(patch_count, args.region_grid)
                    group_indices = torch.as_tensor(groups, device=hidden.device)
                elif int(hidden.shape[1]) != patch_count:
                    raise ValueError("model returned a variable patch count")
                assert group_indices is not None
                batch, _, dimension = hidden.shape
                grouped = hidden[:, group_indices, :].reshape(
                    batch * args.region_grid * args.region_grid,
                    group_indices.shape[1],
                    dimension,
                )
                regions = normalize(model.vision_model.head(grouped)).reshape(
                    batch,
                    args.region_grid * args.region_grid,
                    dimension,
                )
                global_vectors = normalize(output.pooler_output)
            region_chunks.append(regions.cpu().to(torch.float16).numpy())
            global_chunks.append(global_vectors.cpu().float().numpy())
            if batch_index % 20 == 0:
                print(
                    json.dumps(
                        {
                            "encoded_images": min(
                                batch_index * args.batch_size, len(rows)
                            ),
                            "total_images": len(rows),
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )

    regions = np.concatenate(region_chunks)
    extracted_global = np.concatenate(global_chunks)
    cached_global = cache["image_embeddings"].astype(np.float32)
    cached_global /= np.linalg.norm(cached_global, axis=1, keepdims=True).clip(1e-12)
    global_cosine = np.sum(extracted_global * cached_global, axis=1)
    if float(global_cosine.min()) < 0.999:
        raise ValueError(
            "fresh and cached global embeddings do not match; "
            f"minimum cosine={float(global_cosine.min()):.6f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        image_ids=image_ids,
        image_paths=image_paths,
        countries=cache["countries"],
        partitions=partitions,
        region_embeddings=regions,
        region_grid=np.asarray(args.region_grid, dtype=np.int16),
        patch_count=np.asarray(patch_count, dtype=np.int16),
        model=np.asarray(str(args.model)),
        minimum_global_cache_cosine=np.asarray(global_cosine.min(), dtype=np.float32),
        sealed_test_opened=np.asarray(opening_sealed),
    )
    print(
        json.dumps(
            {
                "images": len(image_ids),
                "region_grid": args.region_grid,
                "regions_per_image": int(regions.shape[1]),
                "embedding_dimension": int(regions.shape[2]),
                "minimum_global_cache_cosine": float(global_cosine.min()),
                "elapsed_seconds": time.time() - started,
                "sealed_test_opened": opening_sealed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
