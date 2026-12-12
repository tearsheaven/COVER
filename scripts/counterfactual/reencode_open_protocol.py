from __future__ import annotations

import argparse
import json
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


def normalize(vectors: Any) -> Any:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def validate_partition_scope(
    partitions: set[str],
    *,
    cache_opened_sealed: bool,
    materialize_sealed_test: bool,
) -> None:
    if cache_opened_sealed != materialize_sealed_test:
        raise ValueError("protocol cache and requested sealed status do not match")
    expected = {"sealed_test"} if materialize_sealed_test else {"train", "development"}
    if partitions - expected:
        raise ValueError(f"unexpected partitions for this re-encoding scope: {partitions}")


def text_prompts(
    statement: str,
    domain: str,
    mural_prompt_style: str = "legacy",
) -> tuple[str, str]:
    value = statement.strip().rstrip(".")
    if domain == "mural":
        if mural_prompt_style == "observable":
            prefix = "The Dunhuang mural visibly depicts "
            visible_value = value[len(prefix) :] if value.startswith(prefix) else value
            return value, f"A Dunhuang mural showing {visible_value}."
        if mural_prompt_style != "legacy":
            raise ValueError(f"unknown mural prompt style: {mural_prompt_style}")
        return value, f"A Dunhuang mural visibly depicting {value}."
    if domain == "photograph":
        return value, f"A photograph with visible evidence that {value.lower()}."
    if domain == "caption":
        return value, value
    raise ValueError(f"unknown prompt domain: {domain}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-cache", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--domain", choices=("mural", "photograph", "caption"), required=True
    )
    parser.add_argument(
        "--mural-prompt-style",
        choices=("legacy", "observable"),
        default="legacy",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--materialize-sealed-test",
        action="store_true",
        help="Required when re-encoding a one-time sealed protocol cache.",
    )
    args = parser.parse_args()

    import torch
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    arrays = np.load(args.protocol_cache, allow_pickle=False)
    partitions = arrays["partitions"].astype(str)
    validate_partition_scope(
        set(partitions),
        cache_opened_sealed=bool(arrays["sealed_test_opened"].item()),
        materialize_sealed_test=args.materialize_sealed_test,
    )
    statements = arrays["statements"].astype(str).tolist()
    image_paths = arrays["image_paths"].astype(str).tolist()
    local_only = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModel.from_pretrained(
        args.model, local_files_only=local_only, dtype=torch.float16
    ).to("cuda").eval()
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    started = time.time()
    text_chunks: list[np.ndarray] = []
    image_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for statement_batch in batched(statements, args.batch_size):
            prompts = [
                prompt
                for statement in statement_batch
                for prompt in text_prompts(
                    statement,
                    args.domain,
                    args.mural_prompt_style,
                )
            ]
            inputs = processor(
                text=prompts,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                vectors = normalize(model.get_text_features(**inputs)).reshape(
                    len(statement_batch), 2, -1
                )
                vectors = normalize(vectors.mean(dim=1))
            text_chunks.append(vectors.cpu().float().numpy())

        rows = list(range(len(image_paths)))
        for batch_index, row_batch in enumerate(batched(rows, args.batch_size), start=1):
            images = []
            for row in row_batch:
                with Image.open(resolve_stored_path(args.image_root, image_paths[row])) as handle:
                    images.append(handle.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                vectors = normalize(model.get_image_features(**inputs))
            image_chunks.append(vectors.cpu().float().numpy())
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

    payload = {
        key: arrays[key]
        for key in arrays.files
        if key not in {"image_embeddings", "text_embeddings", "model"}
    }
    payload.update(
        image_embeddings=np.concatenate(image_chunks).astype(np.float32),
        text_embeddings=np.concatenate(text_chunks).astype(np.float32),
        model=np.asarray(str(args.model)),
        prompt_domain=np.asarray(args.domain),
        mural_prompt_style=np.asarray(args.mural_prompt_style),
        sealed_test_opened=np.asarray(args.materialize_sealed_test),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(
        json.dumps(
            {
                "images": len(image_paths),
                "statements": len(statements),
                "dimension": int(payload["image_embeddings"].shape[1]),
                "domain": args.domain,
                "elapsed_seconds": time.time() - started,
                "sealed_test_opened": args.materialize_sealed_test,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
