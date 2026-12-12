from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_clip_surgery_baseline import load_or_encode_features  # noqa: E402


def selected_partition_rows(partitions: np.ndarray, partition: str) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(partitions).astype(str) == partition)
    if not len(rows):
        raise ValueError(f"partition has no images: {partition}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--clip-surgery-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", default="development")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    sys.path.insert(0, str(args.clip_surgery_root))
    import clip  # type: ignore  # noqa: E402

    arrays = np.load(args.metadata, allow_pickle=False)
    if bool(arrays["sealed_test_opened"]):
        raise ValueError("generic CLIP Surgery encoding is open-protocol only")
    selected_rows = selected_partition_rows(arrays["partitions"], args.partition)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load("CS-ViT-B/16", device=device)
    model.eval()
    started = time.time()
    image_features, text_features = load_or_encode_features(
        cache=args.output,
        arrays=arrays,
        selected_rows=selected_rows,
        image_root=args.image_root,
        model=model,
        preprocess=preprocess,
        clip_module=clip,
        device=device,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "images": int(image_features.shape[0]),
                "image_tokens": int(image_features.shape[1]),
                "statements": int(text_features.shape[0]),
                "embedding_dimension": int(text_features.shape[-1]),
                "partition": args.partition,
                "elapsed_seconds": time.time() - started,
                "sealed_test_opened": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
