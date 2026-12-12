from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_region_evidence_pooling import (  # noqa: E402
    discriminative_region_scores,
    parse_countries,
    pool_regions,
    read_jsonl,
    task_metrics,
    unique_witness_pairs,
)


def batched(values: list[Any] | np.ndarray, size: int) -> Iterable[Any]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def feature_surgery_similarity(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Generalize the official CLIP Surgery feature operation per item.

    Shapes are [B, N, D] image tokens and [B, K, D] candidates. The official
    implementation accepts one shared [K, D] candidate set; this equivalent
    batched form lets each benchmark image keep its own candidate statements.
    """
    if image_features.ndim != 3 or text_features.ndim != 3:
        raise ValueError("expected image [B,N,D] and text [B,K,D] features")
    if image_features.shape[0] != text_features.shape[0]:
        raise ValueError("image and text batch sizes differ")
    class_similarity = torch.einsum(
        "bnd,bkd->bnk", image_features[:, :1], text_features
    ).squeeze(1)
    weights = (class_similarity * temperature).softmax(dim=-1)
    weights = weights / weights.mean(dim=-1, keepdim=True)
    products = (
        image_features[:, :, None, :]
        * text_features[:, None, :, :]
        * weights[:, None, :, None]
    )
    products = products - products.mean(dim=2, keepdim=True)
    return products.sum(dim=-1)


def regional_scores(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    grid: int,
    topk: int,
) -> torch.Tensor:
    similarity = feature_surgery_similarity(image_features, text_features)
    patch_similarity = similarity[:, 1:, :]
    side = int(round(patch_similarity.shape[1] ** 0.5))
    if side * side != patch_similarity.shape[1]:
        raise ValueError("CLIP patch tokens do not form a square grid")
    maps = patch_similarity.reshape(
        len(patch_similarity), side, side, text_features.shape[1]
    ).permute(0, 3, 1, 2)
    coarse = functional.interpolate(
        maps.float(), size=(grid, grid), mode="bilinear", align_corners=False
    ).flatten(2)
    if topk < 1 or topk > coarse.shape[-1]:
        raise ValueError("invalid top-k")
    return coarse.topk(topk, dim=-1).values.mean(dim=-1)


def coarse_token_features(image_features: torch.Tensor, *, grid: int) -> torch.Tensor:
    patches = image_features[:, 1:, :]
    side = int(round(patches.shape[1] ** 0.5))
    if side * side != patches.shape[1]:
        raise ValueError("CLIP patch tokens do not form a square grid")
    maps = patches.reshape(len(patches), side, side, patches.shape[-1]).permute(0, 3, 1, 2)
    coarse = functional.interpolate(
        maps.float(), size=(grid, grid), mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1).reshape(len(patches), grid * grid, -1)
    return functional.normalize(coarse, dim=-1)


def force_on_surgery_tokens(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    grid: int,
    topk: int,
) -> torch.Tensor:
    regions = coarse_token_features(image_features, grid=grid)
    frame = functional.normalize(text_features.mean(dim=1), dim=-1)
    evidence = discriminative_region_scores(
        regions,
        text_features,
        frame=frame,
        contrast="mean-other",
    )
    return pool_regions(evidence, topk)


def score_batch(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    grid: int,
    topk: int,
    alpha: float,
) -> dict[str, torch.Tensor]:
    global_scores = torch.einsum(
        "bd,bkd->bk", image_features[:, 0], text_features
    )
    regional = regional_scores(
        image_features, text_features, grid=grid, topk=topk
    )
    force_regional = force_on_surgery_tokens(
        image_features, text_features, grid=grid, topk=topk
    )
    return {
        "combined": global_scores + alpha * regional,
        "global": global_scores,
        "regional": regional,
        "force_cs_combined": global_scores + alpha * force_regional,
        "force_cs_regional": force_regional,
    }


def encode_features(
    *,
    arrays: Any,
    selected_rows: np.ndarray,
    image_root: Path,
    model: Any,
    preprocess: Any,
    clip_module: Any,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    image_paths = arrays["image_paths"].astype(str)
    statements = arrays["statements"].astype(str)
    images_out = []
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with torch.inference_mode():
        for rows in batched(selected_rows, batch_size):
            images = []
            for row in rows:
                with Image.open(image_root / image_paths[row]) as handle:
                    images.append(preprocess(handle))
            inputs = torch.stack(images).to(device)
            values = functional.normalize(model.encode_image(inputs), dim=-1)
            images_out.append(values.cpu().half())
    text_out = []
    with torch.inference_mode():
        for texts in batched(statements.tolist(), batch_size * 4):
            tokens = clip_module.tokenize(texts, truncate=True).to(device)
            values = functional.normalize(model.encode_text(tokens), dim=-1)
            text_out.append(values.cpu().half())
    return torch.cat(images_out, dim=0), torch.cat(text_out, dim=0)


def load_or_encode_features(
    *,
    cache: Path,
    arrays: Any,
    selected_rows: np.ndarray,
    image_root: Path,
    model: Any,
    preprocess: Any,
    clip_module: Any,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_ids = arrays["image_ids"].astype(str)[selected_rows]
    expected_statements = arrays["statements"].astype(str)
    if cache.exists():
        values = np.load(cache, allow_pickle=False)
        if not np.array_equal(values["image_ids"].astype(str), expected_ids):
            raise ValueError("CLIP Surgery cache image order mismatch")
        if not np.array_equal(values["statements"].astype(str), expected_statements):
            raise ValueError("CLIP Surgery cache statement order mismatch")
        return (
            torch.from_numpy(values["image_features"]),
            torch.from_numpy(values["text_features"]),
        )
    image_features, text_features = encode_features(
        arrays=arrays,
        selected_rows=selected_rows,
        image_root=image_root,
        model=model,
        preprocess=preprocess,
        clip_module=clip_module,
        device=device,
        batch_size=batch_size,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        image_ids=expected_ids,
        statements=expected_statements,
        image_features=image_features.numpy(),
        text_features=text_features.numpy(),
        model=np.asarray("official-CLIP-Surgery-CS-ViT-B/16"),
    )
    return image_features, text_features


def pair_report(
    source_scores: torch.Tensor,
    witness_scores: torch.Tensor,
    pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    source_margin = source_scores[:, 0] - witness_scores[:, 0]
    witness_margin = witness_scores[:, 1] - source_scores[:, 1]
    source_correct = source_margin > 0
    witness_correct = witness_margin > 0
    both = source_correct & witness_correct
    symmetric = 0.5 * (source_margin + witness_margin)
    return {
        "pairs": len(pair_rows),
        "source_order_accuracy": float(source_correct.float().mean()),
        "witness_order_accuracy": float(witness_correct.float().mean()),
        "both_orders_correct": float(both.float().mean()),
        "symmetric_order_accuracy": float((symmetric > 0).float().mean()),
        "mean_symmetric_margin": float(symmetric.mean()),
        "pair_ids": [
            f"{row['source_image_id']}::{row['witness_image_id']}" for row in pair_rows
        ],
        "source_image_ids": [row["source_image_id"] for row in pair_rows],
        "witness_image_ids": [row["witness_image_id"] for row in pair_rows],
        "source_correct": source_correct.int().tolist(),
        "witness_correct": witness_correct.int().tolist(),
        "both_correct": both.int().tolist(),
        "source_margin": source_margin.float().tolist(),
        "witness_margin": witness_margin.float().tolist(),
        "symmetric_margin": symmetric.float().tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--clip-surgery-root", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--partition", choices=("train", "development", "sealed_test"), required=True
    )
    parser.add_argument("--countries", default="")
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    sys.path.insert(0, str(args.clip_surgery_root))
    import clip  # type: ignore  # noqa: E402

    arrays = np.load(args.metadata, allow_pickle=False)
    image_ids = arrays["image_ids"].astype(str)
    countries = arrays["countries"].astype(str)
    partitions = arrays["partitions"].astype(str)
    selected = partitions == args.partition
    selected_countries = parse_countries(args.countries)
    if selected_countries:
        selected &= np.isin(countries, sorted(selected_countries))
    selected_rows = np.flatnonzero(selected)
    if not len(selected_rows):
        raise ValueError("evaluation selection is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    model, preprocess = clip.load("CS-ViT-B/16", device=device)
    model.eval()
    image_features, text_features = load_or_encode_features(
        cache=args.feature_cache,
        arrays=arrays,
        selected_rows=selected_rows,
        image_root=args.image_root,
        model=model,
        preprocess=preprocess,
        clip_module=clip,
        device=device,
        batch_size=args.batch_size,
    )
    image_features = image_features.float()
    text_features = text_features.float()
    candidate_indices = torch.from_numpy(
        arrays["candidate_indices"].astype(np.int64)[selected_rows]
    )
    truth = torch.from_numpy(arrays["true_indices"].astype(np.int64)[selected_rows])
    ordinary_scores = score_batch(
        image_features,
        text_features[candidate_indices],
        grid=args.grid,
        topk=args.topk,
        alpha=args.alpha,
    )
    task = {
        name: task_metrics(scores, truth)
        for name, scores in ordinary_scores.items()
    }

    id_to_local = {image_ids[row]: index for index, row in enumerate(selected_rows)}
    statement_to_index = {
        statement: index for index, statement in enumerate(arrays["statements"].astype(str))
    }
    pair_rows = []
    for pair in unique_witness_pairs(read_jsonl(args.witnesses)):
        if pair["source_image_id"] not in id_to_local or pair["witness_image_id"] not in id_to_local:
            continue
        pair_rows.append(
            {
                **pair,
                "source_local": id_to_local[pair["source_image_id"]],
                "witness_local": id_to_local[pair["witness_image_id"]],
                "source_text": statement_to_index[pair["source_candidate"]],
                "witness_text": statement_to_index[pair["witness_candidate"]],
            }
        )
    if not pair_rows:
        raise ValueError("no witnesses match the selected split")
    source_rows = torch.tensor([row["source_local"] for row in pair_rows])
    witness_rows = torch.tensor([row["witness_local"] for row in pair_rows])
    pair_text = torch.tensor(
        [[row["source_text"], row["witness_text"]] for row in pair_rows]
    )
    pair_candidates = text_features[pair_text]
    source_scores = score_batch(
        image_features[source_rows], pair_candidates,
        grid=args.grid, topk=args.topk, alpha=args.alpha,
    )
    witness_scores = score_batch(
        image_features[witness_rows], pair_candidates,
        grid=args.grid, topk=args.topk, alpha=args.alpha,
    )
    witness = {
        name: pair_report(source_scores[name], witness_scores[name], pair_rows)
        for name in source_scores
    }
    report = {
        "method": "official_clip_surgery_candidate_localization",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "images": len(selected_rows),
            "countries": sorted(set(countries[selected_rows])),
            "witness_pairs": len(pair_rows),
            "patch_tokens": int(image_features.shape[1] - 1),
            "coarse_regions": args.grid * args.grid,
        },
        "task": task,
        "witness": witness,
        "elapsed_seconds": time.time() - started,
        "sealed_test_opened": bool(arrays["sealed_test_opened"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    printable = {
        **report,
        "task": {
            key: {name: value for name, value in metrics.items() if name != "per_image_correct"}
            for key, metrics in task.items()
        },
        "witness": {
            key: {
                name: value
                for name, value in metrics.items()
                if not isinstance(value, list)
            }
            for key, metrics in witness.items()
        },
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
