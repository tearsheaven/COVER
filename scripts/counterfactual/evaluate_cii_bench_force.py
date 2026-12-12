from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_region_evidence_pooling import score_candidates  # noqa: E402


LETTERS = "ABCDEF"


def batched(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def normalize(vectors: torch.Tensor) -> torch.Tensor:
    return functional.normalize(vectors, dim=-1)


def grid_group_indices(patch_count: int, region_grid: int) -> np.ndarray:
    side = math.isqrt(patch_count)
    if side * side != patch_count or side % region_grid:
        raise ValueError("patch grid is incompatible with the requested region grid")
    tile = side // region_grid
    indices = np.arange(patch_count).reshape(side, side)
    return (
        indices.reshape(region_grid, tile, region_grid, tile)
        .transpose(0, 2, 1, 3)
        .reshape(region_grid * region_grid, tile * tile)
    )


def parse_truth(answer: str) -> int:
    value = str(answer).strip().upper()
    if value not in LETTERS:
        raise ValueError(f"invalid CII-Bench answer: {answer!r}")
    return LETTERS.index(value)


def candidate_statements(row: Any) -> list[str]:
    question = str(row["question"]).strip()
    return [
        f"{question} 答案：{str(row[f'option{index}']).strip()}"
        for index in range(1, 7)
    ]


def image_from_row(row: Any) -> Image.Image:
    payload = row["image"]
    if not isinstance(payload, dict) or payload.get("bytes") is None:
        raise ValueError("CII-Bench parquet row does not contain embedded image bytes")
    return Image.open(io.BytesIO(payload["bytes"])).convert("RGB")


def paired_bootstrap_accuracy(
    first: np.ndarray,
    second: np.ndarray,
    *,
    seed: int,
    repeats: int = 50000,
) -> dict[str, Any]:
    difference = first.astype(np.float64) - second.astype(np.float64)
    rng = np.random.default_rng(seed)
    values = np.empty(repeats, dtype=np.float64)
    for start in range(0, repeats, 1000):
        count = min(1000, repeats - start)
        indices = rng.integers(0, len(difference), size=(count, len(difference)))
        values[start : start + count] = difference[indices].mean(axis=1)
    return {
        "mean_difference": float(difference.mean()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "probability_positive": float(np.mean(values > 0)),
    }


def metric_block(scores: torch.Tensor, truth: torch.Tensor) -> dict[str, Any]:
    predictions = scores.argmax(dim=1)
    correct = (predictions == truth).cpu().numpy()
    true_scores = scores.gather(1, truth[:, None]).squeeze(1)
    false_scores = scores.masked_fill(
        functional.one_hot(truth, scores.shape[1]).bool(), -torch.inf
    ).max(dim=1).values
    return {
        "accuracy": float(correct.mean()),
        "mean_margin": float((true_scores - false_scores).mean()),
        "predictions": predictions.cpu().tolist(),
        "correct": correct.astype(np.int8).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--region-grid", type=int, default=4)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()

    import pandas as pd
    from transformers import AutoModel, AutoProcessor

    frame = pd.read_parquet(args.parquet)
    rows = [row for _, row in frame.iterrows()]
    statements_by_row = [candidate_statements(row) for row in rows]
    flat_statements = [statement for values in statements_by_row for statement in values]
    truth = torch.tensor([parse_truth(row["answer"]) for row in rows], device="cuda")

    local = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local)
    model = AutoModel.from_pretrained(
        args.model, local_files_only=local, dtype=torch.float16
    ).to("cuda").eval()
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    started = time.time()

    text_chunks = []
    with torch.inference_mode():
        for statement_batch in batched(flat_statements, args.batch_size * 2):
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
            vectors = normalize(model.get_text_features(**inputs)).reshape(
                len(statement_batch), 2, -1
            )
            text_chunks.append(normalize(vectors.mean(dim=1)).float())
    text = torch.cat(text_chunks).reshape(len(rows), 6, -1)

    global_chunks = []
    region_chunks = []
    group_indices = None
    with torch.inference_mode():
        for batch_index, row_batch in enumerate(batched(rows, args.batch_size), start=1):
            images = [image_from_row(row) for row in row_batch]
            inputs = processor(images=images, return_tensors="pt").to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model.vision_model(**inputs, return_dict=True)
                hidden = output.last_hidden_state
                if group_indices is None:
                    groups = grid_group_indices(hidden.shape[1], args.region_grid)
                    group_indices = torch.as_tensor(groups, device=model.device)
                grouped = hidden[:, group_indices, :].reshape(
                    len(row_batch) * args.region_grid * args.region_grid,
                    group_indices.shape[1],
                    hidden.shape[-1],
                )
                regions = normalize(model.vision_model.head(grouped)).reshape(
                    len(row_batch), args.region_grid * args.region_grid, -1
                )
                global_values = normalize(output.pooler_output)
            global_chunks.append(global_values.float())
            region_chunks.append(regions.float())
            if batch_index % 10 == 0:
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
    global_images = torch.cat(global_chunks)
    regions = torch.cat(region_chunks)
    combined, global_scores, regional_scores = score_candidates(
        global_images,
        regions,
        text,
        alpha=args.alpha,
        topk=args.topk,
        center_frame=True,
        contrast="mean-other",
    )
    raw_combined, _, raw_regional = score_candidates(
        global_images,
        regions,
        text,
        alpha=args.alpha,
        topk=args.topk,
        center_frame=False,
        contrast="none",
    )
    score_sets = {
        "global": global_scores,
        "force": combined,
        "force_regional_only": regional_scores,
        "raw_region_fusion": raw_combined,
        "raw_regional_only": raw_regional,
    }
    metrics = {name: metric_block(scores, truth) for name, scores in score_sets.items()}

    strata = {}
    for column in ("domain", "image_type", "difficulty"):
        strata[column] = {}
        for value in sorted(frame[column].astype(str).unique()):
            indices = np.flatnonzero(frame[column].astype(str).to_numpy() == value)
            index_tensor = torch.as_tensor(indices, device=model.device)
            strata[column][value] = {
                "items": len(indices),
                **{
                    name: metric_block(scores[index_tensor], truth[index_tensor])["accuracy"]
                    for name, scores in score_sets.items()
                },
            }

    global_correct = np.asarray(metrics["global"]["correct"])
    force_correct = np.asarray(metrics["force"]["correct"])
    raw_correct = np.asarray(metrics["raw_region_fusion"]["correct"])
    report = {
        "method": "frozen_force_zero_shot_cii_bench",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "items": len(rows),
            "options_per_item": 6,
            "domains": frame["domain"].value_counts().to_dict(),
            "source": "m-a-p/CII-Bench official parquet",
        },
        "metrics": metrics,
        "paired_tests": {
            "force_minus_global_accuracy": paired_bootstrap_accuracy(
                force_correct, global_correct, seed=args.seed
            ),
            "force_minus_raw_region_fusion_accuracy": paired_bootstrap_accuracy(
                force_correct, raw_correct, seed=args.seed + 1
            ),
        },
        "strata": strata,
        "per_item": {
            "ids": frame["id"].astype(str).tolist(),
            "truth": truth.cpu().tolist(),
            "domain": frame["domain"].astype(str).tolist(),
        },
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    printable = {
        **report,
        "metrics": {
            name: {
                key: value
                for key, value in block.items()
                if key not in {"predictions", "correct"}
            }
            for name, block in metrics.items()
        },
        "per_item": "omitted",
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
