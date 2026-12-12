from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_region_evidence_pooling import (  # noqa: E402
    discriminative_region_scores,
    parse_countries,
    read_jsonl,
    unique_witness_pairs,
)
from evaluate_clip_surgery_baseline import (  # noqa: E402
    coarse_token_features,
    feature_surgery_similarity,
)


def batched(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def true_margin(scores: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    true_scores = scores.gather(1, truth[:, None]).squeeze(1)
    false_scores = scores.masked_fill(
        functional.one_hot(truth, scores.shape[1]).bool(), -torch.inf
    ).max(dim=1).values
    return true_scores - false_scores


def paired_bootstrap(
    first: np.ndarray,
    second: np.ndarray,
    *,
    seed: int,
    repeats: int = 20000,
) -> dict[str, Any]:
    difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=np.float64)
    chunk = 1000
    for start in range(0, repeats, chunk):
        size = min(chunk, repeats - start)
        indices = rng.integers(0, len(difference), size=(size, len(difference)))
        samples[start : start + size] = difference[indices].mean(axis=1)
    return {
        "mean_difference": float(difference.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "positive_fraction": float(np.mean(difference > 0)),
    }


def cell_box(width: int, height: int, grid: int, cell: int) -> tuple[int, int, int, int]:
    if cell < 0 or cell >= grid * grid:
        raise ValueError("cell index is outside the grid")
    row, column = divmod(cell, grid)
    return (
        round(column * width / grid),
        round(row * height / grid),
        round((column + 1) * width / grid),
        round((row + 1) * height / grid),
    )


def intervene_image(
    image: Image.Image,
    cells: list[int],
    *,
    grid: int,
    mode: str,
) -> Image.Image:
    image = image.convert("RGB")
    mean = tuple(round(value) for value in ImageStat.Stat(image).mean)
    if mode == "delete":
        result = image.copy()
        fill = Image.new("RGB", image.size, mean)
        for cell in cells:
            box = cell_box(*image.size, grid, cell)
            result.paste(fill.crop(box), box)
        return result
    if mode == "insert":
        result = Image.new("RGB", image.size, mean)
        for cell in cells:
            box = cell_box(*image.size, grid, cell)
            result.paste(image.crop(box), box)
        return result
    raise ValueError(f"unknown intervention mode: {mode}")


def select_candidate_cells(
    evidence: torch.Tensor,
    *,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select evidence cells for every image-candidate pair without labels.

    Evidence has shape [N, R, K]. The returned tensors have shape [N, K, q].
    No truth index is accepted by this function, which makes label leakage
    structurally impossible at the selection boundary.
    """
    if evidence.ndim != 3:
        raise ValueError("evidence must have shape [images, regions, candidates]")
    region_count = evidence.shape[1]
    if topk < 1 or 2 * topk >= region_count:
        raise ValueError("top-k must leave enough cells for disjoint controls")
    candidate_major = evidence.transpose(1, 2)
    selected = candidate_major.topk(topk, dim=2).indices
    lowest = candidate_major.topk(topk, dim=2, largest=False).indices
    return selected, lowest


def deterministic_random_cells(
    image_id: str,
    candidate_index: int,
    *,
    region_count: int,
    count: int,
    repeat: int,
    excluded: set[int],
    seed: int,
) -> list[int]:
    candidates = sorted(set(range(region_count)) - excluded)
    if len(candidates) < count:
        raise ValueError("not enough cells after exclusions")
    key = f"{seed}:{repeat}:{image_id}:candidate={candidate_index}"
    digest = hashlib.sha256(key.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return sorted(rng.choice(candidates, count, replace=False).tolist())


def condition_metrics(scores: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    score_tensor = torch.from_numpy(scores.astype(np.float32))
    truth_tensor = torch.from_numpy(truth.astype(np.int64))
    margins = true_margin(score_tensor, truth_tensor).numpy()
    correct = (score_tensor.argmax(dim=1) == truth_tensor).numpy().astype(np.float64)
    return {
        "accuracy": float(correct.mean()),
        "mean_margin": float(margins.mean()),
        "per_image_margin": margins,
        "per_image_correct": correct,
    }


def assemble_condition_scores(
    score_store: dict[tuple[str, str, int], np.ndarray],
    *,
    mode: str,
    control: str,
    repeats: int,
) -> np.ndarray:
    active_repeats = range(repeats) if control == "random" else range(1)
    matrices = [score_store[(mode, control, repeat)] for repeat in active_repeats]
    if not matrices or any(np.isnan(matrix).any() for matrix in matrices):
        raise ValueError(f"incomplete score matrix for {mode}/{control}")
    return np.mean(np.stack(matrices, axis=0), axis=0)


def clip_surgery_candidate_evidence(
    *,
    cache: Path,
    image_ids: np.ndarray,
    statements: np.ndarray,
    selected_rows: np.ndarray,
    candidate_indices: np.ndarray,
    grid: int,
    batch_size: int,
) -> torch.Tensor:
    """Return official CLIP Surgery maps as [image, region, candidate]."""
    values = np.load(cache, allow_pickle=False)
    if not np.array_equal(values["statements"].astype(str), statements.astype(str)):
        raise ValueError("CLIP Surgery cache statement order mismatch")
    cached_ids = values["image_ids"].astype(str)
    cache_index = {image_id: index for index, image_id in enumerate(cached_ids)}
    try:
        cache_rows = np.asarray(
            [cache_index[image_ids[row]] for row in selected_rows], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(f"image missing from CLIP Surgery cache: {error}") from error
    image_features = torch.from_numpy(values["image_features"])
    text_features = torch.from_numpy(values["text_features"])
    outputs = []
    for start in range(0, len(cache_rows), batch_size):
        stop = min(start + batch_size, len(cache_rows))
        rows = torch.from_numpy(cache_rows[start:stop])
        candidates = torch.from_numpy(candidate_indices[selected_rows[start:stop]])
        images = image_features[rows].float()
        texts = text_features[candidates].float()
        similarity = feature_surgery_similarity(images, texts)[:, 1:, :]
        side = int(round(similarity.shape[1] ** 0.5))
        if side * side != similarity.shape[1]:
            raise ValueError("CLIP Surgery patch tokens do not form a square grid")
        maps = similarity.reshape(
            len(similarity), side, side, similarity.shape[-1]
        ).permute(0, 3, 1, 2)
        coarse = functional.interpolate(
            maps.float(), size=(grid, grid), mode="bilinear", align_corners=False
        )
        outputs.append(coarse.flatten(2).transpose(1, 2))
    return torch.cat(outputs, dim=0)


def force_clip_candidate_evidence(
    *,
    cache: Path,
    image_ids: np.ndarray,
    statements: np.ndarray,
    selected_rows: np.ndarray,
    candidate_indices: np.ndarray,
    grid: int,
    batch_size: int,
) -> torch.Tensor:
    """Return FORCE maps computed on the same official CLIP patch tokens.

    Using the same cached CLIP image/text features as CLIP Surgery isolates the
    regional operator. A different verifier can then test both selectors without
    architecture self-confirmation.
    """
    values = np.load(cache, allow_pickle=False)
    if not np.array_equal(values["statements"].astype(str), statements.astype(str)):
        raise ValueError("CLIP cache statement order mismatch")
    cached_ids = values["image_ids"].astype(str)
    cache_index = {image_id: index for index, image_id in enumerate(cached_ids)}
    try:
        cache_rows = np.asarray(
            [cache_index[image_ids[row]] for row in selected_rows], dtype=np.int64
        )
    except KeyError as error:
        raise ValueError(f"image missing from CLIP cache: {error}") from error
    image_features = torch.from_numpy(values["image_features"])
    text_features = torch.from_numpy(values["text_features"])
    outputs = []
    for start in range(0, len(cache_rows), batch_size):
        stop = min(start + batch_size, len(cache_rows))
        rows = torch.from_numpy(cache_rows[start:stop])
        candidates = torch.from_numpy(candidate_indices[selected_rows[start:stop]])
        images = image_features[rows].float()
        texts = text_features[candidates].float()
        regions = coarse_token_features(images, grid=grid)
        frame = functional.normalize(texts.mean(dim=1), dim=-1)
        outputs.append(
            discriminative_region_scores(
                regions,
                texts,
                frame=frame,
                contrast="mean-other",
            )
        )
    return torch.cat(outputs, dim=0)


def monte_carlo_reference_test(
    selected: np.ndarray,
    random_repeats: np.ndarray,
    *,
    larger_is_better: bool,
) -> dict[str, Any]:
    """Compare selected-cell effect with equal-area random-cell references."""
    chosen = float(np.asarray(selected, dtype=np.float64).mean())
    references = np.asarray(random_repeats, dtype=np.float64).mean(axis=1)
    tail = references >= chosen if larger_is_better else references <= chosen
    return {
        "selected_mean": chosen,
        "random_reference_mean": float(references.mean()),
        "random_reference_sd": float(references.std(ddof=1)) if len(references) > 1 else 0.0,
        "empirical_tail_probability": float((1 + np.sum(tail)) / (1 + len(references))),
        "random_repeats": int(len(references)),
        "null": "equal-area cell-set exchangeability for verifier intervention effects",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--selector",
        choices=("force", "clip_surgery", "force_clip"),
        default="force",
    )
    parser.add_argument("--selector-cache", type=Path)
    parser.add_argument(
        "--witnesses",
        type=Path,
        help="Optional JSONL restricting intervention to accepted-witness images.",
    )
    parser.add_argument(
        "--partition", choices=("train", "development"), default="development"
    )
    parser.add_argument("--countries", default="")
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--random-repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Deterministic prefix for debugging only; zero evaluates the full split.",
    )
    args = parser.parse_args()

    from PIL import ImageFile
    from transformers import AutoModel, AutoProcessor

    arrays = np.load(args.embeddings, allow_pickle=False)
    region_arrays = np.load(args.regions, allow_pickle=False)
    if bool(arrays["sealed_test_opened"]) or bool(region_arrays["sealed_test_opened"]):
        raise ValueError("sealed test must remain closed")
    image_ids = arrays["image_ids"].astype(str)
    if not np.array_equal(image_ids, region_arrays["image_ids"].astype(str)):
        raise ValueError("global and regional caches use different image orderings")
    countries = arrays["countries"].astype(str)
    partitions = arrays["partitions"].astype(str)
    selected_countries = parse_countries(args.countries)
    selected = partitions == args.partition
    if selected_countries:
        selected &= np.isin(countries, sorted(selected_countries))
    selected_rows = np.flatnonzero(selected)
    if args.witnesses:
        witness_ids = {
            image_id
            for pair in unique_witness_pairs(read_jsonl(args.witnesses))
            for image_id in (pair["source_image_id"], pair["witness_image_id"])
        }
        selected_rows = np.asarray(
            [row for row in selected_rows if image_ids[row] in witness_ids], dtype=np.int64
        )
    if args.max_images:
        selected_rows = selected_rows[: args.max_images]
    if not len(selected_rows):
        raise ValueError("evaluation selection is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_images = functional.normalize(
        torch.from_numpy(arrays["image_embeddings"].astype(np.float32)).to(device),
        dim=-1,
    )
    regions = functional.normalize(
        torch.from_numpy(region_arrays["region_embeddings"].astype(np.float32)).to(device),
        dim=-1,
    )
    texts = functional.normalize(
        torch.from_numpy(arrays["text_embeddings"].astype(np.float32)).to(device),
        dim=-1,
    )
    candidate_indices_np = arrays["candidate_indices"].astype(np.int64)
    candidate_indices = torch.from_numpy(candidate_indices_np).to(device)
    truth = arrays["true_indices"].astype(np.int64)[selected_rows]
    image_paths = arrays["image_paths"].astype(str)
    grid = int(region_arrays["region_grid"].item())
    region_count = grid * grid

    row_tensor = torch.as_tensor(selected_rows, dtype=torch.long, device=device)
    candidates = texts[candidate_indices[row_tensor]]
    frames = functional.normalize(candidates.mean(dim=1), dim=-1)
    with torch.inference_mode():
        if args.selector == "force":
            evidence = discriminative_region_scores(
                regions[row_tensor],
                candidates,
                frame=frames,
                contrast="mean-other",
            )
        elif args.selector == "clip_surgery":
            if args.selector_cache is None:
                raise ValueError("--selector-cache is required for CLIP Surgery")
            evidence = clip_surgery_candidate_evidence(
                cache=args.selector_cache,
                image_ids=image_ids,
                statements=arrays["statements"].astype(str),
                selected_rows=selected_rows,
                candidate_indices=candidate_indices_np,
                grid=grid,
                batch_size=args.batch_size,
            ).to(device)
        else:
            if args.selector_cache is None:
                raise ValueError("--selector-cache is required for FORCE-CLIP")
            evidence = force_clip_candidate_evidence(
                cache=args.selector_cache,
                image_ids=image_ids,
                statements=arrays["statements"].astype(str),
                selected_rows=selected_rows,
                candidate_indices=candidate_indices_np,
                grid=grid,
                batch_size=args.batch_size,
            ).to(device)
        selected_cells, lowest_cells = select_candidate_cells(evidence, topk=args.topk)
        original_scores = torch.einsum(
            "nd,nkd->nk", global_images[row_tensor], candidates
        ).cpu().numpy()

    selected_cells_list = selected_cells.cpu().tolist()
    lowest_cells_list = lowest_cells.cpu().tolist()
    candidate_count = candidates.shape[1]
    jobs: list[dict[str, Any]] = []
    for local_index, row in enumerate(selected_rows):
        image_id = image_ids[row]
        for candidate_index in range(candidate_count):
            top = sorted(selected_cells_list[local_index][candidate_index])
            low = sorted(lowest_cells_list[local_index][candidate_index])
            for mode in ("delete", "insert"):
                jobs.append(
                    {
                        "local_index": local_index,
                        "candidate_index": candidate_index,
                        "mode": mode,
                        "control": "selected",
                        "repeat": 0,
                        "cells": top,
                    }
                )
                jobs.append(
                    {
                        "local_index": local_index,
                        "candidate_index": candidate_index,
                        "mode": mode,
                        "control": "lowest",
                        "repeat": 0,
                        "cells": low,
                    }
                )
                for repeat in range(args.random_repeats):
                    random_cells = deterministic_random_cells(
                        image_id,
                        candidate_index,
                        region_count=region_count,
                        count=args.topk,
                        repeat=repeat,
                        excluded=set(top) | set(low),
                        seed=args.seed,
                    )
                    jobs.append(
                        {
                            "local_index": local_index,
                            "candidate_index": candidate_index,
                            "mode": mode,
                            "control": "random",
                            "repeat": repeat,
                            "cells": random_cells,
                        }
                    )

    score_store: dict[tuple[str, str, int], np.ndarray] = {}
    for mode in ("delete", "insert"):
        for control in ("selected", "lowest"):
            score_store[(mode, control, 0)] = np.full(
                (len(selected_rows), candidate_count), np.nan, dtype=np.float32
            )
        for repeat in range(args.random_repeats):
            score_store[(mode, "random", repeat)] = np.full(
                (len(selected_rows), candidate_count), np.nan, dtype=np.float32
            )

    local_only = Path(args.model).exists()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModel.from_pretrained(
        args.model, local_files_only=local_only, dtype=torch.float16
    ).to(device).eval()
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    started = time.time()
    with torch.inference_mode():
        for batch_index, job_batch in enumerate(batched(jobs, args.batch_size), start=1):
            images = []
            for job in job_batch:
                row = selected_rows[job["local_index"]]
                with Image.open(args.image_root / image_paths[row]) as handle:
                    images.append(
                        intervene_image(
                            handle,
                            job["cells"],
                            grid=grid,
                            mode=job["mode"],
                        )
                    )
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                vectors = functional.normalize(model.get_image_features(**inputs), dim=-1)
            target_text = torch.stack(
                [
                    candidates[job["local_index"], job["candidate_index"]]
                    for job in job_batch
                ]
            )
            values = (vectors.float() * target_text).sum(dim=1).cpu().numpy()
            for job, value in zip(job_batch, values):
                key = (job["mode"], job["control"], job["repeat"])
                score_store[key][job["local_index"], job["candidate_index"]] = value
            if batch_index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "processed": min(batch_index * args.batch_size, len(jobs)),
                            "total": len(jobs),
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )

    original = condition_metrics(original_scores, truth)
    condition_scores: dict[str, np.ndarray] = {}
    conditions: dict[str, dict[str, Any]] = {}
    for mode in ("delete", "insert"):
        for control in ("selected", "random", "lowest"):
            name = f"{mode}_{control}"
            scores = assemble_condition_scores(
                score_store,
                mode=mode,
                control=control,
                repeats=args.random_repeats,
            )
            condition_scores[name] = scores
            conditions[name] = condition_metrics(scores, truth)

    deletion_drop = {
        control: original["per_image_margin"]
        - conditions[f"delete_{control}"]["per_image_margin"]
        for control in ("selected", "random", "lowest")
    }
    random_repeat_metrics: dict[str, list[dict[str, Any]]] = {}
    for mode in ("delete", "insert"):
        random_repeat_metrics[mode] = [
            condition_metrics(score_store[(mode, "random", repeat)], truth)
            for repeat in range(args.random_repeats)
        ]
    random_deletion_drop = np.stack(
        [
            original["per_image_margin"] - metrics["per_image_margin"]
            for metrics in random_repeat_metrics["delete"]
        ],
        axis=0,
    )
    random_insertion_margin = np.stack(
        [metrics["per_image_margin"] for metrics in random_repeat_metrics["insert"]],
        axis=0,
    )
    report = {
        "method": "label_free_candidate_conditioned_region_intervention",
        "selector": args.selector,
        "verifier": str(args.model),
        "selection_protocol": (
            "Every candidate independently selects its own cells before labels are read. "
            "Each candidate score is computed from its candidate-conditioned intervened view; "
            "truth is used only after the complete score matrix has been assembled."
        ),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "images": len(selected_rows),
            "candidates_per_image": int(candidate_count),
            "countries": sorted(set(countries[selected_rows])),
            "regions_per_image": region_count,
            "intervention_jobs": len(jobs),
        },
        "original": {
            key: value
            for key, value in original.items()
            if not key.startswith("per_image")
        },
        "conditions": {
            name: {
                key: value
                for key, value in metrics.items()
                if not key.startswith("per_image")
            }
            for name, metrics in conditions.items()
        },
        "necessity": {
            control: {"mean_margin_drop": float(values.mean())}
            for control, values in deletion_drop.items()
        },
        "paired_tests": {
            "selected_vs_random_deletion_drop": paired_bootstrap(
                deletion_drop["selected"], deletion_drop["random"], seed=args.seed
            ),
            "selected_vs_lowest_deletion_drop": paired_bootstrap(
                deletion_drop["selected"], deletion_drop["lowest"], seed=args.seed + 1
            ),
            "selected_vs_random_insertion_margin": paired_bootstrap(
                conditions["insert_selected"]["per_image_margin"],
                conditions["insert_random"]["per_image_margin"],
                seed=args.seed + 2,
            ),
            "selected_vs_lowest_insertion_margin": paired_bootstrap(
                conditions["insert_selected"]["per_image_margin"],
                conditions["insert_lowest"]["per_image_margin"],
                seed=args.seed + 3,
            ),
            "selected_deletion_vs_random_reference": monte_carlo_reference_test(
                deletion_drop["selected"],
                random_deletion_drop,
                larger_is_better=True,
            ),
            "selected_insertion_vs_random_reference": monte_carlo_reference_test(
                conditions["insert_selected"]["per_image_margin"],
                random_insertion_margin,
                larger_is_better=True,
            ),
        },
        "per_image": {
            "image_ids": image_ids[selected_rows].tolist(),
            "truth": truth.tolist(),
            "original_scores": original_scores.tolist(),
            "original_margin": original["per_image_margin"].tolist(),
            "selected_cells_by_candidate": selected_cells_list,
            "lowest_cells_by_candidate": lowest_cells_list,
            **{
                f"{name}_scores": values.tolist()
                for name, values in condition_scores.items()
            },
            **{
                f"{name}_margin": metrics["per_image_margin"].tolist()
                for name, metrics in conditions.items()
            },
            "delete_random_repeat_scores": [
                score_store[("delete", "random", repeat)].tolist()
                for repeat in range(args.random_repeats)
            ],
            "insert_random_repeat_scores": [
                score_store[("insert", "random", repeat)].tolist()
                for repeat in range(args.random_repeats)
            ],
        },
        "elapsed_seconds": time.time() - started,
        "sealed_test_opened": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
