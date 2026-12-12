from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def unique_witness_pairs(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    selected: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        source = str(row["source_image_id"])
        witness = str(row["witness_image_id"])
        key = tuple(sorted((source, witness)))
        record = {
            "source_image_id": source,
            "witness_image_id": witness,
            "source_candidate": str(row["candidate_text"]),
            "witness_candidate": str(row["witness_true_candidate"]),
            "country": str(row["country"]),
            "question_type": str(row.get("question_type", "all")),
        }
        previous = selected.get(key)
        if previous is None or (
            record["source_image_id"], record["witness_image_id"]
        ) < (previous["source_image_id"], previous["witness_image_id"]):
            selected[key] = record
    return [selected[key] for key in sorted(selected)]


def orthogonal(values: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
    residual = values - (values * frame).sum(dim=-1, keepdim=True) * frame
    return functional.normalize(residual, dim=-1)


def discriminative_region_scores(
    regions: torch.Tensor,
    candidates: torch.Tensor,
    *,
    frame: torch.Tensor | None,
    contrast: str,
) -> torch.Tensor:
    """Return candidate-specific evidence for each image region.

    Shapes are regions [..., R, D], candidates [..., K, D], and the result
    [..., R, K]. A region is evidence only relative to the alternatives in the
    same cultural question frame.
    """
    if frame is not None:
        regions = orthogonal(regions, frame[..., None, :])
        candidates = orthogonal(candidates, frame[..., None, :])
    similarities = torch.einsum("...rd,...kd->...rk", regions, candidates)
    candidate_count = similarities.shape[-1]
    if candidate_count < 2:
        raise ValueError("regional contrast needs at least two candidates")
    if contrast == "none":
        return similarities
    if contrast == "mean-other":
        other_mean = (
            similarities.sum(dim=-1, keepdim=True) - similarities
        ) / (candidate_count - 1)
        return similarities - other_mean
    if contrast == "max-other":
        diagonal = torch.eye(
            candidate_count,
            dtype=torch.bool,
            device=similarities.device,
        )
        expanded = similarities[..., :, None, :].expand(
            *similarities.shape[:-1], candidate_count, candidate_count
        )
        other_max = expanded.masked_fill(diagonal, -torch.inf).max(dim=-1).values
        return similarities - other_max
    raise ValueError(f"unknown contrast mode: {contrast}")


def pool_regions(evidence: torch.Tensor, topk: int) -> torch.Tensor:
    if topk < 1 or topk > evidence.shape[-2]:
        raise ValueError("top-k must be between one and the number of regions")
    return evidence.topk(topk, dim=-2).values.mean(dim=-2)


def score_candidates(
    global_images: torch.Tensor,
    regions: torch.Tensor,
    candidates: torch.Tensor,
    *,
    alpha: float,
    topk: int,
    center_frame: bool,
    contrast: str,
    frame: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if frame is None:
        frame = functional.normalize(candidates.mean(dim=-2), dim=-1)
    evidence = discriminative_region_scores(
        regions,
        candidates,
        frame=frame if center_frame else None,
        contrast=contrast,
    )
    regional = pool_regions(evidence, topk)
    global_scores = torch.einsum("...d,...kd->...k", global_images, candidates)
    return global_scores + alpha * regional, global_scores, regional


def task_metrics(scores: torch.Tensor, truth: torch.Tensor) -> dict[str, Any]:
    predictions = scores.argmax(dim=-1)
    correct = predictions == truth
    true_scores = scores.gather(1, truth[:, None])
    false_mask = torch.ones_like(scores, dtype=torch.bool)
    false_mask.scatter_(1, truth[:, None], False)
    false_scores = scores[false_mask].reshape(len(scores), -1)
    pair_correct = true_scores > false_scores
    return {
        "images": len(scores),
        "top1_accuracy": float(correct.float().mean().cpu()),
        "pair_accuracy": float(pair_correct.float().mean().cpu()),
        "per_image_correct": correct.int().cpu().tolist(),
    }


def parse_countries(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--partition",
        choices=("train", "development", "sealed_test"),
        default="development",
    )
    parser.add_argument(
        "--materialize-sealed-test",
        action="store_true",
        help="Required together with --partition sealed_test.",
    )
    parser.add_argument("--countries", default="")
    parser.add_argument(
        "--question-types",
        default="",
        help="Optional comma-separated question types for stratified evaluation.",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--center-frame", action="store_true")
    parser.add_argument(
        "--contrast", choices=("none", "mean-other", "max-other"), default="mean-other"
    )
    args = parser.parse_args()

    arrays = np.load(args.embeddings, allow_pickle=False)
    region_arrays = np.load(args.regions, allow_pickle=False)
    embedding_sealed = bool(arrays["sealed_test_opened"])
    region_sealed = bool(region_arrays["sealed_test_opened"])
    opening_sealed = args.partition == "sealed_test"
    if embedding_sealed != region_sealed:
        raise ValueError("global and regional caches disagree about sealed status")
    if opening_sealed != args.materialize_sealed_test or opening_sealed != embedding_sealed:
        raise ValueError(
            "sealed evaluation requires a sealed cache, --partition sealed_test, "
            "and --materialize-sealed-test together"
        )
    image_ids = arrays["image_ids"].astype(str)
    if not np.array_equal(image_ids, region_arrays["image_ids"].astype(str)):
        raise ValueError("global and regional caches use different image orderings")
    countries = arrays["countries"].astype(str)
    partitions = arrays["partitions"].astype(str)
    question_types = (
        arrays["question_types"].astype(str)
        if "question_types" in arrays.files
        else np.asarray(["all"] * len(image_ids))
    )
    statements = arrays["statements"].astype(str)
    selected_countries = parse_countries(args.countries)
    selected_question_types = parse_countries(args.question_types)
    selected = partitions == args.partition
    if selected_countries:
        selected &= np.isin(countries, sorted(selected_countries))
    if selected_question_types:
        selected &= np.isin(question_types, sorted(selected_question_types))
    selected_rows = np.flatnonzero(selected)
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
    text = functional.normalize(
        torch.from_numpy(arrays["text_embeddings"].astype(np.float32)).to(device),
        dim=-1,
    )
    candidate_indices = torch.from_numpy(
        arrays["candidate_indices"].astype(np.int64)
    ).to(device)
    truth = torch.from_numpy(arrays["true_indices"].astype(np.int64)).to(device)
    id_to_row = {value: index for index, value in enumerate(image_ids)}
    text_to_row = {value: index for index, value in enumerate(statements)}

    indices = torch.as_tensor(selected_rows, dtype=torch.long, device=device)
    with torch.inference_mode():
        combined, global_scores, regional_scores = score_candidates(
            global_images[indices],
            regions[indices],
            text[candidate_indices[indices]],
            alpha=args.alpha,
            topk=args.topk,
            center_frame=args.center_frame,
            contrast=args.contrast,
        )
    task = {
        "combined": task_metrics(combined, truth[indices]),
        "global": task_metrics(global_scores, truth[indices]),
        "regional": task_metrics(regional_scores, truth[indices]),
    }

    allowed_countries = set(countries[selected_rows])
    allowed_question_types = set(question_types[selected_rows])
    pair_rows = []
    for pair in unique_witness_pairs(read_jsonl(args.witnesses)):
        if pair["country"] not in allowed_countries:
            continue
        if pair["question_type"] not in allowed_question_types:
            continue
        pair_rows.append(
            {
                **pair,
                "source_row": id_to_row[pair["source_image_id"]],
                "witness_row": id_to_row[pair["witness_image_id"]],
                "source_text": text_to_row[pair["source_candidate"]],
                "witness_text": text_to_row[pair["witness_candidate"]],
            }
        )
    if not pair_rows:
        raise ValueError("no witness pairs belong to the evaluation selection")

    source_rows = torch.tensor([row["source_row"] for row in pair_rows], device=device)
    witness_rows = torch.tensor([row["witness_row"] for row in pair_rows], device=device)
    source_text = torch.tensor([row["source_text"] for row in pair_rows], device=device)
    witness_text = torch.tensor([row["witness_text"] for row in pair_rows], device=device)
    pair_candidates = torch.stack((text[source_text], text[witness_text]), dim=1)
    source_frames = functional.normalize(
        text[candidate_indices[source_rows]].mean(dim=1), dim=-1
    )
    witness_frames = functional.normalize(
        text[candidate_indices[witness_rows]].mean(dim=1), dim=-1
    )
    shared_frame = functional.normalize(source_frames + witness_frames, dim=-1)

    def pair_scores(rows: torch.Tensor) -> dict[str, torch.Tensor]:
        combined, global_score, regional_score = score_candidates(
            global_images[rows],
            regions[rows],
            pair_candidates,
            alpha=args.alpha,
            topk=args.topk,
            center_frame=args.center_frame,
            contrast=args.contrast,
            frame=shared_frame,
        )
        return {"combined": combined, "global": global_score, "regional": regional_score}

    with torch.inference_mode():
        source_scores = pair_scores(source_rows)
        witness_scores = pair_scores(witness_rows)
    witness_report = {}
    for name in ("combined", "global", "regional"):
        source_margin = source_scores[name][:, 0] - witness_scores[name][:, 0]
        witness_margin = witness_scores[name][:, 1] - source_scores[name][:, 1]
        source_correct = source_margin > 0
        witness_correct = witness_margin > 0
        both = source_correct & witness_correct
        symmetric = 0.5 * (source_margin + witness_margin)
        witness_report[name] = {
            "pairs": len(pair_rows),
            "source_order_accuracy": float(source_correct.float().mean().cpu()),
            "witness_order_accuracy": float(witness_correct.float().mean().cpu()),
            "both_orders_correct": float(both.float().mean().cpu()),
            "symmetric_order_accuracy": float((symmetric > 0).float().mean().cpu()),
            "mean_symmetric_margin": float(symmetric.mean().cpu()),
            "pair_ids": [
                f"{row['source_image_id']}::{row['witness_image_id']}"
                for row in pair_rows
            ],
            "source_image_ids": [row["source_image_id"] for row in pair_rows],
            "witness_image_ids": [row["witness_image_id"] for row in pair_rows],
            "source_correct": source_correct.int().cpu().tolist(),
            "witness_correct": witness_correct.int().cpu().tolist(),
            "both_correct": both.int().cpu().tolist(),
            "source_margin": source_margin.float().cpu().tolist(),
            "witness_margin": witness_margin.float().cpu().tolist(),
            "symmetric_margin": symmetric.float().cpu().tolist(),
        }

    report = {
        "method": "frozen_candidate_discriminative_region_evidence",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "images": len(selected_rows),
            "countries": sorted(allowed_countries),
            "question_types": sorted(allowed_question_types),
            "witness_pairs": len(pair_rows),
            "regions_per_image": int(regions.shape[1]),
        },
        "task": task,
        "witness": witness_report,
        "sealed_test_opened": opening_sealed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    printable = {
        **report,
        "task": {
            key: {k: v for k, v in value.items() if k != "per_image_correct"}
            for key, value in task.items()
        },
        "witness": {
            key: {
                k: v
                for k, v in value.items()
                if k
                not in {
                    "pair_ids",
                    "source_image_ids",
                    "witness_image_ids",
                    "source_correct",
                    "witness_correct",
                    "both_correct",
                    "source_margin",
                    "witness_margin",
                    "symmetric_margin",
                }
            }
            for key, value in witness_report.items()
        },
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
