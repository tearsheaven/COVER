from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageFilter, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_candidate_conditioned_interventions import (  # noqa: E402
    batched,
    clip_surgery_candidate_evidence,
    force_clip_candidate_evidence,
    select_candidate_cells,
)
from evaluate_region_evidence_pooling import (  # noqa: E402
    discriminative_region_scores,
    parse_countries,
    read_jsonl,
    unique_witness_pairs,
)


def score_original_model_views(
    *,
    model: torch.nn.Module,
    processor: Any,
    image_root: Path,
    image_paths: np.ndarray,
    selected_rows: np.ndarray,
    candidates: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Score unmodified images through the same online verifier path as interventions."""
    processor_size = processor.image_processor.size
    model_view_size = (
        int(processor_size["width"]),
        int(processor_size["height"]),
    )
    resample = processor.image_processor.resample
    outputs = np.empty((len(selected_rows), candidates.shape[1]), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(selected_rows), batch_size):
            stop = min(start + batch_size, len(selected_rows))
            images = []
            for row in selected_rows[start:stop]:
                with Image.open(image_root / image_paths[row]) as handle:
                    images.append(
                        handle.convert("RGB").resize(model_view_size, resample=resample)
                    )
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                vectors = functional.normalize(model.get_image_features(**inputs), dim=-1)
            values = torch.einsum(
                "bd,bkd->bk", vectors.float(), candidates[start:stop]
            )
            outputs[start:stop] = values.cpu().numpy()
    return outputs


def candidate_margins(scores: np.ndarray) -> np.ndarray:
    """Return one-vs-strongest-other margins along the last dimension.

    Every margin is computed from candidate scores for the same image view. This
    is the common-view property missing from candidate-specific score matrices.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim < 2 or scores.shape[-1] < 2:
        raise ValueError("scores must end in a candidate dimension of size >= 2")
    outputs = np.empty_like(scores)
    for candidate in range(scores.shape[-1]):
        alternatives = np.concatenate(
            (scores[..., :candidate], scores[..., candidate + 1 :]), axis=-1
        )
        outputs[..., candidate] = scores[..., candidate] - alternatives.max(axis=-1)
    return outputs


def mask_universe(region_count: int, count: int) -> list[tuple[int, ...]]:
    if count < 1 or count >= region_count:
        raise ValueError("mask size must lie between one and region_count - 1")
    return list(itertools.combinations(range(region_count), count))


def mask_indices(
    cells: np.ndarray,
    universe: list[tuple[int, ...]],
) -> np.ndarray:
    lookup = {mask: index for index, mask in enumerate(universe)}
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 3:
        raise ValueError("cells must have shape [images, candidates, mask_size]")
    outputs = np.empty(cells.shape[:2], dtype=np.int64)
    for image in range(cells.shape[0]):
        for candidate in range(cells.shape[1]):
            key = tuple(sorted(cells[image, candidate].tolist()))
            try:
                outputs[image, candidate] = lookup[key]
            except KeyError as error:
                raise ValueError(f"selected mask is outside the universe: {key}") from error
    return outputs


def common_view_intervene_image(
    image: Image.Image,
    cells: tuple[int, ...],
    *,
    grid: int,
    mode: str,
    replacement: str,
    background: Image.Image | None = None,
) -> Image.Image:
    image = image.convert("RGB")
    if replacement not in {"mean", "blur"}:
        raise ValueError(f"unknown replacement operator: {replacement}")
    if background is None:
        if replacement == "mean":
            mean = tuple(round(value) for value in ImageStat.Stat(image).mean)
            background = Image.new("RGB", image.size, mean)
        else:
            radius = max(image.size) / 24
            background = image.filter(ImageFilter.GaussianBlur(radius=radius))
    if background.size != image.size:
        raise ValueError("intervention background must match the image size")
    if mode == "delete":
        result = image.copy()
        source = background
    elif mode == "insert":
        result = background.copy()
        source = image
    else:
        raise ValueError(f"unknown intervention mode: {mode}")
    width, height = image.size
    for cell in cells:
        row, column = divmod(cell, grid)
        box = (
            round(column * width / grid),
            round(row * height / grid),
            round((column + 1) * width / grid),
            round((row + 1) * height / grid),
        )
        result.paste(source.crop(box), box)
    return result


def midrank_percentile(selected: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """Exact within-image percentile, with ties receiving half credit."""
    selected = np.asarray(selected, dtype=np.float64)
    universe = np.asarray(universe, dtype=np.float64)
    if universe.ndim != 2 or universe.shape[0] != len(selected):
        raise ValueError("universe must have shape [images, masks]")
    # `selected` is indexed from `universe`, so exact equality is both available
    # and required by the finite-multiset midrank proposition. Approximate ties
    # can overlap the strict-less relation and would destroy the exact 1/2 mean.
    equal = (universe == selected[:, None]).sum(axis=1)
    less = (universe < selected[:, None]).sum(axis=1)
    return (less + 0.5 * equal) / universe.shape[1]


def hoeffding_lower(values: np.ndarray, alpha: float) -> float:
    """One-sided bound for independent cluster values in [0, 1].

    The target is the average of the cluster-specific expectations, so identical
    distributions are not required. In the paper, evaluable clusters are sampled
    from the population conditional on containing an originally correct decision.
    """
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        raise ValueError("at least one value is required")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Hoeffding rank values must lie in [0, 1]")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    radius = math.sqrt(math.log(1 / alpha) / (2 * len(values)))
    return float(values.mean() - radius)


def paired_bootstrap(
    values: np.ndarray,
    *,
    seed: int,
    repeats: int = 20000,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        raise ValueError("at least one value is required")
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=np.float64)
    chunk = 1000
    for start in range(0, repeats, chunk):
        size = min(chunk, repeats - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        samples[start : start + size] = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def active_cluster_means(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    cluster_ids = np.asarray(cluster_ids).astype(str)
    active = np.asarray(active, dtype=bool)
    if len(values) != len(cluster_ids) or len(values) != len(active):
        raise ValueError("values, cluster ids, and active mask must align")
    outputs = []
    for cluster in dict.fromkeys(cluster_ids.tolist()):
        members = (cluster_ids == cluster) & active
        if members.any():
            outputs.append(values[members].mean())
    if not outputs:
        raise ValueError("no active clusters are available")
    return np.asarray(outputs, dtype=np.float64)


def resolve_cluster_ids(
    arrays: Any,
    selected_rows: np.ndarray,
    mode: str,
) -> np.ndarray:
    image_ids = arrays["image_ids"].astype(str)[selected_rows]
    if mode == "winoground_pair":
        return np.asarray([image_id.rsplit("_", 1)[0] for image_id in image_ids])
    if mode == "source_image":
        if "source_image_ids" not in arrays.files:
            raise ValueError("source_image cluster mode requires source_image_ids")
        return arrays["source_image_ids"].astype(str)[selected_rows]
    if mode != "image":
        raise ValueError(f"unknown cluster mode: {mode}")
    return image_ids


def validate_partition_access(
    *,
    partition: str,
    embeddings_marked_opened: bool,
    regions_marked_opened: bool,
    allow_opened_sealed: bool,
) -> bool:
    """Require an explicit, reportable opt-in for any sealed-test access."""
    inputs_marked_opened = embeddings_marked_opened or regions_marked_opened
    if partition == "sealed_test":
        if not allow_opened_sealed:
            raise ValueError(
                "sealed_test requires the explicit --allow-opened-sealed opt-in"
            )
        return True
    if allow_opened_sealed:
        raise ValueError(
            "--allow-opened-sealed is valid only with --partition sealed_test"
        )
    if inputs_marked_opened:
        raise ValueError("sealed-test material cannot be used in an open partition")
    return False


def cache_row_indices(
    cached_image_ids: np.ndarray,
    cached_candidate_indices: np.ndarray,
    requested_image_ids: np.ndarray,
    requested_candidate_indices: np.ndarray,
) -> np.ndarray:
    """Resolve an ordered request from an exact or superset score cache."""
    cached_image_ids = np.asarray(cached_image_ids).astype(str)
    requested_image_ids = np.asarray(requested_image_ids).astype(str)
    cached_candidate_indices = np.asarray(cached_candidate_indices, dtype=np.int64)
    requested_candidate_indices = np.asarray(requested_candidate_indices, dtype=np.int64)
    if cached_candidate_indices.shape[0] != len(cached_image_ids):
        raise ValueError("cached image and candidate rows do not align")
    if requested_candidate_indices.shape[0] != len(requested_image_ids):
        raise ValueError("requested image and candidate rows do not align")
    lookup: dict[tuple[str, tuple[int, ...]], int] = {}
    for row, (image_id, candidates) in enumerate(
        zip(cached_image_ids, cached_candidate_indices)
    ):
        key = (image_id, tuple(int(value) for value in candidates))
        if key in lookup:
            raise ValueError(f"score cache contains a duplicate row: {key}")
        lookup[key] = row
    output = []
    for image_id, candidates in zip(requested_image_ids, requested_candidate_indices):
        key = (image_id, tuple(int(value) for value in candidates))
        if key not in lookup:
            raise ValueError(f"requested row is absent from score cache: {key}")
        output.append(lookup[key])
    return np.asarray(output, dtype=np.int64)


def gradient_input_candidate_evidence(
    *,
    model: Any,
    processor: Any,
    image_root: Path,
    image_paths: np.ndarray,
    selected_rows: np.ndarray,
    candidates: torch.Tensor,
    grid: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute candidate-margin Grad×Input evidence on the declared grid."""
    outputs = torch.empty(
        (len(selected_rows), grid * grid, candidates.shape[1]),
        dtype=torch.float32,
        device=device,
    )
    for start in range(0, len(selected_rows), batch_size):
        stop = min(start + batch_size, len(selected_rows))
        images = []
        for row in selected_rows[start:stop]:
            with Image.open(image_root / image_paths[row]) as handle:
                images.append(handle.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        pixel_values = inputs["pixel_values"].detach().requires_grad_(True)
        model_inputs = {**inputs, "pixel_values": pixel_values}
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            vectors = functional.normalize(model.get_image_features(**model_inputs), dim=-1)
        batch_candidates = candidates[start:stop]
        scores = torch.einsum("bd,bkd->bk", vectors.float(), batch_candidates)
        for candidate in range(scores.shape[1]):
            alternatives = torch.cat(
                (scores[:, :candidate], scores[:, candidate + 1 :]), dim=1
            )
            margin = scores[:, candidate] - alternatives.max(dim=1).values
            gradient = torch.autograd.grad(
                margin.sum(),
                pixel_values,
                retain_graph=candidate + 1 < scores.shape[1],
            )[0]
            saliency = (gradient * pixel_values).abs().mean(dim=1, keepdim=True)
            cells = functional.adaptive_avg_pool2d(saliency, (grid, grid)).flatten(1)
            outputs[start:stop, :, candidate] = cells.detach().float()
    return outputs


def common_view_summary(
    original_scores: np.ndarray,
    deletion_scores: np.ndarray,
    insertion_scores: np.ndarray,
    selected_mask_indices: np.ndarray,
    lowest_mask_indices: np.ndarray,
    truth: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    *,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Summarize exhaustive interventions without mixing candidate views.

    `deletion_scores` and `insertion_scores` have shape [N, M, K]. For every
    image and mask, all K scores come from the same modified image. The selector
    target is the model's original prediction, chosen before truth is inspected.
    """
    original_scores = np.asarray(original_scores, dtype=np.float64)
    deletion_scores = np.asarray(deletion_scores, dtype=np.float64)
    insertion_scores = np.asarray(insertion_scores, dtype=np.float64)
    selected_mask_indices = np.asarray(selected_mask_indices, dtype=np.int64)
    lowest_mask_indices = np.asarray(lowest_mask_indices, dtype=np.int64)
    truth = np.asarray(truth, dtype=np.int64)
    image_count, candidate_count = original_scores.shape
    if cluster_ids is None:
        cluster_ids = np.arange(image_count).astype(str)
    else:
        cluster_ids = np.asarray(cluster_ids).astype(str)
    if len(cluster_ids) != image_count:
        raise ValueError("cluster ids must align with images")
    if deletion_scores.shape != insertion_scores.shape:
        raise ValueError("deletion and insertion score tensors must match")
    if deletion_scores.shape[0] != image_count or deletion_scores.shape[2] != candidate_count:
        raise ValueError("intervention scores must have shape [N, masks, K]")
    if selected_mask_indices.shape != (image_count, candidate_count):
        raise ValueError("selected indices must have shape [N, K]")
    if lowest_mask_indices.shape != selected_mask_indices.shape:
        raise ValueError("lowest indices must match selected indices")

    rows = np.arange(image_count)
    predicted = original_scores.argmax(axis=1)
    originally_correct = predicted == truth
    original_candidate_margin = candidate_margins(original_scores)
    deletion_candidate_margin = candidate_margins(deletion_scores)
    insertion_candidate_margin = candidate_margins(insertion_scores)
    target = predicted
    selected_index = selected_mask_indices[rows, target]
    lowest_index = lowest_mask_indices[rows, target]

    original_target_margin = original_candidate_margin[rows, target]
    necessity_universe = (
        original_target_margin[:, None]
        - deletion_candidate_margin[rows, :, target]
    )
    sufficiency_universe = insertion_candidate_margin[rows, :, target]
    selected_necessity = necessity_universe[rows, selected_index]
    selected_sufficiency = sufficiency_universe[rows, selected_index]
    lowest_necessity = necessity_universe[rows, lowest_index]
    lowest_sufficiency = sufficiency_universe[rows, lowest_index]
    necessity_rank = midrank_percentile(selected_necessity, necessity_universe)
    sufficiency_rank = midrank_percentile(selected_sufficiency, sufficiency_universe)
    lowest_necessity_rank = midrank_percentile(lowest_necessity, necessity_universe)
    lowest_sufficiency_rank = midrank_percentile(lowest_sufficiency, sufficiency_universe)

    selected_deletion_view = deletion_scores[rows, selected_index]
    selected_insertion_view = insertion_scores[rows, selected_index]
    deletion_predictions = selected_deletion_view.argmax(axis=1)
    insertion_predictions = selected_insertion_view.argmax(axis=1)
    active = originally_correct
    if not active.any():
        raise ValueError("no originally correct examples are available for certification")

    necessity_active = active_cluster_means(necessity_rank, cluster_ids, active)
    sufficiency_active = active_cluster_means(sufficiency_rank, cluster_ids, active)
    necessity_lower = hoeffding_lower(necessity_active, alpha)
    sufficiency_lower = hoeffding_lower(sufficiency_active, alpha)
    certificate = necessity_lower > 0.5 and sufficiency_lower > 0.5
    necessity_advantage = selected_necessity - necessity_universe.mean(axis=1)
    sufficiency_advantage = selected_sufficiency - sufficiency_universe.mean(axis=1)
    necessity_advantage_active = active_cluster_means(
        necessity_advantage, cluster_ids, active
    )
    sufficiency_advantage_active = active_cluster_means(
        sufficiency_advantage, cluster_ids, active
    )
    deletion_retention_on_correct = float(
        (deletion_predictions[active] == truth[active]).mean()
    )
    insertion_retention_on_correct = float(
        (insertion_predictions[active] == truth[active]).mean()
    )

    return {
        "estimand": (
            "For each target candidate, all candidate scores are computed from the same "
            "intervened image. The target is the original model prediction selected before "
            "truth is read. Exact ranks enumerate every equal-area mask."
        ),
        "images": int(image_count),
        "original_accuracy": float(originally_correct.mean()),
        "originally_correct_images": int(active.sum()),
        "active_independent_clusters": int(len(necessity_active)),
        "masks_per_image": int(deletion_scores.shape[1]),
        "alpha": alpha,
        "necessity": {
            "selected_mean": float(selected_necessity[active].mean()),
            "all_mask_mean": float(necessity_universe[active].mean()),
            "selected_minus_all_mask": paired_bootstrap(
                necessity_advantage_active, seed=seed
            ),
            "mean_exact_midrank": float(necessity_active.mean()),
            "hoeffding_lower": necessity_lower,
            "lowest_mean_exact_midrank": float(lowest_necessity_rank[active].mean()),
            "selected_view_accuracy_on_originally_correct": deletion_retention_on_correct,
            "selected_view_flip_rate_on_originally_correct": (
                1.0 - deletion_retention_on_correct
            ),
        },
        "sufficiency": {
            "selected_mean": float(selected_sufficiency[active].mean()),
            "all_mask_mean": float(sufficiency_universe[active].mean()),
            "selected_minus_all_mask": paired_bootstrap(
                sufficiency_advantage_active, seed=seed + 1
            ),
            "mean_exact_midrank": float(sufficiency_active.mean()),
            "hoeffding_lower": sufficiency_lower,
            "lowest_mean_exact_midrank": float(lowest_sufficiency_rank[active].mean()),
            "selected_view_accuracy_on_originally_correct": insertion_retention_on_correct,
        },
        "selected_deletion_accuracy": float((deletion_predictions == truth).mean()),
        "selected_insertion_accuracy": float((insertion_predictions == truth).mean()),
        "dataset_certificate": bool(certificate),
        "certificate_rule": (
            "On originally correct examples, both one-sided Hoeffding lower bounds "
            "for the population mean exact mask rank exceed 0.5. This is an "
            "intersection-union test and uses no selected-mask exchangeability."
        ),
        "per_image": {
            "truth": truth.tolist(),
            "original_prediction": predicted.tolist(),
            "originally_correct": originally_correct.tolist(),
            "selected_target": target.tolist(),
            "cluster_ids": cluster_ids.tolist(),
            "selected_mask_index": selected_index.tolist(),
            "necessity_rank": necessity_rank.tolist(),
            "sufficiency_rank": sufficiency_rank.tolist(),
            "necessity_advantage": necessity_advantage.tolist(),
            "sufficiency_advantage": sufficiency_advantage.tolist(),
        },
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
        choices=(
            "force",
            "clip_surgery",
            "cci_truth_blind",
            "force_clip",
            "raw",
            "random",
            "gradient_input",
            "occlusion_search",
        ),
        default="force",
    )
    parser.add_argument("--selector-cache", type=Path)
    parser.add_argument(
        "--selector-score-cache",
        type=Path,
        help=(
            "Exhaustive score cache used only by occlusion_search. Select with "
            "one replacement operator and verify with a different score cache."
        ),
    )
    parser.add_argument(
        "--score-cache",
        type=Path,
        help=(
            "Reusable exhaustive verifier-score cache. If the file exists it is "
            "validated and loaded; otherwise it is materialized once and saved."
        ),
    )
    parser.add_argument("--witnesses", type=Path)
    parser.add_argument(
        "--partition",
        choices=("train", "development", "sealed_test"),
        default="development",
    )
    parser.add_argument(
        "--allow-opened-sealed",
        action="store_true",
        help=(
            "Explicitly authorize a sealed_test run whose data-level seal has "
            "already been opened. The report records this access."
        ),
    )
    parser.add_argument("--countries", default="")
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument(
        "--replacement",
        choices=("mean", "blur"),
        default="mean",
        help="Background operator used for exhaustive deletion and insertion.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--cluster-mode",
        choices=("image", "source_image", "winoground_pair"),
        default="image",
        help="Independent sampling unit used by finite bounds and bootstrap.",
    )
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    from PIL import ImageFile
    from transformers import AutoModel, AutoProcessor

    arrays = np.load(args.embeddings, allow_pickle=False)
    region_arrays = np.load(args.regions, allow_pickle=False)
    sealed_test_opened = validate_partition_access(
        partition=args.partition,
        embeddings_marked_opened=bool(arrays["sealed_test_opened"]),
        regions_marked_opened=bool(region_arrays["sealed_test_opened"]),
        allow_opened_sealed=args.allow_opened_sealed,
    )
    image_ids = arrays["image_ids"].astype(str)
    if not np.array_equal(image_ids, region_arrays["image_ids"].astype(str)):
        raise ValueError("global and regional caches use different image orderings")
    countries = arrays["countries"].astype(str)
    partitions = arrays["partitions"].astype(str)
    selected_countries = parse_countries(args.countries)
    keep = partitions == args.partition
    if selected_countries:
        keep &= np.isin(countries, sorted(selected_countries))
    selected_rows = np.flatnonzero(keep)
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
        torch.from_numpy(arrays["image_embeddings"].astype(np.float32)).to(device), dim=-1
    )
    regions = functional.normalize(
        torch.from_numpy(region_arrays["region_embeddings"].astype(np.float32)).to(device),
        dim=-1,
    )
    texts = functional.normalize(
        torch.from_numpy(arrays["text_embeddings"].astype(np.float32)).to(device), dim=-1
    )
    candidate_indices_np = arrays["candidate_indices"].astype(np.int64)
    candidate_indices = torch.from_numpy(candidate_indices_np).to(device)
    image_paths = arrays["image_paths"].astype(str)
    grid = int(region_arrays["region_grid"].item())
    region_count = grid * grid
    universe = mask_universe(region_count, args.topk)

    row_tensor = torch.as_tensor(selected_rows, dtype=torch.long, device=device)
    candidates = texts[candidate_indices[row_tensor]]
    frames = functional.normalize(candidates.mean(dim=1), dim=-1)
    selected_mask_indices = None
    lowest_mask_indices = None
    verifier_processor = None
    verifier_model = None
    gradient_evidence = None
    if args.selector == "gradient_input":
        local_only = Path(args.model).exists()
        verifier_processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=local_only
        )
        verifier_model = AutoModel.from_pretrained(
            args.model, local_files_only=local_only, dtype=torch.float16
        ).to(device).eval()
        with torch.inference_mode(False):
            gradient_evidence = gradient_input_candidate_evidence(
                model=verifier_model,
                processor=verifier_processor,
                image_root=args.image_root,
                image_paths=image_paths,
                selected_rows=selected_rows,
                candidates=candidates,
                grid=grid,
                batch_size=max(1, args.batch_size // 4),
                device=device,
            )
    with torch.inference_mode():
        if args.selector == "occlusion_search":
            if args.selector_score_cache is None:
                raise ValueError("--selector-score-cache is required for occlusion_search")
            selector_values = np.load(args.selector_score_cache, allow_pickle=False)
            if "intervention_view" not in selector_values.files or str(
                selector_values["intervention_view"].item()
            ) != "model_input_resize":
                raise ValueError("selector score cache does not use the model-input view")
            selector_rows = cache_row_indices(
                selector_values["image_ids"],
                selector_values["candidate_indices"],
                image_ids[selected_rows],
                candidate_indices_np[selected_rows],
            )
            if not np.array_equal(
                selector_values["mask_universe"], np.asarray(universe, dtype=np.int64)
            ):
                raise ValueError("selector score cache mask universe mismatch")
            selector_original = selector_values["original_scores"][selector_rows].astype(
                np.float64
            )
            selector_deletion = selector_values["deletion_scores"][selector_rows].astype(
                np.float64
            )
            selector_original_margin = candidate_margins(selector_original)
            selector_deletion_margin = candidate_margins(selector_deletion)
            selector_necessity = (
                selector_original_margin[:, None, :] - selector_deletion_margin
            )
            selected_mask_indices = selector_necessity.argmax(axis=1)
            lowest_mask_indices = selector_necessity.argmin(axis=1)
            evidence = None
        elif args.selector == "force":
            evidence = discriminative_region_scores(
                regions[row_tensor], candidates, frame=frames, contrast="mean-other"
            )
        elif args.selector == "raw":
            evidence = torch.einsum("nrd,nkd->nrk", regions[row_tensor], candidates)
        elif args.selector == "random":
            rng = np.random.default_rng(args.seed)
            evidence = torch.from_numpy(
                rng.standard_normal(
                    (len(selected_rows), region_count, candidates.shape[1])
                ).astype(np.float32)
            ).to(device)
        elif args.selector == "gradient_input":
            assert gradient_evidence is not None
            evidence = gradient_evidence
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
        elif args.selector == "cci_truth_blind":
            if args.selector_cache is None:
                raise ValueError("CCI-TB requires --selector-cache")
            cci = np.load(args.selector_cache, allow_pickle=False)
            if bool(cci["sealed_test_opened"]):
                raise ValueError("CCI-TB selector cache must remain open-protocol only")
            if int(cci["output_grid"].item()) != grid:
                raise ValueError("CCI-TB selector cache grid mismatch")
            cci_rows = cache_row_indices(
                cci["image_ids"],
                cci["candidate_indices"],
                image_ids[selected_rows],
                candidate_indices_np[selected_rows],
            )
            evidence = torch.from_numpy(
                cci["evidence"][cci_rows].astype(np.float32)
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
        if evidence is not None:
            selected_cells, lowest_cells = select_candidate_cells(evidence, topk=args.topk)
            selected_mask_indices = mask_indices(selected_cells.cpu().numpy(), universe)
            lowest_mask_indices = mask_indices(lowest_cells.cpu().numpy(), universe)
        reference_original_scores = torch.einsum(
            "nd,nkd->nk", global_images[row_tensor], candidates
        ).cpu().numpy()

    assert selected_mask_indices is not None and lowest_mask_indices is not None
    started = time.time()
    cache_reused = bool(args.score_cache and args.score_cache.exists())
    if cache_reused:
        cached = np.load(args.score_cache, allow_pickle=False)
        if "intervention_view" not in cached.files or str(
            cached["intervention_view"].item()
        ) != "model_input_resize":
            raise ValueError("score cache does not use the declared model-input view")
        expected_ids = image_ids[selected_rows]
        expected_candidates = candidate_indices_np[selected_rows]
        expected_universe = np.asarray(universe, dtype=np.int64)
        cache_rows = cache_row_indices(
            cached["image_ids"],
            cached["candidate_indices"],
            expected_ids,
            expected_candidates,
        )
        if not np.array_equal(cached["mask_universe"], expected_universe):
            raise ValueError("score cache mask universe mismatch")
        if str(cached["verifier"].item()) != str(args.model):
            raise ValueError("score cache verifier mismatch")
        if str(cached["replacement"].item()) != args.replacement:
            raise ValueError("score cache replacement-operator mismatch")
        cached_original = cached["original_scores"][cache_rows].astype(np.float64)
        # The cache may have been materialized from pre-encoded FP32 embeddings,
        # whereas the canonical prediction is recomputed through the online
        # mixed-precision verifier. Original cache scores are never used in the
        # estimand; this bounded check only guards against a mismatched dataset.
        if float(np.max(np.abs(cached_original - reference_original_scores))) > 1e-3:
            raise ValueError("score cache original scores do not match current inputs")
        score_store = {
            "delete": cached["deletion_scores"][cache_rows].astype(np.float32),
            "insert": cached["insertion_scores"][cache_rows].astype(np.float32),
        }
        jobs: list[dict[str, Any]] = []
    else:
        score_store = {
            mode: np.full(
                (len(selected_rows), len(universe), candidates.shape[1]),
                np.nan,
                dtype=np.float32,
            )
            for mode in ("delete", "insert")
        }
        jobs = [
            {
                "local_index": local,
                "mask_index": mask_index,
                "mode": mode,
                "cells": mask,
            }
            for local in range(len(selected_rows))
            for mask_index, mask in enumerate(universe)
            for mode in ("delete", "insert")
        ]

        local_only = Path(args.model).exists()
        processor = verifier_processor or AutoProcessor.from_pretrained(
            args.model, local_files_only=local_only
        )
        model = verifier_model or AutoModel.from_pretrained(
            args.model, local_files_only=local_only, dtype=torch.float16
        ).to(device).eval()
        original_scores = score_original_model_views(
            model=model,
            processor=processor,
            image_root=args.image_root,
            image_paths=image_paths,
            selected_rows=selected_rows,
            candidates=candidates,
            batch_size=args.batch_size,
            device=device,
        )
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        processor_size = processor.image_processor.size
        model_view_size = (
            int(processor_size["width"]),
            int(processor_size["height"]),
        )
        processor_resample = processor.image_processor.resample
        cached_row = -1
        cached_image = None
        cached_background = None
        with torch.inference_mode():
            for batch_index, job_batch in enumerate(batched(jobs, args.batch_size), start=1):
                images = []
                for job in job_batch:
                    row = selected_rows[job["local_index"]]
                    if row != cached_row:
                        with Image.open(args.image_root / image_paths[row]) as handle:
                            cached_image = handle.convert("RGB").resize(
                                model_view_size,
                                resample=processor_resample,
                            )
                        if args.replacement == "mean":
                            mean = tuple(
                                round(value) for value in ImageStat.Stat(cached_image).mean
                            )
                            cached_background = Image.new("RGB", cached_image.size, mean)
                        else:
                            cached_background = cached_image.filter(
                                ImageFilter.GaussianBlur(radius=max(cached_image.size) / 24)
                            )
                        cached_row = int(row)
                    assert cached_image is not None and cached_background is not None
                    images.append(
                        common_view_intervene_image(
                            cached_image,
                            job["cells"],
                            grid=grid,
                            mode=job["mode"],
                            replacement=args.replacement,
                            background=cached_background,
                        )
                    )
                inputs = processor(images=images, return_tensors="pt").to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    vectors = functional.normalize(model.get_image_features(**inputs), dim=-1)
                candidate_batch = torch.stack(
                    [candidates[job["local_index"]] for job in job_batch]
                )
                values = torch.einsum(
                    "bd,bkd->bk", vectors.float(), candidate_batch
                ).cpu().numpy()
                for job, value in zip(job_batch, values):
                    score_store[job["mode"]][
                        job["local_index"], job["mask_index"]
                    ] = value
                if batch_index % 100 == 0:
                    print(
                        json.dumps(
                            {
                                "processed": min(
                                    batch_index * args.batch_size, len(jobs)
                                ),
                                "total": len(jobs),
                                "elapsed_seconds": time.time() - started,
                            }
                        ),
                        flush=True,
                    )
        if args.score_cache:
            args.score_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.score_cache,
                image_ids=image_ids[selected_rows],
                candidate_indices=candidate_indices_np[selected_rows],
                mask_universe=np.asarray(universe, dtype=np.int64),
                verifier=np.asarray(str(args.model)),
                replacement=np.asarray(args.replacement),
                intervention_view=np.asarray("model_input_resize"),
                model_view_size=np.asarray(model_view_size, dtype=np.int64),
                original_scores=original_scores,
                deletion_scores=score_store["delete"],
                insertion_scores=score_store["insert"],
            )

    if cache_reused:
        local_only = Path(args.model).exists()
        processor = verifier_processor or AutoProcessor.from_pretrained(
            args.model, local_files_only=local_only
        )
        model = verifier_model or AutoModel.from_pretrained(
            args.model, local_files_only=local_only, dtype=torch.float16
        ).to(device).eval()
        original_scores = score_original_model_views(
            model=model,
            processor=processor,
            image_root=args.image_root,
            image_paths=image_paths,
            selected_rows=selected_rows,
            candidates=candidates,
            batch_size=args.batch_size,
            device=device,
        )
    reference_original_max_abs_error = float(
        np.max(np.abs(original_scores - reference_original_scores))
    )
    reference_original_prediction_disagreements = int(
        np.count_nonzero(
            original_scores.argmax(axis=1)
            != reference_original_scores.argmax(axis=1)
        )
    )

    if any(np.isnan(values).any() for values in score_store.values()):
        raise ValueError("incomplete exhaustive intervention score tensor")
    cluster_ids = resolve_cluster_ids(arrays, selected_rows, args.cluster_mode)
    # Truth is intentionally materialized only after the prediction, selector
    # masks, intervention images, and exhaustive score tensors are fixed.
    truth = arrays["true_indices"].astype(np.int64)[selected_rows]
    summary = common_view_summary(
        original_scores,
        score_store["delete"],
        score_store["insert"],
        selected_mask_indices,
        lowest_mask_indices,
        truth,
        cluster_ids,
        alpha=args.alpha,
        seed=args.seed,
    )
    summary["per_image"]["image_ids"] = image_ids[selected_rows].tolist()
    report = {
        "method": "common_view_exhaustive_interventional_evidence_audit",
        "selector": args.selector,
        "verifier": str(args.model),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "images": len(selected_rows),
            "candidates_per_image": int(candidates.shape[1]),
            "regions_per_image": region_count,
            "mask_size": args.topk,
            "replacement": args.replacement,
            "intervention_view": "model_input_resize",
            "exhaustive_masks": len(universe),
            "intervention_images": len(jobs),
            "score_cache_reused": cache_reused,
        },
        "summary": summary,
        "elapsed_seconds": time.time() - started,
        "online_vs_preencoded_original_max_abs_error": (
            reference_original_max_abs_error
        ),
        "online_vs_preencoded_original_prediction_disagreements": (
            reference_original_prediction_disagreements
        ),
        "sealed_test_opened": sealed_test_opened,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    printable = {**report, "summary": {k: v for k, v in summary.items() if k != "per_image"}}
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
