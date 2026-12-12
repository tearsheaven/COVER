from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFile, ImageFilter, ImageStat

OPTION_LOGIT_PROMPT_VERSION = "common_view_option_logits_v1"
SEQUENCE_PROMPT_VERSION = "common_view_sequence_likelihood_prior_corrected_v1"
VISUAL_SEQUENCE_PROMPT = (
    "Use only visible evidence in the supplied image. Cultural plausibility without "
    "visible support is insufficient. Complete the following candidate cultural "
    "statement exactly as written.\nCandidate statement:"
)
TEXT_SEQUENCE_PROMPT = (
    "No image is available. Complete a culturally or linguistically plausible "
    "candidate statement exactly as written.\nCandidate statement:"
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_candidate_conditioned_interventions import (  # noqa: E402
    clip_surgery_candidate_evidence,
    select_candidate_cells,
)
from evaluate_common_view_exhaustive_interventions import (  # noqa: E402
    common_view_intervene_image,
    common_view_summary,
    mask_indices,
    mask_universe,
    resolve_cluster_ids,
)
from evaluate_region_evidence_pooling import (  # noqa: E402
    parse_countries,
    read_jsonl,
    unique_witness_pairs,
)


def batched(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def multiple_choice_prompt(statements: list[str]) -> str:
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if len(statements) < 2 or len(statements) > len(labels):
        raise ValueError("candidate count must lie between 2 and 26")
    options = "\n".join(
        f"{labels[index]}. {statement}" for index, statement in enumerate(statements)
    )
    return (
        "Judge only the visible image. Which statement is best supported by the "
        "visible content? Ignore outside cultural or geographic priors. Reply with "
        f"exactly one option letter.\n{options}"
    )


def cyclic_candidate_orders(candidate_count: int) -> list[np.ndarray]:
    """Return cyclic option orders that balance every candidate across letters."""
    if candidate_count < 2:
        raise ValueError("candidate count must be at least two")
    base = np.arange(candidate_count, dtype=np.int64)
    return [np.roll(base, -shift) for shift in range(candidate_count)]


def restore_candidate_order(option_scores: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Map option-position scores back to the original candidate ordering."""
    values = np.asarray(option_scores)
    order = np.asarray(order, dtype=np.int64)
    if values.shape != order.shape:
        raise ValueError("option scores and candidate order must align")
    restored = np.empty_like(values)
    restored[order] = values
    return restored


def stable_cyclic_order(key: str, candidate_count: int, seed: int) -> np.ndarray:
    """Choose one truth-blind cyclic order that is stable across all image views."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    shift = int.from_bytes(digest[:8], "big") % candidate_count
    return np.roll(np.arange(candidate_count, dtype=np.int64), -shift)


def validate_qwen_score_cache(
    cached: Any,
    *,
    image_ids: np.ndarray,
    candidate_indices: np.ndarray,
    universe: list[tuple[int, ...]],
    verifier: str,
    replacement: str,
    view_size: int,
    precision: str,
    option_order_control: str,
    scoring_mode: str = "option_logits",
    prompt_version: str = OPTION_LOGIT_PROMPT_VERSION,
) -> None:
    files = set(cached.files)
    required = {
        "image_ids",
        "candidate_indices",
        "mask_universe",
        "verifier",
        "replacement",
        "view_size",
        "option_order_control",
        "precision",
    }
    missing = required - files
    if missing:
        raise ValueError(f"Qwen score cache is missing metadata: {sorted(missing)}")
    if not np.array_equal(cached["image_ids"].astype(str), np.asarray(image_ids).astype(str)):
        raise ValueError("Qwen score cache image order mismatch")
    if not np.array_equal(cached["candidate_indices"], candidate_indices):
        raise ValueError("Qwen score cache candidate mismatch")
    if not np.array_equal(cached["mask_universe"], np.asarray(universe)):
        raise ValueError("Qwen score cache mask universe mismatch")
    if str(cached["verifier"].item()) != str(verifier):
        raise ValueError("Qwen score cache verifier mismatch")
    if str(cached["replacement"].item()) != replacement:
        raise ValueError("Qwen score cache replacement mismatch")
    if int(cached["view_size"].item()) != view_size:
        raise ValueError("Qwen score cache view-size mismatch")
    if str(cached["precision"].item()) != precision:
        raise ValueError("Qwen score cache precision mismatch")
    if str(cached["option_order_control"].item()) != option_order_control:
        raise ValueError("Qwen score cache option-order control mismatch")

    # Legacy caches predate explicit scorer metadata and are option-logit caches.
    cached_mode = (
        str(cached["scoring_mode"].item())
        if "scoring_mode" in files
        else "option_logits"
    )
    cached_prompt = (
        str(cached["prompt_version"].item())
        if "prompt_version" in files
        else OPTION_LOGIT_PROMPT_VERSION
    )
    if cached_mode != scoring_mode:
        raise ValueError("Qwen score cache scoring-mode mismatch")
    if cached_prompt != prompt_version:
        raise ValueError("Qwen score cache prompt-version mismatch")
    if scoring_mode == "sequence_likelihood_prior_corrected":
        if "candidate_prior_scores" not in files:
            raise ValueError("sequence-likelihood cache is missing candidate priors")
        expected_shape = np.asarray(candidate_indices).shape
        if cached["candidate_prior_scores"].shape != expected_shape:
            raise ValueError("Qwen score cache candidate-prior shape mismatch")


class QwenMultipleChoiceScorer:
    def __init__(
        self,
        model_path: str,
        *,
        candidate_count: int,
        min_pixels: int,
        max_pixels: int,
        precision: str,
    ) -> None:
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        if precision == "nf4":
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif precision == "bfloat16":
            quantization = None
        else:
            raise ValueError(f"unsupported precision: {precision}")
        local_only = Path(model_path).exists()
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            local_files_only=local_only,
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            quantization_config=quantization,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=local_only,
        ).eval()
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:candidate_count]
        token_ids = [
            self.processor.tokenizer.encode(label, add_special_tokens=False)
            for label in labels
        ]
        if any(len(ids) != 1 for ids in token_ids):
            raise RuntimeError(f"option labels must be single tokens: {token_ids}")
        self.option_token_ids = torch.as_tensor(
            [ids[0] for ids in token_ids], dtype=torch.long, device=self.model.device
        )

    def render(self, statements: list[str]) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": multiple_choice_prompt(statements)},
                ],
            }
        ]
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    @torch.inference_mode()
    def score(
        self,
        images: list[Image.Image],
        candidate_statements: list[list[str]],
        candidate_orders: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        if len(images) != len(candidate_statements):
            raise ValueError("images and candidate statements must align")
        candidate_count = len(self.option_token_ids)
        if candidate_orders is None:
            orders_per_image = [cyclic_candidate_orders(candidate_count) for _ in images]
        else:
            if len(candidate_orders) != len(images):
                raise ValueError("candidate orders and images must align")
            orders_per_image = [[np.asarray(order, dtype=np.int64)] for order in candidate_orders]
        expanded_images = []
        expanded_texts = []
        for image, statements, orders in zip(images, candidate_statements, orders_per_image):
            if len(statements) != candidate_count:
                raise ValueError("candidate count changed after scorer initialization")
            for order in orders:
                expanded_images.append(image)
                expanded_texts.append(
                    self.render([statements[index] for index in order.tolist()])
                )
        inputs = self.processor(
            text=expanded_texts,
            images=expanded_images,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :].float()
        option_scores = logits.index_select(1, self.option_token_ids).cpu().numpy()
        outputs = np.empty((len(images), candidate_count), dtype=np.float32)
        cursor = 0
        for image_index, orders in enumerate(orders_per_image):
            restored = [
                restore_candidate_order(
                    option_scores[cursor + shift], order
                )
                for shift, order in enumerate(orders)
            ]
            outputs[image_index] = np.mean(restored, axis=0)
            cursor += len(orders)
        return outputs



def common_view_sequence_tasks(
    images: list[Image.Image], candidate_statements: list[list[str]]
) -> list[tuple[Image.Image, str]]:
    """Pair every candidate with the same image object for each common view."""
    if len(images) != len(candidate_statements):
        raise ValueError("images and candidate statements must align")
    if not images:
        return []
    candidate_count = len(candidate_statements[0])
    if candidate_count < 2:
        raise ValueError("candidate count must be at least two")
    tasks: list[tuple[Image.Image, str]] = []
    for image, statements in zip(images, candidate_statements):
        if len(statements) != candidate_count:
            raise ValueError("candidate count changed within a score batch")
        tasks.extend((image, statement) for statement in statements)
    return tasks


def prior_corrected_score_matrix(
    visual_scores: np.ndarray,
    candidate_statements: list[list[str]],
    priors: dict[str, float],
) -> np.ndarray:
    """Subtract a text-only likelihood prior from every visual candidate score."""
    visual = np.asarray(visual_scores, dtype=np.float64)
    if visual.shape != (
        len(candidate_statements),
        len(candidate_statements[0]) if candidate_statements else 0,
    ):
        raise ValueError("visual score matrix and candidate statements do not align")
    prior_matrix = np.asarray(
        [[priors[statement] for statement in row] for row in candidate_statements],
        dtype=np.float64,
    )
    return visual - prior_matrix


def mean_completion_log_likelihood(
    token_logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Return the length-normalized log likelihood of one completion."""
    if token_logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("completion logits must be [tokens, vocabulary]")
    if token_logits.shape[0] != targets.shape[0] or not len(targets):
        raise ValueError("completion logits and targets must have equal nonzero length")
    return torch.log_softmax(token_logits.float(), dim=-1).gather(
        1, targets[:, None]
    ).mean()


class QwenSequenceLikelihoodScorer:
    """Score candidate statements by image-conditioned likelihood minus text prior."""

    def __init__(
        self,
        model_path: str,
        *,
        min_pixels: int,
        max_pixels: int,
        precision: str,
        task_batch_size: int,
    ) -> None:
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        if precision == "nf4":
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif precision == "bfloat16":
            quantization = None
        else:
            raise ValueError(f"unsupported precision: {precision}")
        if task_batch_size < 1:
            raise ValueError("sequence task batch size must be positive")
        local_only = Path(model_path).exists()
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            local_files_only=local_only,
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            quantization_config=quantization,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=local_only,
        ).eval()
        self.task_batch_size = task_batch_size
        self.priors: dict[str, float] = {}

    def render(self, has_image: bool) -> str:
        content = [
            {
                "type": "text",
                "text": VISUAL_SEQUENCE_PROMPT if has_image else TEXT_SEQUENCE_PROMPT,
            }
        ]
        if has_image:
            content.insert(0, {"type": "image"})
        messages = [{"role": "user", "content": content}]
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    @torch.inference_mode()
    def _score_task_batch(
        self, tasks: list[tuple[Image.Image | None, str]]
    ) -> list[float]:
        if not tasks:
            return []
        has_image = [image is not None for image, _statement in tasks]
        if any(has_image) and not all(has_image):
            raise ValueError("visual and text-only sequence tasks require separate batches")
        visual = all(has_image)
        prompt = self.render(visual)
        prompts = [prompt] * len(tasks)
        full_texts = [prompt + " " + statement for _image, statement in tasks]
        prompt_args: dict[str, Any] = {
            "text": prompts,
            "padding": True,
            "return_tensors": "pt",
        }
        full_args: dict[str, Any] = {
            "text": full_texts,
            "padding": True,
            "return_tensors": "pt",
        }
        if visual:
            images = [image for image, _statement in tasks]
            prompt_args["images"] = images
            full_args["images"] = images
        prompt_inputs = self.processor(**prompt_args)
        full_inputs = self.processor(**full_args)
        lengths = (
            full_inputs.attention_mask.sum(dim=1)
            - prompt_inputs.attention_mask.sum(dim=1)
        ).tolist()
        if any(int(length) < 1 for length in lengths):
            raise RuntimeError(f"empty candidate completion: {lengths}")
        keep = int(max(lengths)) + 1
        full_inputs = full_inputs.to(self.model.device)
        logits = self.model(**full_inputs, logits_to_keep=keep).logits
        scores = []
        for row, length_value in enumerate(lengths):
            length = int(length_value)
            token_logits = logits[row, -(length + 1) : -1]
            targets = full_inputs.input_ids[row, -length:]
            scores.append(
                float(mean_completion_log_likelihood(token_logits, targets).cpu())
            )
        return scores

    def _score_tasks(
        self, tasks: list[tuple[Image.Image | None, str]]
    ) -> list[float]:
        values: list[float] = []
        for batch in batched(tasks, self.task_batch_size):
            values.extend(self._score_task_batch(batch))
        return values

    def prepare_priors(self, candidate_statements: list[list[str]]) -> None:
        missing = sorted(
            {
                statement
                for row in candidate_statements
                for statement in row
                if statement not in self.priors
            }
        )
        if not missing:
            return
        values = self._score_tasks([(None, statement) for statement in missing])
        self.priors.update(zip(missing, values))

    def prior_matrix(self, candidate_statements: list[list[str]]) -> np.ndarray:
        self.prepare_priors(candidate_statements)
        return np.asarray(
            [[self.priors[statement] for statement in row] for row in candidate_statements],
            dtype=np.float32,
        )

    def score(
        self,
        images: list[Image.Image],
        candidate_statements: list[list[str]],
        candidate_orders: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        if candidate_orders is not None:
            raise ValueError("candidate order is not used by sequence likelihood scoring")
        tasks = common_view_sequence_tasks(images, candidate_statements)
        if not tasks:
            return np.empty((0, 0), dtype=np.float32)
        self.prepare_priors(candidate_statements)
        candidate_count = len(candidate_statements[0])
        visual = np.asarray(self._score_tasks(tasks), dtype=np.float64).reshape(
            len(images), candidate_count
        )
        return prior_corrected_score_matrix(
            visual, candidate_statements, self.priors
        ).astype(np.float32)



def seed_sequence_priors(
    scorer: QwenSequenceLikelihoodScorer,
    candidate_statements: list[list[str]],
    prior_scores: np.ndarray,
) -> None:
    """Restore text priors from a partial cache, rejecting inconsistent duplicates."""
    values = np.asarray(prior_scores, dtype=np.float64)
    expected = (
        len(candidate_statements),
        len(candidate_statements[0]) if candidate_statements else 0,
    )
    if values.shape != expected:
        raise ValueError("candidate priors and candidate statements do not align")
    for row, statements in enumerate(candidate_statements):
        for column, statement in enumerate(statements):
            value = float(values[row, column])
            if not np.isfinite(value):
                continue
            previous = scorer.priors.get(statement)
            if previous is not None and not np.isclose(previous, value, atol=1e-6):
                raise ValueError("cached text prior is inconsistent across duplicate statements")
            scorer.priors[statement] = value


def write_qwen_score_cache_atomic(
    path: Path,
    *,
    image_ids: np.ndarray,
    candidate_indices: np.ndarray,
    universe: list[tuple[int, ...]],
    verifier: str,
    replacement: str,
    view_size: int,
    option_order_control: str,
    precision: str,
    scoring_mode: str,
    prompt_version: str,
    candidate_prior_scores: np.ndarray,
    original_scores: np.ndarray,
    deletion_scores: np.ndarray,
    insertion_scores: np.ndarray,
) -> None:
    """Atomically checkpoint exhaustive score tensors so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            image_ids=image_ids,
            candidate_indices=candidate_indices,
            mask_universe=np.asarray(universe, dtype=np.int64),
            verifier=np.asarray(str(verifier)),
            replacement=np.asarray(replacement),
            intervention_view=np.asarray("fixed_square_qwen_input"),
            view_size=np.asarray(view_size),
            option_order_control=np.asarray(option_order_control),
            precision=np.asarray(precision),
            scoring_mode=np.asarray(scoring_mode),
            prompt_version=np.asarray(prompt_version),
            candidate_prior_scores=candidate_prior_scores,
            original_scores=original_scores,
            deletion_scores=deletion_scores,
            insertion_scores=insertion_scores,
        )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--selector-cache", type=Path, required=True)
    parser.add_argument("--score-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--witnesses", type=Path)
    parser.add_argument(
        "--partition", choices=("train", "development"), default="development"
    )
    parser.add_argument("--countries", default="")
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--replacement", choices=("mean", "blur"), default="mean")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--checkpoint-every-batches",
        type=int,
        default=100,
        help="Atomically persist partial exhaustive scores every N view batches.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--cluster-mode",
        choices=("image", "source_image", "winoground_pair"),
        default="image",
    )
    parser.add_argument("--view-size", type=int, default=392)
    parser.add_argument("--precision", choices=("nf4", "bfloat16"), default="bfloat16")
    parser.add_argument(
        "--scoring-mode",
        choices=("option_logits", "sequence_likelihood_prior_corrected"),
        default="option_logits",
    )
    parser.add_argument(
        "--sequence-task-batch-size",
        type=int,
        default=6,
        help="Visual/text sequence tasks per forward pass; each common view has C tasks.",
    )
    parser.add_argument(
        "--option-order-control",
        choices=("all_cyclic_orders_logit_average", "hash_balanced_single_cyclic"),
        default="all_cyclic_orders_logit_average",
    )
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.view_size % 28:
        raise ValueError("Qwen view size must be divisible by 28")
    arrays = np.load(args.embeddings, allow_pickle=False)
    region_arrays = np.load(args.regions, allow_pickle=False)
    if bool(arrays["sealed_test_opened"]) or bool(region_arrays["sealed_test_opened"]):
        raise ValueError("sealed test must remain closed")
    image_ids = arrays["image_ids"].astype(str)
    if not np.array_equal(image_ids, region_arrays["image_ids"].astype(str)):
        raise ValueError("global and regional caches use different image orderings")
    keep = arrays["partitions"].astype(str) == args.partition
    selected_countries = parse_countries(args.countries)
    if selected_countries:
        keep &= np.isin(arrays["countries"].astype(str), sorted(selected_countries))
    selected_rows = np.flatnonzero(keep)
    if args.witnesses:
        witness_ids = {
            image_id
            for pair in unique_witness_pairs(read_jsonl(args.witnesses))
            for image_id in (pair["source_image_id"], pair["witness_image_id"])
        }
        selected_rows = np.asarray(
            [row for row in selected_rows if image_ids[row] in witness_ids],
            dtype=np.int64,
        )
    if args.max_images:
        selected_rows = selected_rows[: args.max_images]
    if not len(selected_rows):
        raise ValueError("evaluation selection is empty")

    image_paths = arrays["image_paths"].astype(str)
    statements = arrays["statements"].astype(str)
    candidate_indices = arrays["candidate_indices"].astype(np.int64)
    selected_candidate_indices = candidate_indices[selected_rows]
    candidate_count = selected_candidate_indices.shape[1]
    candidate_texts = [
        statements[indices].tolist() for indices in selected_candidate_indices
    ]
    stable_orders = [
        stable_cyclic_order(image_ids[row], candidate_count, args.seed)
        for row in selected_rows
    ]
    grid = int(region_arrays["region_grid"].item())
    region_count = grid * grid
    universe = mask_universe(region_count, args.topk)

    # Selection is complete for every candidate before model predictions or labels
    # are inspected; the original Qwen prediction chooses one of these masks later.
    evidence = clip_surgery_candidate_evidence(
        cache=args.selector_cache,
        image_ids=image_ids,
        statements=statements,
        selected_rows=selected_rows,
        candidate_indices=candidate_indices,
        grid=grid,
        batch_size=max(8, args.batch_size),
    )
    selected_cells, lowest_cells = select_candidate_cells(evidence, topk=args.topk)
    selected_mask_indices = mask_indices(selected_cells.cpu().numpy(), universe)
    lowest_mask_indices = mask_indices(lowest_cells.cpu().numpy(), universe)

    prompt_version = (
        OPTION_LOGIT_PROMPT_VERSION
        if args.scoring_mode == "option_logits"
        else SEQUENCE_PROMPT_VERSION
    )
    effective_option_order_control = (
        args.option_order_control
        if args.scoring_mode == "option_logits"
        else "not_applicable_sequence_likelihood"
    )
    if args.checkpoint_every_batches < 1:
        raise ValueError("checkpoint interval must be positive")
    cache_reused = args.score_cache.exists()
    score_cache_complete_on_entry = False
    partial_cache_resumed = False
    started = time.time()
    expected_ids = image_ids[selected_rows]
    score_shape = (len(selected_rows), candidate_count)
    exhaustive_shape = (len(selected_rows), len(universe), candidate_count)
    candidate_prior_scores = np.full(score_shape, np.nan, dtype=np.float32)
    if cache_reused:
        cached = np.load(args.score_cache, allow_pickle=False)
        validate_qwen_score_cache(
            cached,
            image_ids=expected_ids,
            candidate_indices=selected_candidate_indices,
            universe=universe,
            verifier=args.model,
            replacement=args.replacement,
            view_size=args.view_size,
            precision=args.precision,
            option_order_control=effective_option_order_control,
            scoring_mode=args.scoring_mode,
            prompt_version=prompt_version,
        )
        original_scores = cached["original_scores"].astype(np.float32)
        deletion_scores = cached["deletion_scores"].astype(np.float32)
        insertion_scores = cached["insertion_scores"].astype(np.float32)
        if original_scores.shape != score_shape:
            raise ValueError("Qwen score cache original-score shape mismatch")
        if deletion_scores.shape != exhaustive_shape or insertion_scores.shape != exhaustive_shape:
            raise ValueError("Qwen score cache exhaustive-score shape mismatch")
        if "candidate_prior_scores" in cached.files:
            candidate_prior_scores = cached["candidate_prior_scores"].astype(np.float32)
        score_cache_complete_on_entry = bool(
            np.isfinite(original_scores).all()
            and np.isfinite(deletion_scores).all()
            and np.isfinite(insertion_scores).all()
        )
        partial_cache_resumed = not score_cache_complete_on_entry
    else:
        original_scores = np.full(score_shape, np.nan, dtype=np.float32)
        deletion_scores = np.full(exhaustive_shape, np.nan, dtype=np.float32)
        insertion_scores = np.full(exhaustive_shape, np.nan, dtype=np.float32)

    intervention_count = 0
    missing_scores = not (
        np.isfinite(original_scores).all()
        and np.isfinite(deletion_scores).all()
        and np.isfinite(insertion_scores).all()
    )
    if missing_scores:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        pixels = args.view_size * args.view_size
        if args.scoring_mode == "option_logits":
            scorer: QwenMultipleChoiceScorer | QwenSequenceLikelihoodScorer = (
                QwenMultipleChoiceScorer(
                    args.model,
                    candidate_count=candidate_count,
                    min_pixels=pixels,
                    max_pixels=pixels,
                    precision=args.precision,
                )
            )
        else:
            scorer = QwenSequenceLikelihoodScorer(
                args.model,
                min_pixels=pixels,
                max_pixels=pixels,
                precision=args.precision,
                task_batch_size=args.sequence_task_batch_size,
            )
            seed_sequence_priors(scorer, candidate_texts, candidate_prior_scores)
            scorer.prepare_priors(candidate_texts)
            candidate_prior_scores = scorer.prior_matrix(candidate_texts)

        resized_images = []
        for row in selected_rows:
            with Image.open(args.image_root / image_paths[row]) as handle:
                resized_images.append(
                    handle.convert("RGB").resize(
                        (args.view_size, args.view_size), resample=Image.Resampling.BICUBIC
                    )
                )

        original_batches = 0
        for start_index in range(0, len(resized_images), args.batch_size):
            stop = min(start_index + args.batch_size, len(resized_images))
            if np.isfinite(original_scores[start_index:stop]).all():
                continue
            orders = None
            if (
                args.scoring_mode == "option_logits"
                and args.option_order_control == "hash_balanced_single_cyclic"
            ):
                orders = stable_orders[start_index:stop]
            original_scores[start_index:stop] = scorer.score(
                resized_images[start_index:stop],
                candidate_texts[start_index:stop],
                orders,
            )
            original_batches += 1
            if original_batches % args.checkpoint_every_batches == 0:
                write_qwen_score_cache_atomic(
                    args.score_cache,
                    image_ids=expected_ids,
                    candidate_indices=selected_candidate_indices,
                    universe=universe,
                    verifier=args.model,
                    replacement=args.replacement,
                    view_size=args.view_size,
                    option_order_control=effective_option_order_control,
                    precision=args.precision,
                    scoring_mode=args.scoring_mode,
                    prompt_version=prompt_version,
                    candidate_prior_scores=candidate_prior_scores,
                    original_scores=original_scores,
                    deletion_scores=deletion_scores,
                    insertion_scores=insertion_scores,
                )
        # Preserve priors and original predictions even if exhaustive scoring is interrupted.
        write_qwen_score_cache_atomic(
            args.score_cache,
            image_ids=expected_ids,
            candidate_indices=selected_candidate_indices,
            universe=universe,
            verifier=args.model,
            replacement=args.replacement,
            view_size=args.view_size,
            option_order_control=effective_option_order_control,
            precision=args.precision,
            scoring_mode=args.scoring_mode,
            prompt_version=prompt_version,
            candidate_prior_scores=candidate_prior_scores,
            original_scores=original_scores,
            deletion_scores=deletion_scores,
            insertion_scores=insertion_scores,
        )

        jobs = []
        for local in range(len(selected_rows)):
            for mask_index, mask in enumerate(universe):
                for mode, destination in (
                    ("delete", deletion_scores),
                    ("insert", insertion_scores),
                ):
                    if not np.isfinite(destination[local, mask_index]).all():
                        jobs.append((local, mask_index, mode, mask))
        total_missing_jobs = len(jobs)
        for batch_index, batch in enumerate(batched(jobs, args.batch_size), start=1):
            modified = []
            batch_texts = []
            batch_orders = []
            for local, _mask_index, mode, mask in batch:
                image = resized_images[local]
                if args.replacement == "mean":
                    mean = tuple(round(value) for value in ImageStat.Stat(image).mean)
                    background = Image.new("RGB", image.size, mean)
                else:
                    background = image.filter(
                        ImageFilter.GaussianBlur(radius=max(image.size) / 24)
                    )
                modified.append(
                    common_view_intervene_image(
                        image,
                        mask,
                        grid=grid,
                        mode=mode,
                        replacement=args.replacement,
                        background=background,
                    )
                )
                batch_texts.append(candidate_texts[local])
                batch_orders.append(stable_orders[local])
            orders = (
                batch_orders
                if (
                    args.scoring_mode == "option_logits"
                    and args.option_order_control == "hash_balanced_single_cyclic"
                )
                else None
            )
            values = scorer.score(modified, batch_texts, orders)
            for (local, mask_index, mode, _mask), value in zip(batch, values):
                destination = deletion_scores if mode == "delete" else insertion_scores
                destination[local, mask_index] = value
            intervention_count += len(batch)
            if batch_index % args.checkpoint_every_batches == 0:
                write_qwen_score_cache_atomic(
                    args.score_cache,
                    image_ids=expected_ids,
                    candidate_indices=selected_candidate_indices,
                    universe=universe,
                    verifier=args.model,
                    replacement=args.replacement,
                    view_size=args.view_size,
                    option_order_control=effective_option_order_control,
                    precision=args.precision,
                    scoring_mode=args.scoring_mode,
                    prompt_version=prompt_version,
                    candidate_prior_scores=candidate_prior_scores,
                    original_scores=original_scores,
                    deletion_scores=deletion_scores,
                    insertion_scores=insertion_scores,
                )
                print(
                    json.dumps(
                        {
                            "processed_new_views": intervention_count,
                            "missing_views_at_start": total_missing_jobs,
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )
        write_qwen_score_cache_atomic(
            args.score_cache,
            image_ids=expected_ids,
            candidate_indices=selected_candidate_indices,
            universe=universe,
            verifier=args.model,
            replacement=args.replacement,
            view_size=args.view_size,
            option_order_control=effective_option_order_control,
            precision=args.precision,
            scoring_mode=args.scoring_mode,
            prompt_version=prompt_version,
            candidate_prior_scores=candidate_prior_scores,
            original_scores=original_scores,
            deletion_scores=deletion_scores,
            insertion_scores=insertion_scores,
        )

    if np.isnan(deletion_scores).any() or np.isnan(insertion_scores).any():
        raise ValueError("incomplete Qwen exhaustive score tensor")
    # Truth is materialized only after predictions, masks, images, and scores.
    truth = arrays["true_indices"].astype(np.int64)[selected_rows]
    correct_option_positions = [
        int(np.flatnonzero(order == target)[0])
        for order, target in zip(stable_orders, truth)
    ]
    cluster_ids = resolve_cluster_ids(arrays, selected_rows, args.cluster_mode)
    summary = common_view_summary(
        original_scores,
        deletion_scores,
        insertion_scores,
        selected_mask_indices,
        lowest_mask_indices,
        truth,
        cluster_ids,
        alpha=args.alpha,
        seed=args.seed,
    )
    report = {
        "method": "common_view_exhaustive_qwen_mllm_verifier",
        "selector": "clip_surgery",
        "verifier": str(args.model),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "data": {
            "images": len(selected_rows),
            "candidates_per_image": candidate_count,
            "regions_per_image": region_count,
            "mask_size": args.topk,
            "replacement": args.replacement,
            "intervention_view": "fixed_square_qwen_input",
            "scoring_mode": args.scoring_mode,
            "prompt_version": prompt_version,
            "prior_correction": (
                "text_only_mean_token_log_likelihood"
                if args.scoring_mode == "sequence_likelihood_prior_corrected"
                else "none"
            ),
            "option_order_control": effective_option_order_control,
            "option_position_counts": (
                np.bincount(
                    [int(np.flatnonzero(order == 0)[0]) for order in stable_orders],
                    minlength=candidate_count,
                ).tolist()
                if args.scoring_mode == "option_logits"
                else None
            ),
            "correct_option_position_counts": (
                np.bincount(correct_option_positions, minlength=candidate_count).tolist()
                if args.scoring_mode == "option_logits"
                else None
            ),
            "precision": args.precision,
            "exhaustive_masks": len(universe),
            "intervention_images_scored_this_run": intervention_count,
            "intervention_images_total": 2 * len(selected_rows) * len(universe),
            "score_cache_reused": cache_reused,
            "score_cache_complete_on_entry": score_cache_complete_on_entry,
            "partial_cache_resumed": partial_cache_resumed,
            "checkpoint_every_batches": args.checkpoint_every_batches,
        },
        "summary": summary,
        "elapsed_seconds": time.time() - started,
        "sealed_test_opened": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    printable = {
        **report,
        "summary": {key: value for key, value in summary.items() if key != "per_image"},
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
