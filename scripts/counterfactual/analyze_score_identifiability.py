#!/usr/bin/env python3
"""Audit whether reciprocal score gains identify visual grounding.

For a two-image/two-candidate score matrix, adding one constant to every
candidate score of an image preserves that image's answer ranking. Such row
shifts can nevertheless change both candidate-to-image margins. The unique
shift that equalizes those margins maps each to half of the four-score tetrad.
This script quantifies how much strict reciprocal accuracy can therefore be
changed without changing a single image, embedding, or ordinary prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def strict_vector(margins: np.ndarray) -> np.ndarray:
    values = np.asarray(margins, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"expected [pairs, 2] margins, got {values.shape}")
    return np.all(values > 0, axis=1)


def candidate_centered_margins(margins: np.ndarray) -> np.ndarray:
    """Return margins after per-image candidate-score centering.

    If the original directional margins are (M_a, M_b), candidate centering
    makes both margins (M_a + M_b) / 2. This is also the largest possible
    minimum margin over all row shifts that preserve within-image rankings.
    """
    values = np.asarray(margins, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"expected [pairs, 2] margins, got {values.shape}")
    half_tetrad = values.sum(axis=1, keepdims=True) / 2.0
    return np.repeat(half_tetrad, 2, axis=1)


def center_score_matrix(scores: np.ndarray) -> np.ndarray:
    """Remove each image row's candidate-constant score component."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (2, 2):
        raise ValueError(f"expected [pairs, 2, 2] score matrices, got {values.shape}")
    return values - values.mean(axis=2, keepdims=True)


def directional_margins(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (2, 2):
        raise ValueError(f"expected [pairs, 2, 2] score matrices, got {values.shape}")
    return np.stack((values[:, 0, 0] - values[:, 1, 0], values[:, 1, 1] - values[:, 0, 1]), axis=1)


def paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    first = np.asarray(candidate, dtype=np.float64)
    second = np.asarray(baseline, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 1:
        raise ValueError("paired bootstrap inputs must be equal-length vectors")
    difference = first - second
    rng = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, 1000):
        count = min(1000, samples - start)
        indices = rng.integers(0, len(difference), size=(count, len(difference)))
        draws[start : start + count] = difference[indices].mean(axis=1)
    return {
        "pairs": int(len(difference)),
        "difference": float(difference.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "probability_difference_le_zero": float(np.mean(draws <= 0)),
    }


def audit_method(
    report: dict[str, Any],
    method: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    witness = report["witness"][method]
    if "source_margin" not in witness or "witness_margin" not in witness:
        raw = float(witness["both_orders_correct"])
        centered = float(witness["symmetric_order_accuracy"])
        return {
            "pairs": int(witness["pairs"]),
            "raw_strict_accuracy": raw,
            "candidate_centered_strict_accuracy": centered,
            "zero_pixel_gain": centered - raw,
            "tetrad_orientation_accuracy": centered,
            "ordinary_prediction_change": 0.0,
            "paired_test": None,
            "note": "Aggregate legacy report lacks directional arrays; paired CI unavailable.",
        }
    margins = np.stack(
        (witness["source_margin"], witness["witness_margin"]), axis=1
    ).astype(np.float64)
    centered = candidate_centered_margins(margins)
    raw_success = strict_vector(margins).astype(np.float64)
    centered_success = strict_vector(centered).astype(np.float64)
    return {
        "pairs": int(len(margins)),
        "raw_strict_accuracy": float(raw_success.mean()),
        "candidate_centered_strict_accuracy": float(centered_success.mean()),
        "zero_pixel_gain": float((centered_success - raw_success).mean()),
        "tetrad_orientation_accuracy": float(np.mean(margins.sum(axis=1) > 0)),
        "collision_rate": float(np.mean(np.prod(margins, axis=1) <= 0)),
        "complete_wrong_bijection_rate": float(np.mean(np.all(margins < 0, axis=1))),
        "ordinary_prediction_change": 0.0,
        "paired_test": paired_bootstrap(
            centered_success, raw_success, samples=samples, seed=seed
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", default="global")
    parser.add_argument("--samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20_260_722)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    missing = [value for value in methods if value not in report.get("witness", {})]
    if missing:
        raise ValueError(f"methods missing from report: {missing}")
    result = {
        "analysis": "score_only_grounding_identifiability_audit",
        "report": str(args.report),
        "invariance": (
            "Per-image candidate centering preserves every within-image argmax. "
            "For two candidates it equalizes both cross-image margins at half "
            "the tetrad, so any strict gain requires no pixel or model change."
        ),
        "methods": {
            method: audit_method(
                report, method, samples=args.samples, seed=args.seed + index
            )
            for index, method in enumerate(methods)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
