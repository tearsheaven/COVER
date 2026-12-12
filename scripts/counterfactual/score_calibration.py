from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class RowShiftCalibration:
    """Optimal prediction-preserving row calibration for a matched score matrix."""

    shifts: np.ndarray
    margin: float
    calibrated_scores: np.ndarray


def candidate_to_image_margin(scores: np.ndarray) -> float:
    """Return the worst correct-image margin over all candidates."""
    scores = _validate_scores(scores)
    n = scores.shape[0]
    margins = [
        scores[k, k] - scores[i, k]
        for k in range(n)
        for i in range(n)
        if i != k
    ]
    return float(min(margins))


def optimal_prediction_preserving_row_shift(scores: np.ndarray) -> RowShiftCalibration:
    """Maximize the worst candidate-to-image margin using image-row shifts.

    Adding one scalar to every candidate score in an image row preserves all
    within-image candidate rankings. The optimization fixes the first shift to
    zero to remove the otherwise free global translation.
    """
    scores = _validate_scores(scores)
    n = scores.shape[0]

    # Variables are r_0, ..., r_{n-1}, gamma.  For each i != k,
    # r_k - r_i >= s_ik - s_kk + gamma.
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for k in range(n):
        for i in range(n):
            if i == k:
                continue
            row = np.zeros(n + 1, dtype=np.float64)
            row[i] = 1.0
            row[k] = -1.0
            row[-1] = 1.0
            a_ub.append(row)
            b_ub.append(float(scores[k, k] - scores[i, k]))

    objective = np.zeros(n + 1, dtype=np.float64)
    objective[-1] = -1.0
    bounds = [(None, None)] * (n + 1)
    bounds[0] = (0.0, 0.0)
    result = linprog(
        objective,
        A_ub=np.asarray(a_ub),
        b_ub=np.asarray(b_ub),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"row-shift calibration failed: {result.message}")

    shifts = np.asarray(result.x[:-1], dtype=np.float64)
    calibrated = scores + shifts[:, None]
    margin = candidate_to_image_margin(calibrated)
    if not np.isclose(margin, result.x[-1], atol=1e-8, rtol=1e-8):
        raise RuntimeError("LP margin disagrees with the calibrated score matrix")
    return RowShiftCalibration(shifts=shifts, margin=margin, calibrated_scores=calibrated)


def _validate_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("scores must be a square matrix")
    if scores.shape[0] < 2:
        raise ValueError("at least two matched image-candidate pairs are required")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return scores
