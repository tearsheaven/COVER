from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "counterfactual" / "evaluate_candidate_conditioned_interventions.py"
SPEC = importlib.util.spec_from_file_location("candidate_interventions", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_selection_is_candidate_conditioned_and_truth_free() -> None:
    evidence = torch.tensor(
        [
            [
                [9.0, 0.0, -1.0],
                [8.0, 1.0, -2.0],
                [0.0, 9.0, -3.0],
                [1.0, 8.0, -4.0],
                [-1.0, -2.0, 9.0],
                [-2.0, -3.0, 8.0],
                [0.0, 0.0, 0.0],
            ]
        ]
    )
    selected, _ = MODULE.select_candidate_cells(evidence, topk=2)
    assert selected.shape == (1, 3, 2)
    assert set(selected[0, 0].tolist()) == {0, 1}
    assert set(selected[0, 1].tolist()) == {2, 3}
    assert set(selected[0, 2].tolist()) == {4, 5}

    # Changing or permuting labels cannot affect a function that accepts no truth input.
    truth_a = torch.tensor([0])
    truth_b = torch.tensor([2])
    selected_a, _ = MODULE.select_candidate_cells(evidence, topk=2)
    selected_b, _ = MODULE.select_candidate_cells(evidence, topk=2)
    assert not torch.equal(truth_a, truth_b)
    assert torch.equal(selected_a, selected_b)


def test_random_control_is_candidate_specific_and_reproducible() -> None:
    kwargs = {
        "region_count": 16,
        "count": 2,
        "repeat": 0,
        "excluded": {0, 1, 14, 15},
        "seed": 7,
    }
    first = MODULE.deterministic_random_cells("image-1", 0, **kwargs)
    again = MODULE.deterministic_random_cells("image-1", 0, **kwargs)
    other_candidate = MODULE.deterministic_random_cells("image-1", 1, **kwargs)
    assert first == again
    assert first != other_candidate
    assert not set(first) & kwargs["excluded"]


def test_condition_score_assembly_averages_only_random_repeats() -> None:
    selected = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    random_0 = np.asarray([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
    random_1 = np.asarray([[2.0, 2.0], [4.0, 4.0]], dtype=np.float32)
    store = {
        ("delete", "selected", 0): selected,
        ("delete", "random", 0): random_0,
        ("delete", "random", 1): random_1,
    }
    selected_result = MODULE.assemble_condition_scores(
        store, mode="delete", control="selected", repeats=2
    )
    random_result = MODULE.assemble_condition_scores(
        store, mode="delete", control="random", repeats=2
    )
    np.testing.assert_array_equal(selected_result, selected)
    np.testing.assert_array_equal(random_result, (random_0 + random_1) / 2)


def test_monte_carlo_reference_tail_uses_all_repeats() -> None:
    selected = np.asarray([3.0, 3.0])
    random = np.asarray([[0.0, 0.0], [1.0, 1.0], [4.0, 4.0]])
    result = MODULE.monte_carlo_reference_test(
        selected, random, larger_is_better=True
    )
    assert result["random_repeats"] == 3
    assert result["empirical_tail_probability"] == 0.5


def test_force_clip_selector_uses_cached_candidate_order() -> None:
    image_ids = np.asarray(["image-a", "image-b"])
    statements = np.asarray(["c0", "c1", "c2"])
    image_features = np.asarray(
        [
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
            ],
            [
                [0.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, -1.0],
                [1.0, 1.0],
            ],
        ],
        dtype=np.float16,
    )
    text_features = np.asarray(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float16
    )
    candidate_indices = np.asarray([[0, 1], [2, 1]], dtype=np.int64)
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory) / "clip.npz"
        np.savez_compressed(
            cache,
            image_ids=image_ids,
            statements=statements,
            image_features=image_features,
            text_features=text_features,
        )
        evidence = MODULE.force_clip_candidate_evidence(
            cache=cache,
            image_ids=image_ids,
            statements=statements,
            selected_rows=np.asarray([1, 0]),
            candidate_indices=candidate_indices,
            grid=2,
            batch_size=2,
        )
    assert evidence.shape == (2, 4, 2)
    assert torch.isfinite(evidence).all()
