from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "counterfactual"
    / "evaluate_common_view_exhaustive_interventions.py"
)
SPEC = importlib.util.spec_from_file_location("common_view", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_candidate_margins_use_one_common_score_vector() -> None:
    scores = np.asarray([[0.8, 0.2, 0.1], [0.1, 0.4, 0.3]])
    margins = MODULE.candidate_margins(scores)
    np.testing.assert_allclose(margins[0], [0.6, -0.6, -0.7])
    np.testing.assert_allclose(margins[1], [-0.3, 0.1, -0.1])


def test_mask_universe_and_indices_are_exhaustive() -> None:
    universe = MODULE.mask_universe(4, 2)
    assert len(universe) == 6
    cells = np.asarray([[[1, 0], [2, 3]]])
    indices = MODULE.mask_indices(cells, universe)
    assert universe[indices[0, 0]] == (0, 1)
    assert universe[indices[0, 1]] == (2, 3)


def test_midrank_percentile_handles_ties() -> None:
    selected = np.asarray([2.0, 1.0])
    universe = np.asarray([[1.0, 2.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0]])
    ranks = MODULE.midrank_percentile(selected, universe)
    np.testing.assert_allclose(ranks, [0.5, 0.25])


def test_every_mask_midrank_has_exact_random_baseline() -> None:
    universe = np.asarray(
        [
            [0.1, 0.1, 0.100000000001, 0.4, 0.8],
            [-2.0, -1.0, -1.0, 3.0, 7.0],
        ],
        dtype=np.float64,
    )
    all_ranks = np.stack(
        [MODULE.midrank_percentile(universe[:, index], universe) for index in range(5)],
        axis=1,
    )
    np.testing.assert_allclose(all_ranks.mean(axis=1), 0.5, rtol=0.0, atol=0.0)


def test_common_view_summary_uses_original_prediction_before_truth() -> None:
    original = np.asarray([[0.9, 0.1], [0.2, 0.8]])
    # Two masks. Each [image, mask] slice is one common image scored by both candidates.
    deletion = np.asarray(
        [
            [[0.2, 0.1], [0.8, 0.1]],
            [[0.2, 0.7], [0.2, 0.1]],
        ]
    )
    insertion = np.asarray(
        [
            [[0.8, 0.1], [0.3, 0.1]],
            [[0.2, 0.3], [0.2, 0.7]],
        ]
    )
    selected = np.asarray([[0, 1], [0, 1]])
    lowest = np.asarray([[1, 0], [1, 0]])
    truth = np.asarray([0, 1])
    result = MODULE.common_view_summary(
        original,
        deletion,
        insertion,
        selected,
        lowest,
        truth,
        np.asarray(["pair_0", "pair_0"]),
        alpha=0.05,
        seed=7,
    )
    assert result["per_image"]["selected_target"] == [0, 1]
    assert result["per_image"]["selected_mask_index"] == [0, 1]
    assert result["selected_insertion_accuracy"] == 1.0
    assert result["necessity"]["selected_view_accuracy_on_originally_correct"] == 0.5
    assert result["necessity"]["selected_view_flip_rate_on_originally_correct"] == 0.5
    assert result["sufficiency"]["selected_view_accuracy_on_originally_correct"] == 1.0
    assert result["active_independent_clusters"] == 1

    permuted = MODULE.common_view_summary(
        original,
        deletion,
        insertion,
        selected,
        lowest,
        np.asarray([1, 1]),
        np.asarray(["pair_0", "pair_0"]),
        alpha=0.05,
        seed=7,
    )
    assert permuted["per_image"]["selected_target"] == [0, 1]
    assert permuted["per_image"]["selected_mask_index"] == [0, 1]


def test_hoeffding_lower_is_finite_and_conservative() -> None:
    values = np.ones(1000)
    lower = MODULE.hoeffding_lower(values, 0.05)
    assert 0.9 < lower < 1.0


def test_cluster_means_do_not_treat_correlated_images_as_independent() -> None:
    values = np.asarray([0.2, 0.8, 0.9])
    clusters = np.asarray(["a", "a", "b"])
    active = np.asarray([True, True, True])
    result = MODULE.active_cluster_means(values, clusters, active)
    np.testing.assert_allclose(result, [0.5, 0.9])


def test_source_image_cluster_mode_groups_multiple_tasks() -> None:
    class Arrays(dict):
        @property
        def files(self) -> list[str]:
            return list(self)

    arrays = Arrays(
        image_ids=np.asarray(["task_a", "task_b", "task_c"]),
        source_image_ids=np.asarray(["mural_1", "mural_1", "mural_2"]),
    )
    clusters = MODULE.resolve_cluster_ids(arrays, np.asarray([0, 1, 2]), "source_image")
    assert clusters.tolist() == ["mural_1", "mural_1", "mural_2"]


def test_sealed_partition_requires_explicit_reported_access() -> None:
    try:
        MODULE.validate_partition_access(
            partition="sealed_test",
            embeddings_marked_opened=True,
            regions_marked_opened=True,
            allow_opened_sealed=False,
        )
    except ValueError as error:
        assert "--allow-opened-sealed" in str(error)
    else:
        raise AssertionError("sealed_test access should require an explicit opt-in")

    assert MODULE.validate_partition_access(
        partition="sealed_test",
        embeddings_marked_opened=True,
        regions_marked_opened=True,
        allow_opened_sealed=True,
    )


def test_open_partition_rejects_sealed_inputs_and_override() -> None:
    for opened, override in ((True, False), (False, True)):
        try:
            MODULE.validate_partition_access(
                partition="development",
                embeddings_marked_opened=opened,
                regions_marked_opened=False,
                allow_opened_sealed=override,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("open partitions must not accept sealed access")

    assert not MODULE.validate_partition_access(
        partition="development",
        embeddings_marked_opened=False,
        regions_marked_opened=False,
        allow_opened_sealed=False,
    )


def test_superset_score_cache_is_reordered_and_subset_safely() -> None:
    cached_ids = np.asarray(["image_c", "image_a", "image_b"])
    cached_candidates = np.asarray([[4, 5], [0, 1], [2, 3]])
    requested_ids = np.asarray(["image_b", "image_a"])
    requested_candidates = np.asarray([[2, 3], [0, 1]])
    rows = MODULE.cache_row_indices(
        cached_ids, cached_candidates, requested_ids, requested_candidates
    )
    assert rows.tolist() == [2, 1]


def test_blur_intervention_preserves_image_shape_and_common_background() -> None:
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[:, :16] = 255
    image = Image.fromarray(pixels)
    deleted = MODULE.common_view_intervene_image(
        image, (0,), grid=2, mode="delete", replacement="blur"
    )
    inserted = MODULE.common_view_intervene_image(
        image, (0,), grid=2, mode="insert", replacement="blur"
    )
    assert deleted.size == image.size
    assert inserted.size == image.size
    assert not np.array_equal(np.asarray(deleted), np.asarray(image))
    assert not np.array_equal(np.asarray(inserted), np.asarray(image))
