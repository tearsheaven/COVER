from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "counterfactual"
    / "evaluate_common_view_qwen_verifier.py"
)
SPEC = importlib.util.spec_from_file_location("qwen_common_view", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_multiple_choice_prompt_contains_each_candidate_once() -> None:
    prompt = MODULE.multiple_choice_prompt(["first statement", "second statement"])
    assert prompt.count("first statement") == 1
    assert prompt.count("second statement") == 1
    assert "A. first statement" in prompt
    assert "B. second statement" in prompt
    assert "visible image" in prompt


def test_multiple_choice_prompt_rejects_invalid_candidate_counts() -> None:
    with pytest.raises(ValueError):
        MODULE.multiple_choice_prompt(["only one"])
    with pytest.raises(ValueError):
        MODULE.multiple_choice_prompt([str(index) for index in range(27)])


def test_cyclic_orders_balance_each_candidate_across_positions() -> None:
    orders = MODULE.cyclic_candidate_orders(3)
    assert [order.tolist() for order in orders] == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    for candidate in range(3):
        assert sorted(int(np.flatnonzero(order == candidate)[0]) for order in orders) == [0, 1, 2]


def test_restore_candidate_order_inverts_option_permutation() -> None:
    scores = np.asarray([10.0, 20.0, 30.0])
    order = np.asarray([1, 2, 0])
    restored = MODULE.restore_candidate_order(scores, order)
    assert restored.tolist() == [30.0, 10.0, 20.0]


def test_stable_cyclic_order_is_deterministic_and_valid() -> None:
    first = MODULE.stable_cyclic_order("image-1", 3, 17)
    second = MODULE.stable_cyclic_order("image-1", 3, 17)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == [0, 1, 2]


def _cache(tmp_path: Path, *, verifier: str) -> np.lib.npyio.NpzFile:
    path = tmp_path / "cache.npz"
    np.savez(
        path,
        image_ids=np.asarray(["image-1"]),
        candidate_indices=np.asarray([[2, 5, 7]]),
        mask_universe=np.asarray([(0, 1), (0, 2)]),
        verifier=np.asarray(verifier),
        replacement=np.asarray("mean"),
        view_size=np.asarray(392),
        option_order_control=np.asarray("all_cyclic_orders_logit_average"),
        precision=np.asarray("bfloat16"),
    )
    return np.load(path, allow_pickle=False)


def test_qwen_cache_validation_accepts_matching_verifier(tmp_path: Path) -> None:
    cached = _cache(tmp_path, verifier="qwen-model")
    MODULE.validate_qwen_score_cache(
        cached,
        image_ids=np.asarray(["image-1"]),
        candidate_indices=np.asarray([[2, 5, 7]]),
        universe=[(0, 1), (0, 2)],
        verifier="qwen-model",
        replacement="mean",
        view_size=392,
        precision="bfloat16",
        option_order_control="all_cyclic_orders_logit_average",
    )


def test_qwen_cache_validation_rejects_wrong_verifier(tmp_path: Path) -> None:
    cached = _cache(tmp_path, verifier="other-model")
    with pytest.raises(ValueError, match="verifier mismatch"):
        MODULE.validate_qwen_score_cache(
            cached,
            image_ids=np.asarray(["image-1"]),
            candidate_indices=np.asarray([[2, 5, 7]]),
            universe=[(0, 1), (0, 2)],
            verifier="qwen-model",
            replacement="mean",
            view_size=392,
            precision="bfloat16",
            option_order_control="all_cyclic_orders_logit_average",
        )


def test_qwen_cache_validation_rejects_wrong_precision(tmp_path: Path) -> None:
    cached = _cache(tmp_path, verifier="qwen-model")
    with pytest.raises(ValueError, match="precision mismatch"):
        MODULE.validate_qwen_score_cache(
            cached,
            image_ids=np.asarray(["image-1"]),
            candidate_indices=np.asarray([[2, 5, 7]]),
            universe=[(0, 1), (0, 2)],
            verifier="qwen-model",
            replacement="mean",
            view_size=392,
            precision="nf4",
            option_order_control="all_cyclic_orders_logit_average",
        )


def test_sequence_tasks_reuse_one_common_view_for_all_candidates() -> None:
    from PIL import Image

    first = Image.new("RGB", (8, 8), "red")
    second = Image.new("RGB", (8, 8), "blue")
    tasks = MODULE.common_view_sequence_tasks(
        [first, second],
        [["candidate a", "candidate b"], ["candidate c", "candidate d"]],
    )
    assert [statement for _image, statement in tasks] == [
        "candidate a",
        "candidate b",
        "candidate c",
        "candidate d",
    ]
    assert tasks[0][0] is first and tasks[1][0] is first
    assert tasks[2][0] is second and tasks[3][0] is second


def test_prior_corrected_scores_remove_text_only_likelihood() -> None:
    visual = np.asarray([[3.0, 5.0], [7.0, 11.0]])
    candidates = [["a", "b"], ["b", "a"]]
    observed = MODULE.prior_corrected_score_matrix(
        visual, candidates, {"a": 1.0, "b": 2.0}
    )
    np.testing.assert_allclose(observed, [[2.0, 3.0], [5.0, 10.0]])


def test_mean_completion_log_likelihood_uses_every_target_token() -> None:
    import torch

    logits = torch.tensor([[3.0, 1.0], [0.0, 2.0]])
    targets = torch.tensor([0, 1])
    expected = torch.stack(
        [
            torch.log_softmax(logits[0], dim=0)[0],
            torch.log_softmax(logits[1], dim=0)[1],
        ]
    ).mean()
    observed = MODULE.mean_completion_log_likelihood(logits, targets)
    assert torch.allclose(observed, expected)


def _sequence_cache(tmp_path: Path, *, prompt_version: str) -> np.lib.npyio.NpzFile:
    path = tmp_path / "sequence-cache.npz"
    np.savez(
        path,
        image_ids=np.asarray(["image-1"]),
        candidate_indices=np.asarray([[2, 5, 7]]),
        mask_universe=np.asarray([(0, 1), (0, 2)]),
        verifier=np.asarray("qwen-model"),
        replacement=np.asarray("mean"),
        view_size=np.asarray(392),
        option_order_control=np.asarray("not_applicable_sequence_likelihood"),
        precision=np.asarray("bfloat16"),
        scoring_mode=np.asarray("sequence_likelihood_prior_corrected"),
        prompt_version=np.asarray(prompt_version),
        candidate_prior_scores=np.asarray([[-1.0, -2.0, -3.0]]),
    )
    return np.load(path, allow_pickle=False)


def test_sequence_cache_accepts_exact_protocol_metadata(tmp_path: Path) -> None:
    cached = _sequence_cache(tmp_path, prompt_version=MODULE.SEQUENCE_PROMPT_VERSION)
    MODULE.validate_qwen_score_cache(
        cached,
        image_ids=np.asarray(["image-1"]),
        candidate_indices=np.asarray([[2, 5, 7]]),
        universe=[(0, 1), (0, 2)],
        verifier="qwen-model",
        replacement="mean",
        view_size=392,
        precision="bfloat16",
        option_order_control="not_applicable_sequence_likelihood",
        scoring_mode="sequence_likelihood_prior_corrected",
        prompt_version=MODULE.SEQUENCE_PROMPT_VERSION,
    )


def test_sequence_cache_rejects_prompt_drift(tmp_path: Path) -> None:
    cached = _sequence_cache(tmp_path, prompt_version="different-prompt")
    with pytest.raises(ValueError, match="prompt-version mismatch"):
        MODULE.validate_qwen_score_cache(
            cached,
            image_ids=np.asarray(["image-1"]),
            candidate_indices=np.asarray([[2, 5, 7]]),
            universe=[(0, 1), (0, 2)],
            verifier="qwen-model",
            replacement="mean",
            view_size=392,
            precision="bfloat16",
            option_order_control="not_applicable_sequence_likelihood",
            scoring_mode="sequence_likelihood_prior_corrected",
            prompt_version=MODULE.SEQUENCE_PROMPT_VERSION,
        )


def test_legacy_option_cache_cannot_be_reused_for_sequence_scoring(
    tmp_path: Path,
) -> None:
    cached = _cache(tmp_path, verifier="qwen-model")
    with pytest.raises(ValueError, match="option-order control mismatch|scoring-mode mismatch"):
        MODULE.validate_qwen_score_cache(
            cached,
            image_ids=np.asarray(["image-1"]),
            candidate_indices=np.asarray([[2, 5, 7]]),
            universe=[(0, 1), (0, 2)],
            verifier="qwen-model",
            replacement="mean",
            view_size=392,
            precision="bfloat16",
            option_order_control="not_applicable_sequence_likelihood",
            scoring_mode="sequence_likelihood_prior_corrected",
            prompt_version=MODULE.SEQUENCE_PROMPT_VERSION,
        )


def test_atomic_score_cache_round_trip_includes_resume_metadata(tmp_path: Path) -> None:
    path = tmp_path / "scores.npz"
    original = np.asarray([[1.0, 0.0]], dtype=np.float32)
    deletion = np.full((1, 2, 2), np.nan, dtype=np.float32)
    insertion = np.full((1, 2, 2), np.nan, dtype=np.float32)
    deletion[0, 0] = [0.4, 0.2]
    MODULE.write_qwen_score_cache_atomic(
        path,
        image_ids=np.asarray(["image-1"]),
        candidate_indices=np.asarray([[2, 5]]),
        universe=[(0,), (1,)],
        verifier="qwen-model",
        replacement="mean",
        view_size=392,
        option_order_control="not_applicable_sequence_likelihood",
        precision="bfloat16",
        scoring_mode="sequence_likelihood_prior_corrected",
        prompt_version=MODULE.SEQUENCE_PROMPT_VERSION,
        candidate_prior_scores=np.asarray([[-1.0, -2.0]], dtype=np.float32),
        original_scores=original,
        deletion_scores=deletion,
        insertion_scores=insertion,
    )
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    cached = np.load(path, allow_pickle=False)
    assert str(cached["scoring_mode"].item()) == "sequence_likelihood_prior_corrected"
    np.testing.assert_allclose(cached["deletion_scores"][0, 0], [0.4, 0.2])
    assert np.isnan(cached["deletion_scores"][0, 1]).all()


def test_seed_sequence_priors_rejects_inconsistent_duplicate_text() -> None:
    class FakeScorer:
        def __init__(self) -> None:
            self.priors: dict[str, float] = {}

    scorer = FakeScorer()
    with pytest.raises(ValueError, match="inconsistent"):
        MODULE.seed_sequence_priors(
            scorer,
            [["same", "other"], ["same", "third"]],
            np.asarray([[-1.0, -2.0], [-1.2, -3.0]]),
        )
