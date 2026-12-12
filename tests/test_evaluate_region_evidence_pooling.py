import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as functional


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "counterfactual"
    / "evaluate_region_evidence_pooling.py"
)
SPEC = importlib.util.spec_from_file_location("evaluate_region_evidence_pooling", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_orthogonal_removes_frame_component() -> None:
    frame = functional.normalize(torch.tensor([[1.0, 1.0, 0.0]]), dim=-1)
    values = functional.normalize(torch.tensor([[2.0, 1.0, 1.0]]), dim=-1)
    residual = MODULE.orthogonal(values, frame)
    assert torch.sum(residual * frame).abs().item() < 1e-6
    assert torch.linalg.vector_norm(residual).item() == pytest.approx(1.0)


def test_mean_other_contrast_is_candidate_specific() -> None:
    regions = functional.normalize(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), dim=-1
    )
    candidates = functional.normalize(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), dim=-1
    )
    evidence = MODULE.discriminative_region_scores(
        regions, candidates, frame=None, contrast="mean-other"
    )
    assert evidence.shape == (1, 2, 2)
    assert evidence[0, 0, 0] > 0
    assert evidence[0, 0, 1] < 0
    assert evidence[0, 1, 1] > 0
    assert evidence[0, 1, 0] < 0


def test_candidate_score_combines_global_and_top_region() -> None:
    global_image = functional.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    regions = functional.normalize(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), dim=-1
    )
    candidates = functional.normalize(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), dim=-1
    )
    combined, global_scores, regional = MODULE.score_candidates(
        global_image,
        regions,
        candidates,
        alpha=0.5,
        topk=1,
        center_frame=False,
        contrast="mean-other",
    )
    assert torch.allclose(global_scores, torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(regional, torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(combined, torch.tensor([[1.5, 0.5]]))


def test_pool_regions_rejects_invalid_topk() -> None:
    evidence = torch.zeros((2, 4, 3))
    with pytest.raises(ValueError):
        MODULE.pool_regions(evidence, 0)
    with pytest.raises(ValueError):
        MODULE.pool_regions(evidence, 5)


def test_unique_witness_pairs_preserve_question_type() -> None:
    pairs = MODULE.unique_witness_pairs(
        [
            {
                "source_image_id": "a",
                "witness_image_id": "b",
                "candidate_text": "source",
                "witness_true_candidate": "witness",
                "country": "cave",
                "question_type": "theme",
            }
        ]
    )
    assert pairs[0]["question_type"] == "theme"
