from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "counterfactual" / "evaluate_clip_surgery_baseline.py"
SPEC = importlib.util.spec_from_file_location("clip_surgery_baseline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def official_shared_candidate_formula(images: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
    probability = images[:, :1] @ texts.t()
    weights = (probability * 2).softmax(-1)
    weights = weights / weights.mean(-1, keepdim=True)
    batch, tokens, dim = images.shape
    candidates = texts.shape[0]
    products = images.reshape(batch, tokens, 1, dim) * texts.reshape(1, 1, candidates, dim)
    products *= weights.reshape(batch, 1, candidates, 1)
    products -= products.mean(2, keepdim=True)
    return products.sum(-1)


def test_batched_feature_surgery_matches_official_shared_formula() -> None:
    generator = torch.Generator().manual_seed(4)
    images = torch.nn.functional.normalize(torch.randn(3, 5, 7, generator=generator), dim=-1)
    texts = torch.nn.functional.normalize(torch.randn(4, 7, generator=generator), dim=-1)
    expected = official_shared_candidate_formula(images, texts)
    actual = MODULE.feature_surgery_similarity(
        images, texts.unsqueeze(0).expand(len(images), -1, -1)
    )
    torch.testing.assert_close(actual, expected)


def test_regional_score_has_one_value_per_candidate() -> None:
    generator = torch.Generator().manual_seed(8)
    images = torch.nn.functional.normalize(torch.randn(2, 17, 8, generator=generator), dim=-1)
    texts = torch.nn.functional.normalize(torch.randn(2, 3, 8, generator=generator), dim=-1)
    scores = MODULE.regional_scores(images, texts, grid=4, topk=2)
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()


def test_force_on_surgery_tokens_has_one_value_per_candidate() -> None:
    generator = torch.Generator().manual_seed(10)
    images = torch.nn.functional.normalize(torch.randn(2, 17, 8, generator=generator), dim=-1)
    texts = torch.nn.functional.normalize(torch.randn(2, 3, 8, generator=generator), dim=-1)
    scores = MODULE.force_on_surgery_tokens(images, texts, grid=4, topk=2)
    assert scores.shape == (2, 3)
    assert torch.isfinite(scores).all()
