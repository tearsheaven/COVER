"""Regression checks for the published estimands, not just the decision flags."""
from itertools import combinations, permutations

import numpy as np
import pytest

from reproduce import reproduce, source_rank
from scripts.counterfactual.score_calibration import optimal_prediction_preserving_row_shift


@pytest.fixture(scope="module")
def results():
    return reproduce()


def test_winoground(results):
    assert results["centering"] == {
        "pairs": 400, "unchanged_answers": 800, "raw": 0.15, "centered": 0.725
    }


@pytest.mark.parametrize("scope,dataset,n,values,p,adj", [
    ("primary", "m2cqa", 1879, [85.37, 63.96, 71.30, 6.12, 87.55], 7.24e-34, 2.17e-33),
    ("primary", "winoground", 368, [64.88, 56.65, 59.76, 11.56, 73.60], 0.01674, 0.03347),
    ("primary", "cii", 180, [24.84, 56.47, 56.01, 14.21, 51.05], 0.16826, 0.16826),
    ("replication", "heldout", 1651, [84.45, 66.08, 71.79, 8.00, 86.49], 2.047e-39, None),
    ("exploratory", "dunhuang", 35, [41.05, 63.58, 66.26, 25.64, 76.92], 0.20099, None),
])
def test_table_two(results, scope, dataset, n, values, p, adj):
    row = results[scope]["siglip2_" + dataset]
    assert row["sources"] == n
    keys = ("accuracy", "deletion", "insertion", "flip", "retention")
    assert [round(100 * row[k], 2) for k in keys] == values
    assert row["joint_p"] == pytest.approx(p, rel=1e-3, abs=0)
    if adj is None:
        assert "holm_p" not in row
    else:
        assert row["holm_p"] == pytest.approx(adj, rel=1e-3, abs=0)
        assert row["certified"] == (adj <= 0.05)


def test_separate_generative_family(results):
    rows = results["generative"]
    assert len(rows) == 6
    assert {k for k, v in rows.items() if v["certified"]} == {
        "qwen35_m2cqa", "internvl35_m2cqa"
    }
    for model, n, ranks, p in [
        ("qwen35", 1703, [58.04, 66.96], 2.37e-10),
        ("internvl35", 1680, [58.56, 64.65], 1.91e-11),
    ]:
        row = rows[model + "_m2cqa"]
        assert row["sources"] == n
        assert [round(100 * row[k], 2) for k in ("deletion", "insertion")] == ranks
        assert row["holm_p"] == pytest.approx(p, rel=1e-3, abs=0)


def test_ties_and_equal_source_weight():
    effects = np.zeros((3, 120))
    selected = np.zeros(3, dtype=int)
    ids = np.array([0, 0, 1])
    assert source_rank(effects, selected, ids) == 0.5
    effects[2, 0] = 1
    assert source_rank(effects, selected, ids) == (0.5 + 119.5 / 120) / 2


def test_theorem_one_against_explicit_cycles():
    rng = np.random.default_rng(34)
    for n in range(2, 7):
        for _ in range(20):
            scores = rng.normal(size=(n, n))
            fit = optimal_prediction_preserving_row_shift(scores)
            weights = scores - np.diag(scores)[None, :]
            means = []
            for k in range(2, n + 1):
                for nodes in combinations(range(n), k):
                    for suffix in permutations(nodes[1:]):
                        path = (nodes[0],) + suffix + (nodes[0],)
                        means.append(sum(weights[i, j] for i, j in zip(path, path[1:])) / k)
            assert fit.margin == pytest.approx(-max(means), rel=0, abs=1e-10)
            assert np.array_equal(fit.calibrated_scores.argmax(1), scores.argmax(1))
