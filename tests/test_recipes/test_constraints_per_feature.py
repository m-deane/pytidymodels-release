"""CP3 — per-feature constraint penalties + structural action mask."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_recipes.rl.action_mask import compute_action_mask, safe_to_flip
from py_recipes.utils.constraints import ConstraintEvaluator

# ---------------------------------------------------------------------------
# Per-feature penalty tests (real models on synthetic data).
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_data():
    rng = np.random.default_rng(0)
    n = 120
    x_signal = rng.standard_normal(n)
    x_collinear = x_signal * 0.99 + 0.01 * rng.standard_normal(n)  # near-duplicate
    x_noise1 = rng.standard_normal(n)
    x_noise2 = rng.standard_normal(n)
    y = 2.5 * x_signal + 0.3 * rng.standard_normal(n)
    return pd.DataFrame(
        {
            "y": y,
            "x_signal": x_signal,
            "x_collinear": x_collinear,
            "x_noise1": x_noise1,
            "x_noise2": x_noise2,
        }
    )


@pytest.fixture
def evaluator(simple_data):
    from py_parsnip import linear_reg

    spec = linear_reg().set_engine("sklearn")
    return ConstraintEvaluator(
        data=simple_data,
        outcome_col="y",
        model_spec=spec,
        cv_type="kfold",
        penalty_scale=1.0,
    )


def _all_feats():
    return ["x_signal", "x_collinear", "x_noise1", "x_noise2"]


def test_p_value_per_feature_sums_to_scalar_for_soft_penalty(evaluator):
    selected = ["x_noise1", "x_noise2"]  # both expected to be insignificant
    constraint = {"max": 0.05, "method": "none"}

    scalar = evaluator.p_value_penalty(selected, constraint)
    per_feature = evaluator.p_value_per_feature(selected, _all_feats(), constraint)

    assert per_feature.shape == (4,)
    np.testing.assert_allclose(per_feature.sum(), scalar, rtol=1e-5)


def test_p_value_per_feature_zero_for_unselected(evaluator):
    selected = ["x_noise1"]
    constraint = {"max": 0.05, "method": "none"}

    per = evaluator.p_value_per_feature(selected, _all_feats(), constraint)
    # Unselected indices must be exactly 0.
    assert per[0] == 0  # x_signal not selected
    assert per[1] == 0  # x_collinear not selected
    assert per[3] == 0  # x_noise2 not selected


def test_p_value_per_feature_signal_passes_threshold(evaluator):
    """Strong signal feature should NOT receive a p-value penalty."""
    selected = ["x_signal"]
    constraint = {"max": 0.05, "method": "none"}

    per = evaluator.p_value_per_feature(selected, _all_feats(), constraint)
    assert per[0] == 0  # x_signal is highly significant


def test_vif_per_feature_max_matches_scalar(evaluator):
    """For the soft VIF path, the max of per-feature equals the scalar penalty."""
    selected = ["x_signal", "x_collinear"]  # near-duplicate -> high VIF
    constraint = {"max": 5.0}

    scalar = evaluator.vif_penalty(selected, constraint)
    per = evaluator.vif_per_feature(selected, _all_feats(), constraint)

    assert per.shape == (4,)
    if scalar > 0:  # collinearity present
        np.testing.assert_allclose(per.max(), scalar, rtol=1e-5)
    # Both collinear features should get a positive penalty.
    assert per[0] > 0 and per[1] > 0
    # Unselected features must be 0.
    assert per[2] == 0 and per[3] == 0


def test_evaluate_constraints_per_feature_returns_dict(evaluator):
    selected = ["x_signal", "x_noise1"]
    constraints = {"p_value": {"max": 0.05, "method": "none"}, "vif": {"max": 5.0}}
    result = evaluator.evaluate_constraints_per_feature(selected, _all_feats(), constraints)
    assert set(result) == {"p_value", "vif"}
    assert result["p_value"].shape == (4,)
    assert result["vif"].shape == (4,)


def test_existing_scalar_methods_unchanged(evaluator):
    """The original scalar API must keep working — no regressions."""
    selected = ["x_noise1", "x_noise2"]
    pv = evaluator.p_value_penalty(selected, {"max": 0.05, "method": "none"})
    vi = evaluator.vif_penalty(selected, {"max": 5.0})
    assert isinstance(pv, float)
    assert isinstance(vi, float)


# ---------------------------------------------------------------------------
# Structural action mask tests.
# ---------------------------------------------------------------------------


def test_mask_default_all_true():
    chrom = np.array([1, 0, 1, 0], dtype=np.uint8)
    mask = compute_action_mask(chrom)
    assert mask.dtype == bool and mask.all() and mask.shape == (4,)


def test_mandatory_blocked():
    chrom = np.array([1, 1, 0, 0], dtype=np.uint8)
    mask = compute_action_mask(chrom, mandatory_indices=[0])
    assert mask[0] == False  # noqa: E712 — explicit boolean intent
    assert mask[1] and mask[2] and mask[3]


def test_forbidden_blocked():
    chrom = np.array([0, 0, 1, 0], dtype=np.uint8)
    mask = compute_action_mask(chrom, forbidden_indices=[2])
    assert mask[2] == False  # noqa: E712
    assert mask[0] and mask[1] and mask[3]


def test_max_features_blocks_flip_up_at_budget():
    chrom = np.array([1, 1, 0, 0], dtype=np.uint8)  # 2 selected
    mask = compute_action_mask(chrom, max_features=2)
    # Already at budget: 0->1 flips blocked, 1->0 still allowed.
    assert mask[0] and mask[1]  # 1->0 is fine
    assert not mask[2] and not mask[3]  # 0->1 blocked


def test_max_features_allows_flip_when_below_budget():
    chrom = np.array([1, 0, 0, 0], dtype=np.uint8)  # 1 selected, budget 2
    mask = compute_action_mask(chrom, max_features=2)
    assert mask.all()


def test_mandatory_intersect_forbidden_raises():
    chrom = np.zeros(4, dtype=np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        compute_action_mask(chrom, mandatory_indices=[1], forbidden_indices=[1])


def test_index_out_of_bounds_raises():
    chrom = np.zeros(3, dtype=np.uint8)
    with pytest.raises(ValueError, match="out of bounds"):
        compute_action_mask(chrom, mandatory_indices=[5])


def test_max_features_must_be_positive():
    chrom = np.zeros(3, dtype=np.uint8)
    with pytest.raises(ValueError, match="positive"):
        compute_action_mask(chrom, max_features=0)


def test_mandatory_count_exceeding_budget_raises():
    chrom = np.zeros(5, dtype=np.uint8)
    with pytest.raises(ValueError, match="exceeds max_features"):
        compute_action_mask(chrom, mandatory_indices=[0, 1, 2], max_features=2)


def test_max_features_one_with_mandatory():
    """Edge: max_features=1, one mandatory feature -> only mandatory locked at 1, all others unflippable."""
    chrom = np.array([1, 0, 0, 0], dtype=np.uint8)
    mask = compute_action_mask(chrom, mandatory_indices=[0], max_features=1)
    # mandatory locked, others can't flip up because budget full.
    assert not mask.any()


def test_all_forbidden_but_one_returns_only_one_flippable():
    """Edge: all features forbidden except one, which is the only legal flip."""
    chrom = np.array([0, 0, 0, 0, 0], dtype=np.uint8)
    mask = compute_action_mask(chrom, forbidden_indices=[0, 1, 2, 3])
    assert (mask == [False, False, False, False, True]).all()


def test_safe_to_flip_convenience():
    chrom = np.array([1, 0, 1, 0], dtype=np.uint8)
    assert safe_to_flip(chrom, 1, mandatory_indices=[0]) is True
    assert safe_to_flip(chrom, 0, mandatory_indices=[0]) is False
