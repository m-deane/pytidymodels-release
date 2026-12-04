"""Per-score Derringer-Suich desirability spec for step_predictor_desirability."""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.filter_scores import compute_filter_scores
from py_recipes.steps.select_auto import StepSelectAuto


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    n = 200
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 7)})
    df["y"] = (
        2.0 * df["x1"]
        + 1.0 * df["x2"]
        + 0.4 * df["x3"]
        + 0.1 * df["x4"]
        + rng.normal(scale=1.0, size=n)
    )
    return df


COLS = [f"x{i}" for i in range(1, 7)]


def _ramp(x, goal, low, high, s=1.0, target=None):
    if goal == "maximize":
        return 0.0 if x <= low else 1.0 if x >= high else ((x - low) / (high - low)) ** s
    if goal == "minimize":
        return 1.0 if x <= low else 0.0 if x >= high else ((high - x) / (high - low)) ** s
    if x <= low or x >= high:
        return 0.0
    if x <= target:
        return ((x - low) / (target - low)) ** s
    return ((high - x) / (high - target)) ** s


def test_composite_matches_manual_weighted_geometric_mean(data):
    spec = {
        "cor_spearman": {"goal": "maximize", "low": 0.05, "high": 0.8, "exponent": 2.0},
        "aov_pval": {"goal": "minimize", "low": 1e-6, "high": 0.9, "weight": 3.0},
    }
    step = StepSelectAuto(desirability=spec, outcome="y", top_n=2).prep(data)
    table = step.desirability_.set_index("variable")

    raw = compute_filter_scores(data, "y", ["cor_spearman", "aov_pval"], columns=COLS)
    for col in COLS:
        d1 = _ramp(raw.loc[col, "cor_spearman"], "maximize", 0.05, 0.8, 2.0)
        d2 = _ramp(raw.loc[col, "aov_pval"], "minimize", 1e-6, 0.9)
        expected = 0.0 if min(d1, d2) == 0 else float(np.exp((np.log(d1) + 3 * np.log(d2)) / 4))
        assert table.loc[col, "d_cor_spearman"] == pytest.approx(d1, abs=1e-12)
        assert table.loc[col, "d_aov_pval"] == pytest.approx(d2, abs=1e-12)
        assert table.loc[col, "desirability"] == pytest.approx(expected, abs=1e-12)

    top2 = table["desirability"].sort_values(ascending=False).index[:2].tolist()
    assert step.selected_features_ == top2
    assert set(top2) == {"x1", "x2"}


def test_zero_tolerance_any_zero_desirability_zeroes_composite(data):
    # x1 has the strongest correlation, but its variance is above the
    # "acceptable" ceiling for a minimize-variance spec -> composite 0.
    df = data.copy()
    df["x1"] = df["x1"] * 10.0
    spec = {
        "cor_pearson": {"goal": "maximize", "low": 0.0, "high": 0.5},
        "variance": {"goal": "minimize", "low": 0.0, "high": 5.0},
    }
    step = StepSelectAuto(desirability=spec, outcome="y", top_n=1).prep(df)
    table = step.desirability_.set_index("variable")
    assert table.loc["x1", "d_cor_pearson"] == pytest.approx(1.0)
    assert table.loc["x1", "d_variance"] == 0.0
    assert table.loc["x1", "desirability"] == 0.0
    assert step.selected_features_ == ["x2"]


def test_zero_weight_score_cannot_veto(data):
    df = data.copy()
    df["x1"] = df["x1"] * 10.0
    spec = {
        "cor_pearson": {"goal": "maximize", "low": 0.0, "high": 0.5},
        "variance": {"goal": "minimize", "low": 0.0, "high": 5.0, "importance": 0.0},
    }
    step = StepSelectAuto(desirability=spec, outcome="y", top_n=1).prep(df)
    table = step.desirability_.set_index("variable")
    assert table.loc["x1", "d_variance"] == 0.0
    assert table.loc["x1", "desirability"] == pytest.approx(1.0)
    assert step.selected_features_ == ["x1"]


def test_target_goal_prefers_values_near_target(data):
    spec = {"cor_pearson": {"goal": "target", "low": 0.0, "target": 0.3, "high": 0.9}}
    step = StepSelectAuto(desirability=spec, outcome="y", top_n=1).prep(data)
    table = step.desirability_.set_index("variable")
    raw = compute_filter_scores(data, "y", ["cor_pearson"], columns=COLS)["cor_pearson"]
    for col in COLS:
        assert table.loc[col, "desirability"] == pytest.approx(
            _ramp(raw[col], "target", 0.0, 0.9, target=0.3), abs=1e-12
        )
    expected = (raw - 0.3).abs().idxmin()
    assert step.selected_features_ == [expected]


def test_default_bounds_use_observed_range_and_registry_direction(data):
    # aov_pval is a minimize score in the registry: with no goal the smallest
    # p-value maps to 1 and the largest to 0.
    step = StepSelectAuto(desirability={"aov_pval": {}}, outcome="y", top_n=1).prep(data)
    table = step.desirability_.set_index("variable")
    pmin = table["aov_pval"].idxmin()
    pmax = table["aov_pval"].idxmax()
    assert table.loc[pmin, "d_aov_pval"] == pytest.approx(1.0)
    assert table.loc[pmax, "d_aov_pval"] == pytest.approx(0.0)
    assert step.selected_features_ == [pmin]


def test_no_spec_keeps_legacy_selection(data):
    legacy = StepSelectAuto(scores=["corr", "variance"], outcome="y", top_n=3).prep(data)
    assert legacy.selected_features_ == list(legacy._blend.index[:3])
    detail = legacy.desirability_.set_index("variable")
    for col in COLS:
        assert detail.loc[col, "desirability"] == pytest.approx(legacy._blend[col], abs=1e-12)


def test_registry_names_accepted_in_scores(data):
    step = StepSelectAuto(scores=["cor_spearman", "gain_ratio"], outcome="y", top_n=2).prep(data)
    assert set(step.selected_features_) == {"x1", "x2"}
    with pytest.raises(ValueError, match="unknown score"):
        StepSelectAuto(scores=["bogus"])


def test_scores_and_desirability_are_unioned(data):
    step = StepSelectAuto(
        scores=["corr"], desirability={"cor_spearman": {"weight": 2}}, outcome="y"
    )
    assert step.scores == ["cor_spearman", "corr"]


@pytest.mark.parametrize(
    "spec, match",
    [
        ({"cor_pearson": {"goal": "up"}}, "goal"),
        ({"cor_pearson": {"low": 0.5, "high": 0.1}}, "low < high"),
        ({"cor_pearson": {"goal": "target", "low": 0, "high": 1}}, "requires 'target'"),
        ({"cor_pearson": {"goal": "target", "low": 0, "high": 1, "target": 2}}, "low < target"),
        ({"cor_pearson": {"exponent": 0}}, "exponent"),
        ({"cor_pearson": {"weight": -1}}, "weight"),
        ({"cor_pearson": {"weight": 0}}, "sum to a positive"),
        ({"cor_pearson": {"colour": 1}}, "unknown key"),
        ({"cor_pearson": {"exponent": 1, "scale": 2}}, "not both"),
        ({}, "non-empty"),
    ],
)
def test_invalid_specs_raise(spec, match):
    with pytest.raises(ValueError, match=match):
        StepSelectAuto(desirability=spec)


def test_front_door_desirability_through_recipe(data):
    spec = {
        "cor_pearson": {"goal": "maximize", "low": 0.1, "high": 0.7},
        "symmetrical_uncertainty": {"goal": "maximize", "low": 0.0, "high": 0.3},
    }
    rec = recipe(data, "y ~ .").step_predictor_desirability(desirability=spec, top_n=2)
    prepped = rec.prep(data)
    baked = prepped.bake(data)
    assert set(baked.columns) == {"y", "x1", "x2"}
    # Plural spelling and step_select_auto produce the same selection.
    other = recipe(data, "y ~ .").step_predictors_desirability(desirability=spec, top_n=2)
    assert set(other.prep(data).bake(data).columns) == {"y", "x1", "x2"}
