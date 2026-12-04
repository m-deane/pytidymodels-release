"""PFI at the original-predictor level for recipes with one-to-many steps.

Gap G1 (r_pkg_gap_review_2026-11-03/selection_importance.md): a factor that
``step_dummy`` expands must be scorable as one original predictor, the
outcome must never be reported as a feature, and a ``"derived"`` level must
roll dummy columns back to their parent through a mapping read from the
prepped recipe.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_sensitivity import sensitivity
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge
from py_workflows import workflow


def _factor_data(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.choice(["a", "b", "c"], n)
    x1 = rng.normal(size=n)
    effect = np.select([g == "a", g == "b"], [0.0, 3.0], -3.0)
    y = effect + 0.3 * x1 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "g": g})


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return _factor_data()


@pytest.fixture(scope="module")
def dummy_fit(data):
    rec = recipe(data, "y ~ x1 + g").step_dummy(["g"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow().add_recipe(rec).add_model(linear_reg()).fit(data)


def _pfi(fit, data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit.sensitivity(data, method="pfi", n_repeats=5, **kwargs)


def test_variables_g_resolves_to_dummy_family(dummy_fit, data):
    result = _pfi(dummy_fit, data, variables=["g"])
    scores = result.scores
    assert list(scores["feature"]) == ["g"]
    assert set(scores["baked_feature"].iloc[0].split(",")) == {"g_a", "g_b", "g_c"}
    assert scores["importance"].iloc[0] > 1.0


def test_default_rows_are_exactly_original_predictors(dummy_fit, data):
    scores = _pfi(dummy_fit, data).scores
    assert sorted(scores["feature"]) == ["g", "x1"]
    assert "y" not in set(scores["feature"])
    assert not any(str(f).startswith("g_") for f in scores["feature"])


def test_factor_that_drives_y_ranks_first(dummy_fit, data):
    scores = _pfi(dummy_fit, data).scores.sort_values("importance", ascending=False)
    assert scores["feature"].iloc[0] == "g"
    assert scores["importance"].iloc[0] > 5 * scores["importance"].iloc[1]


def test_original_level_permutes_raw_column_before_baking(dummy_fit, data):
    """Importance equals a hand-rolled raw shuffle of ``g`` followed by bake."""
    result = _pfi(dummy_fit, data, variables=["g"], random_state=7)
    assert result.metadata["feature_level"] == "original"

    from sklearn.metrics import r2_score

    # Each reported target draws from its own stream, keyed by its name.
    from py_sensitivity.engines.pfi import _TargetRngs

    rng = _TargetRngs(7).for_target("g")
    baseline = r2_score(data["y"], dummy_fit.predict(data)[".pred"])
    deltas = []
    for _ in range(5):
        idx = rng.permutation(len(data))
        shuffled = data.copy()
        shuffled["g"] = data["g"].to_numpy()[idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = dummy_fit.predict(shuffled)[".pred"]
        deltas.append(baseline - r2_score(data["y"], pred))
    assert result.scores["importance"].iloc[0] == pytest.approx(np.mean(deltas), rel=1e-6)


def test_derived_mode_rolls_dummies_into_parent(dummy_fit, data):
    result = _pfi(dummy_fit, data, feature_level="derived")
    scores = result.scores
    assert result.metadata["feature_level"] == "derived"
    assert sorted(scores["feature"]) == ["g", "x1"]
    g_row = scores.loc[scores["feature"] == "g"].iloc[0]
    assert set(g_row["baked_feature"].split(",")) == {"g_a", "g_b", "g_c"}
    assert scores.sort_values("importance", ascending=False)["feature"].iloc[0] == "g"


def test_derived_mode_without_rollup_reports_each_dummy_with_parent(dummy_fit, data):
    scores = _pfi(dummy_fit, data, feature_level="derived", rollup=False).scores
    assert set(scores["feature"]) == {"x1", "g_a", "g_b", "g_c"}
    parents = dict(zip(scores["feature"], scores["parent"]))
    assert parents == {"x1": "x1", "g_a": "g", "g_b": "g", "g_c": "g"}
    assert "y" not in set(scores["feature"])


def test_derived_rollup_sums_member_importances(dummy_fit, data):
    per_col = _pfi(dummy_fit, data, feature_level="derived", rollup=False).scores
    rolled = _pfi(dummy_fit, data, feature_level="derived").scores
    g_sum = per_col.loc[per_col["parent"] == "g", "importance"].sum()
    g_rolled = rolled.loc[rolled["feature"] == "g", "importance"].iloc[0]
    assert g_rolled == pytest.approx(g_sum, rel=1e-9)


def test_derived_mode_for_named_parent(dummy_fit, data):
    scores = _pfi(dummy_fit, data, variables=["g"], feature_level="derived").scores
    assert list(scores["feature"]) == ["g"]


def test_bridge_parent_map_comes_from_prepped_recipe(dummy_fit):
    bridge = PreprocessBridge(dummy_fit)
    mapping = bridge.derived_parent_map()
    assert mapping["g_a"] == ("g",)
    assert mapping["g_b"] == ("g",)
    assert mapping["g_c"] == ("g",)
    assert mapping["x1"] == ("x1",)
    assert "y" not in mapping
    assert bridge.outcome_names() == {"y"}


def test_mapping_does_not_rely_on_name_prefix():
    """``step_dummy`` on two factors whose names share a prefix."""
    rng = np.random.default_rng(3)
    n = 240
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "g": rng.choice(["p", "q"], n),
            "g_x": rng.choice(["m", "n", "o"], n),
        }
    )
    df["y"] = df["y"] + np.where(df["g_x"] == "o", 4.0, 0.0)
    rec = recipe(df, "y ~ g + g_x").step_dummy(["g", "g_x"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    mapping = PreprocessBridge(fit).derived_parent_map()
    assert mapping["g_x_o"] == ("g_x",)
    assert mapping["g_x_m"] == ("g_x",)
    assert mapping["g_p"] == ("g",)
    scores = _pfi(fit, df).scores.sort_values("importance", ascending=False)
    assert list(scores["feature"]) == ["g_x", "g"]


def test_outcome_is_not_a_default_feature(dummy_fit, data):
    """The outcome never appears in the default PFI variable list."""
    scores = _pfi(dummy_fit, data).scores
    assert "y" not in set(scores["feature"])


def test_invalid_feature_level_raises(dummy_fit, data):
    with pytest.raises(SensitivityError, match="feature_level"):
        _pfi(dummy_fit, data, feature_level="baked")


def test_functional_api_accepts_feature_level(dummy_fit, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sensitivity(dummy_fit, data, method="pfi", n_repeats=3, feature_level="derived")
    assert sorted(result.scores["feature"]) == ["g", "x1"]


def test_interaction_column_reacts_to_raw_shuffle():
    """A product column depends on both parents; original mode shuffles raw."""
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2.0 * df["x1"] * df["x2"] + rng.normal(scale=0.1, size=n)
    rec = recipe(df, "y ~ x1 + x2").step_interact([("x1", "x2")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    mapping = PreprocessBridge(fit).derived_parent_map()
    inter = [c for c in mapping if c not in ("x1", "x2")]
    assert inter, mapping
    assert all(set(mapping[c]) == {"x1", "x2"} for c in inter)
    scores = _pfi(fit, df).scores
    assert sorted(scores["feature"]) == ["x1", "x2"]
    assert (scores["importance"] > 0.5).all()
