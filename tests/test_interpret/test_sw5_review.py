"""SW5 checks for entry points that accept a fit.

The raw-path cases are written against the behaviour the review measured:
``explain_interactions`` and ``partial_effects`` used to refuse an ARIMA fit
with a different error than ``ShapEngine.explain``.

The classification cases lock signed binary SHAP and the logistic coefficient
shape. Before the fix, ``logistic_reg`` raised ``ValueError`` on ``coef_``
shape ``(1, n_features)``, and a binary tree was aggregated as mean absolute
SHAP with an additivity warning on every row.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")

from py_interpret.hybrid_shap import explain_hybrid
from py_interpret.partial_effects import partial_effects
from py_interpret.shap_engine import ShapEngine


class _MockSpec:
    def __init__(self, model_type, engine):
        self.model_type = model_type
        self.engine = engine


class _MockFit:
    """Only the attributes a real ModelFit carries."""

    def __init__(self, model_type="arima_reg", engine="statsmodels"):
        self.spec = _MockSpec(model_type, engine)
        self.fit_data = {"model": None}
        self.blueprint = None
        self.model_name = None
        self.model_group_name = None
        self.evaluation_data = {}


def test_explain_interactions_raw_path_uses_the_same_guard():
    fit = _MockFit()
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(NotImplementedError, match="raw-path"):
        ShapEngine.explain_interactions(fit, frame)


def test_partial_effects_raw_path_uses_the_same_guard():
    fit = _MockFit()
    with pytest.raises(NotImplementedError, match="raw-path"):
        partial_effects(fit)


def test_real_arima_partial_effects_and_interactions_name_the_model():
    from py_parsnip import arima_reg

    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "y": np.cumsum(rng.standard_normal(n)) + 50,
        }
    )
    fit = arima_reg().set_engine("auto_arima").fit(df, "y ~ date")

    with pytest.raises(NotImplementedError, match="arima_reg") as interactions:
        ShapEngine.explain_interactions(fit, df)
    assert "raw-path" in str(interactions.value)
    assert "method='pfi'" in str(interactions.value)

    with pytest.raises(NotImplementedError, match="arima_reg") as effects:
        partial_effects(fit)
    assert "raw-path" in str(effects.value)
    assert "engine='sensitivity'" in str(effects.value)


def _binary_frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 + 0.2 * x2 > 0).astype(int)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _additivity_error(shap_df):
    grouped = shap_df.groupby("observation_id")
    recon = grouped["shap_value"].sum() + grouped["base_value"].first()
    return float((recon - grouped["prediction"].first()).abs().max())


def test_logistic_explain_matches_the_decision_function():
    from py_parsnip import logistic_reg

    df = _binary_frame()
    fit = logistic_reg().fit(df, "y ~ x1 + x2")
    shap_df = ShapEngine.explain(fit, df, check_additivity=True)
    assert (shap_df["shap_value"] < 0).any()
    assert shap_df["prediction"].nunique() > 2
    assert _additivity_error(shap_df) < 1e-6


def test_binary_tree_keeps_the_positive_class_sign():
    from py_parsnip import decision_tree

    df = _binary_frame()
    fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, "y ~ x1 + x2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shap_df = ShapEngine.explain(fit, df, check_additivity=True)
    text = " ".join(str(item.message) for item in caught)
    assert "Multi-class" not in text
    assert "don't sum" not in text
    assert (shap_df["shap_value"] < 0).any()
    assert shap_df["prediction"].between(0, 1).all()
    assert _additivity_error(shap_df) < 1e-6


def test_multiclass_tree_stays_unsigned_without_an_additivity_warning_per_row():
    from py_parsnip import decision_tree

    rng = np.random.default_rng(1)
    n = 80
    df = pd.DataFrame(
        {
            "y": rng.integers(0, 3, size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, "y ~ x1 + x2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shap_df = ShapEngine.explain(fit, df, check_additivity=True)
    text = " ".join(str(item.message) for item in caught)
    assert "Multi-class" in text
    assert "don't sum" not in text
    assert (shap_df["shap_value"] >= -1e-12).all()


def test_native_pdp_and_sensitivity_engine_share_a_slope():
    """Native PDP is the average prediction. The sensitivity engine centres it.

    On a linear fit the slope of the two curves matches. The grids do not:
    native uses sklearn's 5th-95th percentile line, and py_sensitivity uses a
    quantile grid from the minimum to the maximum.
    """
    from py_parsnip import linear_reg

    rng = np.random.default_rng(0)
    n = 80
    x1 = rng.normal(size=n)
    x2 = 0.95 * x1 + 0.05 * rng.normal(size=n)
    y = 2.0 * x1 - 0.5 * x2 + rng.normal(scale=0.05, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    fit = linear_reg().fit(df, "y ~ x1 + x2")

    native = partial_effects(fit, feature="x1", grid_resolution=8)
    bridged = partial_effects(fit, feature="x1", grid_resolution=8, engine="sensitivity")

    assert list(native.columns) == ["feature", "x_grid", "y_effect", "method"]
    assert native["method"].iloc[0] == "pdp"
    assert bridged["method"].iloc[0] == "pdp_sensitivity"
    assert abs(float(native["y_effect"].mean())) > 0.05
    assert abs(float(bridged["y_effect"].mean())) < 1e-8
    assert not np.allclose(np.sort(native["x_grid"]), np.sort(bridged["x_grid"]))
    slope_native = float(np.polyfit(native["x_grid"], native["y_effect"], 1)[0])
    slope_bridged = float(np.polyfit(bridged["x_grid"], bridged["y_effect"], 1)[0])
    assert slope_native == pytest.approx(slope_bridged, rel=1e-5, abs=1e-5)
    codes = {item["code"] for item in native.attrs["caveats"]}
    assert "correlated_features" in codes
    assert "small_sample" in codes


def test_partial_effects_rejects_an_unknown_engine():
    from py_parsnip import linear_reg

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"y": rng.normal(size=20), "x1": rng.normal(size=20)})
    fit = linear_reg().fit(df, "y ~ x1")
    with pytest.raises(ValueError, match="engine"):
        partial_effects(fit, engine="kernel")


def test_explain_hybrid_rejects_a_shorter_frame():
    from tests.test_interpret.test_hybrid_shap import MockHybridFit

    fit = MockHybridFit(n=20, n_features=2)
    short = fit.fit_data["X_boost_train"].iloc[:5].copy()
    with pytest.raises(ValueError, match="training matrix"):
        explain_hybrid(fit, data=short)


def test_explain_hybrid_rejects_values_that_differ_from_training():
    from tests.test_interpret.test_hybrid_shap import MockHybridFit

    fit = MockHybridFit(n=20, n_features=2)
    altered = fit.fit_data["X_boost_train"].copy()
    altered["x1"] = altered["x1"] + 10
    with pytest.raises(ValueError, match="x1"):
        explain_hybrid(fit, data=altered)


def test_explain_hybrid_accepts_the_training_matrix():
    from tests.test_interpret.test_hybrid_shap import MockHybridFit

    fit = MockHybridFit(n=20, n_features=2)
    training = fit.fit_data["X_boost_train"]
    result = explain_hybrid(fit, data=training)
    assert result["observation_id"].nunique() == 20
    assert result.attrs["row_source"] == "training_matrix"
