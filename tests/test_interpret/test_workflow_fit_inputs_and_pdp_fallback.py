"""
Regression tests for issue #551.

- ``partial_effects`` accepts a ``WorkflowFit`` (formula and recipe workflows) and returns
  what the wrapped parsnip fit returns.
- ``is_hybrid_fit`` / ``explain_hybrid`` see through a ``WorkflowFit``; an object that is
  not a fit raises ``TypeError``, not ``AttributeError``.
- The PDP fallback works for fits whose design matrix keeps an ``Intercept`` column
  (xgboost ``boost_tree``) and for fits whose model is not a scikit-learn estimator
  (statsmodels ``linear_reg``). It raises instead of returning an empty frame.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_interpret import explain_hybrid, is_hybrid_fit, partial_effects
from py_parsnip import arima_boost, boost_tree, gen_additive_mod, linear_reg
from py_recipes import recipe
from py_workflows import workflow

pytest.importorskip("pygam")
pytest.importorskip("xgboost")

COLUMNS = ["feature", "x_grid", "y_effect", "method"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.uniform(0, 6, 200), "z": rng.normal(size=200)})
    df["y"] = np.sin(df["x"]) + 0.5 * df["z"] + rng.normal(0, 0.1, 200)
    return df


@pytest.fixture(scope="module")
def ts_data():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=120, freq="D"), "x": rng.normal(size=120)}
    )
    df["y"] = np.arange(120) * 0.1 + df["x"] + rng.normal(0, 0.1, 120)
    return df


def _no_user_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert messages == [], messages
    return result


def _brute_pdp(fit, data, feature, grid):
    """Mean prediction over the training rows with ``feature`` held at each grid value."""
    out = []
    for value in grid:
        frame = data.copy()
        frame[feature] = value
        out.append(fit.predict(frame)[".pred"].mean())
    return np.array(out)


# ---------------------------------------------------------------------------
# 1. partial_effects on a WorkflowFit
# ---------------------------------------------------------------------------


def test_partial_effects_formula_workflow_fit_matches_parsnip_fit(data):
    wf_fit = workflow().add_formula("y ~ x + z").add_model(gen_additive_mod()).fit(data)

    from_workflow = partial_effects(wf_fit, feature="x")
    from_parsnip = partial_effects(wf_fit.extract_fit_parsnip(), feature="x")

    assert list(from_workflow.columns) == COLUMNS
    assert len(from_workflow) == 50
    assert (from_workflow["method"] == "gam_smooth").all()
    pd.testing.assert_frame_equal(from_workflow, from_parsnip)


def test_partial_effects_formula_workflow_fit_all_features(data):
    wf_fit = workflow().add_formula("y ~ x + z").add_model(gen_additive_mod()).fit(data)

    result = partial_effects(wf_fit)

    assert set(result["feature"]) == {"x", "z"}
    pd.testing.assert_frame_equal(result, partial_effects(wf_fit.extract_fit_parsnip()))


def test_partial_effects_formula_workflow_fit_pdp_matches_parsnip_fit(data):
    wf_fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)

    from_workflow = partial_effects(wf_fit, feature="x")

    assert len(from_workflow) > 0
    assert (from_workflow["method"] == "pdp").all()
    pd.testing.assert_frame_equal(
        from_workflow, partial_effects(wf_fit.extract_fit_parsnip(), feature="x")
    )


def test_partial_effects_recipe_workflow_fit_uses_baked_features(data):
    rec = recipe(data, "y ~ x + z").step_normalize()
    wf_fit = workflow().add_recipe(rec).add_model(gen_additive_mod()).fit(data)

    result = partial_effects(wf_fit, feature="x")

    pd.testing.assert_frame_equal(
        result, partial_effects(wf_fit.extract_fit_parsnip(), feature="x")
    )
    # The grid is on the scale the model was fitted on: the normalised x, not raw x in [0, 6].
    baked_x = wf_fit.pre.bake(data)["x"]
    assert result["x_grid"].min() == pytest.approx(baked_x.min())
    assert result["x_grid"].max() == pytest.approx(baked_x.max())
    assert result["x_grid"].min() < 0


def test_partial_effects_rejects_non_fit_object():
    with pytest.raises(ValueError, match="ModelFit or WorkflowFit"):
        partial_effects("not a fit")


# ---------------------------------------------------------------------------
# 2. hybrid helpers on a WorkflowFit
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hybrid_workflow_fit(ts_data):
    spec = arima_boost(non_seasonal_ar=1, trees=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow().add_formula("y ~ x + date").add_model(spec).fit(ts_data)


def test_is_hybrid_fit_true_for_workflow_fit_wrapping_hybrid(hybrid_workflow_fit):
    assert is_hybrid_fit(hybrid_workflow_fit.extract_fit_parsnip()) is True
    assert is_hybrid_fit(hybrid_workflow_fit) is True


def test_is_hybrid_fit_false_for_workflow_fit_wrapping_plain_model(data):
    wf_fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)
    assert is_hybrid_fit(wf_fit) is False
    assert is_hybrid_fit("not a fit") is False


def test_explain_hybrid_workflow_fit_matches_parsnip_fit(hybrid_workflow_fit):
    from_workflow = explain_hybrid(hybrid_workflow_fit)
    from_parsnip = explain_hybrid(hybrid_workflow_fit.extract_fit_parsnip())

    assert len(from_workflow) > 0
    assert {"booster", "trend"} <= set(from_workflow["component"])
    pd.testing.assert_frame_equal(from_workflow, from_parsnip)


def test_explain_hybrid_non_hybrid_workflow_fit_raises_value_error(data):
    wf_fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)
    with pytest.raises(ValueError, match="not a hybrid"):
        explain_hybrid(wf_fit)


def test_explain_hybrid_non_fit_object_raises_type_error():
    with pytest.raises(TypeError, match="ModelFit or WorkflowFit"):
        explain_hybrid("not a fit")


# ---------------------------------------------------------------------------
# 3. PDP fallback on non-GAM ModelFits
# ---------------------------------------------------------------------------


def test_pdp_fallback_xgboost_boost_tree(data):
    fit = boost_tree(trees=20).set_engine("xgboost").fit(data, "y ~ x + z")

    result = _no_user_warnings(lambda: partial_effects(fit, feature="x", grid_resolution=10))

    assert list(result.columns) == COLUMNS
    assert len(result) == 10
    assert (result["method"] == "pdp").all()
    expected = _brute_pdp(fit, data, "x", result["x_grid"].to_numpy())
    np.testing.assert_allclose(result["y_effect"].to_numpy(), expected, rtol=1e-5)


def test_pdp_fallback_xgboost_all_features_excludes_intercept(data):
    fit = boost_tree(trees=20).set_engine("xgboost").fit(data, "y ~ x + z")

    result = _no_user_warnings(lambda: partial_effects(fit, grid_resolution=10))

    assert set(result["feature"]) == {"x", "z"}


def test_pdp_fallback_statsmodels_linear_reg(data):
    fit = linear_reg().set_engine("statsmodels").fit(data, "y ~ x + z")

    result = _no_user_warnings(lambda: partial_effects(fit, feature="x", grid_resolution=10))

    assert len(result) == 10
    assert (result["method"] == "pdp").all()
    grid = result["x_grid"].to_numpy()
    assert data["x"].min() <= grid.min() < grid.max() <= data["x"].max()
    np.testing.assert_allclose(
        result["y_effect"].to_numpy(), _brute_pdp(fit, data, "x", grid), rtol=1e-8
    )
    # A linear model's partial dependence is a straight line with the fitted slope.
    slope = float(fit.fit_data["model"].params["x"])
    np.testing.assert_allclose(np.diff(result["y_effect"]) / np.diff(grid), slope, rtol=1e-8)


def test_pdp_fallback_statsmodels_workflow_fit(data):
    spec = linear_reg().set_engine("statsmodels")
    wf_fit = workflow().add_formula("y ~ x + z").add_model(spec).fit(data)

    result = _no_user_warnings(lambda: partial_effects(wf_fit))

    assert set(result["feature"]) == {"x", "z"}
    pd.testing.assert_frame_equal(result, partial_effects(wf_fit.extract_fit_parsnip()))


def test_pdp_fallback_raises_when_nothing_can_be_computed(data):
    fit = linear_reg().set_engine("statsmodels").fit(data, "y ~ x + z")
    fit.fit_data["model"] = object()  # a fitted object with no predict()

    with pytest.raises(ValueError, match="no predict"):
        partial_effects(fit, feature="x")
