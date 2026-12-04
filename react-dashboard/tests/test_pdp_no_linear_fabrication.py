"""Regression tests for F1: the PDP/ALE endpoint must not fabricate a
linear-coefficient line for arbitrary (incl. non-linear) models.

Fail-before: for ANY model with a coefficient row, results.py synthesised a
straight line ``intercept + coef * x`` and returned it as the partial-dependence
curve — even for trees/boosting/SVM, where that is meaningless.
Pass-after: the coefficient line is gated to linear models (linear_reg/glm/
poisson_reg) and flagged approximation=True / method='linear_from_coefficients';
non-linear models with no real PDP get a 404.
"""

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.results as results_mod
from api.routes.results import _is_linear_model, get_pdp_data, PDPResponse


class _FakeSpec:
    def __init__(self, model_type):
        self.model_type = model_type


class _FakeFit:
    def __init__(self, model_type, train=None):
        self.spec = _FakeSpec(model_type)
        if train is not None:
            self._raw_training_data = train


def _train_frame():
    import pandas as pd

    return pd.DataFrame({"x1": [float(i) for i in range(10, 60)]})


class TestIsLinearModel:
    def test_spec_linear_reg_is_linear(self):
        assert _is_linear_model("wf1", {"wf1": _FakeFit("linear_reg")}) is True

    def test_spec_glm_is_linear(self):
        assert _is_linear_model("wf1", {"wf1": _FakeFit("glm")}) is True

    def test_spec_boost_tree_is_not_linear(self):
        assert _is_linear_model("wf1", {"wf1": _FakeFit("boost_tree")}) is False

    def test_spec_rand_forest_is_not_linear(self):
        assert _is_linear_model("wf1", {"wf1": _FakeFit("rand_forest")}) is False

    def test_name_fallback_linear(self):
        assert _is_linear_model("recipe_0_linear_reg", None) is True

    def test_name_fallback_nonlinear(self):
        assert _is_linear_model("recipe_0_boost_tree", None) is False


def _patch_loaders(monkeypatch, results, fitted_wfs=None, test_data=None):
    monkeypatch.setattr(results_mod, "_load_results", lambda job_id: results)
    monkeypatch.setattr(results_mod, "_load_fitted_workflows", lambda job_id: fitted_wfs)
    monkeypatch.setattr(results_mod, "_load_test_data", lambda job_id: test_data)


def test_nonlinear_model_coef_does_not_fabricate_pdp(monkeypatch):
    """A non-linear model with a coefficient row but no real PDP -> 404,
    NOT a fabricated linear line."""
    results = {
        "outputs": [],
        "coefficients": [
            {"model_id": "boost_wf", "term": "x1", "estimate": 2.5},
            {"model_id": "boost_wf", "term": "(Intercept)", "estimate": 1.0},
        ],
    }
    # No fitted pkl/test data; model id signals a tree model -> not linear.
    _patch_loaders(monkeypatch, results, fitted_wfs={"boost_wf": _FakeFit("boost_tree")})

    with pytest.raises(HTTPException) as exc:
        get_pdp_data(job_id="j", model_id="boost_wf", variable="x1")
    assert exc.value.status_code == 404


def test_linear_model_coef_is_flagged_approximation(monkeypatch):
    """A linear model coefficient line IS allowed but must be flagged as an
    approximation with method='linear_from_coefficients'."""
    results = {
        "outputs": [],
        "coefficients": [
            {"model_id": "lin_wf", "term": "x1", "estimate": 2.5},
            {"model_id": "lin_wf", "term": "(Intercept)", "estimate": 1.0},
        ],
    }
    _patch_loaders(
        monkeypatch, results, fitted_wfs={"lin_wf": _FakeFit("linear_reg", _train_frame())}
    )

    resp = get_pdp_data(job_id="j", model_id="lin_wf", variable="x1")
    assert isinstance(resp, PDPResponse)
    assert resp.approximation is True
    assert resp.method == "linear_from_coefficients"
    assert len(resp.x_values) == len(resp.y_values) > 0


def test_linear_model_ale_flagged_approximation(monkeypatch):
    results = {
        "outputs": [],
        "coefficients": [
            {"model_id": "recipe_0_glm", "term": "x1", "estimate": 3.0},
            {"model_id": "recipe_0_glm", "term": "(Intercept)", "estimate": 0.0},
        ],
    }
    _patch_loaders(
        monkeypatch, results, fitted_wfs={"recipe_0_glm": _FakeFit("glm", _train_frame())}
    )

    resp = get_pdp_data(job_id="j", model_id="recipe_0_glm", variable="x1", plot_type="ALE")
    assert resp.approximation is True
    assert resp.method == "linear_from_coefficients"
