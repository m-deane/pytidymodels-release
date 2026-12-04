"""Regression test: _compute_pdp_from_model must not fabricate a curve point
(carry forward the previous point's y-value, or hardcode 0.0 for the first
point) when a single grid-point predict() call fails -- it must drop that
point instead, and the failure must never be silently laundered into a
PDPResponse(approximation=False) via get_pdp_data.

Fail-before: the ``except Exception:`` handler in the grid loop did
``pdp_values[i] = pdp_values[i - 1]`` (or ``0.0`` for i == 0), so the returned
x_values/y_values arrays always had length n_grid with no record that one
point was fabricated, and get_pdp_data wrapped that in
PDPResponse(approximation=False, method="model_pdp").
Pass-after: a failed grid point is dropped from the returned arrays (never
copied/hardcoded), the drop count is reported via "failed_points", and (when
every point fails) the function returns None instead of an all-fabricated
curve.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.results as results_mod
from api.routes.results import PDPResponse, _compute_pdp_from_model, get_pdp_data


class _FlakyPredictFit:
    """Fake fitted workflow whose .predict() raises on exactly one call."""

    def __init__(self, fail_on_call: int):
        self.fail_on_call = fail_on_call
        self.calls = 0

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated prediction failure")
        return pd.DataFrame({".pred": 2.0 * data["x1"].values})


class _AlwaysFailFit:
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("simulated total prediction failure")


def _make_test_data(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x1": rng.uniform(0, 10, size=n), "y": rng.uniform(0, 1, size=n)})


def test_failed_grid_point_is_dropped_not_fabricated():
    test_data = _make_test_data()
    n_grid = 30
    wf_fit = _FlakyPredictFit(fail_on_call=15)  # fails on grid index 14 (the 15th call)

    result = _compute_pdp_from_model(wf_fit, test_data, "x1", n_grid=n_grid)

    assert result is not None
    assert wf_fit.calls == n_grid  # the loop still visits every grid point

    # Exactly one point was dropped -- the arrays are shorter, not padded with
    # a copied/fabricated value.
    assert len(result["x_values"]) == n_grid - 1
    assert len(result["y_values"]) == n_grid - 1
    assert result["failed_points"] == 1

    # Every surviving point is a genuine 2*x prediction -- no duplicated
    # adjacent y-values from the old "carry forward previous point" bug.
    for x, y in zip(result["x_values"], result["y_values"]):
        assert y == pytest.approx(2.0 * x, rel=1e-6)
    assert len(set(result["y_values"])) == len(result["y_values"])


def test_first_grid_point_failure_not_hardcoded_zero():
    """The old code special-cased i == 0 to hardcode 0.0 -- confirm that's gone."""
    test_data = _make_test_data()
    wf_fit = _FlakyPredictFit(fail_on_call=1)  # fails on the very first grid point

    result = _compute_pdp_from_model(wf_fit, test_data, "x1", n_grid=30)

    assert result is not None
    assert result["failed_points"] == 1
    assert len(result["x_values"]) == 29
    assert len(result["y_values"]) == 29
    # No fabricated 0.0 sitting in the output in place of a genuine prediction.
    assert 0.0 not in result["y_values"]
    for x, y in zip(result["x_values"], result["y_values"]):
        assert y == pytest.approx(2.0 * x, rel=1e-6)


def test_all_grid_points_failing_returns_none():
    """When nothing genuine can be computed, return None -- not an
    all-fabricated curve."""
    test_data = _make_test_data()
    result = _compute_pdp_from_model(_AlwaysFailFit(), test_data, "x1", n_grid=30)
    assert result is None


def _patch_loaders(monkeypatch, results, fitted_wfs=None, test_data=None):
    monkeypatch.setattr(results_mod, "_load_results", lambda job_id: results)
    monkeypatch.setattr(results_mod, "_load_fitted_workflows", lambda job_id: fitted_wfs)
    monkeypatch.setattr(results_mod, "_load_test_data", lambda job_id: test_data)


def test_get_pdp_data_reports_only_genuine_points(monkeypatch):
    """End-to-end: a mid-curve prediction failure must shrink the response
    arrays rather than silently duplicating a neighbouring value, even though
    the endpoint still reports approximation=False for the (now-honest)
    model_pdp curve."""
    test_data = _make_test_data()
    wf_fit = _FlakyPredictFit(fail_on_call=15)
    results = {"outputs": [], "coefficients": []}
    _patch_loaders(monkeypatch, results, fitted_wfs={"wf1": wf_fit}, test_data=test_data)

    resp = get_pdp_data(job_id="j", model_id="wf1", variable="x1")

    assert isinstance(resp, PDPResponse)
    assert resp.method == "model_pdp"
    assert resp.approximation is False
    assert len(resp.x_values) == len(resp.y_values) == 29
    for x, y in zip(resp.x_values, resp.y_values):
        assert y == pytest.approx(2.0 * x, rel=1e-6)
    assert len(set(resp.y_values)) == len(resp.y_values)
