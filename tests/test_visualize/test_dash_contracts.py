"""Dashboard contract: yardstick metric names, coefficient layouts, public fit accessors.

These tests fail on the pre-item-9 dashboard:
- R² was keyed ``rsq`` and reimplemented locally.
- PyMC ``term`` / ``estimate`` frames were dropped.
- Fitted models were read from ``group_fits`` and ``results``.
"""

import inspect

import numpy as np
import pandas as pd
import pytest

import py_visualize.dash.utils.metrics as dash_metrics

from py_visualize.dash.utils.contracts import (
    canonical_metric_name,
    normalize_coefficient_frame,
    normalize_metric_frame,
)
from py_visualize.dash.utils.fitted_access import retrieve_fitted_model
from py_visualize.dash.utils.data_processing import aggregate_coefficients_by_workflow
from py_visualize.dash.utils.formula_parsing import extract_variables_from_coefficients
from py_visualize.dash.utils.metrics import (
    AVAILABLE_METRICS,
    calculate_metric,
    calculate_r_squared,
)
from py_workflows import NestedWorkflowFit
from py_workflowsets import WorkflowSetNestedResults, WorkflowSetResults
from py_yardstick.metrics import r_squared


def test_r_squared_is_the_yardstick_metric_key():
    source = inspect.getsource(dash_metrics)
    assert "rsq" not in source
    assert "r_squared" in AVAILABLE_METRICS
    assert "rsq" not in AVAILABLE_METRICS
    assert AVAILABLE_METRICS["r_squared"]["lower_is_better"] is False


def test_r_squared_matches_yardstick_and_accepts_legacy_alias():
    actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    fitted = np.array([1.1, 2.2, 2.9, 4.1, 4.8])
    expected = float(r_squared(pd.Series(actuals), pd.Series(fitted))["value"].iloc[0])
    assert calculate_r_squared(actuals, fitted) == pytest.approx(expected)
    assert calculate_metric(actuals, fitted, "r_squared") == pytest.approx(expected)
    assert calculate_metric(actuals, fitted, "rsq") == pytest.approx(expected)
    assert canonical_metric_name("rsq") == "r_squared"


def test_metric_frame_rewrites_legacy_r_squared_key():
    frame = pd.DataFrame({"metric": ["rmse", "rsq", "r2"], "value": [1.0, 0.9, 0.8]})
    out = normalize_metric_frame(frame)
    assert list(out["metric"]) == ["rmse", "r_squared", "r_squared"]
    assert list(frame["metric"]) == ["rmse", "rsq", "r2"]


def test_coefficient_frame_accepts_pymc_term_estimate():
    pymc = pd.DataFrame(
        {
            "term": ["(Intercept)", "price"],
            "estimate": [1.0, 2.5],
            "std_error": [0.1, 0.2],
            "model": ["wf", "wf"],
        }
    )
    normalized = normalize_coefficient_frame(pymc)
    assert list(normalized["variable"]) == ["(Intercept)", "price"]
    assert list(normalized["coefficient"]) == [1.0, 2.5]
    assert "term" in normalized.columns
    variables = extract_variables_from_coefficients(pymc, "wf")
    assert variables == ["price"]
    grouped = pymc.copy()
    grouped["wflow_id"] = "wf1"
    aggregated = aggregate_coefficients_by_workflow(grouped)
    assert set(aggregated["variable"]) == {"(Intercept)", "price"}
    assert set(aggregated["coefficient"]) == {1.0, 2.5}


def test_coefficient_frame_keeps_sklearn_layout():
    sklearn = pd.DataFrame(
        {
            "variable": ["x1"],
            "coefficient": [3.0],
            "model": ["wf"],
        }
    )
    out = normalize_coefficient_frame(sklearn)
    assert list(out["variable"]) == ["x1"]
    assert list(out["coefficient"]) == [3.0]


def test_mixed_coefficient_rows_fill_missing_sklearn_columns():
    mixed = pd.DataFrame(
        {
            "variable": ["x1", np.nan],
            "coefficient": [1.5, np.nan],
            "term": ["x1", "x2"],
            "estimate": [1.5, -0.4],
            "model": ["wf", "wf"],
        }
    )
    out = normalize_coefficient_frame(mixed)
    assert list(out["variable"]) == ["x1", "x2"]
    assert list(out["coefficient"]) == [1.5, -0.4]


class _Poison:
    """Private shapes that the old dashboard read, plus the public accessors."""

    def __init__(self):
        self.group_fits = {"A": "PRIVATE_GROUP"}
        self.nested_fits = {"A": "PRIVATE_NESTED"}
        self.results = [
            {
                "wflow_id": "wf",
                "nested_fit": self,
                "workflow_fit": "PRIVATE_WF",
            }
        ]
        self.workflows = {"wf": "PRIVATE_WF"}
        self.group_calls = []

    def extract_workflow(self, wflow_id):
        return "EXTRACT"

    def get_fit(self, wflow_id):
        assert wflow_id == "wf"
        return self

    @property
    def group_names(self):
        return ["A", "B"]

    def get_group_fit(self, group):
        self.group_calls.append(group)
        return f"PUBLIC-{group}"


class _PrivateOnly:
    def __init__(self):
        self.group_fits = {"A": "PRIVATE_GROUP"}
        self.results = [{"wflow_id": "wf", "workflow_fit": "PRIVATE_WF"}]
        self.workflows = {"wf": "PRIVATE_WF"}

    def extract_workflow(self, wflow_id):
        return "EXTRACT"


def test_retrieve_fitted_model_uses_public_accessors_not_private_shapes():
    results = _Poison()
    assert retrieve_fitted_model(results, "wf | A | linear") == "PUBLIC-A"
    assert results.group_calls == ["A"]
    assert retrieve_fitted_model(results, "wf | linear") is results
    assert retrieve_fitted_model(results, "wf | missing | linear") is None
    assert results.group_calls == ["A"]


def test_retrieve_fitted_model_ignores_private_results_when_accessor_missing():
    assert retrieve_fitted_model(_PrivateOnly(), "wf | linear") is None
    assert retrieve_fitted_model(_PrivateOnly(), "wf | A | linear") is None
    assert retrieve_fitted_model(None, "wf | linear") is None


def test_retrieve_fitted_model_resolves_stringified_group_names():
    class _IntGroups:
        @property
        def group_names(self):
            return [1, 2]

        def get_fit(self, wflow_id):
            return self

        def get_group_fit(self, group):
            return ("group", group)

    assert retrieve_fitted_model(_IntGroups(), "wf | 1 | linear") == ("group", 1)


def test_w4a_public_accessors_exist_on_library_types():
    """The dashboard calls these. They land with W4-A; this fails until that rebase."""
    missing = []
    if not isinstance(getattr(NestedWorkflowFit, "group_names", None), property):
        missing.append("NestedWorkflowFit.group_names")
    if not callable(getattr(NestedWorkflowFit, "get_group_fit", None)):
        missing.append("NestedWorkflowFit.get_group_fit")
    if not callable(getattr(WorkflowSetResults, "get_fit", None)):
        missing.append("WorkflowSetResults.get_fit")
    if not callable(getattr(WorkflowSetNestedResults, "get_fit", None)):
        missing.append("WorkflowSetNestedResults.get_fit")
    if missing:
        pytest.fail("Rebase onto W4-A before the final gate. Missing: " + ", ".join(missing))
