"""
Tests for the improved NotImplementedError raised when SHAP is requested for
raw-path time-series engines.

The error must:
- Be a NotImplementedError (not a generic Exception)
- Contain the model_type in the message
- Point to py_sensitivity / PFI / PDP / ALE as alternatives
- Include a code example the user can copy

Regression note (H-F1 dead-guard bug): the guard in ShapEngine.explain() used
to read `getattr(fit, "engine", None)`, but a real `ModelFit` (see
py_parsnip/model_spec.py) never sets an `.engine` attribute — only
`spec, fit_data, blueprint, fit_time, evaluation_data, model_name,
model_group_name`. That made the guard permanently dead: it fell through to
the standard forge()-based SHAP path for every raw-path TS engine and crashed
with a confusing `AttributeError: 'dict' object has no attribute 'roles'`
instead of this documented `NotImplementedError`. The previous version of
this test file never caught that because its `_MockFit` set `self.engine =
_MockEngine()` directly — an attribute real fits don't have — so it exercised
the mock's shortcut rather than the actual detection path. The mocks below
now carry only the attributes a real `ModelFit` has (`spec` + `spec.engine`
naming an engine genuinely registered in `ENGINE_REGISTRY`), so the guard is
exercised through the same `py_sensitivity.ts_utils.is_time_series_fit()`
registry lookup production code uses. `test_real_arima_fit_raises_not_implemented_error`
additionally fits and explains a real `arima_reg` model end-to-end (the exact
repro from the bug report) so a regression can never hide behind a mock again.
"""

import pytest
import pandas as pd
import numpy as np

# ShapEngine.explain() checks `import shap` before any other logic (including
# the raw-path TS-engine guard this file tests), so every test here needs
# shap installed just to reach the code path under test.
pytest.importorskip("shap")

from py_interpret.shap_engine import ShapEngine

# ---------------------------------------------------------------------------
# Helpers — minimal mock objects to trigger the raw-path guard
#
# `spec.engine` must name an engine actually registered in ENGINE_REGISTRY
# for that model_type (checked via `py_sensitivity.ts_utils.is_time_series_fit`,
# which looks the engine up from the registry — it does NOT read a `.engine`
# attribute off `fit`, since real ModelFit objects never have one).
# ---------------------------------------------------------------------------

_REAL_TS_ENGINE_BY_MODEL_TYPE = {
    "arima_reg": "statsmodels",
    "prophet_reg": "prophet",
    "exp_smoothing": "statsmodels",
    "tbats_reg": "statsforecast",
    "theta_reg": "statsforecast",
    "croston_reg": "statsforecast",
    "neural_prophet_reg": "neuralprophet",
    "stl_reg": "statsmodels",
    "auto_ces": "statsforecast",
    "auto_theta": "statsforecast",
}


class _MockSpec:
    def __init__(self, model_type="arima_reg"):
        self.model_type = model_type
        self.engine = _REAL_TS_ENGINE_BY_MODEL_TYPE.get(model_type, "statsmodels")


class _MockFit:
    """Mimics the real ModelFit's attribute surface only — no `.engine`."""

    def __init__(self, model_type="arima_reg"):
        self.spec = _MockSpec(model_type=model_type)
        self.fit_data = {"model": None}
        self.blueprint = None
        self.model_name = None
        self.model_group_name = None
        self.evaluation_data = {}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_ts_engine_raises_not_implemented_error():
    """SHAP on a raw-path TS engine must raise NotImplementedError."""
    fit = _MockFit("arima_reg")
    with pytest.raises(NotImplementedError):
        ShapEngine.explain(fit, pd.DataFrame({"x": [1, 2, 3]}))


def test_real_arima_fit_raises_not_implemented_error():
    """
    End-to-end regression test for the H-F1 dead-guard bug: a genuine
    ModelFit (not a mock) for a raw-path TS engine must raise the documented
    NotImplementedError from fit.explain()/fit.explain_plot(), not crash with
    AttributeError: 'dict' object has no attribute 'roles' deep inside
    forge()'s _validate_factor_levels().
    """
    from py_parsnip import arima_reg

    rng = np.random.default_rng(0)
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = np.cumsum(rng.standard_normal(n)) + 50
    df = pd.DataFrame({"date": dates, "y": y})

    fit = arima_reg().set_engine("auto_arima").fit(df, "y ~ date")

    with pytest.raises(NotImplementedError, match="arima_reg"):
        fit.explain(df)

    with pytest.raises(NotImplementedError, match="arima_reg"):
        fit.explain_plot(df)


def test_real_arima_workflow_fit_raises_not_implemented_error():
    """WorkflowFit.explain() must forward to the same NotImplementedError, not AttributeError."""
    from py_parsnip import arima_reg
    from py_workflows import Workflow

    rng = np.random.default_rng(1)
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = np.cumsum(rng.standard_normal(n)) + 50
    df = pd.DataFrame({"date": dates, "y": y})

    wflow = Workflow().add_formula("y ~ date").add_model(arima_reg().set_engine("auto_arima"))
    wflow_fit = wflow.fit(df)

    with pytest.raises(NotImplementedError, match="arima_reg"):
        wflow_fit.explain(df)


@pytest.mark.parametrize(
    "model_type",
    [
        "arima_reg",
        "prophet_reg",
        "exp_smoothing",
        "tbats_reg",
        "theta_reg",
        "croston_reg",
        "neural_prophet_reg",
        "stl_reg",
        "auto_ces",
        "auto_theta",
    ],
)
def test_ts_engine_error_contains_model_type(model_type):
    """Error message must include the specific model_type so users can self-diagnose."""
    fit = _MockFit(model_type)
    with pytest.raises(NotImplementedError, match=model_type):
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0, 3.0]}))


def test_ts_engine_error_points_to_sensitivity():
    """Error message must mention py_sensitivity or 'sensitivity'."""
    fit = _MockFit("arima_reg")
    with pytest.raises(NotImplementedError) as exc_info:
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0]}))
    msg = str(exc_info.value)
    assert "sensitivity" in msg.lower(), (
        "Error must mention py_sensitivity as an alternative. Got:\n" + msg
    )


def test_ts_engine_error_mentions_pfi():
    """Error message must include PFI as the primary TS-compatible alternative."""
    fit = _MockFit("arima_reg")
    with pytest.raises(NotImplementedError) as exc_info:
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0]}))
    msg = str(exc_info.value)
    assert "pfi" in msg.lower(), (
        "Error must mention PFI (permutation feature importance). Got:\n" + msg
    )


def test_ts_engine_error_mentions_pdp():
    """Error message must also mention PDP as an alternative."""
    fit = _MockFit("prophet_reg")
    with pytest.raises(NotImplementedError) as exc_info:
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0]}))
    msg = str(exc_info.value)
    assert "pdp" in msg.lower(), "Error must mention PDP. Got:\n" + msg


def test_ts_engine_error_contains_code_example():
    """Error must contain a runnable code snippet referencing method='pfi'."""
    fit = _MockFit("arima_reg")
    with pytest.raises(NotImplementedError) as exc_info:
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0]}))
    msg = str(exc_info.value)
    assert "method='pfi'" in msg, (
        "Error must include a copy-paste code snippet with method='pfi'. Got:\n" + msg
    )


def test_non_ts_engine_does_not_raise_notimplemented():
    """A standard (non-raw-path) engine must NOT be rejected by the TS guard."""

    # spec.engine="statsmodels" for model_type="linear_reg" is a real registry
    # entry (py_parsnip/engines/statsmodels_linear_reg.py) whose engine class
    # has no fit_raw → must NOT trigger the raw-path guard.
    class _StdFit:
        spec = _MockSpec("linear_reg")
        fit_data = {"model": None}
        blueprint = None
        model_name = None
        model_group_name = None
        evaluation_data = {}

    fit = _StdFit()
    # Must not raise NotImplementedError for the raw-path guard specifically.
    # It may raise another error because the mock has no real model, but that
    # error should not be the TS-engine guard.
    try:
        ShapEngine.explain(fit, pd.DataFrame({"x": [1.0, 2.0]}))
    except NotImplementedError as e:
        msg = str(e)
        # Only the PyMC guard or some other path may fire — NOT the TS guard
        assert "raw-path" not in msg and "fit_raw" not in msg, (
            "Non-TS engine should not be rejected by the raw-path guard. Got:\n" + msg
        )
    except Exception:
        # Any other exception is fine — we only care the TS guard doesn't fire
        pass
