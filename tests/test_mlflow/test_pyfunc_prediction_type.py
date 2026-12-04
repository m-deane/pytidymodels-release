"""
Regression tests for M-1 (ultra review 2026-06-10, report 02):

``_TidymodelsPyFuncWrapper.predict`` hardcoded ``type="numeric"``, which
crashes classification engines whose predict only accepts ``class``/``prob``
(e.g. logistic_bayes raises ``ValueError: Unsupported prediction type:
numeric``) -- breaking every pyfunc-served classification model.

The wrapper is now mode-aware (spec.mode == "classification" -> "class")
with a try/except fallback chain across the remaining types.

Note: tests/test_mlflow is excluded from the project's fast gate -- run
this file explicitly. A full PyMC fit is too slow for a unit test, so the
type-selection logic is exercised with stub models exposing the same
spec/predict interface, plus one real sklearn regression round trip.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py_mlflow.flavor import _TidymodelsPyFuncWrapper

# ---------------------------------------------------------------------------
# Stubs mirroring the fitted-object interface the wrapper relies on
# ---------------------------------------------------------------------------


class _StubModelFit:
    """ModelFit-shaped stub: spec on the object itself."""

    def __init__(self, mode: str, supported: dict):
        self.spec = SimpleNamespace(mode=mode)
        self._supported = supported
        self.calls = []

    def predict(self, new_data, type="numeric", **kwargs):
        self.calls.append(type)
        if type not in self._supported:
            raise ValueError(f"Unsupported prediction type: {type}")
        col = self._supported[type]
        return pd.DataFrame({col: np.zeros(len(new_data))})


class _StubWorkflowFit:
    """WorkflowFit-shaped stub: spec lives on the inner .fit (ModelFit)."""

    def __init__(self, mode: str, supported: dict):
        self.fit = SimpleNamespace(spec=SimpleNamespace(mode=mode))
        self._supported = supported
        self.calls = []

    def predict(self, new_data, type="numeric", **kwargs):
        self.calls.append(type)
        if type not in self._supported:
            raise ValueError(f"Unsupported prediction type: {type}")
        col = self._supported[type]
        return pd.DataFrame({col: np.zeros(len(new_data))})


def _input_df(n=5):
    return pd.DataFrame({"x1": np.arange(n, dtype=float)})


class TestPredictionTypeSelection:
    def test_regression_mode_uses_numeric(self):
        model = _StubModelFit("regression", {"numeric": ".pred"})
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls == ["numeric"]
        assert ".pred" in out.columns

    def test_classification_mode_uses_class(self):
        """logistic_bayes-shaped model: only prob/class supported.

        Pre-fix this raised ValueError('Unsupported prediction type:
        numeric') on every pyfunc-served classification model.
        """
        model = _StubModelFit("classification", {"class": ".pred_class", "prob": ".pred_prob"})
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls == ["class"]
        assert ".pred_class" in out.columns

    def test_unknown_mode_class_only_engine_falls_back(self):
        """mode='unknown' but engine rejects numeric -> fallback chain."""
        model = _StubModelFit("unknown", {"class": ".pred_class"})
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls[0] == "numeric"  # mode-derived primary
        assert ".pred_class" in out.columns  # fallback succeeded

    def test_classification_prob_only_engine_falls_back_to_prob(self):
        model = _StubModelFit("classification", {"prob": ".pred_prob"})
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls[0] == "class"
        assert ".pred_prob" in out.columns

    def test_all_types_fail_reraises_primary_error(self):
        model = _StubModelFit("regression", {})
        wrapper = _TidymodelsPyFuncWrapper(model)

        with pytest.raises(ValueError, match="numeric"):
            wrapper.predict(_input_df())

    def test_workflowfit_shaped_spec_resolution(self):
        """Spec found via .fit.spec (WorkflowFit layout)."""
        model = _StubWorkflowFit("classification", {"class": ".pred_class", "prob": ".pred_prob"})
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls == ["class"]
        assert ".pred_class" in out.columns

    def test_spec_unresolvable_defaults_to_numeric(self):
        model = _StubModelFit("regression", {"numeric": ".pred"})
        del model.spec  # nothing to resolve
        wrapper = _TidymodelsPyFuncWrapper(model)

        out = wrapper.predict(_input_df())
        assert model.calls == ["numeric"]
        assert ".pred" in out.columns


class TestRealRegressionRoundTrip:
    """Real sklearn linear_reg fit through the wrapper (numeric path)."""

    def test_linear_reg_modelfit_pyfunc_predict(self):
        from py_parsnip import linear_reg

        rng = np.random.default_rng(42)
        n = 60
        x1 = rng.normal(size=n)
        y = 3 * x1 + rng.normal(0, 0.1, n)
        df = pd.DataFrame({"y": y, "x1": x1})

        fit = linear_reg().set_engine("sklearn").fit(df, "y ~ x1")
        wrapper = _TidymodelsPyFuncWrapper(fit)

        out = wrapper.predict(df.iloc[:10])
        assert ".pred" in out.columns
        assert len(out) == 10
        np.testing.assert_allclose(
            out[".pred"].to_numpy(),
            fit.predict(df.iloc[:10])[".pred"].to_numpy(),
        )
