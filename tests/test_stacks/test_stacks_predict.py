"""
Tests for py_stacks predict() and SimpleEnsemble.

Tests cover:
- BlendedStack.predict() with fitted base models
- SimpleEnsemble with equal and custom weights
- Serialization (pickle round-trip)
- Edge cases: single model, all-zero weights, missing models
"""

import pickle
import pytest
import pandas as pd
import numpy as np

from py_stacks import stacks, Stacks, BlendedStack, SimpleEnsemble

# ---------------------------------------------------------------------------
# Helpers: lightweight mock models that behave like ModelFit / WorkflowFit
# ---------------------------------------------------------------------------


class _MockModel:
    """Minimal mock that implements .predict(new_data) -> DataFrame with .pred."""

    def __init__(self, coef: float = 1.0, intercept: float = 0.0):
        self.coef = coef
        self.intercept = intercept

    def predict(self, new_data: pd.DataFrame) -> pd.DataFrame:
        # Use the first numeric column as feature
        numeric_cols = new_data.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            return pd.DataFrame({".pred": np.zeros(len(new_data))})
        x = new_data[numeric_cols[0]].values
        return pd.DataFrame({".pred": self.coef * x + self.intercept})


class _MockWorkflow:
    """Mock unfitted workflow with a fit() method."""

    def __init__(self, coef: float = 1.0, intercept: float = 0.0):
        self.coef = coef
        self.intercept = intercept

    def fit(self, data: pd.DataFrame, **kwargs):
        return _MockModel(coef=self.coef, intercept=self.intercept)


def _make_cv_data(n: int, noise_scale: float, actual: np.ndarray):
    """Create a candidate predictions DataFrame."""
    preds = actual + np.random.default_rng(42).normal(0, noise_scale, n)
    return pd.DataFrame({".pred": preds, "actual": actual})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    n = 80
    x = rng.uniform(0, 10, n)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture
def train_test(sample_data):
    train = sample_data.iloc[:60].copy()
    test = sample_data.iloc[60:].copy()
    return train, test


# ===========================================================================
# BlendedStack.predict()
# ===========================================================================


class TestBlendedStackPredict:
    """Test BlendedStack.predict() with fitted base models."""

    def test_predict_basic_two_models(self, train_test):
        """predict() returns a DataFrame with .pred column."""
        train, test = train_test
        actual = train["y"].values

        model_a = _MockModel(coef=2.0, intercept=1.0)
        model_b = _MockModel(coef=1.8, intercept=1.5)

        pred_a = pd.DataFrame(
            {
                ".pred": model_a.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_b = pd.DataFrame(
            {
                ".pred": model_b.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_a, name="model_a", fitted_models={"model_a": model_a})
            .add_candidates(pred_b, name="model_b", fitted_models={"model_b": model_b})
            .blend_predictions(penalty=0.001, non_negative=True)
        )

        result = blended.predict(test)

        assert isinstance(result, pd.DataFrame)
        assert ".pred" in result.columns
        assert len(result) == len(test)
        assert not result[".pred"].isna().any()

    def test_predict_three_models(self, train_test):
        """predict() works with 3 base models."""
        train, test = train_test
        actual = train["y"].values

        models = {
            "m1": _MockModel(coef=2.0, intercept=1.0),
            "m2": _MockModel(coef=1.9, intercept=1.2),
            "m3": _MockModel(coef=2.1, intercept=0.8),
        }

        stack_obj = stacks()
        for name, model in models.items():
            preds = pd.DataFrame(
                {
                    ".pred": model.predict(train)[".pred"].values,
                    "actual": actual,
                }
            )
            stack_obj = stack_obj.add_candidates(preds, name=name, fitted_models={name: model})

        blended = stack_obj.blend_predictions(penalty=0.001)
        result = blended.predict(test)

        assert len(result) == len(test)
        assert ".pred" in result.columns

    def test_predict_values_are_blended(self, train_test):
        """Predictions should differ from any individual base model."""
        train, test = train_test
        actual = train["y"].values

        model_a = _MockModel(coef=2.0, intercept=1.0)
        model_b = _MockModel(coef=1.0, intercept=5.0)

        pred_a = pd.DataFrame(
            {
                ".pred": model_a.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_b = pd.DataFrame(
            {
                ".pred": model_b.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_a, name="a", fitted_models={"a": model_a})
            .add_candidates(pred_b, name="b", fitted_models={"b": model_b})
            .blend_predictions(penalty=0.001, non_negative=True)
        )

        result = blended.predict(test)
        preds_a = model_a.predict(test)[".pred"].values
        preds_b = model_b.predict(test)[".pred"].values
        blended_preds = result[".pred"].values

        # Blended should not be exactly equal to either base model
        assert not np.allclose(blended_preds, preds_a)
        assert not np.allclose(blended_preds, preds_b)

    def test_predict_error_no_fitted_models(self, train_test):
        """predict() raises when no fitted models were provided."""
        train, test = train_test
        actual = train["y"].values

        pred = pd.DataFrame({".pred": actual + 0.1, "actual": actual})
        blended = stacks().add_candidates(pred, name="m1").blend_predictions()

        with pytest.raises(ValueError, match="No fitted base models"):
            blended.predict(test)

    def test_predict_error_missing_model(self, train_test):
        """predict() raises when a required model is missing."""
        train, test = train_test
        actual = train["y"].values

        model_a = _MockModel(coef=2.0, intercept=1.0)

        pred_a = pd.DataFrame(
            {
                ".pred": model_a.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_b = pd.DataFrame(
            {
                ".pred": actual + 0.5,
                "actual": actual,
            }
        )

        # Only provide fitted model for model_a, not model_b
        blended = (
            stacks()
            .add_candidates(pred_a, name="a", fitted_models={"a": model_a})
            .add_candidates(pred_b, name="b")
            .blend_predictions(penalty=0.001)
        )

        with pytest.raises(ValueError, match="Missing fitted models"):
            blended.predict(test)


# ===========================================================================
# SimpleEnsemble
# ===========================================================================


class TestSimpleEnsemble:
    """Test SimpleEnsemble class."""

    def test_equal_weights(self, train_test):
        """Equal-weight ensemble averages predictions."""
        _, test = train_test

        model_a = _MockModel(coef=2.0, intercept=0.0)
        model_b = _MockModel(coef=4.0, intercept=0.0)

        ensemble = SimpleEnsemble(models={"a": model_a, "b": model_b})
        result = ensemble.predict(test)

        expected = (
            model_a.predict(test)[".pred"].values + model_b.predict(test)[".pred"].values
        ) / 2.0

        assert isinstance(result, pd.DataFrame)
        assert ".pred" in result.columns
        np.testing.assert_allclose(result[".pred"].values, expected)

    def test_custom_weights(self, train_test):
        """Custom weights are applied correctly."""
        _, test = train_test

        model_a = _MockModel(coef=2.0, intercept=0.0)
        model_b = _MockModel(coef=4.0, intercept=0.0)

        ensemble = SimpleEnsemble(
            models={"a": model_a, "b": model_b},
            weights={"a": 0.75, "b": 0.25},
        )
        result = ensemble.predict(test)

        expected = (
            0.75 * model_a.predict(test)[".pred"].values
            + 0.25 * model_b.predict(test)[".pred"].values
        )

        np.testing.assert_allclose(result[".pred"].values, expected)

    def test_weights_normalized(self, train_test):
        """Non-normalized weights get normalized to sum to 1."""
        _, test = train_test

        model_a = _MockModel(coef=2.0)
        model_b = _MockModel(coef=4.0)

        ensemble = SimpleEnsemble(
            models={"a": model_a, "b": model_b},
            weights={"a": 3.0, "b": 1.0},
        )

        # Weights should be normalized
        assert abs(sum(ensemble.weights.values()) - 1.0) < 1e-10

        result = ensemble.predict(test)
        expected = (
            0.75 * model_a.predict(test)[".pred"].values
            + 0.25 * model_b.predict(test)[".pred"].values
        )
        np.testing.assert_allclose(result[".pred"].values, expected)

    def test_single_model(self, train_test):
        """Single-model ensemble returns that model's predictions."""
        _, test = train_test

        model_a = _MockModel(coef=2.0, intercept=1.0)
        ensemble = SimpleEnsemble(models={"only": model_a})
        result = ensemble.predict(test)

        expected = model_a.predict(test)[".pred"].values
        np.testing.assert_allclose(result[".pred"].values, expected)

    def test_no_models_error(self):
        """Empty models dict raises ValueError."""
        with pytest.raises(ValueError, match="At least one model"):
            SimpleEnsemble(models={})

    def test_missing_weight_key_error(self):
        """Weights missing a model name raises ValueError."""
        model_a = _MockModel()
        model_b = _MockModel()
        with pytest.raises(ValueError, match="Weights missing"):
            SimpleEnsemble(
                models={"a": model_a, "b": model_b},
                weights={"a": 1.0},  # missing 'b'
            )

    def test_extra_weight_key_error(self):
        """A weight key not present in models raises ValueError instead of
        silently diluting the normalization total (regression test: extra
        key 'c' used to eat half the normalization budget with no error,
        making predict() return half the intended weighted average)."""
        model_a = _MockModel(coef=2.0)
        model_b = _MockModel(coef=4.0)

        with pytest.raises(ValueError, match="not in the ensemble"):
            SimpleEnsemble(
                models={"a": model_a, "b": model_b},
                weights={"a": 0.5, "b": 0.5, "c": 1.0},  # 'c' is not a model
            )

    def test_get_model_weights(self):
        """get_model_weights() returns correct DataFrame."""
        model_a = _MockModel()
        model_b = _MockModel()

        ensemble = SimpleEnsemble(
            models={"a": model_a, "b": model_b},
            weights={"a": 0.7, "b": 0.3},
        )

        df = ensemble.get_model_weights()
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["model", "weight"]
        assert len(df) == 2
        assert abs(df["weight"].sum() - 1.0) < 1e-10

    def test_fit_method(self):
        """fit() trains unfitted workflows and returns self."""
        wf_a = _MockWorkflow(coef=2.0)
        wf_b = _MockWorkflow(coef=3.0)

        ensemble = SimpleEnsemble(models={"a": wf_a, "b": wf_b})

        train = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6]})
        result = ensemble.fit(train, outcome="y")

        assert result is ensemble

        # After fit, models should be _MockModel instances (returned by _MockWorkflow.fit)
        test = pd.DataFrame({"x": [4.0, 5.0]})
        preds = ensemble.predict(test)
        assert len(preds) == 2
        assert ".pred" in preds.columns

    def test_predict_before_fit_raises_clear_error(self):
        """predict() on an ensemble of unfitted Workflow specs (constructed
        per fit()'s documented two-step flow, but .fit() not yet called)
        must raise the intended 'call fit() first' ValueError, not a
        low-level AttributeError from a spec object with no predict().

        Regression test: __post_init__ used to set _is_fitted = True
        unconditionally, making the predict() guard permanently dead code.
        """
        wf_a = _MockWorkflow(coef=2.0)
        wf_b = _MockWorkflow(coef=3.0)

        ensemble = SimpleEnsemble(models={"a": wf_a, "b": wf_b})
        assert ensemble._is_fitted is False

        test = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="Call fit\\(\\) first"):
            ensemble.predict(test)

        # After fit(), predict() works and the flag flips to True.
        train = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6]})
        ensemble.fit(train, outcome="y")
        assert ensemble._is_fitted is True
        preds = ensemble.predict(test)
        assert len(preds) == 3


# ===========================================================================
# Serialization (pickle round-trip)
# ===========================================================================


class TestSerialization:
    """Test pickle round-trip for BlendedStack and SimpleEnsemble."""

    def test_blended_stack_pickle(self, train_test):
        """BlendedStack survives pickle round-trip."""
        train, test = train_test
        actual = train["y"].values

        model_a = _MockModel(coef=2.0, intercept=1.0)
        model_b = _MockModel(coef=1.8, intercept=1.5)

        pred_a = pd.DataFrame(
            {
                ".pred": model_a.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_b = pd.DataFrame(
            {
                ".pred": model_b.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_a, name="a", fitted_models={"a": model_a})
            .add_candidates(pred_b, name="b", fitted_models={"b": model_b})
            .blend_predictions(penalty=0.001)
        )

        # Pickle and unpickle
        data = pickle.dumps(blended)
        restored = pickle.loads(data)

        # Predictions should match
        orig_preds = blended.predict(test)[".pred"].values
        rest_preds = restored.predict(test)[".pred"].values
        np.testing.assert_allclose(orig_preds, rest_preds)

    def test_simple_ensemble_pickle(self, train_test):
        """SimpleEnsemble survives pickle round-trip."""
        _, test = train_test

        model_a = _MockModel(coef=2.0)
        model_b = _MockModel(coef=3.0)

        ensemble = SimpleEnsemble(
            models={"a": model_a, "b": model_b},
            weights={"a": 0.6, "b": 0.4},
        )

        data = pickle.dumps(ensemble)
        restored = pickle.loads(data)

        orig_preds = ensemble.predict(test)[".pred"].values
        rest_preds = restored.predict(test)[".pred"].values
        np.testing.assert_allclose(orig_preds, rest_preds)


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEdgeCases:
    """Additional edge cases for predict functionality."""

    def test_single_model_blended_stack(self, train_test):
        """BlendedStack with a single base model."""
        train, test = train_test
        actual = train["y"].values

        model = _MockModel(coef=2.0, intercept=1.0)
        pred = pd.DataFrame(
            {
                ".pred": model.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred, name="only", fitted_models={"only": model})
            .blend_predictions(penalty=0.001)
        )

        result = blended.predict(test)
        assert len(result) == len(test)
        assert ".pred" in result.columns

    def test_all_zero_weight_blended(self, train_test):
        """When all elastic net weights are zero, predictions come from intercept."""
        train, test = train_test
        actual = train["y"].values

        model_a = _MockModel(coef=2.0)
        model_b = _MockModel(coef=3.0)

        pred_a = pd.DataFrame({".pred": model_a.predict(train)[".pred"].values, "actual": actual})
        pred_b = pd.DataFrame({".pred": model_b.predict(train)[".pred"].values, "actual": actual})

        # Very high penalty to drive all weights to zero
        blended = (
            stacks()
            .add_candidates(pred_a, name="a", fitted_models={"a": model_a})
            .add_candidates(pred_b, name="b", fitted_models={"b": model_b})
            .blend_predictions(penalty=1e6, non_negative=True)
        )

        result = blended.predict(test)
        assert len(result) == len(test)

        # All predictions should be equal (just the intercept)
        preds = result[".pred"].values
        assert np.allclose(preds, preds[0])

    def test_existing_tests_still_pass(self):
        """Backward compatibility: old add_candidates without fitted_models still works."""
        np.random.seed(42)
        actual = np.random.randn(50) * 2 + 10
        pred1 = pd.DataFrame({".pred": actual + np.random.randn(50) * 0.5, "actual": actual})
        pred2 = pd.DataFrame({".pred": actual + np.random.randn(50) * 0.3, "actual": actual})

        blended = (
            stacks()
            .add_candidates(pred1, name="model_1")
            .add_candidates(pred2, name="model_2")
            .blend_predictions()
        )

        assert isinstance(blended, BlendedStack)
        weights = blended.get_model_weights()
        assert len(weights) >= 2
        metrics = blended.get_metrics()
        assert "rmse" in metrics["metric"].values
