"""
Tests for custom_engine.py - @custom_engine decorator.

Tests wrapping user-defined classes as py-parsnip engines, including
basic usage, custom extract_outputs, parameter mapping, and error cases.
"""

import pytest
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import ENGINE_REGISTRY, get_engine
from py_parsnip.engines.custom_engine import custom_engine
from py_parsnip.model_spec import ModelSpec

# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def regression_data():
    """Simple regression dataset."""
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "x3": np.random.randn(n),
        }
    )
    y = 3 * X["x1"] - 2 * X["x2"] + 0.5 * X["x3"] + np.random.randn(n) * 0.1
    data = X.copy()
    data["y"] = y
    return data


@pytest.fixture
def classification_data():
    """Simple classification dataset."""
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
        }
    )
    y = (X["x1"] + X["x2"] > 0).astype(int)
    data = X.copy()
    data["y"] = y
    return data


@pytest.fixture(autouse=True)
def cleanup_registry():
    """Remove test engines from registry after each test."""
    before = set(ENGINE_REGISTRY.keys())
    yield
    after = set(ENGINE_REGISTRY.keys())
    for key in after - before:
        del ENGINE_REGISTRY[key]


# ============================================================
# Basic regression model
# ============================================================


class TestBasicRegression:
    def test_simple_model(self, regression_data):
        @custom_engine(name="ce_mean_1", mode="regression")
        class MeanPredictor:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

        assert ("ce_mean_1", "ce_mean_1") in ENGINE_REGISTRY

        spec = ModelSpec(
            model_type="ce_mean_1",
            engine="ce_mean_1",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        assert fit.fit_data["model_class"] == "MeanPredictor"

    def test_predict(self, regression_data):
        @custom_engine(name="ce_mean_2", mode="regression")
        class MeanPredictor:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

        spec = ModelSpec(
            model_type="ce_mean_2",
            engine="ce_mean_2",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(regression_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(regression_data)
        # All predictions should be the mean
        assert np.allclose(preds[".pred"].values, preds[".pred"].iloc[0])

    def test_extract_outputs(self, regression_data):
        @custom_engine(name="ce_mean_3", mode="regression")
        class MeanPredictor:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

        spec = ModelSpec(
            model_type="ce_mean_3",
            engine="ce_mean_3",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, coefficients, stats = fit.extract_outputs()

        # Three DataFrames returned
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

        # Outputs
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns

        # Coefficients - MeanPredictor has no coef_ or feature_importances_
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns

        # Stats
        rmse_rows = stats[stats["metric"] == "rmse"]
        assert len(rmse_rows) >= 1


# ============================================================
# Sklearn-wrapped via decorator
# ============================================================


class TestSklearnViaDecorator:
    def test_ridge_wrapper(self, regression_data):
        @custom_engine(name="ce_ridge_1", mode="regression")
        class MyRidge:
            def __init__(self, alpha=1.0):
                self.alpha = alpha

            def fit(self, X, y, **kwargs):
                from sklearn.linear_model import Ridge

                self._model = Ridge(alpha=self.alpha)
                self._model.fit(X, y)
                self.coef_ = self._model.coef_
                self.intercept_ = self._model.intercept_
                return self

            def predict(self, X):
                return self._model.predict(X)

        spec = ModelSpec(
            model_type="ce_ridge_1",
            engine="ce_ridge_1",
            mode="regression",
            args={"alpha": 0.5},
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        model = fit.fit_data["model"]
        assert model.alpha == 0.5

        # Test predictions
        preds = fit.predict(regression_data)
        assert ".pred" in preds.columns
        assert len(preds) == len(regression_data)

    def test_coefficients_exposed(self, regression_data):
        @custom_engine(name="ce_ridge_2", mode="regression")
        class MyRidge:
            def __init__(self, alpha=1.0):
                self.alpha = alpha

            def fit(self, X, y, **kwargs):
                from sklearn.linear_model import Ridge

                self._model = Ridge(alpha=self.alpha)
                self._model.fit(X, y)
                self.coef_ = self._model.coef_
                self.intercept_ = self._model.intercept_
                return self

            def predict(self, X):
                return self._model.predict(X)

        spec = ModelSpec(
            model_type="ce_ridge_2",
            engine="ce_ridge_2",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, coefficients, stats = fit.extract_outputs()

        # coef_ + intercept_ exposed -> should show coefficients
        assert "Intercept" in coefficients["variable"].values
        assert len(coefficients) == 4  # Intercept + 3 features


# ============================================================
# Custom extract_outputs
# ============================================================


class TestCustomExtractOutputs:
    def test_custom_extract(self, regression_data):
        @custom_engine(name="ce_custom_extract_1", mode="regression")
        class CustomModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

            def extract_outputs(
                self, fit_data, spec, blueprint, model_name, model_group_name, evaluation_data
            ):
                outputs = pd.DataFrame({"custom_col": [1, 2, 3]})
                coefficients = pd.DataFrame({"variable": ["custom"], "coefficient": [42.0]})
                stats = pd.DataFrame({"metric": ["custom_metric"], "value": [99.0]})
                return outputs, coefficients, stats

        spec = ModelSpec(
            model_type="ce_custom_extract_1",
            engine="ce_custom_extract_1",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, coefficients, stats = fit.extract_outputs()

        # Custom extract_outputs was used
        assert "custom_col" in outputs.columns
        assert coefficients["coefficient"].iloc[0] == 42.0
        assert stats["metric"].iloc[0] == "custom_metric"


# ============================================================
# Parameter mapping
# ============================================================


class TestParamMap:
    def test_param_map(self, regression_data):
        @custom_engine(
            name="ce_parammap_1",
            mode="regression",
            param_map={"regularization": "alpha"},
        )
        class MyRidge:
            def __init__(self, alpha=1.0):
                self.alpha = alpha

            def fit(self, X, y, **kwargs):
                from sklearn.linear_model import Ridge

                self._model = Ridge(alpha=self.alpha)
                self._model.fit(X, y)
                return self

            def predict(self, X):
                return self._model.predict(X)

        # Use tidymodels-style param name
        spec = ModelSpec(
            model_type="ce_parammap_1",
            engine="ce_parammap_1",
            mode="regression",
            args={"regularization": 0.01},
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        model = fit.fit_data["model"]
        assert model.alpha == 0.01


# ============================================================
# model_type parameter
# ============================================================


class TestModelType:
    def test_separate_model_type(self, regression_data):
        @custom_engine(
            name="ce_eng_name",
            mode="regression",
            model_type="my_custom_model",
        )
        class SimpleModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

        assert ("my_custom_model", "ce_eng_name") in ENGINE_REGISTRY

        spec = ModelSpec(
            model_type="my_custom_model",
            engine="ce_eng_name",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        assert fit is not None


# ============================================================
# Classification via decorator
# ============================================================


class TestClassification:
    def test_classifier(self, classification_data):
        @custom_engine(name="ce_clf_1", mode="classification")
        class SimpleClassifier:
            def fit(self, X, y, **kwargs):
                from sklearn.tree import DecisionTreeClassifier

                self._model = DecisionTreeClassifier(random_state=42)
                self._model.fit(X, y)
                self.classes_ = self._model.classes_
                return self

            def predict(self, X):
                return self._model.predict(X)

            def predict_proba(self, X):
                return self._model.predict_proba(X)

        spec = ModelSpec(
            model_type="ce_clf_1",
            engine="ce_clf_1",
            mode="classification",
        )
        fit = spec.fit(classification_data, "y ~ x1 + x2")

        # Class predictions
        preds = fit.predict(classification_data, type="class")
        assert ".pred_class" in preds.columns

        # Probability predictions
        probs = fit.predict(classification_data, type="prob")
        assert any(c.startswith(".pred_") for c in probs.columns)


# ============================================================
# Fit returns self vs new object
# ============================================================


class TestFitReturnBehavior:
    def test_fit_returns_self(self, regression_data):
        @custom_engine(name="ce_ret_self", mode="regression")
        class ReturnsNone:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                # Returns None implicitly (common pattern)

            def predict(self, X):
                return np.full(len(X), self.mean_)

        spec = ModelSpec(
            model_type="ce_ret_self",
            engine="ce_ret_self",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(regression_data)
        assert len(preds) == len(regression_data)


# ============================================================
# Decorator metadata on original class
# ============================================================


class TestDecoratorMetadata:
    def test_class_has_engine_ref(self):
        @custom_engine(name="ce_meta_1", mode="regression")
        class MyModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = 0.0
                return self

            def predict(self, X):
                return np.zeros(len(X))

        assert hasattr(MyModel, "_parsnip_engine")
        assert hasattr(MyModel, "_parsnip_engine_name")
        assert MyModel._parsnip_engine_name == "ce_meta_1"
        assert hasattr(MyModel, "_parsnip_model_type")
        assert MyModel._parsnip_model_type == "ce_meta_1"


# ============================================================
# Error cases
# ============================================================


class TestErrorCases:
    def test_empty_name(self):
        with pytest.raises(ValueError, match="non-empty string"):

            @custom_engine(name="", mode="regression")
            class Bad:
                def fit(self, X, y):
                    pass

                def predict(self, X):
                    pass

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="must be 'regression' or 'classification'"):

            @custom_engine(name="bad_mode", mode="banana")
            class Bad:
                def fit(self, X, y):
                    pass

                def predict(self, X):
                    pass

    def test_no_fit_method(self):
        with pytest.raises(ValueError, match="must have a fit"):

            @custom_engine(name="no_fit_ce", mode="regression")
            class NoFit:
                def predict(self, X):
                    pass

    def test_no_predict_method(self):
        with pytest.raises(ValueError, match="must have a predict"):

            @custom_engine(name="no_pred_ce", mode="regression")
            class NoPred:
                def fit(self, X, y):
                    pass

    def test_duplicate_name(self):
        @custom_engine(name="ce_dup_1", mode="regression")
        class First:
            def fit(self, X, y, **kwargs):
                return self

            def predict(self, X):
                return np.zeros(len(X))

        with pytest.raises(RuntimeError, match="already registered"):

            @custom_engine(name="ce_dup_1", mode="regression")
            class Second:
                def fit(self, X, y, **kwargs):
                    return self

                def predict(self, X):
                    return np.zeros(len(X))

    def test_wrong_predict_type_regression(self, regression_data):
        @custom_engine(name="ce_wrong_type", mode="regression")
        class SimpleModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = np.mean(y)
                return self

            def predict(self, X):
                return np.full(len(X), self.mean_)

        spec = ModelSpec(
            model_type="ce_wrong_type",
            engine="ce_wrong_type",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        with pytest.raises(ValueError, match="only supports type='numeric'"):
            fit.predict(regression_data, type="class")

    def test_no_predict_proba_for_prob(self, classification_data):
        @custom_engine(name="ce_no_proba", mode="classification")
        class NoProbModel:
            def fit(self, X, y, **kwargs):
                self._vals = np.zeros(len(y))
                return self

            def predict(self, X):
                return np.zeros(len(X))

        spec = ModelSpec(
            model_type="ce_no_proba",
            engine="ce_no_proba",
            mode="classification",
        )
        fit = spec.fit(classification_data, "y ~ x1 + x2")

        with pytest.raises(ValueError, match="does not support predict_proba"):
            fit.predict(classification_data, type="prob")


# ============================================================
# Engine integration
# ============================================================


class TestEngineIntegration:
    def test_get_engine(self):
        @custom_engine(name="ce_get_1", mode="regression")
        class SimpleModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = 0.0
                return self

            def predict(self, X):
                return np.zeros(len(X))

        engine = get_engine("ce_get_1", "ce_get_1")
        assert engine is not None

    def test_engine_is_engine_subclass(self):
        from py_parsnip.engine_registry import Engine

        @custom_engine(name="ce_sub_1", mode="regression")
        class SimpleModel:
            def fit(self, X, y, **kwargs):
                self.mean_ = 0.0
                return self

            def predict(self, X):
                return np.zeros(len(X))

        engine = get_engine("ce_sub_1", "ce_sub_1")
        assert isinstance(engine, Engine)
