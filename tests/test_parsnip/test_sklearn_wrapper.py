"""
Tests for sklearn_wrapper.py - create_sklearn_engine() utility.

Tests auto-generation of py-parsnip engines from sklearn-compatible estimators
including GradientBoosting, Ridge, ElasticNet, and error cases.
"""

import pytest
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import ENGINE_REGISTRY, get_engine
from py_parsnip.engines.sklearn_wrapper import create_sklearn_engine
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
# GradientBoostingRegressor
# ============================================================


class TestGradientBoostingWrapper:
    def test_create_and_fit(self, regression_data):
        from sklearn.ensemble import GradientBoostingRegressor

        GBREngine = create_sklearn_engine(
            GradientBoostingRegressor,
            name="test_gbr_1",
            mode="regression",
            default_params={"n_estimators": 50, "random_state": 42},
        )

        # Verify registration
        assert ("test_gbr_1", "test_gbr_1") in ENGINE_REGISTRY

        # Create spec and fit
        spec = ModelSpec(
            model_type="test_gbr_1",
            engine="test_gbr_1",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        assert fit.fit_data["model_class"] == "GradientBoostingRegressor"
        assert fit.fit_data["n_features"] == 3

    def test_predict(self, regression_data):
        from sklearn.ensemble import GradientBoostingRegressor

        create_sklearn_engine(
            GradientBoostingRegressor,
            name="test_gbr_2",
            mode="regression",
            default_params={"n_estimators": 50, "random_state": 42},
        )

        spec = ModelSpec(
            model_type="test_gbr_2",
            engine="test_gbr_2",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        preds = fit.predict(regression_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(regression_data)
        assert not preds[".pred"].isna().any()

    def test_extract_outputs(self, regression_data):
        from sklearn.ensemble import GradientBoostingRegressor

        create_sklearn_engine(
            GradientBoostingRegressor,
            name="test_gbr_3",
            mode="regression",
            default_params={"n_estimators": 50, "random_state": 42},
        )

        spec = ModelSpec(
            model_type="test_gbr_3",
            engine="test_gbr_3",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, coefficients, stats = fit.extract_outputs()

        # Outputs should have training data
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns
        assert (outputs["split"] == "train").all()

        # GBR has feature_importances_ so coefficients should have them
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns
        assert len(coefficients) == 3  # x1, x2, x3

        # Stats should have metrics
        assert "metric" in stats.columns
        assert "value" in stats.columns
        rmse_row = stats[stats["metric"] == "rmse"]
        assert len(rmse_row) == 1
        assert rmse_row["value"].iloc[0] >= 0


# ============================================================
# Ridge Regression
# ============================================================


class TestRidgeWrapper:
    def test_create_and_fit(self, regression_data):
        from sklearn.linear_model import Ridge

        RidgeEngine = create_sklearn_engine(
            Ridge,
            name="test_ridge_1",
            mode="regression",
            default_params={"alpha": 1.0},
        )

        spec = ModelSpec(
            model_type="test_ridge_1",
            engine="test_ridge_1",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        assert fit.fit_data["model_class"] == "Ridge"

    def test_coefficients_with_intercept(self, regression_data):
        from sklearn.linear_model import Ridge

        create_sklearn_engine(
            Ridge,
            name="test_ridge_2",
            mode="regression",
            default_params={"alpha": 0.01},
        )

        spec = ModelSpec(
            model_type="test_ridge_2",
            engine="test_ridge_2",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, coefficients, stats = fit.extract_outputs()

        # Ridge has coef_ and intercept_ -> should include intercept
        assert "Intercept" in coefficients["variable"].values
        assert len(coefficients) == 4  # Intercept + x1 + x2 + x3

    def test_param_override(self, regression_data):
        from sklearn.linear_model import Ridge

        create_sklearn_engine(
            Ridge,
            name="test_ridge_3",
            mode="regression",
            default_params={"alpha": 100.0},
        )

        # Override alpha via spec args
        spec = ModelSpec(
            model_type="test_ridge_3",
            engine="test_ridge_3",
            mode="regression",
            args={"alpha": 0.001},
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        # The model should use the spec's alpha (0.001), not default (100.0)
        model = fit.fit_data["model"]
        assert model.alpha == 0.001


# ============================================================
# ElasticNet
# ============================================================


class TestElasticNetWrapper:
    def test_create_and_fit(self, regression_data):
        from sklearn.linear_model import ElasticNet

        create_sklearn_engine(
            ElasticNet,
            name="test_enet_1",
            mode="regression",
            default_params={"alpha": 0.1, "l1_ratio": 0.5, "random_state": 42},
        )

        spec = ModelSpec(
            model_type="test_enet_1",
            engine="test_enet_1",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        assert fit.fit_data["model_class"] == "ElasticNet"

    def test_param_map(self, regression_data):
        from sklearn.linear_model import ElasticNet

        create_sklearn_engine(
            ElasticNet,
            name="test_enet_2",
            mode="regression",
            default_params={"random_state": 42},
            param_map={"penalty": "alpha", "mixture": "l1_ratio"},
        )

        # Use tidymodels-style param names
        spec = ModelSpec(
            model_type="test_enet_2",
            engine="test_enet_2",
            mode="regression",
            args={"penalty": 0.05, "mixture": 0.7},
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        model = fit.fit_data["model"]
        assert model.alpha == 0.05
        assert model.l1_ratio == 0.7


# ============================================================
# Classification mode
# ============================================================


class TestClassificationWrapper:
    def test_classifier(self, classification_data):
        from sklearn.ensemble import RandomForestClassifier

        create_sklearn_engine(
            RandomForestClassifier,
            name="test_rfc_1",
            mode="classification",
            default_params={"n_estimators": 10, "random_state": 42},
        )

        spec = ModelSpec(
            model_type="test_rfc_1",
            engine="test_rfc_1",
            mode="classification",
        )
        fit = spec.fit(classification_data, "y ~ x1 + x2")

        # Test class predictions
        preds = fit.predict(classification_data, type="class")
        assert ".pred_class" in preds.columns
        assert len(preds) == len(classification_data)

    def test_classifier_proba(self, classification_data):
        from sklearn.ensemble import RandomForestClassifier

        create_sklearn_engine(
            RandomForestClassifier,
            name="test_rfc_2",
            mode="classification",
            default_params={"n_estimators": 10, "random_state": 42},
        )

        spec = ModelSpec(
            model_type="test_rfc_2",
            engine="test_rfc_2",
            mode="classification",
        )
        fit = spec.fit(classification_data, "y ~ x1 + x2")

        # Test probability predictions
        preds = fit.predict(classification_data, type="prob")
        assert any(c.startswith(".pred_") for c in preds.columns)
        assert len(preds) == len(classification_data)


# ============================================================
# model_type parameter
# ============================================================


class TestModelTypeParam:
    def test_separate_model_type_and_engine_name(self, regression_data):
        from sklearn.linear_model import Ridge

        create_sklearn_engine(
            Ridge,
            name="custom_ridge",
            mode="regression",
            model_type="my_ridge_model",
            default_params={"alpha": 1.0},
        )

        assert ("my_ridge_model", "custom_ridge") in ENGINE_REGISTRY

        spec = ModelSpec(
            model_type="my_ridge_model",
            engine="custom_ridge",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        assert fit is not None


# ============================================================
# Error cases
# ============================================================


class TestErrorCases:
    def test_empty_name(self):
        from sklearn.linear_model import Ridge

        with pytest.raises(ValueError, match="non-empty string"):
            create_sklearn_engine(Ridge, name="", mode="regression")

    def test_invalid_mode(self):
        from sklearn.linear_model import Ridge

        with pytest.raises(ValueError, match="must be 'regression' or 'classification'"):
            create_sklearn_engine(Ridge, name="bad_mode", mode="invalid")

    def test_no_fit_method(self):
        class NoFit:
            def predict(self, X):
                pass

        with pytest.raises(ValueError, match="must have a fit"):
            create_sklearn_engine(NoFit, name="no_fit", mode="regression")

    def test_no_predict_method(self):
        class NoPredict:
            def fit(self, X, y):
                pass

        with pytest.raises(ValueError, match="must have a predict"):
            create_sklearn_engine(NoPredict, name="no_predict", mode="regression")

    def test_duplicate_name(self):
        from sklearn.linear_model import Ridge

        create_sklearn_engine(Ridge, name="dup_test", mode="regression")

        with pytest.raises(RuntimeError, match="already registered"):
            create_sklearn_engine(Ridge, name="dup_test", mode="regression")

    def test_wrong_predict_type_regression(self, regression_data):
        from sklearn.linear_model import Ridge

        create_sklearn_engine(
            Ridge,
            name="test_wrong_type",
            mode="regression",
            default_params={"alpha": 1.0},
        )

        spec = ModelSpec(
            model_type="test_wrong_type",
            engine="test_wrong_type",
            mode="regression",
        )
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        with pytest.raises(ValueError, match="only supports type='numeric'"):
            fit.predict(regression_data, type="class")


# ============================================================
# Engine class properties
# ============================================================


class TestEngineClassProperties:
    def test_class_name_and_doc(self):
        from sklearn.linear_model import Ridge

        engine_cls = create_sklearn_engine(
            Ridge,
            name="test_props",
            mode="regression",
        )

        assert "Ridge" in engine_cls.__name__
        assert "Ridge" in engine_cls.__doc__
        assert "test_props" in engine_cls.__doc__

    def test_returns_engine_subclass(self):
        from sklearn.linear_model import Ridge
        from py_parsnip.engine_registry import Engine

        engine_cls = create_sklearn_engine(
            Ridge,
            name="test_subclass",
            mode="regression",
        )

        assert issubclass(engine_cls, Engine)

    def test_engine_instantiable(self, regression_data):
        from sklearn.linear_model import Ridge

        engine_cls = create_sklearn_engine(
            Ridge,
            name="test_inst",
            mode="regression",
        )

        # Should be retrievable via get_engine
        engine = get_engine("test_inst", "test_inst")
        assert engine is not None
