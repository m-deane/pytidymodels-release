"""
Tests for lm_boost model specification

Tests cover:
- Model specification creation
- Fitting hybrid Linear Regression + Gradient Boosting model (XGBoost, LightGBM, CatBoost)
- Prediction with combined models
- Extract outputs with both components
- Regularization variants (Ridge, Lasso, ElasticNet)
- Engine consistency across backends
"""

import pandas as pd
import numpy as np
import pytest

from py_parsnip import lm_boost

# ====================
# Test data fixtures
# ====================


@pytest.fixture
def regression_data():
    """Create sample data with linear + non-linear patterns."""
    np.random.seed(42)
    n = 200

    x1 = np.random.uniform(0, 10, n)
    x2 = np.random.uniform(0, 5, n)
    x3 = np.random.uniform(-3, 3, n)

    # Linear + non-linear target
    y = 3 * x1 + 2 * x2 + 0.5 * x1**2 + np.sin(x3 * 2) + np.random.normal(0, 2, n)

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def train_test_data(regression_data):
    """Split regression data into train/test."""
    train = regression_data.iloc[:150]
    test = regression_data.iloc[150:]
    return train, test


# ====================
# Spec tests
# ====================


class TestLMBoostSpec:
    """Test lm_boost() model specification."""

    def test_default_spec(self):
        spec = lm_boost()

        assert spec.model_type == "lm_boost"
        assert spec.engine == "hybrid_lm_xgboost"
        assert spec.mode == "regression"

        # Linear defaults
        assert spec.args["penalty"] is None
        assert spec.args["mixture"] is None
        assert spec.args["intercept"] is True

        # Boost defaults are now the auto sentinel (None) — overfit-safe defaults are
        # resolved at FIT TIME by the central frequency/length-aware resolver.
        assert spec.args["trees"] is None
        assert spec.args["tree_depth"] is None
        assert spec.args["learn_rate"] is None
        assert spec.args["stop_iter"] is None

    def test_spec_with_custom_params(self):
        spec = lm_boost(
            penalty=1.0,
            mixture=0.5,
            trees=200,
            tree_depth=3,
            learn_rate=0.05,
            stop_iter=20,
        )

        assert spec.args["penalty"] == 1.0
        assert spec.args["mixture"] == 0.5
        assert spec.args["trees"] == 200
        assert spec.args["tree_depth"] == 3
        assert spec.args["learn_rate"] == 0.05
        assert spec.args["stop_iter"] == 20

    def test_all_engine_names(self):
        for engine_name in ["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"]:
            spec = lm_boost(engine=engine_name)
            assert spec.engine == engine_name
            assert spec.model_type == "lm_boost"

    def test_ridge_spec(self):
        spec = lm_boost(penalty=1.0, mixture=0.0)
        assert spec.args["penalty"] == 1.0
        assert spec.args["mixture"] == 0.0

    def test_lasso_spec(self):
        spec = lm_boost(penalty=0.1, mixture=1.0)
        assert spec.args["penalty"] == 0.1
        assert spec.args["mixture"] == 1.0

    def test_elasticnet_spec(self):
        spec = lm_boost(penalty=0.5, mixture=0.5)
        assert spec.args["penalty"] == 0.5
        assert spec.args["mixture"] == 0.5


# ====================
# Fit tests (parametrized across engines)
# ====================


class TestLMBoostFit:
    """Test lm_boost fitting across all engines."""

    @pytest.mark.parametrize(
        "engine",
        [
            "hybrid_lm_xgboost",
            "hybrid_lm_lightgbm",
            "hybrid_lm_catboost",
        ],
    )
    def test_fit_basic(self, regression_data, engine):
        spec = lm_boost(trees=50, tree_depth=3, engine=engine)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        assert "linear_model" in fit.fit_data
        assert "boost_model" in fit.fit_data
        assert fit.fit_data["n_obs"] == 200

    @pytest.mark.parametrize(
        "engine",
        [
            "hybrid_lm_xgboost",
            "hybrid_lm_lightgbm",
            "hybrid_lm_catboost",
        ],
    )
    def test_fit_stores_both_models(self, regression_data, engine):
        spec = lm_boost(trees=50, engine=engine)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["linear_model"] is not None
        assert "linear_fitted" in fit.fit_data
        assert fit.fit_data["boost_model"] is not None
        assert "boost_fitted" in fit.fit_data
        assert "fitted" in fit.fit_data

    @pytest.mark.parametrize(
        "engine",
        [
            "hybrid_lm_xgboost",
            "hybrid_lm_lightgbm",
            "hybrid_lm_catboost",
        ],
    )
    def test_fitted_values_sum_correctly(self, regression_data, engine):
        """Verify fitted = linear_fitted + boost_fitted."""
        spec = lm_boost(trees=50, tree_depth=3, engine=engine)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        linear_fitted = fit.fit_data["linear_fitted"]
        boost_fitted = fit.fit_data["boost_fitted"]
        fitted = fit.fit_data["fitted"]

        np.testing.assert_allclose(fitted, linear_fitted + boost_fitted, rtol=1e-5)

    def test_fit_with_dot_formula(self, regression_data):
        """Test fitting with dot notation formula."""
        spec = lm_boost(trees=50, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ .")

        assert fit is not None
        assert fit.fit_data["n_obs"] == 200


# ====================
# Predict tests
# ====================


class TestLMBoostPredict:
    """Test lm_boost prediction across all engines."""

    @pytest.mark.parametrize(
        "engine",
        [
            "hybrid_lm_xgboost",
            "hybrid_lm_lightgbm",
            "hybrid_lm_catboost",
        ],
    )
    def test_predict_numeric(self, train_test_data, engine):
        train, test = train_test_data
        spec = lm_boost(trees=50, tree_depth=3, engine=engine)
        fit = spec.fit(train, "y ~ x1 + x2 + x3")

        preds = fit.predict(test, type="numeric")

        assert ".pred" in preds.columns
        assert len(preds) == len(test)
        assert not preds[".pred"].isna().any()

    @pytest.mark.parametrize(
        "engine",
        [
            "hybrid_lm_xgboost",
            "hybrid_lm_lightgbm",
            "hybrid_lm_catboost",
        ],
    )
    def test_predictions_reasonable_range(self, train_test_data, engine):
        train, test = train_test_data
        spec = lm_boost(trees=50, tree_depth=3, engine=engine)
        fit = spec.fit(train, "y ~ x1 + x2 + x3")

        preds = fit.predict(test, type="numeric")

        # Predictions should be in a reasonable range
        assert preds[".pred"].notna().all()
        assert (preds[".pred"] > -100).all()
        assert (preds[".pred"] < 500).all()


# ====================
# Extract outputs tests
# ====================


class TestLMBoostExtractOutputs:
    """Test lm_boost extract_outputs."""

    @pytest.fixture
    def fitted_model(self, regression_data):
        # penalty=0.0 -> OLS base linear model (LinearRegression), so the
        # std_error / p_value inference asserted below is available. CONTRACT:
        # an UNSET base-LM penalty now resolves to a ridge default at fit time
        # (no inference for regularised models), so OLS is requested explicitly.
        spec = lm_boost(trees=50, tree_depth=3, penalty=0.0)
        return spec.fit(regression_data, "y ~ x1 + x2 + x3")

    def test_extract_outputs_structure(self, fitted_model):
        outputs, coefficients, stats = fitted_model.extract_outputs()

        # Check outputs
        assert isinstance(outputs, pd.DataFrame)
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "linear_fitted" in outputs.columns
        assert "boost_fitted" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns

        # Check coefficients
        assert isinstance(coefficients, pd.DataFrame)
        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns

        # Check stats
        assert isinstance(stats, pd.DataFrame)
        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert "split" in stats.columns

    def test_extract_outputs_metrics(self, fitted_model):
        _, _, stats = fitted_model.extract_outputs()

        metrics = stats["metric"].unique()
        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r_squared" in metrics
        assert "model_type" in metrics

        # Boost hyperparams should be in stats
        assert any("boost_" in str(m) for m in metrics)

    def test_extract_outputs_coefficients(self, fitted_model):
        _, coefficients, _ = fitted_model.extract_outputs()

        # Should have linear regression coefficients
        variables = coefficients["variable"].tolist()
        assert "Intercept" in variables
        assert "x1" in variables
        assert "x2" in variables
        assert "x3" in variables

        # OLS should have inference (std_error, p_value)
        assert "std_error" in coefficients.columns
        assert "p_value" in coefficients.columns
        # At least some non-NaN values for OLS
        assert coefficients["std_error"].notna().any()

    def test_hybrid_predictions_sum(self, fitted_model):
        outputs, _, _ = fitted_model.extract_outputs()

        train_data = outputs[outputs["split"] == "train"]

        expected = train_data["linear_fitted"] + train_data["boost_fitted"]
        actual = train_data["fitted"]

        np.testing.assert_allclose(actual, expected, rtol=1e-5)


# ====================
# Comparison tests
# ====================


class TestLMBoostComparison:
    """Test that lm_boost improves over plain linear_reg on non-linear data."""

    def test_hybrid_captures_non_linear_patterns(self, train_test_data):
        from py_parsnip import linear_reg

        train, test = train_test_data

        # Fit plain linear regression
        spec_linear = linear_reg()
        fit_linear = spec_linear.fit(train, "y ~ x1 + x2 + x3")
        preds_linear = fit_linear.predict(test, type="numeric")

        # Fit hybrid model
        spec_hybrid = lm_boost(trees=100, tree_depth=5, learn_rate=0.1)
        fit_hybrid = spec_hybrid.fit(train, "y ~ x1 + x2 + x3")
        preds_hybrid = fit_hybrid.predict(test, type="numeric")

        # Calculate RMSEs
        test_actuals = test["y"].values
        rmse_linear = np.sqrt(np.mean((test_actuals - preds_linear[".pred"].values) ** 2))
        rmse_hybrid = np.sqrt(np.mean((test_actuals - preds_hybrid[".pred"].values) ** 2))

        # Hybrid should be at least as good (likely better) on non-linear data
        assert rmse_hybrid <= rmse_linear * 1.1  # Allow small tolerance


# ====================
# Regularization tests
# ====================


class TestLMBoostRegularization:
    """Test lm_boost with different regularization settings."""

    def test_ridge_boost(self, regression_data):
        spec = lm_boost(penalty=1.0, mixture=0.0, trees=50, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["model_class"] == "Ridge"
        assert fit is not None

        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()

    def test_lasso_boost(self, regression_data):
        spec = lm_boost(penalty=0.1, mixture=1.0, trees=50, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["model_class"] == "Lasso"
        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()

    def test_elasticnet_boost(self, regression_data):
        spec = lm_boost(penalty=0.5, mixture=0.5, trees=50, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["model_class"] == "ElasticNet"
        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()

    def test_regularized_coefficients_are_nan_inference(self, regression_data):
        """Regularized models should have NaN for std_error/p_value."""
        spec = lm_boost(penalty=1.0, mixture=0.0, trees=50, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        _, coefficients, _ = fit.extract_outputs()
        # Ridge should not have inference stats
        assert coefficients["std_error"].isna().all()
        assert coefficients["p_value"].isna().all()


# ====================
# Early stopping tests
# ====================


class TestLMBoostEarlyStopping:
    """Test early stopping functionality."""

    def test_early_stopping_xgboost(self, regression_data):
        spec = lm_boost(trees=500, stop_iter=10, tree_depth=3)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()

    def test_early_stopping_lightgbm(self, regression_data):
        spec = lm_boost(trees=500, stop_iter=10, tree_depth=3, engine="hybrid_lm_lightgbm")
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()

    def test_early_stopping_catboost(self, regression_data):
        spec = lm_boost(trees=500, stop_iter=10, tree_depth=3, engine="hybrid_lm_catboost")
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit is not None
        preds = fit.predict(regression_data, type="numeric")
        assert preds[".pred"].notna().all()


# ====================
# Engine consistency tests
# ====================


class TestLMBoostEngineConsistency:
    """Test that all engines produce valid, consistent-style outputs."""

    def test_all_engines_produce_valid_predictions(self, train_test_data):
        train, test = train_test_data

        for engine in ["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"]:
            spec = lm_boost(trees=50, tree_depth=3, engine=engine)
            fit = spec.fit(train, "y ~ x1 + x2 + x3")
            preds = fit.predict(test, type="numeric")

            assert ".pred" in preds.columns, f"Engine {engine} missing .pred"
            assert len(preds) == len(test), f"Engine {engine} wrong prediction count"
            assert preds[".pred"].notna().all(), f"Engine {engine} has NaN predictions"
            assert np.isfinite(
                preds[".pred"].values
            ).all(), f"Engine {engine} has non-finite predictions"

    def test_all_engines_extract_outputs(self, regression_data):
        for engine in ["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"]:
            spec = lm_boost(trees=50, tree_depth=3, engine=engine)
            fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

            outputs, coefficients, stats = fit.extract_outputs()

            assert isinstance(outputs, pd.DataFrame), f"Engine {engine}: outputs not DataFrame"
            assert isinstance(
                coefficients, pd.DataFrame
            ), f"Engine {engine}: coefficients not DataFrame"
            assert isinstance(stats, pd.DataFrame), f"Engine {engine}: stats not DataFrame"

            assert "fitted" in outputs.columns, f"Engine {engine}: missing fitted"
            assert "variable" in coefficients.columns, f"Engine {engine}: missing variable"
            assert "metric" in stats.columns, f"Engine {engine}: missing metric"

    def test_all_engines_same_linear_coefficients(self, regression_data):
        """All engines should produce identical linear regression coefficients."""
        coefs = {}
        for engine in ["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"]:
            spec = lm_boost(trees=50, tree_depth=3, engine=engine)
            fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
            _, coefficients, _ = fit.extract_outputs()
            coefs[engine] = coefficients.set_index("variable")["coefficient"]

        # Linear coefficients should be identical across engines
        ref = coefs["hybrid_lm_xgboost"]
        for engine_name, engine_coefs in coefs.items():
            np.testing.assert_allclose(
                ref.values,
                engine_coefs.values,
                rtol=1e-10,
                err_msg=f"Linear coefficients differ for {engine_name}",
            )
