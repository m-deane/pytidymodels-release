"""
Tests for lm_gam model specification and hybrid_lm_gam engine

Tests cover:
- Model specification creation and default parameters
- Linear stage variants (OLS, Ridge, Lasso, ElasticNet)
- GAM stage options (n_splines, select_splines)
- Fitting with simple synthetic data
- Prediction (numeric, conf_int)
- Extract outputs (outputs, coefficients, stats)
- Error handling (NaN predictors, invalid predict type)
- Workflow integration
"""

import importlib.util

import pytest
import pandas as pd
import numpy as np

from py_parsnip import lm_gam, ModelSpec, ModelFit

_needs_pygam = pytest.mark.skipif(
    importlib.util.find_spec("pygam") is None,
    reason='pygam is not installed. Install with: pip install "py-tidymodels[gam]"',
)


# ====================
# Test data fixtures
# ====================


@pytest.fixture
def regression_data():
    """Create sample data with linear + non-linear patterns for lm_gam."""
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "x3": np.random.uniform(0, 5, n),
        }
    )
    y = 2 * X["x1"] + 0.5 * X["x2"] ** 2 + np.random.randn(n) * 0.5
    df = X.copy()
    df["y"] = y
    return df


@pytest.fixture
def train_test_data(regression_data):
    """Split regression data into train/test."""
    train = regression_data.iloc[:80].reset_index(drop=True)
    test = regression_data.iloc[80:].reset_index(drop=True)
    return train, test


@pytest.fixture
def fitted_model(regression_data):
    """Create a basic fitted lm_gam model."""
    spec = lm_gam()
    return spec.fit(regression_data, "y ~ x1 + x2 + x3")


# ====================
# Spec tests
# ====================


class TestLMGAMImports:
    """Test lm_gam imports and basic spec."""

    def test_lm_gam_imports(self):
        """Import lm_gam from py_parsnip, verify it returns ModelSpec."""
        from py_parsnip import lm_gam

        spec = lm_gam()
        assert isinstance(spec, ModelSpec)

    def test_lm_gam_default_params(self):
        """Test default parameters."""
        spec = lm_gam()

        assert spec.model_type == "lm_gam"
        assert spec.engine == "hybrid_lm_gam"
        assert spec.mode == "regression"
        assert spec.args["penalty"] is None
        assert spec.args["mixture"] is None
        assert spec.args["intercept"] is True
        assert spec.args["n_splines"] == 10
        assert spec.args["select_splines"] is False


@_needs_pygam
class TestLMGAMLinearStage:
    """Test linear stage variants."""

    def test_lm_gam_ols(self, regression_data):
        """penalty=None → OLS linear stage."""
        spec = lm_gam(penalty=None)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        from sklearn.linear_model import LinearRegression

        assert isinstance(fit.fit_data["lm_model"], LinearRegression)

    def test_lm_gam_ridge(self, regression_data):
        """penalty=0.5, mixture=0.0 → Ridge linear stage."""
        spec = lm_gam(penalty=0.5, mixture=0.0)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        from sklearn.linear_model import Ridge

        assert isinstance(fit.fit_data["lm_model"], Ridge)

    def test_lm_gam_lasso(self, regression_data):
        """penalty=0.5, mixture=1.0 → Lasso linear stage."""
        spec = lm_gam(penalty=0.5, mixture=1.0)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        from sklearn.linear_model import Lasso

        assert isinstance(fit.fit_data["lm_model"], Lasso)

    def test_lm_gam_elasticnet(self, regression_data):
        """penalty=0.5, mixture=0.5 → ElasticNet linear stage."""
        spec = lm_gam(penalty=0.5, mixture=0.5)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        from sklearn.linear_model import ElasticNet

        assert isinstance(fit.fit_data["lm_model"], ElasticNet)

    def test_ridge_spec(self):
        spec = lm_gam(penalty=1.0, mixture=0.0)
        assert spec.args["penalty"] == 1.0
        assert spec.args["mixture"] == 0.0

    def test_lasso_spec(self):
        spec = lm_gam(penalty=0.1, mixture=1.0)
        assert spec.args["penalty"] == 0.1
        assert spec.args["mixture"] == 1.0

    def test_elasticnet_spec(self):
        spec = lm_gam(penalty=0.5, mixture=0.5)
        assert spec.args["penalty"] == 0.5
        assert spec.args["mixture"] == 0.5


@_needs_pygam
class TestLMGAMGAMStage:
    """Test GAM stage options."""

    def test_lm_gam_n_splines(self, regression_data):
        """n_splines=15 is stored correctly and used in fit."""
        spec = lm_gam(n_splines=15)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["n_splines"] == 15

    def test_lm_gam_select_splines(self, regression_data):
        """select_splines=True runs pygam gridsearch."""
        spec = lm_gam(select_splines=True, n_splines=5)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        assert fit.fit_data["n_splines"] == 5

    def test_n_splines_spec(self):
        spec = lm_gam(n_splines=20)
        assert spec.args["n_splines"] == 20

    def test_select_splines_spec(self):
        spec = lm_gam(select_splines=True)
        assert spec.args["select_splines"] is True


# ====================
# Fit tests
# ====================


@_needs_pygam
class TestLMGAMFit:
    """Test lm_gam fitting."""

    def test_lm_gam_fit_basic(self, regression_data):
        """Fit with simple synthetic data, check ModelFit returned."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert isinstance(fit, ModelFit)
        assert fit.spec.model_type == "lm_gam"
        assert fit.blueprint is not None

    def test_fit_stores_both_models(self, regression_data):
        """Fit should store both lm_model and gam_model."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert "lm_model" in fit.fit_data
        assert "gam_model" in fit.fit_data
        assert fit.fit_data["lm_model"] is not None
        assert fit.fit_data["gam_model"] is not None

    def test_fit_stores_decomposed_predictions(self, regression_data):
        """Fit should store lm_fitted, gam_correction, fitted, residuals."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert "lm_fitted" in fit.fit_data
        assert "gam_correction" in fit.fit_data
        assert "fitted" in fit.fit_data
        assert "residuals" in fit.fit_data

    def test_fitted_values_sum_correctly(self, regression_data):
        """Verify fitted = lm_fitted + gam_correction."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        lm_fitted = fit.fit_data["lm_fitted"]
        gam_correction = fit.fit_data["gam_correction"]
        fitted = fit.fit_data["fitted"]

        np.testing.assert_allclose(fitted, lm_fitted + gam_correction, rtol=1e-5)

    def test_fit_records_n_obs(self, regression_data):
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["n_obs"] == len(regression_data)

    def test_fit_records_n_features(self, regression_data):
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        assert fit.fit_data["n_features"] == 3

    def test_fit_with_dot_formula(self, regression_data):
        """Test fitting with dot notation formula."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ .")

        assert isinstance(fit, ModelFit)
        assert fit.fit_data["n_obs"] == len(regression_data)

    def test_fit_single_predictor(self):
        """Test fitting with a single predictor."""
        np.random.seed(42)
        n = 60
        df = pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "y": np.random.randn(n),
            }
        )
        spec = lm_gam()
        fit = spec.fit(df, "y ~ x1")

        assert isinstance(fit, ModelFit)
        assert fit.fit_data["n_features"] == 1


# ====================
# Predict tests
# ====================


@_needs_pygam
class TestLMGAMPredict:
    """Test lm_gam prediction."""

    def test_lm_gam_predict_numeric(self, fitted_model, regression_data):
        """type='numeric' check .pred column."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:10]
        preds = fitted_model.predict(test, type="numeric")

        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == 10
        assert preds[".pred"].notna().all()

    def test_lm_gam_predict_conf_int(self, fitted_model, regression_data):
        """type='conf_int' check .pred, .pred_lower, .pred_upper."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:10]
        preds = fitted_model.predict(test, type="conf_int")

        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        assert len(preds) == 10
        assert preds[".pred"].notna().all()

    def test_predict_default_is_numeric(self, fitted_model, regression_data):
        """Default predict type should produce .pred column."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:5]
        preds = fitted_model.predict(test)

        assert ".pred" in preds.columns
        assert len(preds) == 5

    def test_predict_different_size(self, fitted_model, regression_data):
        """Test prediction with test data of different size than training."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:25]
        preds = fitted_model.predict(test, type="numeric")

        assert len(preds) == 25

    def test_predictions_finite(self, fitted_model, regression_data):
        """Verify predictions are finite (no inf/nan)."""
        test = regression_data[["x1", "x2", "x3"]]
        preds = fitted_model.predict(test, type="numeric")

        assert np.isfinite(preds[".pred"].values).all()

    def test_conf_int_lower_leq_upper(self, fitted_model, regression_data):
        """Lower bounds should be <= upper bounds."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:20]
        preds = fitted_model.predict(test, type="conf_int")

        assert (preds[".pred_lower"] <= preds[".pred_upper"]).all()


# ====================
# Extract outputs tests
# ====================


@_needs_pygam
class TestLMGAMExtractOutputs:
    """Test lm_gam extract_outputs."""

    def test_lm_gam_extract_outputs_structure(self, fitted_model):
        """Check returns (outputs, coefficients, stats) tuple."""
        result = fitted_model.extract_outputs()

        assert isinstance(result, tuple)
        assert len(result) == 3

        outputs, coefficients, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_lm_gam_extract_outputs_train_only(self, regression_data):
        """outputs has actuals, fitted, residuals, split='train'."""
        spec = lm_gam()
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        outputs, _, _ = fit.extract_outputs()

        required_cols = ["actuals", "fitted", "forecast", "residuals", "split", "model"]
        for col in required_cols:
            assert col in outputs.columns, f"Missing column: {col}"

        assert all(outputs["split"] == "train")
        assert len(outputs) == len(regression_data)
        assert outputs["actuals"].notna().all()
        assert outputs["fitted"].notna().all()

    def test_outputs_has_decomposed_columns(self, fitted_model):
        """Outputs should have lm_fitted and gam_correction columns."""
        outputs, _, _ = fitted_model.extract_outputs()

        assert "lm_fitted" in outputs.columns
        assert "gam_correction" in outputs.columns

    def test_lm_gam_extract_outputs_with_test(self, train_test_data):
        """With test data, check both train and test splits present."""
        train, test = train_test_data

        spec = lm_gam()
        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        fit = fit.evaluate(test)

        outputs, _, _ = fit.extract_outputs()

        assert "train" in outputs["split"].values
        assert "test" in outputs["split"].values
        assert len(outputs[outputs["split"] == "train"]) == len(train)
        assert len(outputs[outputs["split"] == "test"]) == len(test)

    def test_lm_gam_coefficients(self, fitted_model):
        """Coefficients has variable, coefficient columns; includes (Intercept)."""
        _, coefficients, _ = fitted_model.extract_outputs()

        assert "variable" in coefficients.columns
        assert "coefficient" in coefficients.columns

        variables = coefficients["variable"].tolist()
        assert "(Intercept)" in variables
        assert "x1" in variables
        assert "x2" in variables
        assert "x3" in variables

    def test_lm_gam_coefficients_intercept_is_first(self, fitted_model):
        """(Intercept) should be the first row in coefficients."""
        _, coefficients, _ = fitted_model.extract_outputs()

        assert coefficients.iloc[0]["variable"] == "(Intercept)"

    def test_lm_gam_stats(self, fitted_model):
        """Stats has metric, value columns; includes rmse, mae, r_squared, n_splines, gam_aic."""
        _, _, stats = fitted_model.extract_outputs()

        assert "metric" in stats.columns
        assert "value" in stats.columns
        assert "split" in stats.columns

        metrics = stats["metric"].tolist()
        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r_squared" in metrics
        assert "n_splines" in metrics
        assert "gam_aic" in metrics

    def test_stats_metrics_have_valid_values(self, fitted_model):
        """Train metrics should be non-negative finite numbers."""
        _, _, stats = fitted_model.extract_outputs()

        train_stats = stats[stats["split"] == "train"]
        rmse_row = train_stats[train_stats["metric"] == "rmse"]
        assert len(rmse_row) == 1
        assert rmse_row["value"].iloc[0] >= 0

        mae_row = train_stats[train_stats["metric"] == "mae"]
        assert len(mae_row) == 1
        assert mae_row["value"].iloc[0] >= 0

    def test_stats_n_splines_value(self, regression_data):
        """n_splines in stats should match the spec parameter."""
        spec = lm_gam(n_splines=15)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")
        _, _, stats = fit.extract_outputs()

        n_splines_row = stats[stats["metric"] == "n_splines"]
        assert len(n_splines_row) == 1
        assert n_splines_row["value"].iloc[0] == 15

    def test_stats_has_test_metrics_after_evaluate(self, train_test_data):
        """Stats includes test metrics after evaluate()."""
        train, test = train_test_data

        spec = lm_gam()
        fit = spec.fit(train, "y ~ x1 + x2 + x3")
        fit = fit.evaluate(test)

        _, _, stats = fit.extract_outputs()

        test_stats = stats[stats["split"] == "test"]
        assert len(test_stats) > 0

        test_rmse = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]
        assert len(test_rmse) == 1
        assert test_rmse["value"].iloc[0] > 0

    def test_outputs_lm_fitted_plus_gam_correction_equals_fitted(self, fitted_model):
        """Verify lm_fitted + gam_correction = fitted in outputs DataFrame."""
        outputs, _, _ = fitted_model.extract_outputs()

        train_data = outputs[outputs["split"] == "train"]
        expected = train_data["lm_fitted"] + train_data["gam_correction"]
        actual = train_data["fitted"]

        np.testing.assert_allclose(actual.values, expected.values, rtol=1e-5)


# ====================
# Error handling tests
# ====================


@_needs_pygam
class TestLMGAMErrors:
    """Test error handling."""

    def test_lm_gam_nan_predictors(self):
        """NaN in predictors: mold() drops rows with a UserWarning (does not raise)."""
        import warnings

        np.random.seed(42)
        n = 50
        df = pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "y": np.random.randn(n),
            }
        )
        df.loc[5, "x1"] = np.nan

        spec = lm_gam()
        # mold() silently drops the NaN row (with a UserWarning), not raises
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = spec.fit(df, "y ~ x1 + x2")
        # Should have fitted on n-1 rows (the NaN row was dropped)
        assert fit.fit_data["n_obs"] == n - 1

    def test_lm_gam_invalid_predict_type(self, fitted_model, regression_data):
        """type='class' raises ValueError."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:5]
        with pytest.raises(ValueError, match="conf_int"):
            fitted_model.predict(test, type="class")

    def test_lm_gam_invalid_predict_type_prob(self, fitted_model, regression_data):
        """type='prob' raises ValueError."""
        test = regression_data[["x1", "x2", "x3"]].iloc[:5]
        with pytest.raises(ValueError, match="conf_int"):
            fitted_model.predict(test, type="prob")


# ====================
# Regularization tests
# ====================


@_needs_pygam
class TestLMGAMRegularization:
    """Test that regularized models produce valid results."""

    def test_ridge_model_predictions(self, regression_data):
        spec = lm_gam(penalty=1.0, mixture=0.0)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        preds = fit.predict(regression_data[["x1", "x2", "x3"]], type="numeric")
        assert preds[".pred"].notna().all()
        assert np.isfinite(preds[".pred"].values).all()

    def test_lasso_model_predictions(self, regression_data):
        spec = lm_gam(penalty=0.1, mixture=1.0)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        preds = fit.predict(regression_data[["x1", "x2", "x3"]], type="numeric")
        assert preds[".pred"].notna().all()

    def test_elasticnet_model_predictions(self, regression_data):
        spec = lm_gam(penalty=0.5, mixture=0.5)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        preds = fit.predict(regression_data[["x1", "x2", "x3"]], type="numeric")
        assert preds[".pred"].notna().all()

    def test_regularized_coefficients_have_nan_inference(self, regression_data):
        """Regularized linear models should have NaN std_error/p_value."""
        spec = lm_gam(penalty=1.0, mixture=0.0)
        fit = spec.fit(regression_data, "y ~ x1 + x2 + x3")

        _, coefficients, _ = fit.extract_outputs()
        # Ridge does not provide inference stats
        assert "std_error" in coefficients.columns
        assert coefficients["std_error"].isna().all()


# ====================
# Spec immutability
# ====================


class TestLMGAMImmutability:
    """Test ModelSpec immutability."""

    def test_spec_immutability(self):
        spec1 = lm_gam(n_splines=10)
        spec2 = spec1.set_args(n_splines=20)

        assert spec1.args["n_splines"] == 10
        assert spec2.args["n_splines"] == 20

    def test_set_args_preserves_other_params(self):
        spec1 = lm_gam(penalty=0.5, mixture=0.0, n_splines=10)
        spec2 = spec1.set_args(n_splines=15)

        # n_splines changed
        assert spec2.args["n_splines"] == 15
        # penalty/mixture remain
        assert spec2.args["penalty"] == 0.5
        assert spec2.args["mixture"] == 0.0


# ====================
# Workflow integration
# ====================


@_needs_pygam
class TestLMGAMWorkflow:
    """Test lm_gam via py-workflows Workflow."""

    def test_lm_gam_via_workflow(self, regression_data):
        """Fit via Workflow with add_formula + add_model, verify predictions."""
        from py_workflows import Workflow

        wf = Workflow().add_formula("y ~ x1 + x2 + x3").add_model(lm_gam())
        fit = wf.fit(regression_data)

        assert fit is not None

        # Predict on test data
        test = regression_data.iloc[:10].drop(columns=["y"])
        preds = fit.predict(test, type="numeric")

        assert ".pred" in preds.columns
        assert len(preds) == 10
        assert preds[".pred"].notna().all()

    def test_lm_gam_workflow_evaluate(self, train_test_data):
        """Test Workflow with fit + evaluate."""
        from py_workflows import Workflow

        train, test = train_test_data

        wf = Workflow().add_formula("y ~ x1 + x2 + x3").add_model(lm_gam())
        fit = wf.fit(train)
        evaluated = fit.evaluate(test)

        outputs, _, stats = evaluated.extract_outputs()

        assert "train" in outputs["split"].values
        assert "test" in outputs["split"].values

        test_rmse = stats[(stats["metric"] == "rmse") & (stats["split"] == "test")]
        assert len(test_rmse) == 1
        assert test_rmse["value"].iloc[0] > 0
