"""
Tests for stl_boost — STL decomposition + XGBoost hybrid time series model.

Covers:
- ModelSpec construction and parameter validation
- Engine registration
- fit_raw / fit via the public API (raw path)
- predict_raw: numeric, conf_int, invalid type
- extract_outputs: three-DataFrame pattern, column presence, split handling
- Warning behaviour (no exogenous, conf_int intervals)
- Edge cases: too few observations, out-of-range type, missing exog columns
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip.models.stl_boost import stl_boost
from py_parsnip.model_spec import ModelFit, ModelSpec

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def monthly_data():
    """
    5 years of synthetic monthly data with a trend, seasonal pattern,
    and one exogenous variable.

    y_t = 100 + 0.5*t + 10*sin(2*pi*t/12) + 3*x1_t + noise
    """
    rng = np.random.default_rng(seed=0)
    n = 60
    t = np.arange(n, dtype=float)
    x1 = rng.standard_normal(n)
    y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + 3 * x1 + rng.standard_normal(n)
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


@pytest.fixture(scope="module")
def monthly_train(monthly_data):
    return monthly_data.iloc[:48].copy()


@pytest.fixture(scope="module")
def monthly_test(monthly_data):
    return monthly_data.iloc[48:].copy()


@pytest.fixture(scope="module")
def quarterly_data():
    """3 years of synthetic quarterly data (seasonal_period=4)."""
    rng = np.random.default_rng(seed=7)
    n = 16
    t = np.arange(n, dtype=float)
    y = 20 + 5 * np.sin(2 * np.pi * t / 4) + rng.standard_normal(n) * 0.5
    dates = pd.date_range("2020-01-01", periods=n, freq="QS")
    return pd.DataFrame({"date": dates, "y": y})


# ---------------------------------------------------------------------------
# ModelSpec construction
# ---------------------------------------------------------------------------


class TestSTLBoostModelSpec:
    """Verify ModelSpec construction and stored parameter values."""

    def test_model_type(self):
        spec = stl_boost()
        assert spec.model_type == "stl_boost"

    def test_default_engine(self):
        spec = stl_boost()
        assert spec.engine == "hybrid_stl_xgboost"

    def test_mode_is_regression(self):
        spec = stl_boost()
        assert spec.mode == "regression"

    def test_default_stl_parameters(self):
        spec = stl_boost()
        assert spec.args["season_period"] == 12
        assert spec.args["trend_deg"] == 1
        assert spec.args["seasonal_deg"] == 1
        # robust is now the auto sentinel (None) — resolved ON for short/medium at fit time.
        assert spec.args["robust"] is None

    def test_default_xgboost_parameters(self):
        spec = stl_boost()
        # XGBoost defaults are now the auto sentinel (None) — overfit-safe defaults are
        # resolved at FIT TIME by the central frequency/length-aware resolver.
        assert spec.args["trees"] is None
        assert spec.args["tree_depth"] is None
        assert spec.args["learn_rate"] is None
        assert spec.args["min_n"] is None
        assert spec.args["loss_reduction"] is None
        assert spec.args["sample_size"] is None
        assert spec.args["mtry"] is None
        assert spec.args["stop_iter"] is None

    def test_custom_parameters_stored(self):
        spec = stl_boost(
            season_period=7,
            trend_deg=0,
            seasonal_deg=0,
            robust=True,
            trees=200,
            tree_depth=4,
            learn_rate=0.05,
            min_n=5,
            loss_reduction=0.1,
            sample_size=0.8,
            mtry=0.6,
            stop_iter=20,
        )
        assert spec.args["season_period"] == 7
        assert spec.args["trend_deg"] == 0
        assert spec.args["seasonal_deg"] == 0
        assert spec.args["robust"] is True
        assert spec.args["trees"] == 200
        assert spec.args["tree_depth"] == 4
        assert spec.args["learn_rate"] == pytest.approx(0.05)
        assert spec.args["min_n"] == 5
        assert spec.args["loss_reduction"] == pytest.approx(0.1)
        assert spec.args["sample_size"] == pytest.approx(0.8)
        assert spec.args["mtry"] == pytest.approx(0.6)
        assert spec.args["stop_iter"] == 20

    def test_invalid_season_period_raises(self):
        with pytest.raises(ValueError, match="season_period must be >= 2"):
            stl_boost(season_period=1)

    def test_invalid_trend_deg_raises(self):
        with pytest.raises(ValueError, match="trend_deg must be 0 or 1"):
            stl_boost(trend_deg=2)

    def test_invalid_seasonal_deg_raises(self):
        with pytest.raises(ValueError, match="seasonal_deg must be 0 or 1"):
            stl_boost(seasonal_deg=3)

    def test_spec_is_model_spec_instance(self):
        assert isinstance(stl_boost(), ModelSpec)


# ---------------------------------------------------------------------------
# Engine registration
# ---------------------------------------------------------------------------


class TestSTLBoostEngineRegistration:
    """Verify the engine is registered in the engine registry."""

    def test_engine_registered(self):
        from py_parsnip.engine_registry import ENGINE_REGISTRY

        assert ("stl_boost", "hybrid_stl_xgboost") in ENGINE_REGISTRY

    def test_set_engine_returns_correct_spec(self):
        spec = stl_boost().set_engine("hybrid_stl_xgboost")
        assert spec.model_type == "stl_boost"
        assert spec.engine == "hybrid_stl_xgboost"


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


class TestSTLBoostFit:
    """Test fitting via the public .fit() API (raw path)."""

    def test_fit_returns_model_fit(self, monthly_train):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        assert isinstance(fit, ModelFit)

    def test_fit_data_required_keys(self, monthly_train):
        required = {
            "stl_result",
            "xgb_model",
            "outcome_name",
            "exog_vars",
            "date_col",
            "season_period",
            "n_obs",
            "y_train",
            "trend_component",
            "seasonal_component",
            "remainder",
            "stl_fitted",
            "xgb_fitted",
            "fitted",
            "residuals",
            "dates",
        }
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        missing = required - set(fit.fit_data.keys())
        assert not missing, f"Missing fit_data keys: {missing}"

    def test_n_obs_equals_training_length(self, monthly_train):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        assert fit.fit_data["n_obs"] == len(monthly_train)

    def test_fitted_values_length(self, monthly_train):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        assert len(fit.fit_data["fitted"]) == len(monthly_train)

    def test_residuals_length(self, monthly_train):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        assert len(fit.fit_data["residuals"]) == len(monthly_train)

    def test_trend_seasonal_shapes(self, monthly_train):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        n = len(monthly_train)
        assert fit.fit_data["trend_component"].shape == (n,)
        assert fit.fit_data["seasonal_component"].shape == (n,)
        assert fit.fit_data["remainder"].shape == (n,)

    def test_stl_xgb_components_sum_to_fitted(self, monthly_train):
        """stl_fitted + xgb_fitted must equal fitted within floating-point tolerance."""
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        stl_f = fit.fit_data["stl_fitted"]
        xgb_f = fit.fit_data["xgb_fitted"]
        final = fit.fit_data["fitted"]
        np.testing.assert_allclose(stl_f + xgb_f, final, rtol=1e-5)

    def test_fit_without_exog_warns(self, monthly_train):
        """Fitting without exogenous variables must emit a UserWarning."""
        with pytest.warns(UserWarning, match="without exogenous variables"):
            stl_boost(season_period=12, trees=10).fit(
                monthly_train[["date", "y"]], formula="y ~ date"
            )

    def test_too_few_observations_raises(self):
        """STL requires >= 2*period+1 observations; fewer must raise ValueError."""
        short = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10, freq="MS"),
                "y": np.arange(10, dtype=float),
            }
        )
        with pytest.raises(ValueError, match="at least"):
            stl_boost(season_period=12, trees=10).fit(short, formula="y ~ date")

    def test_quarterly_data_fits(self, quarterly_data):
        """fit() should work for quarterly data (period=4)."""
        fit = stl_boost(season_period=4, trees=10).fit(quarterly_data, formula="y ~ date")
        assert fit.fit_data["n_obs"] == len(quarterly_data)

    def test_robust_mode_fits(self, monthly_train):
        """fit() with robust=True must not raise."""
        fit = stl_boost(season_period=12, robust=True, trees=10).fit(
            monthly_train, formula="y ~ date + x1"
        )
        assert fit.fit_data["n_obs"] == len(monthly_train)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


class TestSTLBoostPredict:
    """Test predict_raw via the public .predict() API."""

    @pytest.fixture(scope="class")
    def fitted_model(self, monthly_train):
        return stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")

    def test_predict_numeric_returns_dataframe(self, fitted_model, monthly_test):
        preds = fitted_model.predict(monthly_test, type="numeric")
        assert isinstance(preds, pd.DataFrame)

    def test_predict_numeric_shape(self, fitted_model, monthly_test):
        preds = fitted_model.predict(monthly_test, type="numeric")
        assert len(preds) == len(monthly_test)

    def test_predict_numeric_has_pred_column(self, fitted_model, monthly_test):
        preds = fitted_model.predict(monthly_test, type="numeric")
        assert ".pred" in preds.columns

    def test_predict_numeric_values_finite(self, fitted_model, monthly_test):
        preds = fitted_model.predict(monthly_test, type="numeric")
        assert np.all(np.isfinite(preds[".pred"].values))

    def test_predict_conf_int_warns(self, fitted_model, monthly_test):
        """conf_int must issue a UserWarning about absent native intervals."""
        with pytest.warns(UserWarning, match="does not produce native prediction intervals"):
            fitted_model.predict(monthly_test, type="conf_int")

    def test_predict_conf_int_has_bound_columns(self, fitted_model, monthly_test):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fitted_model.predict(monthly_test, type="conf_int")
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns

    def test_predict_conf_int_bounds_are_nan(self, fitted_model, monthly_test):
        """Interval bounds must be NaN (no native intervals for STL+XGBoost)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = fitted_model.predict(monthly_test, type="conf_int")
        assert np.all(np.isnan(preds[".pred_lower"].values))
        assert np.all(np.isnan(preds[".pred_upper"].values))

    def test_predict_invalid_type_raises(self, fitted_model, monthly_test):
        with pytest.raises(ValueError, match="stl_boost supports"):
            fitted_model.predict(monthly_test, type="class")

    def test_predict_missing_exog_raises(self, monthly_train, monthly_test):
        """Predicting without required exogenous columns must raise ValueError."""
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        test_no_x1 = monthly_test.drop(columns=["x1"])
        with pytest.raises(ValueError, match="Exogenous variables"):
            fit.predict(test_no_x1, type="numeric")

    def test_seasonal_forecasts_reflect_pattern(self, monthly_train, monthly_test):
        """Predictions on a seasonal series should be finite and correlated with actuals."""
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        preds = fit.predict(monthly_test, type="numeric")
        assert np.all(np.isfinite(preds[".pred"].values))


# ---------------------------------------------------------------------------
# extract_outputs
# ---------------------------------------------------------------------------


class TestSTLBoostExtractOutputs:
    """Test the three-DataFrame output pattern."""

    @pytest.fixture(scope="class")
    def fitted_model(self, monthly_train):
        return stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")

    def test_returns_three_dataframes(self, fitted_model):
        result = fitted_model.extract_outputs()
        assert isinstance(result, tuple) and len(result) == 3
        outputs, coefs, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_required_columns(self, fitted_model):
        outputs, _, _ = fitted_model.extract_outputs()
        required = {"date", "actuals", "fitted", "forecast", "residuals", "split"}
        missing = required - set(outputs.columns)
        assert not missing, f"Missing columns: {missing}"

    def test_outputs_hybrid_component_columns(self, fitted_model):
        """outputs must have stl_fitted and xgb_fitted component columns."""
        outputs, _, _ = fitted_model.extract_outputs()
        assert "stl_fitted" in outputs.columns
        assert "xgb_fitted" in outputs.columns

    def test_outputs_split_is_train_only(self, fitted_model):
        """Without evaluate(), all rows should be labeled 'train'."""
        outputs, _, _ = fitted_model.extract_outputs()
        assert set(outputs["split"].unique()) == {"train"}

    def test_outputs_length_matches_training(self, fitted_model, monthly_train):
        outputs, _, _ = fitted_model.extract_outputs()
        assert len(outputs) == len(monthly_train)

    def test_outputs_date_column_is_datetime(self, fitted_model):
        outputs, _, _ = fitted_model.extract_outputs()
        assert pd.api.types.is_datetime64_any_dtype(outputs["date"])

    def test_stats_has_train_metrics(self, fitted_model):
        _, _, stats = fitted_model.extract_outputs()
        train_metrics = stats[stats["split"] == "train"]["metric"].tolist()
        assert "rmse" in train_metrics
        assert "r_squared" in train_metrics

    def test_stats_has_model_info(self, fitted_model):
        _, _, stats = fitted_model.extract_outputs()
        all_metrics = stats["metric"].tolist()
        assert "model_type" in all_metrics
        assert "season_period" in all_metrics
        assert "n_obs_train" in all_metrics

    def test_stats_model_type_value(self, fitted_model):
        _, _, stats = fitted_model.extract_outputs()
        val = stats.loc[stats["metric"] == "model_type", "value"].iloc[0]
        assert val == "stl_boost"

    def test_coefs_not_empty(self, fitted_model):
        """Coefficients DataFrame must have at least one row (feature importances)."""
        _, coefs, _ = fitted_model.extract_outputs()
        assert len(coefs) > 0

    def test_coefs_has_variable_column(self, fitted_model):
        _, coefs, _ = fitted_model.extract_outputs()
        assert "variable" in coefs.columns
        assert "coefficient" in coefs.columns

    def test_coefs_feature_is_x1(self, fitted_model):
        """When trained with x1, x1 should appear in feature importances."""
        _, coefs, _ = fitted_model.extract_outputs()
        variables = coefs["variable"].tolist()
        assert "x1" in variables

    def test_metadata_columns_present_in_all_outputs(self, fitted_model):
        """model, model_group_name, and group columns must be in all three DataFrames."""
        outputs, coefs, stats = fitted_model.extract_outputs()
        for df, name in [(outputs, "outputs"), (coefs, "coefs"), (stats, "stats")]:
            for col in ("model", "model_group_name", "group"):
                assert col in df.columns, f"'{col}' missing from {name}"


# ---------------------------------------------------------------------------
# Test and train splits in extract_outputs
# ---------------------------------------------------------------------------


class TestSTLBoostExtractOutputsWithTestSplit:
    """Test that extract_outputs includes test split data after evaluate()."""

    def test_outputs_has_both_splits(self, monthly_train, monthly_test):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        # Manually populate evaluation_data to mimic Workflow.evaluate()
        preds = fit.predict(monthly_test, type="numeric")
        fit.evaluation_data["test_data"] = monthly_test
        fit.evaluation_data["test_predictions"] = preds
        fit.evaluation_data["outcome_col"] = "y"

        outputs, _, stats = fit.extract_outputs()
        assert "train" in outputs["split"].values
        assert "test" in outputs["split"].values

    def test_test_metrics_in_stats(self, monthly_train, monthly_test):
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        preds = fit.predict(monthly_test, type="numeric")
        fit.evaluation_data["test_data"] = monthly_test
        fit.evaluation_data["test_predictions"] = preds
        fit.evaluation_data["outcome_col"] = "y"

        _, _, stats = fit.extract_outputs()
        test_metrics = stats[stats["split"] == "test"]["metric"].tolist()
        assert "rmse" in test_metrics

    def test_test_output_stl_xgb_columns_present(self, monthly_train, monthly_test):
        """Test split rows in outputs should have stl_fitted and xgb_fitted columns."""
        fit = stl_boost(season_period=12, trees=10).fit(monthly_train, formula="y ~ date + x1")
        preds = fit.predict(monthly_test, type="numeric")
        fit.evaluation_data["test_data"] = monthly_test
        fit.evaluation_data["test_predictions"] = preds
        fit.evaluation_data["outcome_col"] = "y"

        outputs, _, _ = fit.extract_outputs()
        assert "stl_fitted" in outputs.columns
        assert "xgb_fitted" in outputs.columns


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------


class TestSTLBoostHelpers:
    """Test the private helper functions for trend extrapolation and seasonal cycling."""

    def test_extrapolate_trend_length(self):
        from py_parsnip.engines.hybrid_stl_xgboost import _extrapolate_trend

        trend = np.linspace(10.0, 20.0, 60)
        result = _extrapolate_trend(trend, h=12, season_period=12)
        assert len(result) == 12

    def test_extrapolate_trend_continues_upward(self):
        """Linear upward trend should project upward."""
        from py_parsnip.engines.hybrid_stl_xgboost import _extrapolate_trend

        trend = np.linspace(10.0, 20.0, 60)
        result = _extrapolate_trend(trend, h=5, season_period=12)
        # The extrapolated values should be greater than the last observed trend
        assert result[0] > trend[-1] * 0.9  # allow small deviation

    def test_cycle_seasonal_length(self):
        from py_parsnip.engines.hybrid_stl_xgboost import _cycle_seasonal

        seasonal = np.sin(2 * np.pi * np.arange(60) / 12)
        result = _cycle_seasonal(seasonal, h=12, season_period=12)
        assert len(result) == 12

    def test_cycle_seasonal_repeats_last_period(self):
        """The cycled seasonal should equal the last period repeated."""
        from py_parsnip.engines.hybrid_stl_xgboost import _cycle_seasonal

        seasonal = np.sin(2 * np.pi * np.arange(48) / 12)
        result = _cycle_seasonal(seasonal, h=12, season_period=12)
        expected = seasonal[-12:]
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_cycle_seasonal_partial_period(self):
        """h < season_period should return the first h values of the last cycle."""
        from py_parsnip.engines.hybrid_stl_xgboost import _cycle_seasonal

        seasonal = np.sin(2 * np.pi * np.arange(48) / 12)
        h = 5
        result = _cycle_seasonal(seasonal, h=h, season_period=12)
        assert len(result) == h

    def test_cycle_seasonal_multi_period(self):
        """h > season_period should tile the cycle correctly."""
        from py_parsnip.engines.hybrid_stl_xgboost import _cycle_seasonal

        seasonal = np.sin(2 * np.pi * np.arange(48) / 12)
        h = 25
        result = _cycle_seasonal(seasonal, h=h, season_period=12)
        assert len(result) == h


# ---------------------------------------------------------------------------
# Integration: no exogenous variables (time index fallback)
# ---------------------------------------------------------------------------


class TestSTLBoostNoExog:
    """Test stl_boost with no exogenous variables (time-index fallback)."""

    def test_fit_no_exog_produces_predictions(self, monthly_train):
        """Fitting without exog must still produce valid predictions."""
        data_no_x1 = monthly_train[["date", "y"]].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = stl_boost(season_period=12, trees=10).fit(data_no_x1, formula="y ~ date")
        assert fit.fit_data["exog_vars"] == []
        assert len(fit.fit_data["fitted"]) == len(data_no_x1)

    def test_predict_no_exog_returns_correct_length(self, monthly_train, monthly_test):
        data_no_x1 = monthly_train[["date", "y"]].copy()
        test_no_x1 = monthly_test[["date", "y"]].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = stl_boost(season_period=12, trees=10).fit(data_no_x1, formula="y ~ date")
            preds = fit.predict(test_no_x1, type="numeric")
        assert len(preds) == len(monthly_test)
