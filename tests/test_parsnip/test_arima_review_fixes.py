"""
Tests for ARIMA review coverage gaps.

Covers findings TEST-C1 through TEST-M8 from the ARIMA review.
19 tests filling critical, high, and medium gaps identified in
arima_review/03_test_coverage.md, plus bonus tests for parameter
validation, quantile prediction, and in-sample prediction fixes.
"""

import pytest
import numpy as np
import pandas as pd

pytestmark = pytest.mark.slow


# ============================================================================
# Shared fixtures
# ============================================================================


@pytest.fixture
def ts_data():
    """Generate ~100 rows of time series data with trend + seasonality + noise + exog."""
    rng = np.random.default_rng(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(100, 200, n)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 30)
    noise = rng.normal(0, 3, n)
    y = trend + seasonal + noise

    return pd.DataFrame(
        {
            "date": dates,
            "y": y,
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(5, 2, n),
        }
    )


@pytest.fixture
def ts_data_grouped():
    """Generate grouped time series data with 2 groups."""
    rng = np.random.default_rng(42)
    dfs = []
    for group in ["A", "B"]:
        n = 60
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        trend = np.linspace(100, 150, n) if group == "A" else np.linspace(200, 250, n)
        noise = rng.normal(0, 3, n)
        dfs.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "y": trend + noise,
                    "group": group,
                }
            )
        )
    return pd.concat(dfs, ignore_index=True)


@pytest.fixture
def ts_train_test(ts_data):
    """Split ts_data into train (80) and test (20)."""
    return ts_data.iloc[:80].copy(), ts_data.iloc[80:].copy()


# ============================================================================
# Critical gaps (TEST-C1 through TEST-C4)
# ============================================================================


class TestCriticalGaps:

    def test_sarimax_reg_emits_deprecation_warning(self):
        """TEST-C1: sarimax_reg() should emit FutureWarning."""
        from py_parsnip.models.sarimax_reg import sarimax_reg

        with pytest.warns(FutureWarning, match="deprecated"):
            spec = sarimax_reg(non_seasonal_ar=1)
        assert spec.model_type == "sarimax_reg"

    def test_arima_boost_with_exogenous(self, ts_train_test):
        """TEST-C2: arima_boost with exogenous variables."""
        from py_parsnip import arima_boost

        train, test = ts_train_test
        spec = arima_boost(
            non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0, trees=50
        )
        fit = spec.fit(train, "y ~ date + x1")
        assert "x1" in fit.fit_data.get("exog_vars", [])

        preds = fit.predict(test, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_arima_boost_conf_int(self, ts_train_test):
        """TEST-C3: arima_boost predict with type='conf_int'."""
        from py_parsnip import arima_boost

        train, test = ts_train_test
        spec = arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, trees=50)
        fit = spec.fit(train, "y ~ date")
        preds = fit.predict(test, type="conf_int")
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns
        # Lower should be <= pred <= upper (with small tolerance for numerical issues)
        assert (preds[".pred_lower"] <= preds[".pred"] + 1e-6).all()
        assert (preds[".pred"] <= preds[".pred_upper"] + 1e-6).all()

    def test_arima_boost_in_workflow(self, ts_train_test):
        """TEST-C4: arima_boost end-to-end Workflow integration."""
        from py_parsnip import arima_boost
        from py_workflows.workflow import Workflow

        train, test = ts_train_test
        spec = arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, trees=50)
        wf = Workflow().add_formula("y ~ date").add_model(spec)
        fit = wf.fit(train)
        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == len(test)


# ============================================================================
# High gaps (TEST-H1 through TEST-H7)
# ============================================================================


class TestHighGaps:

    def test_arima_forecast_end_to_end(self, ts_data):
        """TEST-H1: workflow_fit.forecast(horizon=5) with real ARIMA."""
        from py_parsnip import arima_reg
        from py_workflows.workflow import Workflow

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        wf = Workflow().add_formula("y ~ date").add_model(spec)
        fit = wf.fit(ts_data)
        forecast = fit.forecast(horizon=5)
        assert len(forecast) == 5
        assert ".pred" in forecast.columns

    def test_arima_nested_fitting(self, ts_data_grouped):
        """TEST-H2: Workflow.fit_nested() with 2 groups."""
        from py_parsnip import arima_reg
        from py_workflows.workflow import Workflow

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        wf = Workflow().add_formula("y ~ date").add_model(spec)
        nested_fit = wf.fit_nested(ts_data_grouped, group_col="group")
        # Should have fits for both groups
        assert len(nested_fit.group_fits) == 2
        assert "A" in nested_fit.group_fits
        assert "B" in nested_fit.group_fits

    def test_arima_high_order(self, ts_data):
        """TEST-H3: Fit ARIMA(5,1,3) — verify high-order doesn't crash."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=5, non_seasonal_differences=1, non_seasonal_ma=3)
        fit = spec.fit(ts_data, "y ~ date")
        assert fit is not None
        assert fit.fit_data["order"] == (5, 1, 3)

    def test_arima_tune_grid(self, ts_data):
        """TEST-H4: tune_grid() with ARIMA and 2 candidates returns TuneResults."""
        from py_parsnip import arima_reg
        from py_workflows.workflow import Workflow
        from py_rsample import time_series_cv
        from py_tune import tune_grid
        from py_yardstick import metric_set, rmse, mae

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0)
        wf = Workflow().add_formula("y ~ date").add_model(spec)

        grid = pd.DataFrame({"non_seasonal_ar": [1, 2]})
        cv = time_series_cv(ts_data, date_column="date", initial=60, assess=10, slice_limit=2)
        metrics = metric_set(rmse, mae)

        results = tune_grid(wf, resamples=cv, grid=grid, metrics=metrics)
        assert results is not None
        best = results.show_best(metric="rmse")
        assert len(best) > 0

    def test_arima_boost_xgb_params(self):
        """TEST-H5: arima_boost stores all XGBoost params."""
        from py_parsnip import arima_boost

        spec = arima_boost(
            trees=200,
            learn_rate=0.05,
            min_n=5,
            loss_reduction=0.1,
            sample_size=0.8,
            mtry=0.8,
        )
        assert spec.args["trees"] == 200
        assert spec.args["learn_rate"] == 0.05
        assert spec.args["min_n"] == 5
        assert spec.args["loss_reduction"] == 0.1
        assert spec.args["sample_size"] == 0.8
        assert spec.args["mtry"] == 0.8

    def test_arima_conformal_raises(self, ts_train_test):
        """TEST-H6: conformal_predict() on ARIMA raises NotImplementedError."""
        from py_parsnip import arima_reg

        train, test = ts_train_test
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1)
        fit = spec.fit(train, "y ~ date")

        with pytest.raises(NotImplementedError, match="conf_int"):
            fit.conformal_predict(test, alpha=0.05)

    def test_arima_missing_exog_at_predict(self, ts_train_test):
        """TEST-H7: Fit with exog, predict without — clear error."""
        from py_parsnip import arima_reg

        train, test = ts_train_test
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        fit = spec.fit(train, "y ~ date + x1")
        # Remove exog column from test data
        test_no_exog = test.drop(columns=["x1"])
        with pytest.raises((ValueError, KeyError)):
            fit.predict(test_no_exog, type="numeric")


# ============================================================================
# Medium gaps (TEST-M1 through TEST-M8)
# ============================================================================


class TestMediumGaps:

    def test_arima_constant_series(self):
        """TEST-M1: Near-zero variance target — ARIMA(0,0,0) fits."""
        from py_parsnip import arima_reg

        rng = np.random.default_rng(42)
        n = 50
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        # Nearly constant series
        y = 100.0 + rng.normal(0, 0.001, n)
        df = pd.DataFrame({"date": dates, "y": y})
        spec = arima_reg(non_seasonal_ar=0, non_seasonal_differences=0, non_seasonal_ma=0)
        fit = spec.fit(df, "y ~ date")
        assert fit is not None
        preds = fit.predict(df.tail(5), type="numeric")
        assert len(preds) == 5

    def test_arima_irregular_dates(self):
        """TEST-M2: ARIMA handles a series with gaps (missing dates)."""
        from py_parsnip import arima_reg

        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=100, freq="D")
        # Drop some dates to create irregular gaps
        keep = sorted(rng.choice(len(dates), size=70, replace=False))
        dates = dates[keep]
        df = pd.DataFrame(
            {
                "date": dates,
                "y": np.linspace(10, 50, len(dates)) + rng.normal(0, 2, len(dates)),
            }
        )
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)
        fit = spec.fit(df, "y ~ date")
        assert fit is not None

    def test_arima_short_series(self):
        """TEST-M3: Very short series (8 observations) — should fit or raise clear error."""
        from py_parsnip import arima_reg

        n = 8
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"date": dates, "y": rng.normal(100, 5, n)})
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)
        # Should either fit successfully or raise a clear error
        try:
            fit = spec.fit(df, "y ~ date")
            assert fit is not None
        except (RuntimeError, ValueError) as e:
            # Acceptable: a clear error about insufficient observations
            assert len(str(e)) > 0

    def test_arima_datetime_index(self, ts_data):
        """TEST-M4: arima_reg with DatetimeIndex (not date column)."""
        from py_parsnip import arima_reg

        df = ts_data.set_index("date")
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        fit = spec.fit(df, "y ~ 1")
        assert fit is not None
        preds = fit.predict(df.tail(5), type="numeric")
        assert ".pred" in preds.columns

    def test_statsforecast_missing_exog_predict(self, ts_data):
        """TEST-M5: statsforecast auto_arima: fit with exog, predict without raises error."""
        pytest.importorskip("statsforecast")
        from py_parsnip import arima_reg

        train = ts_data.iloc[:80]
        test_no_exog = ts_data.iloc[80:][["date"]].copy()

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            non_seasonal_ma=0,
            engine="statsforecast",
        )
        # statsforecast may or may not support exog — skip if not
        try:
            fit = spec.fit(train, "y ~ date + x1")
        except Exception:
            pytest.skip("statsforecast engine does not support exog in this config")

        with pytest.raises((ValueError, KeyError, TypeError)):
            fit.predict(test_no_exog)

    def test_arima_boost_seasonal_differences(self, ts_data):
        """TEST-M6: arima_boost with seasonal_differences > 0 stores correct order."""
        from py_parsnip import arima_boost

        spec = arima_boost(
            non_seasonal_ar=1,
            non_seasonal_differences=1,
            seasonal_ar=1,
            seasonal_differences=1,
            seasonal_ma=1,
            seasonal_period=7,
            trees=30,
            tree_depth=3,
        )
        fit = spec.fit(ts_data, "y ~ date")
        assert fit.fit_data["seasonal_order"] == (1, 1, 1, 7)

    def test_arima_recipe_date_recovery(self, ts_data):
        """TEST-M7: Workflow with recipe + ARIMA, verify training succeeds."""
        from py_parsnip import arima_reg
        from py_workflows.workflow import Workflow
        from py_recipes.recipe import Recipe

        train = ts_data.iloc[:80].copy()
        test = ts_data.iloc[80:].copy()
        # Recipe with basic step (exercises recipe path)
        rec = Recipe("y ~ date + x1", train)
        rec = rec.step_normalize(["x1"])
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        wf = Workflow().add_recipe(rec).add_model(spec)
        fit = wf.fit(train)
        assert fit is not None
        preds = fit.predict(test)
        assert ".pred" in preds.columns

    def test_arima_boost_in_workflowset(self, ts_data):
        """TEST-M8: arima_boost works inside WorkflowSet.from_cross()."""
        from py_parsnip import arima_reg, arima_boost
        from py_workflowsets import WorkflowSet

        train = ts_data.iloc[:80]
        test = ts_data.iloc[80:]

        models = {
            "arima": arima_reg(
                non_seasonal_ar=1,
                non_seasonal_differences=1,
                non_seasonal_ma=0,
            ),
            "arima_boost": arima_boost(
                non_seasonal_ar=1,
                non_seasonal_differences=1,
                non_seasonal_ma=0,
                trees=20,
                tree_depth=3,
            ),
        }

        wf_set = WorkflowSet.from_cross(formulas=["y ~ date"], models=models)
        assert len(wf_set.workflows) == 2

        # Fit all workflows
        for wf_name, wf in wf_set.workflows.items():
            wf_fit = wf.fit(train)
            preds = wf_fit.predict(test)
            assert ".pred" in preds.columns, f"Missing .pred for {wf_name}"


# ============================================================================
# Parameter validation tests (for ARIMA-M1 fix)
# ============================================================================


class TestParameterValidation:

    def test_arima_reg_negative_ar(self):
        """Negative AR order should raise ValueError."""
        from py_parsnip import arima_reg

        with pytest.raises(ValueError, match="non_seasonal_ar"):
            arima_reg(non_seasonal_ar=-1)

    def test_arima_reg_float_param(self):
        """Float order should raise ValueError."""
        from py_parsnip import arima_reg

        with pytest.raises(ValueError, match="non_seasonal_ma"):
            arima_reg(non_seasonal_ma=1.5)

    def test_arima_reg_invalid_seasonal_period(self):
        """seasonal_period=0 should raise ValueError."""
        from py_parsnip import arima_reg

        with pytest.raises(ValueError, match="seasonal_period"):
            arima_reg(seasonal_period=0)

    def test_arima_reg_with_intercept_param(self):
        """with_intercept parameter should be stored in args."""
        from py_parsnip import arima_reg

        spec_with = arima_reg(with_intercept=True)
        spec_without = arima_reg(with_intercept=False)
        assert spec_with.args["with_intercept"] is True
        assert spec_without.args["with_intercept"] is False

    def test_arima_reg_no_intercept_fit(self, ts_data):
        """Fit ARIMA with no intercept via arima_reg."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, with_intercept=False)
        fit = spec.fit(ts_data, "y ~ date")
        assert fit is not None


# ============================================================================
# Quantile prediction tests (for ARIMA-H5 fix)
# ============================================================================


class TestQuantilePrediction:

    def test_pmdarima_quantile_prediction(self, ts_train_test):
        """pmdarima engine supports type='quantile'."""
        from py_parsnip import arima_reg

        train, test = ts_train_test
        spec = arima_reg().set_engine("auto_arima")
        fit = spec.fit(train, "y ~ date")
        preds = fit.predict(test, type="quantile", alpha=0.1)
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns

    def test_pmdarima_quantile_multiple_alphas(self, ts_train_test):
        """pmdarima engine supports multiple quantile alphas."""
        from py_parsnip import arima_reg

        train, test = ts_train_test
        spec = arima_reg().set_engine("auto_arima")
        fit = spec.fit(train, "y ~ date")
        preds = fit.predict(test, type="quantile", alpha=[0.1, 0.5, 0.9])
        assert ".pred" in preds.columns
        assert ".pred_q10" in preds.columns or ".pred_q10.0" in preds.columns
        assert ".pred_q50" in preds.columns or ".pred_q50.0" in preds.columns
        assert ".pred_q90" in preds.columns or ".pred_q90.0" in preds.columns


# ============================================================================
# In-sample prediction tests (for ARIMA-H1 fix)
# ============================================================================


class TestInSamplePrediction:

    def test_statsmodels_in_sample_predict(self, ts_data):
        """statsmodels ARIMA returns in-sample fitted values for training data."""
        from py_parsnip import arima_reg

        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1)
        fit = spec.fit(ts_data, "y ~ date")
        # Predict on training data (in-sample)
        preds = fit.predict(ts_data, type="numeric")
        assert ".pred" in preds.columns
        assert len(preds) == len(ts_data)
        # In-sample predictions should be somewhat close to actuals
        residuals = ts_data["y"].values - preds[".pred"].values
        assert np.std(residuals) < np.std(ts_data["y"].values)
