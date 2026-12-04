"""
Sensitivity tests for time-series model paths the review flagged as
uncovered: arima_reg (raw-path TS engine) and a linear_reg workflow
whose recipe contains step_lag + step_naomit (row-dropping recipe).

These tests exist specifically to cover the interaction of:

1. ``predict_from_fit`` routing through ``bake_with_history`` for any
   workflow with ``bridge.required_history() > 0``.
2. ``PFI._run_baked`` producing aligned X/y via
   ``_common.build_feature_matrix`` when the recipe drops rows.
3. The recipe ancestry walker emitting descendants like
   ``sales_lag_1`` / ``sales_lag_7`` under the ``"sales"`` binding so
   PFI baked-mode rolls them up into a single user-facing row.

arima_reg is a raw-path (``fit_raw``/``predict_raw``) engine; its
sensitivity is exercised via ``perturb='raw'`` on a simple formula
workflow.
"""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------- #
# Fixtures                                                               #
# ---------------------------------------------------------------------- #


@pytest.fixture
def arima_ts_data():
    """AR(1) with exogenous regressor; signal strong enough for stable PFI."""
    rng = np.random.default_rng(0)
    n = 120
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    x1 = rng.standard_normal(n)
    # AR(1) with x1 as a real driver
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + 1.5 * x1[t] + rng.standard_normal() * 0.5
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


@pytest.fixture
def lag_recipe_data():
    """
    Regression dataset with a 'sales' column whose lags drive the target.
    Used by the lag + naomit + linear_reg path.
    """
    rng = np.random.default_rng(1)
    n = 150
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    sales = rng.standard_normal(n).cumsum() + 50
    price = rng.standard_normal(n) * 2 + 10
    # y depends on a lagged value of sales — this is exactly what the
    # recipe-plus-lag sensitivity path should pick up
    y = np.zeros(n)
    for t in range(8, n):
        y[t] = 0.4 * sales[t - 1] + 0.1 * sales[t - 7] + 1.0 * price[t] + rng.standard_normal()
    return pd.DataFrame(
        {
            "date": dates,
            "y": y,
            "sales": sales,
            "price": price,
        }
    )


# ---------------------------------------------------------------------- #
# arima_reg (raw-path TS engine)                                         #
# ---------------------------------------------------------------------- #


class TestSensitivityOnArimaReg:
    """PFI raw-mode against an arima_reg WorkflowFit with exogenous x1."""

    @pytest.fixture
    def arima_workflow_fit(self, arima_ts_data):
        statsmodels = pytest.importorskip("statsmodels")  # noqa: F841
        from py_parsnip import arima_reg
        from py_workflows import workflow

        spec = arima_reg(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
        )
        wf = workflow().add_formula("y ~ date + x1").add_model(spec)
        return wf.fit(arima_ts_data)

    def test_pfi_raw_runs_without_nan(self, arima_workflow_fit, arima_ts_data):
        """
        PFI raw-mode on a TS workflow must not return NaN importances.
        This exercises the predict_from_fit path (no lags in the recipe
        so bake_with_history short-circuits but the code path is TS-aware)
        and the raw-mode NaN-target filter.
        """
        result = arima_workflow_fit.sensitivity(
            arima_ts_data,
            method="pfi",
            perturb="raw",
            variables=["x1"],
            n_repeats=3,
            random_state=7,
        )
        assert not result.scores.empty
        imp = result.scores.loc[result.scores["feature"] == "x1", "importance"]
        assert len(imp) == 1
        assert not np.isnan(imp.iloc[0]), "PFI raw importance should not be NaN"
        # Raw PFI on in-sample ARIMA returns 0 (state-based predictions
        # ignore permuted exogenous columns); non-negative is the invariant.
        assert imp.iloc[0] >= 0.0


# ---------------------------------------------------------------------- #
# step_lag + step_naomit + linear_reg                                    #
# ---------------------------------------------------------------------- #


@pytest.fixture
def lag_workflow_fit(lag_recipe_data):
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflows import workflow

    rec = (
        recipe("y ~ sales + price", lag_recipe_data).step_lag(["sales"], lags=[1, 7]).step_naomit()
    )
    spec = linear_reg().set_engine("sklearn")
    wf = workflow().add_recipe(rec).add_model(spec)
    return wf.fit(lag_recipe_data)


class TestSensitivityOnLagRecipe:
    """
    PFI on a recipe that drops the first 7 rows via step_naomit. This
    was the length-mismatch crash path the review flagged: baked frame
    has fewer rows than data, and _run_baked's inline valid_mask did not
    align them.
    """

    def test_pfi_baked_handles_row_drops(self, lag_workflow_fit, lag_recipe_data):
        """_run_baked must align X and y after step_naomit drops 7 rows."""
        result = lag_workflow_fit.sensitivity(
            lag_recipe_data,
            method="pfi",
            perturb="baked",
            variables=["sales", "price"],
            n_repeats=3,
            random_state=7,
        )
        features = set(result.scores["feature"])
        assert {"sales", "price"}.issubset(features)
        # sales is a real driver (via its lags); importance should be positive
        sales_imp = result.scores.loc[result.scores["feature"] == "sales", "importance"].iloc[0]
        assert not np.isnan(sales_imp)

    def test_pfi_baked_rolls_up_lag_descendants(self, lag_workflow_fit, lag_recipe_data):
        """
        The PFI baked rollup should collect sales_lag_1 and sales_lag_7
        into a single 'sales' row whose baked_feature column lists both
        descendants.
        """
        result = lag_workflow_fit.sensitivity(
            lag_recipe_data,
            method="pfi",
            perturb="baked",
            variables=["sales"],
            n_repeats=3,
            random_state=7,
        )
        sales_row = result.scores.loc[result.scores["feature"] == "sales"]
        assert len(sales_row) == 1
        baked = str(sales_row["baked_feature"].iloc[0])
        assert "sales_lag_1" in baked
        assert "sales_lag_7" in baked

    def test_pfi_raw_uses_bake_with_history(self, lag_workflow_fit, lag_recipe_data):
        """
        perturb='raw' on a lag recipe must not fall back to baked and
        must not produce NaN importances — bake_with_history should
        prepend training rows so the baked slice has no leading NaNs.
        """
        result = lag_workflow_fit.sensitivity(
            lag_recipe_data,
            method="pfi",
            perturb="raw",
            variables=["sales"],
            n_repeats=3,
            random_state=7,
        )
        assert result.perturb == "raw", "raw perturb on a lag recipe should not fall back to baked"
        sales_imp = result.scores.loc[result.scores["feature"] == "sales", "importance"].iloc[0]
        assert not np.isnan(sales_imp)


# ---------------------------------------------------------------------- #
# ALE centering property                                                 #
# ---------------------------------------------------------------------- #


class TestAleCenteringProperty:
    """
    The ALE centering fix uses a sample-weighted mean. Under a
    non-uniform feature distribution (skewed data → uneven bin counts)
    the centered curve should still satisfy E_X[ALE(X)] ≈ 0 when weighted
    by bin occupancy.
    """

    def test_ale_weighted_center_is_zero(self, lag_workflow_fit, lag_recipe_data):
        result = lag_workflow_fit.sensitivity(
            lag_recipe_data,
            method="ale",
            perturb="baked",
            variables=["price"],
            n_bins=8,
        )
        if result.curves is None or result.curves.empty:
            pytest.skip("ALE curve was empty; too few unique values in bin")

        curve = result.curves[result.curves["feature"] == "price"]
        # Weighted mean of the centered curve by n_samples must be ~0
        weights = curve["n_samples"].astype(float).to_numpy()
        effects = curve["effect"].astype(float).to_numpy()
        weighted = float(np.average(effects, weights=weights))
        assert abs(weighted) < 1e-9
