"""Regression tests for FINDING R2: univariate nested fits must build
autoregressive features from the outcome.

Background
----------
In a nested fit (``Workflow.fit_nested`` / per-group prep), a *univariate*
series has only the outcome as a numeric column — there are no numeric
predictors. Autoregressive recipe steps (``step_lag`` / ``step_rolling`` / …)
must therefore lag the outcome itself.

The non-nested ``fit()`` path preps the recipe on the full data (outcome
present), so ``resolve_step_columns``'s univariate ``all_numeric()`` fallback
fires and lag features are built from the outcome. The nested path used to drop
the outcome before per-group / global prep, which left a univariate frame with
NO numeric columns at all — so the fallback could not fire, lag/rolling steps
silently resolved to ``[]`` (no features), and the group then failed to fit
with "at least one array or dtype is required".

The fix threads the outcome into the nested prep path *only* for the univariate
case, so:

  * univariate nested fits build autoregressive features from the outcome
    exactly like the non-nested ``fit()`` path, and
  * multivariate nested fits still EXCLUDE the outcome from predictor-derived
    features (leak protection is untouched).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes.recipe import Recipe
from py_workflows.workflow import workflow


def _univariate_panel(n_per_group=60, groups=("A", "B"), seed=0):
    """Two-group panel where the outcome ('sales') is the only numeric column."""
    rng = np.random.default_rng(seed)
    frames = []
    for g in groups:
        dates = pd.date_range("2020-01-01", periods=n_per_group, freq="D")
        sales = np.cumsum(rng.normal(0, 1, n_per_group)) + 100.0
        frames.append(pd.DataFrame({"group": g, "date": dates, "sales": sales}))
    return pd.concat(frames, ignore_index=True)


def _multivariate_panel(n_per_group=60, groups=("A", "B"), seed=1):
    """Two-group panel WITH numeric predictors x1, x2 plus the outcome 'sales'."""
    rng = np.random.default_rng(seed)
    frames = []
    for g in groups:
        dates = pd.date_range("2020-01-01", periods=n_per_group, freq="D")
        x1 = rng.normal(0, 1, n_per_group)
        x2 = rng.normal(5, 2, n_per_group)
        sales = 100.0 + 2.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n_per_group)
        frames.append(pd.DataFrame({"group": g, "date": dates, "x1": x1, "x2": x2, "sales": sales}))
    return pd.concat(frames, ignore_index=True)


def _coef_variables(nested_fit):
    _, coef, _ = nested_fit.extract_outputs()
    assert "variable" in coef.columns, f"coef columns: {coef.columns.tolist()}"
    return sorted(coef["variable"].astype(str).unique().tolist())


class TestUnivariateNestedAutoregressiveFeatures:
    """R2: univariate nested fits must produce non-empty lag features."""

    def test_step_lag_builds_outcome_lags_per_group(self):
        """step_lag(lags=[1,7]) on a univariate panel must lag the OUTCOME for
        every group, mirroring the non-nested fit() path."""
        df = _univariate_panel()
        rec = Recipe(df, "sales ~ .").step_lag(lags=[1, 7]).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # min_group_size small so per-group prep is used (not the global fallback)
            nested_fit = wf.fit_nested(df, group_col="group", min_group_size=10)

        variables = _coef_variables(nested_fit)
        lag_vars = [v for v in variables if "sales_lag" in v]
        # Both lags must be present (this is exactly what regressed to []).
        assert "sales_lag_1" in lag_vars, variables
        assert "sales_lag_7" in lag_vars, variables

    def test_nested_matches_non_nested_lag_features(self):
        """The univariate nested fit must produce the SAME autoregressive
        features as the non-nested fit() on a single series."""
        df = _univariate_panel(groups=("A",))
        single = df.drop(columns=["group"]).reset_index(drop=True)

        rec_single = Recipe(single, "sales ~ .").step_lag(lags=[1, 7]).step_naomit()
        wf_single = workflow().add_recipe(rec_single).add_model(linear_reg())

        rec_nested = Recipe(df, "sales ~ .").step_lag(lags=[1, 7]).step_naomit()
        wf_nested = workflow().add_recipe(rec_nested).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            single_fit = wf_single.fit(single)
            nested_fit = wf_nested.fit_nested(df, group_col="group", min_group_size=10)

        _, single_coef, _ = single_fit.extract_outputs()
        single_lags = {v for v in single_coef["variable"].astype(str) if "sales_lag" in v}
        nested_lags = {v for v in _coef_variables(nested_fit) if "sales_lag" in v}
        assert single_lags == nested_lags == {"sales_lag_1", "sales_lag_7"}

    def test_fitted_values_finite(self):
        """Every group's in-sample fitted values must be finite (the model
        actually fit on real autoregressive features)."""
        df = _univariate_panel()
        rec = Recipe(df, "sales ~ .").step_lag(lags=[1, 7]).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested_fit = wf.fit_nested(df, group_col="group", min_group_size=10)

        outputs, _, _ = nested_fit.extract_outputs()
        assert "fitted" in outputs.columns
        fitted = pd.to_numeric(outputs["fitted"], errors="coerce")
        assert len(fitted) > 0
        assert np.isfinite(fitted).all(), "Some fitted values are NaN/inf"
        # Features were genuinely built for each group.
        assert set(outputs["group"].unique()) == {"A", "B"}

    def test_univariate_nested_finite_forecast(self):
        """A univariate nested fit must produce a finite forecast for every
        group. Uses date features (forecast-friendly) so the forecast path is
        exercised end-to-end without recursive-lag reconstruction."""
        df = _univariate_panel(n_per_group=80)
        rec = Recipe(df, "sales ~ .").step_date(
            "date", features=["month", "dayofweek"], keep_original_date=True
        )
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested_fit = wf.fit_nested(df, group_col="group", min_group_size=10)
            fc = nested_fit.forecast(horizon=7)

        assert ".pred" in fc.columns, fc.columns.tolist()
        preds = pd.to_numeric(fc[".pred"], errors="coerce")
        assert len(preds) == 7 * 2  # horizon x groups
        assert np.isfinite(preds).all(), "Forecast contains NaN/inf"

    def test_global_fallback_small_group_univariate(self):
        """When a univariate group is too small for per-group prep it falls back
        to the GLOBAL recipe — that path must also build outcome lags (the
        global prep was the second regressed site)."""
        df = _univariate_panel(n_per_group=40)
        rec = Recipe(df, "sales ~ .").step_lag(lags=[1, 7]).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # min_group_size larger than each group -> global recipe fallback used
            nested_fit = wf.fit_nested(
                df, group_col="group", min_group_size=100, allow_pooled_fallback=True
            )

        lag_vars = [v for v in _coef_variables(nested_fit) if "sales_lag" in v]
        assert "sales_lag_1" in lag_vars
        assert "sales_lag_7" in lag_vars


class TestMultivariateNestedLeakProtection:
    """R2: the fix must NOT weaken multivariate leak protection."""

    def test_outcome_excluded_from_predictor_lags(self):
        """With numeric predictors present, default step_lag must lag the
        PREDICTORS only — never the outcome (that would leak the target)."""
        df = _multivariate_panel()
        rec = Recipe(df, "sales ~ .").step_lag(lags=[1]).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested_fit = wf.fit_nested(df, group_col="group", min_group_size=10)

        variables = _coef_variables(nested_fit)
        # Predictors are lagged ...
        assert any("x1_lag" in v for v in variables), variables
        assert any("x2_lag" in v for v in variables), variables
        # ... but the OUTCOME is never lagged (leak protection intact).
        assert not any("sales_lag" in v for v in variables), variables

    def test_multivariate_finite_and_groups(self):
        """Multivariate nested fit still produces finite fitted values for all
        groups (sanity: the fix did not break the common path)."""
        df = _multivariate_panel()
        rec = Recipe(df, "sales ~ .").step_lag(lags=[1]).step_naomit()
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nested_fit = wf.fit_nested(df, group_col="group", min_group_size=10)

        outputs, _, _ = nested_fit.extract_outputs()
        fitted = pd.to_numeric(outputs["fitted"], errors="coerce")
        assert np.isfinite(fitted).all()
        assert set(outputs["group"].unique()) == {"A", "B"}


class TestIsUnivariateNumericHelper:
    """Unit tests for the _is_univariate_numeric guard that drives the fix."""

    def test_true_when_outcome_only_numeric(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=5),
                "sales": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        assert workflow()._is_univariate_numeric(df, "sales") is True

    def test_false_when_numeric_predictors_present(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=5),
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
                "sales": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        assert workflow()._is_univariate_numeric(df, "sales") is False

    def test_false_when_outcome_absent(self):
        df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3)})
        assert workflow()._is_univariate_numeric(df, "sales") is False


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
