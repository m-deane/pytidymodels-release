"""
Tests for Hybrid TS-SHAP (Theme-C / I6).

Two layers:
  * Mock-fit tests — fast detection / schema checks against a synthetic hybrid
    fit that injects an explicit booster feature matrix.
  * Real-fit integration tests (I6) — fit genuine arima_boost / prophet_boost
    models and assert the attribution is REAL (booster tree SHAP is additive to
    the actual booster prediction; ARIMA exog trend attribution matches the
    fitted coefficients), with honesty flags set where a component is genuinely
    undecomposable. These prove the path is non-proxy where supported.
"""

import numpy as np
import pandas as pd
import pytest

from py_interpret.hybrid_shap import is_hybrid_fit, explain_hybrid

pytestmark = pytest.mark.slow


class MockHybridFit:
    """Mock a hybrid booster fit with xgb_model + trend components."""

    def __init__(self, n=50, n_features=3):
        from sklearn.ensemble import GradientBoostingRegressor

        rng = np.random.RandomState(42)
        X = rng.normal(0, 1, (n, n_features))
        trend = np.linspace(100, 200, n)
        residuals = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.5, n)

        xgb = GradientBoostingRegressor(n_estimators=20, random_state=42)
        X_df = pd.DataFrame(X, columns=[f"x{i+1}" for i in range(n_features)])
        xgb.fit(X_df, residuals)

        self.fit_data = {
            "arima_model": "mock_arima",
            "xgb_model": xgb,
            "arima_fitted": trend,
            "xgb_fitted": xgb.predict(X_df),
            "fitted": trend + xgb.predict(X_df),
            "y_train": pd.Series(trend + residuals),
            "X_boost_train": X_df,
            "residuals": residuals - xgb.predict(X_df),
        }


class MockNonHybridFit:
    """Mock a regular (non-hybrid) fit."""

    def __init__(self):
        self.fit_data = {
            "model": "some_model",
            "fitted": np.array([1, 2, 3]),
        }


class TestIsHybridFit:
    """Tests for hybrid fit detection."""

    def test_detects_arima_hybrid(self):
        fit = MockHybridFit()
        assert is_hybrid_fit(fit)

    def test_rejects_non_hybrid(self):
        fit = MockNonHybridFit()
        assert not is_hybrid_fit(fit)

    def test_rejects_no_fit_data(self):
        class NoFitData:
            pass

        assert not is_hybrid_fit(NoFitData())

    def test_detects_prophet_hybrid(self):
        class ProphetHybrid:
            fit_data = {"prophet_model": "mock", "xgb_model": "mock"}

        assert is_hybrid_fit(ProphetHybrid())


class TestExplainHybridMock:
    """Schema / structural tests against the mock hybrid fit."""

    def setup_method(self):
        pytest.importorskip("shap")

    @pytest.fixture
    def hybrid_fit(self):
        return MockHybridFit(n=50, n_features=3)

    def test_returns_dataframe(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_output_columns(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        required = {
            "observation_id",
            "variable",
            "shap_value",
            "abs_shap",
            "component",
            "trend_contribution",
            "booster_contribution",
            "prediction",
            "base_value",
            "feature_value",
            "attribution_path",
            "explainability_flag",
        }
        assert required.issubset(set(result.columns))

    def test_booster_rows_present(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        assert "booster" in result["component"].unique()

    def test_booster_features_match_training(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        booster = result[result["component"] == "booster"]
        features = set(booster["variable"].unique())
        assert features == {"x1", "x2", "x3"}

    def test_trend_contribution_is_trend_fitted(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        trend_vals = result.groupby("observation_id")["trend_contribution"].first().values
        expected = hybrid_fit.fit_data["arima_fitted"]
        np.testing.assert_allclose(trend_vals, expected, rtol=1e-6)

    def test_prediction_is_trend_plus_booster(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        per_obs = result.groupby("observation_id").first()
        np.testing.assert_allclose(
            per_obs["prediction"].values,
            per_obs["trend_contribution"].values + per_obs["booster_contribution"].values,
            rtol=1e-6,
        )

    def test_abs_shap_is_absolute(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        np.testing.assert_allclose(
            result["abs_shap"].values,
            np.abs(result["shap_value"].values),
            atol=1e-10,
            equal_nan=True,
        )

    def test_booster_attribution_path_labelled(self, hybrid_fit):
        result = explain_hybrid(hybrid_fit)
        booster = result[result["component"] == "booster"]
        assert (booster["attribution_path"] == "booster_tree_shap").all()

    def test_no_xgb_model_raises(self):
        class BadFit:
            fit_data = {"arima_model": "x"}

        with pytest.raises(ValueError, match="No xgb_model"):
            explain_hybrid(BadFit())


# ---------------------------------------------------------------------------
# Real-fit integration tests (I6) — genuine, non-proxy attribution.
# ---------------------------------------------------------------------------


def _make_ts(n=70, with_exog=True, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(10.0, 20.0, n)
    if with_exog:
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        y = trend + 2.0 * x1 - 1.0 * x2 + rng.normal(0, 0.3, n)
        return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
    y = trend + rng.normal(0, 0.3, n)
    return pd.DataFrame({"date": dates, "y": y})


@pytest.fixture(scope="module")
def real_arima_boost_exog():
    pytest.importorskip("xgboost")
    pytest.importorskip("statsmodels")
    pytest.importorskip("shap")
    import warnings

    from py_parsnip.models.arima_boost import arima_boost

    df = _make_ts(n=70, with_exog=True)
    spec = (
        arima_boost(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
            trees=20,
        )
        .set_engine("hybrid_arima_xgboost")
        .set_mode("regression")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = spec.fit(df, "y ~ date + x1 + x2")
    return fit, df


@pytest.fixture(scope="module")
def real_arima_boost_no_exog():
    pytest.importorskip("xgboost")
    pytest.importorskip("statsmodels")
    pytest.importorskip("shap")
    import warnings

    from py_parsnip.models.arima_boost import arima_boost

    df = _make_ts(n=70, with_exog=False)
    spec = (
        arima_boost(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
            trees=15,
        )
        .set_engine("hybrid_arima_xgboost")
        .set_mode("regression")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = spec.fit(df, "y ~ date")
    return fit, df


class TestRealArimaBoostExog:
    """arima_boost WITH exogenous regressors: both components decomposable."""

    def test_is_hybrid(self, real_arima_boost_exog):
        fit, _ = real_arima_boost_exog
        assert is_hybrid_fit(fit)

    def test_booster_uses_real_exog_features(self, real_arima_boost_exog):
        fit, _ = real_arima_boost_exog
        res = explain_hybrid(fit)
        booster = res[res["component"] == "booster"]
        assert set(booster["variable"].unique()) == {"x1", "x2"}
        # Reconstruction must be the genuine engine matrix, not a fallback.
        assert res.attrs["booster_feature_source"] == "exog_reconstruction"

    def test_booster_shap_is_nonproxy_additive(self, real_arima_boost_exog):
        """Booster SHAP must reconstruct the ACTUAL booster prediction.

        sum(shap) + base_value == xgb_fitted (booster_contribution) within tol.
        A proxy (e.g. coefficient magnitude) could not satisfy this exactly.
        """
        fit, _ = real_arima_boost_exog
        res = explain_hybrid(fit)
        booster = res[res["component"] == "booster"]
        for oid in booster["observation_id"].unique():
            sub = booster[booster["observation_id"] == oid]
            recon = sub["shap_value"].sum() + sub["base_value"].iloc[0]
            actual = sub["booster_contribution"].iloc[0]
            assert abs(recon - actual) < 1e-4

    def test_booster_shap_values_are_nonzero(self, real_arima_boost_exog):
        """Real SHAP produces nonzero attributions for predictive features."""
        fit, _ = real_arima_boost_exog
        res = explain_hybrid(fit)
        booster = res[res["component"] == "booster"]
        # The booster genuinely uses x1/x2, so most attributions are nonzero.
        assert (booster["shap_value"].abs() > 1e-9).mean() > 0.5

    def test_trend_attribution_path_is_arima_coef(self, real_arima_boost_exog):
        fit, _ = real_arima_boost_exog
        res = explain_hybrid(fit)
        trend = res[res["component"] == "trend"]
        assert (trend["attribution_path"] == "trend_arima_coef").all()
        # Genuine path => no undecomposable flag.
        assert trend["explainability_flag"].isna().all()

    def test_trend_arima_attribution_matches_coefficients(self, real_arima_boost_exog):
        """ARIMA exog trend attribution must equal beta_k*(x_k - mean) exactly.

        This is the genuine decomposition, NOT a magnitude proxy — verified
        against the fitted state-space coefficients.
        """
        fit, df = real_arima_boost_exog
        res = explain_hybrid(fit)
        params = fit.fit_data["arima_model"].params
        for feat in ("x1", "x2"):
            beta = float(params[feat])
            x = df[feat].to_numpy(dtype=float)
            expected = beta * (x - x.mean())
            got = (
                res[res["variable"] == f"{feat}__trend"]
                .sort_values("observation_id")["shap_value"]
                .to_numpy()
            )
            np.testing.assert_allclose(got, expected, atol=1e-8)

    def test_fit_explain_routes_to_hybrid(self, real_arima_boost_exog):
        """The public fit.explain() API must route hybrid fits to this path."""
        fit, df = real_arima_boost_exog
        res = fit.explain(df)
        assert "attribution_path" in res.columns
        assert set(res["attribution_path"].dropna().unique()) == {
            "booster_tree_shap",
            "trend_arima_coef",
        }


class TestRealArimaBoostNoExog:
    """arima_boost WITHOUT exog: booster real, trend honestly undecomposable."""

    def test_booster_uses_verified_time_index(self, real_arima_boost_no_exog):
        fit, _ = real_arima_boost_no_exog
        res = explain_hybrid(fit)
        # No exog: booster fit on the time index, reconstructed + verified.
        assert res.attrs["booster_feature_source"] == "time_index_reconstruction"
        booster = res[res["component"] == "booster"]
        assert "time_index" in booster["variable"].unique()

    def test_booster_shap_still_additive(self, real_arima_boost_no_exog):
        fit, _ = real_arima_boost_no_exog
        res = explain_hybrid(fit)
        booster = res[res["component"] == "booster"]
        for oid in booster["observation_id"].unique():
            sub = booster[booster["observation_id"] == oid]
            recon = sub["shap_value"].sum() + sub["base_value"].iloc[0]
            actual = sub["booster_contribution"].iloc[0]
            assert abs(recon - actual) < 1e-4

    def test_trend_flagged_undecomposable_not_faked(self, real_arima_boost_no_exog):
        """No exog => no honest per-feature trend attribution: flag, don't fake."""
        fit, _ = real_arima_boost_no_exog
        res = explain_hybrid(fit)
        trend = res[res["component"] == "trend"]
        assert (trend["attribution_path"] == "trend_undecomposable").all()
        assert (trend["explainability_flag"] == "undecomposable_trend").all()
        # Exactly one honest summary row per observation, no fabricated split.
        assert (trend["variable"] == "__trend__").all()


class TestRealProphetBoost:
    """prophet_boost: booster real (exog), trend honestly undecomposable."""

    @pytest.fixture(scope="class")
    def real_prophet_boost_exog(self):
        pytest.importorskip("xgboost")
        pytest.importorskip("prophet")
        pytest.importorskip("shap")
        import warnings

        from py_parsnip.models.prophet_boost import prophet_boost

        df = _make_ts(n=80, with_exog=True, seed=1)
        spec = prophet_boost(trees=20).set_engine("hybrid_prophet_xgboost").set_mode("regression")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = spec.fit(df, "y ~ date + x1 + x2")
        return fit, df

    def test_is_hybrid(self, real_prophet_boost_exog):
        fit, _ = real_prophet_boost_exog
        assert is_hybrid_fit(fit)

    def test_booster_real_exog_shap_additive(self, real_prophet_boost_exog):
        fit, _ = real_prophet_boost_exog
        res = explain_hybrid(fit)
        assert res.attrs["booster_feature_source"] == "exog_reconstruction"
        booster = res[res["component"] == "booster"]
        assert set(booster["variable"].unique()) == {"x1", "x2"}
        for oid in booster["observation_id"].unique():
            sub = booster[booster["observation_id"] == oid]
            recon = sub["shap_value"].sum() + sub["base_value"].iloc[0]
            actual = sub["booster_contribution"].iloc[0]
            assert abs(recon - actual) < 1e-4

    def test_prophet_trend_flagged_undecomposable(self, real_prophet_boost_exog):
        """Prophet trend has no honest per-feature attribution: must be flagged."""
        fit, _ = real_prophet_boost_exog
        res = explain_hybrid(fit)
        trend = res[res["component"] == "trend"]
        assert (trend["attribution_path"] == "trend_undecomposable").all()
        assert (trend["explainability_flag"] == "undecomposable_trend").all()
