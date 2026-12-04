"""
Tests for the dynamic (time-varying-coefficient) Bayesian regression engine.

``dynamic_reg().set_engine("pymc")`` is a Dynamic Linear Model: the
intercept and each predictor's coefficient follow an independent Gaussian
random walk over time, rather than being fixed constants as in
``linear_reg``. Raw-path time series model (requires a date column, like
arima_reg/prophet_reg).

Uses small synthetic datasets for fast MCMC sampling:
- N = 80 observations
- chains = 2
- draws = 400
- tune = 300
"""

import pytest
import pandas as pd
import numpy as np

pytestmark = pytest.mark.slow

try:
    import pymc as pm
    import arviz as az

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_parsnip import dynamic_reg
from py_workflows import workflow


@pytest.fixture
def drifting_coef_data():
    """A single predictor whose true coefficient drifts linearly from 2.0
    down to 0.5 over the training window -- a fixed-coefficient linear_reg
    could not track this, but dynamic_reg's random-walk coefficients should."""
    rng = np.random.default_rng(7)
    n = 80
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    x1 = rng.standard_normal(n)
    true_beta = np.linspace(2.0, 0.5, n)
    y = true_beta * x1 + rng.standard_normal(n) * 0.2
    return pd.DataFrame({"date": dates, "x1": x1, "y": y}), true_beta


def _pymc_spec():
    return dynamic_reg().set_engine(
        "pymc", chains=2, draws=400, tune=300, progressbar=False, random_seed=0
    )


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestDynamicRegFit:
    def test_fit_basic(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        assert fit is not None
        assert fit.fit.fit_data["n_obs"] == len(df)
        assert "coef_trace" in fit.fit.fit_data
        assert "beta_x1" in fit.fit.fit_data["coef_trace"]
        assert len(fit.fit.fit_data["coef_trace"]["beta_x1"]) == len(df)

    def test_coefficient_trajectory_tracks_true_drift(self, drifting_coef_data):
        """The core claim of this engine: the estimated coefficient should
        actually MOVE over time to follow the true drifting relationship,
        not settle on one fixed value like linear_reg would."""
        df, true_beta = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        beta_trace = fit.fit.fit_data["coef_trace"]["beta_x1"]
        # Early estimate should be close to the true early value (~2.0),
        # late estimate close to the true late value (~0.5) -- and the two
        # must clearly differ from each other (proving genuine drift, not a
        # single fixed estimate).
        early_estimate = np.mean(beta_trace[:10])
        late_estimate = np.mean(beta_trace[-10:])
        assert abs(early_estimate - true_beta[:10].mean()) < 0.5
        assert abs(late_estimate - true_beta[-10:].mean()) < 0.5
        assert early_estimate - late_estimate > 0.5  # unambiguous drift

    def test_no_exogenous_predictors_still_fits_local_level(self):
        """y ~ 1 (no predictors) should still fit as a pure local-level
        (random-walk intercept) model."""
        rng = np.random.default_rng(3)
        n = 60
        dates = pd.date_range("2021-01-01", periods=n, freq="D")
        level = np.cumsum(rng.standard_normal(n) * 0.05) + 5.0
        y = level + rng.standard_normal(n) * 0.1
        df = pd.DataFrame({"date": dates, "y": y})

        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ 1").add_model(spec)
        fit = wf.fit(df)
        assert fit.fit.fit_data["n_features"] == 0
        assert fit.fit.fit_data["exog_vars"] == []


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestDynamicRegPredict:
    def test_in_sample_prediction_matches_fitted(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        preds = fit.predict(df.iloc[:5])
        np.testing.assert_allclose(preds[".pred"].values, fit.fit.fit_data["fitted"][:5], atol=1e-8)

    def test_out_of_sample_forecast_uses_last_state(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        future_dates = pd.date_range(
            df["date"].iloc[-1] + pd.Timedelta(days=1), periods=5, freq="D"
        )
        rng = np.random.default_rng(9)
        future = pd.DataFrame({"date": future_dates, "x1": rng.standard_normal(5)})

        preds = fit.predict(future)
        assert len(preds) == 5
        assert preds[".pred"].notna().all()

        # Manually reconstruct the expected point forecast from the last
        # estimated state -- confirms predict_raw() really does hold the
        # last state constant rather than something else.
        last_state = fit.fit.fit_data["last_state_mean"]
        expected = last_state["Intercept"] + last_state["beta_x1"] * future["x1"].values
        np.testing.assert_allclose(preds[".pred"].values, expected, atol=1e-8)

    def test_conf_int_widens_further_out_of_sample(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        future_dates = pd.date_range(
            df["date"].iloc[-1] + pd.Timedelta(days=1), periods=5, freq="D"
        )
        # Hold predictors constant so horizon-only RW accumulation is isolated
        # from X²-weighted coefficient-drift variance (which can shrink width
        # when |x| falls even as steps_ahead grows).
        future = pd.DataFrame({"date": future_dates, "x1": np.ones(5)})

        preds = fit.predict(future, type="conf_int")
        widths = (preds[".pred_upper"] - preds[".pred_lower"]).values
        # Interval width should be non-decreasing as the forecast horizon
        # extends (each additional step accumulates more random-walk
        # uncertainty on top of observation noise).
        assert np.all(np.diff(widths) >= -1e-9)
        # And strictly wider at the far horizon than the near one.
        assert widths[-1] > widths[0]

    def test_missing_exog_column_raises_clear_error(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        future_dates = pd.date_range(
            df["date"].iloc[-1] + pd.Timedelta(days=1), periods=3, freq="D"
        )
        bad_future = pd.DataFrame({"date": future_dates})  # missing x1
        with pytest.raises(ValueError, match="missing exogenous variable"):
            fit.predict(bad_future)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestDynamicRegExtractOutputs:
    def test_extract_outputs_shapes(self, drifting_coef_data):
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        outputs, coefficients, stats = fit.fit.extract_outputs()
        assert len(outputs) == len(df)
        assert set(["date", "actuals", "fitted", "residuals", "split"]).issubset(outputs.columns)

        assert list(coefficients["term"]) == ["Intercept", "x1"]
        assert set(["term", "estimate", "std_error", "lower_ci", "upper_ci"]).issubset(
            coefficients.columns
        )

        assert set(stats["metric"]) >= {"rmse", "mae", "r_squared"}
        assert (stats["split"] == "train").all()

    def test_coefficient_estimate_matches_last_timestep(self, drifting_coef_data):
        """The reported 'estimate' for x1 must be the LAST timestep's
        posterior mean (the current/most decision-relevant snapshot), not
        an average over the whole drifting trajectory."""
        df, _ = drifting_coef_data
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1").add_model(spec)
        fit = wf.fit(df)

        _, coefficients, _ = fit.fit.extract_outputs()
        x1_estimate = coefficients.loc[coefficients["term"] == "x1", "estimate"].iloc[0]
        last_trace_value = fit.fit.fit_data["coef_trace"]["beta_x1"][-1]
        assert abs(x1_estimate - last_trace_value) < 1e-8
