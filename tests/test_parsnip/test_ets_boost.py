"""
Tests for ets_boost() model spec and hybrid_ets_xgboost engine.

Coverage:
- Model spec creation and validation
- fit_raw() with and without exogenous variables
- predict_raw() numeric and conf_int prediction types
- extract_outputs() three-DataFrame pattern
- Integration via py_parsnip public API
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip.models.ets_boost import ets_boost
from py_parsnip.engines.hybrid_ets_xgboost import HybridETSBoostEngine
from py_parsnip.model_spec import ModelFit, ModelSpec

# ------------------------------------------------------------------ #
#  Fixtures                                                            #
# ------------------------------------------------------------------ #


@pytest.fixture
def monthly_data():
    """60-month series with trend + seasonal + noise and one exogenous variable."""
    np.random.seed(0)
    n = 60
    dates = pd.date_range("2019-01-01", periods=n, freq="MS")
    t = np.arange(n)
    y = 200 + t * 0.8 + 15 * np.sin(2 * np.pi * t / 12) + np.random.normal(0, 3, n)
    x1 = np.random.normal(0, 1, n)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


@pytest.fixture
def train_test(monthly_data):
    train = monthly_data.iloc[:48].copy()
    test = monthly_data.iloc[48:].copy()
    return train, test


@pytest.fixture
def fitted_mf(train_test):
    """Return a ModelFit for the standard ETS(A,A,A) + XGBoost configuration."""
    train, _ = train_test
    spec = ets_boost(
        trend="add",
        seasonal="add",
        seasonal_period=12,
        trees=30,
        tree_depth=3,
    )
    engine = HybridETSBoostEngine()
    fit_data, blueprint = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
    return ModelFit(spec=spec, fit_data=fit_data, blueprint=blueprint)


# ------------------------------------------------------------------ #
#  Model spec tests                                                    #
# ------------------------------------------------------------------ #


class TestETSBoostSpec:
    def test_default_spec(self):
        spec = ets_boost()
        assert spec.model_type == "ets_boost"
        assert spec.engine == "hybrid_ets_xgboost"
        assert spec.mode == "regression"
        # All overfit-prone defaults are now the auto sentinel (None) — overfit-safe
        # defaults (incl. the ETS trend/seasonal components and the previously-aggressive
        # learn_rate=0.3) are resolved at FIT TIME by the central freq/length-aware resolver.
        assert spec.args["trees"] is None
        assert spec.args["tree_depth"] is None
        assert spec.args["learn_rate"] is None
        assert spec.args["trend"] is None
        assert spec.args["seasonal"] is None

    def test_custom_spec(self):
        spec = ets_boost(
            trend="add",
            seasonal="mul",
            seasonal_period=12,
            trees=200,
            tree_depth=4,
            learn_rate=0.05,
        )
        assert spec.args["trend"] == "add"
        assert spec.args["seasonal"] == "mul"
        assert spec.args["seasonal_period"] == 12
        assert spec.args["trees"] == 200
        assert spec.args["tree_depth"] == 4
        assert spec.args["learn_rate"] == pytest.approx(0.05)

    def test_multiplicative_seasonal(self):
        spec = ets_boost(seasonal="mul", seasonal_period=7)
        assert spec.args["seasonal"] == "mul"
        assert spec.args["seasonal_period"] == 7

    def test_returns_model_spec(self):
        assert isinstance(ets_boost(), ModelSpec)

    def test_public_api_import(self):
        import py_parsnip

        assert hasattr(py_parsnip, "ets_boost")
        from py_parsnip import ets_boost as api_ets_boost

        assert api_ets_boost is ets_boost


# ------------------------------------------------------------------ #
#  fit_raw tests                                                       #
# ------------------------------------------------------------------ #


class TestETSBoostFitRaw:
    def test_fit_returns_fit_data_and_blueprint(self, train_test):
        train, _ = train_test
        spec = ets_boost(trend="add", seasonal="add", seasonal_period=12, trees=20)
        engine = HybridETSBoostEngine()
        fit_data, blueprint = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
        assert isinstance(fit_data, dict)
        assert isinstance(blueprint, dict)

    def test_fit_data_required_keys(self, train_test):
        train, _ = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        fit_data, _ = engine.fit_raw(spec, train, formula="y ~ date", date_col="date")
        required_keys = [
            "ets_model",
            "xgb_model",
            "outcome_name",
            "exog_vars",
            "date_col",
            "n_obs",
            "y_train",
            "ets_fitted",
            "xgb_fitted",
            "fitted",
            "residuals",
            "dates",
        ]
        for key in required_keys:
            assert key in fit_data, f"Missing key: {key}"

    def test_n_obs_matches_training_length(self, train_test):
        train, _ = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        fit_data, _ = engine.fit_raw(spec, train, formula="y ~ date", date_col="date")
        assert fit_data["n_obs"] == len(train)

    def test_fitted_length_matches_training(self, train_test):
        train, _ = train_test
        spec = ets_boost(trend="add", seasonal="add", seasonal_period=12, trees=20)
        engine = HybridETSBoostEngine()
        fit_data, _ = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
        assert len(fit_data["fitted"]) == len(train)
        assert len(fit_data["ets_fitted"]) == len(train)
        assert len(fit_data["xgb_fitted"]) == len(train)
        assert len(fit_data["residuals"]) == len(train)

    def test_no_exog_emits_warning(self, train_test):
        train, _ = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            engine.fit_raw(spec, train, formula="y ~ date", date_col="date")
        texts = [str(warning.message).lower() for warning in w]
        assert any("exogenous" in t for t in texts), "Expected a no-exogenous-variables warning"

    def test_exog_vars_stored(self, train_test):
        train, _ = train_test
        spec = ets_boost(trend="add", seasonal="add", seasonal_period=12, trees=20)
        engine = HybridETSBoostEngine()
        fit_data, _ = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
        assert "x1" in fit_data["exog_vars"]

    def test_outcome_not_in_data_raises(self, train_test):
        train, _ = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        with pytest.raises(ValueError, match="Outcome 'missing_col' not found"):
            engine.fit_raw(spec, train, formula="missing_col ~ date", date_col="date")

    def test_fit_simple_level_only_ets(self, train_test):
        train, _ = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_data, _ = engine.fit_raw(spec, train, formula="y ~ date", date_col="date")
        assert fit_data["n_obs"] == len(train)


# ------------------------------------------------------------------ #
#  predict_raw tests                                                   #
# ------------------------------------------------------------------ #


class TestETSBoostPredictRaw:
    def test_numeric_predictions_shape(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="numeric")
        assert isinstance(preds, pd.DataFrame)
        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_numeric_predictions_are_finite(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="numeric")
        assert np.all(np.isfinite(preds[".pred"].values))

    def test_conf_int_columns(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="conf_int", alpha=0.05)
        assert ".pred" in preds.columns
        assert ".pred_lower" in preds.columns
        assert ".pred_upper" in preds.columns

    def test_conf_int_lower_less_than_upper(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="conf_int", alpha=0.05)
        assert np.all(preds[".pred_lower"].values <= preds[".pred_upper"].values)

    def test_conf_int_alpha_default(self, fitted_mf, train_test):
        """Calling conf_int without alpha should default to 0.05 (95% interval)."""
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="conf_int")
        assert len(preds) == len(test)

    def test_invalid_type_raises(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        with pytest.raises(ValueError, match="ets_boost supports"):
            engine.predict_raw(fitted_mf, test, type="class")

    def test_missing_exog_raises(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        test_no_x1 = test.drop(columns=["x1"])
        with pytest.raises(ValueError, match="Exogenous variables"):
            engine.predict_raw(fitted_mf, test_no_x1, type="numeric")

    def test_date_index_preserved(self, fitted_mf, train_test):
        _, test = train_test
        engine = HybridETSBoostEngine()
        preds = engine.predict_raw(fitted_mf, test, type="numeric")
        assert len(preds.index) == len(test)

    def test_no_exog_numeric_predictions(self, train_test):
        """Without exogenous variables, predictions use time-index fallback."""
        train, test = train_test
        spec = ets_boost(trees=20)
        engine = HybridETSBoostEngine()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_data, blueprint = engine.fit_raw(spec, train, formula="y ~ date", date_col="date")
        mf = ModelFit(spec=spec, fit_data=fit_data, blueprint=blueprint)
        preds = engine.predict_raw(mf, test, type="numeric")
        assert len(preds) == len(test)
        assert np.all(np.isfinite(preds[".pred"].values))


# ------------------------------------------------------------------ #
#  conf_int simulate() failure fallback (F2 regression)               #
# ------------------------------------------------------------------ #


class TestETSBoostConfIntSimulateFallback:
    """F2 regression: when ETS simulate() fails, the engine must NOT fabricate
    a flat 10%-of-mean band (which ignores ci_alpha) and present it as a real
    prediction interval. It must return NaN bounds and warn that intervals are
    unavailable."""

    def test_simulate_failure_returns_nan_bounds_not_fabricated_band(
        self, fitted_mf, train_test, monkeypatch
    ):
        _, test = train_test
        engine = HybridETSBoostEngine()

        # Force the ETS simulate() path to fail so the fallback engages.
        ets_model = fitted_mf.fit_data["ets_model"]

        def _boom(*args, **kwargs):
            raise RuntimeError("simulate unavailable")

        monkeypatch.setattr(ets_model, "simulate", _boom)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            preds = engine.predict_raw(fitted_mf, test, type="conf_int", alpha=0.05)

        # Point forecast must still be produced and finite.
        assert ".pred" in preds.columns
        assert np.all(np.isfinite(preds[".pred"].values))

        # Interval bounds must be NaN (genuinely unavailable), NOT a band.
        assert preds[".pred_lower"].isna().all()
        assert preds[".pred_upper"].isna().all()

        # A warning must flag that intervals are unavailable.
        texts = [str(warning.message).lower() for warning in w]
        assert any(
            "interval" in t and ("unavailable" in t or "simulate" in t) for t in texts
        ), "Expected a warning that prediction intervals are unavailable"

    def test_simulate_failure_does_not_produce_flat_10pct_band(
        self, fitted_mf, train_test, monkeypatch
    ):
        """Explicitly assert the old fabricated band (mean +/- 10%*|mean|) is
        never emitted as a real interval on the fallback path."""
        _, test = train_test
        engine = HybridETSBoostEngine()

        ets_model = fitted_mf.fit_data["ets_model"]
        monkeypatch.setattr(
            ets_model,
            "simulate",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulate unavailable")),
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = engine.predict_raw(fitted_mf, test, type="conf_int", alpha=0.05)

        mean = preds[".pred"].values
        # The fabricated half-width was abs(ets_mean)*0.1 added to the hybrid
        # mean. If the bug were present, bounds would be finite and equal to
        # mean +/- some positive half_width. Assert that is NOT what we get.
        fabricated_lower = mean - np.abs(mean) * 0.1
        fabricated_upper = mean + np.abs(mean) * 0.1
        # NaN bounds will never compare equal to the fabricated band.
        assert not np.allclose(preds[".pred_lower"].values, fabricated_lower, equal_nan=False)
        assert not np.allclose(preds[".pred_upper"].values, fabricated_upper, equal_nan=False)
        # And confirm they are genuinely NaN.
        assert preds[".pred_lower"].isna().all()
        assert preds[".pred_upper"].isna().all()


# ------------------------------------------------------------------ #
#  extract_outputs tests                                               #
# ------------------------------------------------------------------ #


class TestETSBoostExtractOutputs:
    def test_returns_three_dataframes(self, fitted_mf):
        engine = HybridETSBoostEngine()
        result = engine.extract_outputs(fitted_mf)
        assert len(result) == 3
        outputs, coefs, stats = result
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefs, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

    def test_outputs_columns(self, fitted_mf):
        engine = HybridETSBoostEngine()
        outputs, _, _ = engine.extract_outputs(fitted_mf)
        required_cols = [
            "date",
            "actuals",
            "ets_fitted",
            "xgb_fitted",
            "fitted",
            "forecast",
            "residuals",
            "split",
            "model",
            "model_group_name",
            "group",
        ]
        for col in required_cols:
            assert col in outputs.columns, f"Missing column: {col}"

    def test_outputs_train_split(self, fitted_mf):
        engine = HybridETSBoostEngine()
        outputs, _, _ = engine.extract_outputs(fitted_mf)
        assert "train" in outputs["split"].values

    def test_outputs_actuals_not_all_nan(self, fitted_mf):
        engine = HybridETSBoostEngine()
        outputs, _, _ = engine.extract_outputs(fitted_mf)
        train_rows = outputs[outputs["split"] == "train"]
        assert not train_rows["actuals"].isna().all()

    def test_coefs_smoothing_params(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, coefs, _ = engine.extract_outputs(fitted_mf)
        if len(coefs) > 0:
            assert "variable" in coefs.columns
            assert "coefficient" in coefs.columns
            assert np.all(np.isfinite(coefs["coefficient"].values))

    def test_stats_contains_train_metrics(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        train_metrics = stats[stats["split"] == "train"]["metric"].tolist()
        assert "rmse" in train_metrics
        assert "mae" in train_metrics
        assert "r_squared" in train_metrics

    def test_stats_contains_model_info(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        metric_names = stats["metric"].tolist()
        assert "model_type" in metric_names
        assert "ets_trend" in metric_names
        assert "ets_seasonal" in metric_names
        assert "n_obs_train" in metric_names

    def test_stats_contains_xgb_params(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        metric_names = stats["metric"].tolist()
        assert any(m.startswith("xgb_") for m in metric_names)

    def test_stats_contains_ets_ic(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        metric_names = stats["metric"].tolist()
        assert "ets_aic" in metric_names

    def test_stats_contains_date_range(self, fitted_mf):
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        metric_names = stats["metric"].tolist()
        assert "train_start_date" in metric_names
        assert "train_end_date" in metric_names

    def test_metadata_columns_present(self, fitted_mf):
        engine = HybridETSBoostEngine()
        outputs, coefs, stats = engine.extract_outputs(fitted_mf)
        for df in (outputs, coefs, stats):
            if len(df) > 0:
                assert "model" in df.columns
                assert "model_group_name" in df.columns
                assert "group" in df.columns

    def test_date_column_datetime_type(self, fitted_mf):
        engine = HybridETSBoostEngine()
        outputs, _, _ = engine.extract_outputs(fitted_mf)
        assert pd.api.types.is_datetime64_any_dtype(outputs["date"])

    def test_outputs_row_count_matches_training(self, fitted_mf, train_test):
        train, _ = train_test
        engine = HybridETSBoostEngine()
        outputs, _, _ = engine.extract_outputs(fitted_mf)
        train_rows = outputs[outputs["split"] == "train"]
        assert len(train_rows) == len(train)


# ------------------------------------------------------------------ #
#  error parameter (ETSModel innovations-state-space regression)      #
# ------------------------------------------------------------------ #


class TestETSBoostErrorParameter:
    """Regression tests for the ``error`` knob.

    Historically stage-1 used statsmodels' Holt-Winters ``ExponentialSmoothing``,
    which has no error-type parameter at all — ``error="add"`` and
    ``error="mul"`` silently produced identical fits. Stage-1 now uses
    ``ETSModel`` (the innovations-state-space ETS estimator), which does model
    an explicit error term, so the two must genuinely diverge.
    """

    def test_default_error_is_add(self):
        assert ets_boost().args["error"] == "add"

    def test_default_error_fits_and_predicts(self, train_test):
        """Callers who never pass ``error`` must see no regression."""
        train, test = train_test
        spec = ets_boost(trend="add", seasonal="add", seasonal_period=12, trees=20)
        engine = HybridETSBoostEngine()
        fit_data, blueprint = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
        mf = ModelFit(spec=spec, fit_data=fit_data, blueprint=blueprint)
        preds = engine.predict_raw(mf, test, type="numeric")
        assert len(preds) == len(test)
        assert np.all(np.isfinite(preds[".pred"].values))
        assert fit_data["ets_kwargs"]["error"] == "add"

    def test_error_add_vs_mul_fitted_values_differ(self, train_test):
        train, _ = train_test
        engine = HybridETSBoostEngine()

        spec_add = ets_boost(error="add", trend="add", seasonal="add", seasonal_period=12, trees=20)
        spec_mul = ets_boost(error="mul", trend="add", seasonal="add", seasonal_period=12, trees=20)
        fit_data_add, _ = engine.fit_raw(spec_add, train, formula="y ~ date + x1", date_col="date")
        fit_data_mul, _ = engine.fit_raw(spec_mul, train, formula="y ~ date + x1", date_col="date")

        assert not np.allclose(fit_data_add["ets_fitted"], fit_data_mul["ets_fitted"])
        assert not np.allclose(fit_data_add["fitted"], fit_data_mul["fitted"])

    def test_error_add_vs_mul_forecasts_differ(self, train_test):
        train, test = train_test
        engine = HybridETSBoostEngine()

        spec_add = ets_boost(error="add", trend="add", seasonal="add", seasonal_period=12, trees=20)
        spec_mul = ets_boost(error="mul", trend="add", seasonal="add", seasonal_period=12, trees=20)
        fit_data_add, bp_add = engine.fit_raw(
            spec_add, train, formula="y ~ date + x1", date_col="date"
        )
        fit_data_mul, bp_mul = engine.fit_raw(
            spec_mul, train, formula="y ~ date + x1", date_col="date"
        )
        mf_add = ModelFit(spec=spec_add, fit_data=fit_data_add, blueprint=bp_add)
        mf_mul = ModelFit(spec=spec_mul, fit_data=fit_data_mul, blueprint=bp_mul)

        pred_add = engine.predict_raw(mf_add, test, type="numeric")
        pred_mul = engine.predict_raw(mf_mul, test, type="numeric")

        assert not np.allclose(pred_add[".pred"].values, pred_mul[".pred"].values)

    def test_stats_contains_ets_error(self, fitted_mf):
        """``fitted_mf`` uses the default (unset -> "add") error."""
        engine = HybridETSBoostEngine()
        _, _, stats = engine.extract_outputs(fitted_mf)
        error_rows = stats[stats["metric"] == "ets_error"]
        assert len(error_rows) == 1
        assert error_rows["value"].iloc[0] == "add"

    def test_stats_ets_error_reflects_mul(self, train_test):
        train, _ = train_test
        spec = ets_boost(error="mul", trend="add", seasonal="add", seasonal_period=12, trees=20)
        engine = HybridETSBoostEngine()
        fit_data, blueprint = engine.fit_raw(spec, train, formula="y ~ date + x1", date_col="date")
        mf = ModelFit(spec=spec, fit_data=fit_data, blueprint=blueprint)
        _, _, stats = engine.extract_outputs(mf)
        error_rows = stats[stats["metric"] == "ets_error"]
        assert error_rows["value"].iloc[0] == "mul"


# ------------------------------------------------------------------ #
#  Standard path raises                                                #
# ------------------------------------------------------------------ #


class TestETSBoostStandardPathNotImplemented:
    def test_fit_raises(self):
        engine = HybridETSBoostEngine()
        with pytest.raises(NotImplementedError):
            engine.fit(None, None)

    def test_predict_raises(self):
        engine = HybridETSBoostEngine()
        with pytest.raises(NotImplementedError):
            engine.predict(None, None, type="numeric")


# ------------------------------------------------------------------ #
#  Engine registration                                                 #
# ------------------------------------------------------------------ #


class TestETSBoostEngineRegistration:
    def test_engine_registered(self):
        from py_parsnip.engine_registry import get_engine

        engine = get_engine("ets_boost", "hybrid_ets_xgboost")
        assert engine is not None

    def test_engine_is_time_series_engine(self):
        from py_parsnip.engines.base_ts_engine import TimeSeriesEngine

        engine = HybridETSBoostEngine()
        assert isinstance(engine, TimeSeriesEngine)

    def test_param_map_contains_ets_and_xgb(self):
        engine = HybridETSBoostEngine()
        assert "trees" in engine.param_map
        assert "trend" in engine.param_map
        assert "seasonal" in engine.param_map or "season" in engine.param_map
        assert "seasonal_period" in engine.param_map or "season_period" in engine.param_map
