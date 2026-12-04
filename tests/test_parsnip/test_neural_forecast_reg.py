"""Tests for ``neural_forecast_reg`` (Nixtla ``neuralforecast``, ``nhits`` engine).

Every test is marked ``slow``: N-HiTS trains a real neural network by SGD, so
even the deliberately short ``max_steps`` used here costs seconds, not
milliseconds. ``importorskip`` keeps the suite green without the optional
``[neural]`` extra installed.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralforecast")

from py_parsnip import neural_forecast_reg  # noqa: E402
from py_parsnip.model_spec import ModelSpec  # noqa: E402

pytestmark = pytest.mark.slow

HORIZON = 7
INPUT_SIZE = 21
MAX_STEPS = 12


@pytest.fixture(scope="module")
def series():
    """A real (deterministic) daily series with trend + weekly seasonality."""
    n = 160
    rng = np.random.RandomState(42)
    t = np.arange(n)
    y = 50.0 + 0.08 * t + 6.0 * np.sin(2 * np.pi * t / 7.0) + rng.randn(n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "value": y,
            "x1": np.cos(2 * np.pi * t / 7.0) + rng.randn(n) * 0.1,
        }
    )


@pytest.fixture(scope="module")
def fitted(series):
    spec = neural_forecast_reg(
        horizon=HORIZON, input_size=INPUT_SIZE, max_steps=MAX_STEPS, random_seed=7
    )
    return spec.fit(series, "value ~ 1", date_col="date")


# --------------------------------------------------------------------- spec


def test_spec_is_model_spec():
    spec = neural_forecast_reg()
    assert isinstance(spec, ModelSpec)
    assert spec.model_type == "neural_forecast_reg"
    assert spec.engine == "nhits"
    assert spec.mode == "regression"


def test_spec_default_input_size_is_three_horizons():
    spec = neural_forecast_reg(horizon=10)
    assert spec.args["input_size"] == 30


def test_spec_default_levels():
    assert neural_forecast_reg().args["levels"] == [80, 90, 95, 99]


def test_spec_levels_normalised_and_sorted():
    assert neural_forecast_reg(levels=[95, 80, 80]).args["levels"] == [80, 95]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"input_size": 0},
        {"max_steps": 0},
        {"learn_rate": 0.0},
        {"levels": [0]},
        {"levels": [100]},
        {"levels": []},
        {"engine": "patchtst"},
    ],
)
def test_spec_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        neural_forecast_reg(**kwargs)


def test_spec_passes_through_stack_shapes():
    spec = neural_forecast_reg(n_pool_kernel_size=[4, 2, 1], n_freq_downsample=[8, 4, 1])
    assert spec.args["n_pool_kernel_size"] == [4, 2, 1]
    assert spec.args["n_freq_downsample"] == [8, 4, 1]


# ---------------------------------------------------------------------- fit


def test_fit_produces_fit_data(fitted):
    assert fitted.fit_data["horizon"] == HORIZON
    assert fitted.fit_data["input_size"] == INPUT_SIZE
    assert fitted.fit_data["freq"] == "D"
    assert fitted.fit_data["n_parameters"] > 0


def test_fitted_values_have_warmup_nans_then_real_numbers(fitted):
    fitted_vals = fitted.fit_data["fitted"]
    assert np.all(np.isnan(fitted_vals[:INPUT_SIZE]))
    tail = fitted_vals[INPUT_SIZE:]
    assert np.isfinite(tail).sum() > 0.5 * len(tail)


def test_fit_rejects_too_short_a_series():
    short = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=10, freq="D"),
            "value": np.arange(10, dtype=float),
        }
    )
    spec = neural_forecast_reg(horizon=HORIZON, input_size=INPUT_SIZE, max_steps=2)
    with pytest.raises(ValueError, match="at least input_size"):
        spec.fit(short, "value ~ 1", date_col="date")


def test_fit_with_historic_exogenous(series):
    spec = neural_forecast_reg(
        horizon=HORIZON, input_size=INPUT_SIZE, max_steps=MAX_STEPS, random_seed=7
    )
    fit = spec.fit(series, "value ~ x1", date_col="date")
    assert fit.fit_data["exog_vars"] == ["x1"]


def test_standard_path_is_refused(series):
    from py_parsnip.engines.neuralforecast_nhits import NeuralForecastNHITSEngine

    engine = NeuralForecastNHITSEngine()
    with pytest.raises(NotImplementedError):
        engine.fit(neural_forecast_reg(), None)
    with pytest.raises(NotImplementedError):
        engine.predict(None, None, "numeric")


# ------------------------------------------------------------------ predict


def test_in_sample_predict_matches_fitted(fitted, series):
    preds = fitted.predict(series.tail(30))
    assert list(preds.columns) == [".pred"]
    assert len(preds) == 30
    assert np.isfinite(preds[".pred"]).all()


def test_forecast_horizon_steps(fitted, series):
    future = pd.DataFrame(
        {"date": pd.date_range(series["date"].iloc[-1], periods=HORIZON + 1, freq="D")[1:]}
    )
    preds = fitted.predict(future)
    assert len(preds) == HORIZON
    assert np.isfinite(preds[".pred"]).all()


def test_forecast_beyond_horizon_raises(fitted, series):
    future = pd.DataFrame(
        {"date": pd.date_range(series["date"].iloc[-1], periods=HORIZON + 5, freq="D")[1:]}
    )
    with pytest.raises(ValueError, match="horizon"):
        fitted.predict(future)


def test_conf_int_from_quantile_loss(fitted, series):
    future = pd.DataFrame(
        {"date": pd.date_range(series["date"].iloc[-1], periods=HORIZON + 1, freq="D")[1:]}
    )
    preds = fitted.predict(future, type="conf_int", alpha=0.05)
    assert {".pred", ".pred_lower", ".pred_upper"}.issubset(preds.columns)
    assert (preds[".pred_lower"] <= preds[".pred_upper"]).all()
    assert np.isfinite(preds[".pred_lower"]).all()


def test_conf_int_untrained_level_raises(fitted, series):
    future = pd.DataFrame(
        {"date": pd.date_range(series["date"].iloc[-1], periods=HORIZON + 1, freq="D")[1:]}
    )
    with pytest.raises(ValueError, match="never trained on"):
        fitted.predict(future, type="conf_int", alpha=0.37)


def test_conf_int_rejects_bad_alpha(fitted, series):
    future = pd.DataFrame(
        {"date": pd.date_range(series["date"].iloc[-1], periods=HORIZON + 1, freq="D")[1:]}
    )
    with pytest.raises(ValueError, match="alpha"):
        fitted.predict(future, type="conf_int", alpha=1.5)


# ---------------------------------------------------------- extract_outputs


def test_extract_outputs_three_frames(fitted):
    outputs, coefficients, stats = fitted.extract_outputs()
    assert isinstance(outputs, pd.DataFrame)
    assert isinstance(coefficients, pd.DataFrame)
    assert isinstance(stats, pd.DataFrame)
    assert len(outputs) > 0
    assert {"metric", "value"}.issubset(stats.columns)


def test_coefficients_are_sparse_hyperparameters_only(fitted):
    _, coefficients, _ = fitted.extract_outputs()
    assert len(coefficients) > 0
    terms = set(coefficients["term"])
    assert "input_size" in terms
    assert "max_steps" in terms
    assert any(t.startswith("n_pool_kernel_size[") for t in terms)
    assert (coefficients["component"] == "hyperparameter").all()
    # Deliberately NaN: a hyperparameter has no sampling distribution, and this
    # engine does not fabricate coefficient-like uncertainty for a neural net.
    for col in ("std_error", "lower_ci", "upper_ci"):
        assert coefficients[col].isna().all()


def test_coefficients_report_actual_values(fitted):
    _, coefficients, _ = fitted.extract_outputs()
    lookup = dict(zip(coefficients["term"], coefficients["estimate"]))
    assert lookup["input_size"] == float(INPUT_SIZE)
    assert lookup["max_steps"] == float(MAX_STEPS)


def test_stats_carry_model_size_and_error_metrics(fitted):
    _, _, stats = fitted.extract_outputs()
    metrics = dict(zip(stats["metric"], stats["value"]))
    for key in ("rmse", "mae", "r_squared", "n_parameters", "input_size", "horizon"):
        assert key in metrics
    assert metrics["rmse"] > 0
    assert metrics["n_parameters"] > 0
    assert metrics["n_fitted_obs"] > 0
