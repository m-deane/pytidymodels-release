"""modeltime_forecast argument parity for WorkflowFit.forecast and nested forecasts."""

import re

import numpy as np
import pandas as pd
import pytest

from py_parsnip import ModelSpec, linear_reg
from py_workflows import Workflow
from py_workflows.forecast_args import resolve_horizon


def _series(n=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"date": dates, "y": y, "x": x})


def _fit_linear(data):
    return Workflow().add_formula("y ~ x + date").add_model(linear_reg()).fit(data)


def _fit_arima(data):
    spec = ModelSpec(
        model_type="arima_reg",
        engine="statsmodels",
        args={"non_seasonal_ar": 1, "non_seasonal_differences": 0, "non_seasonal_ma": 0},
    )
    return Workflow().add_formula("y ~ x + date").add_model(spec).fit(data)


def _future(n, start="2020-02-10"):
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"date": pd.date_range(start, periods=n, freq="D"), "x": rng.normal(size=n)}
    )


@pytest.mark.parametrize("fitter", [_fit_linear, _fit_arima])
def test_forecast_new_data_standard_and_raw(fitter):
    data = _series()
    fit = fitter(data)
    future = _future(4)
    result = fit.forecast(new_data=future)
    assert len(result) == 4
    assert result[".pred"].notna().all()
    direct = fit.predict(future)
    pd.testing.assert_series_equal(
        result[".pred"].reset_index(drop=True),
        direct[".pred"].reset_index(drop=True),
        check_names=False,
    )


def test_horizon_keyword_still_works():
    fit = _fit_linear(_series())
    result = fit.forecast(horizon=3, new_data=_future(3))
    assert len(result) == 3
    assert ".key" not in result.columns


def test_h_alias_matches_horizon():
    fit = _fit_linear(_series())
    future = _future(3)
    by_h = fit.forecast(h=3, new_data=future)
    by_horizon = fit.forecast(horizon=3, new_data=future)
    pd.testing.assert_series_equal(
        by_h[".pred"].reset_index(drop=True),
        by_horizon[".pred"].reset_index(drop=True),
        check_names=False,
    )


def test_horizon_and_h_disagree():
    fit = _fit_linear(_series())
    with pytest.raises(ValueError, match="disagree"):
        fit.forecast(horizon=3, h=4, new_data=_future(3))


def test_actual_data_passthrough_labels_rows():
    data = _series()
    fit = _fit_linear(data)
    future = _future(3)
    result = fit.forecast(horizon=3, new_data=future, actual_data=data.iloc[:5])
    assert list(result[".key"].iloc[:5]) == ["actual"] * 5
    assert list(result[".key"].iloc[5:]) == ["prediction"] * 3
    assert result[".pred"].iloc[:5].tolist() == data["y"].iloc[:5].tolist()
    assert result[".pred"].iloc[5:].notna().all()


def test_conf_interval_alias_matches_conf_level():
    fit = _fit_linear(_series())
    future = _future(3)
    by_interval = fit.forecast(horizon=3, new_data=future, conf_interval=0.9)
    by_level = fit.forecast(horizon=3, new_data=future, conf_level=0.9)
    assert ".pred" in by_interval.columns
    pd.testing.assert_series_equal(
        by_interval[".pred"].reset_index(drop=True),
        by_level[".pred"].reset_index(drop=True),
        check_names=False,
    )


def test_alpha_is_one_minus_coverage():
    fit = _fit_linear(_series())
    future = _future(3)
    by_alpha = fit.forecast(horizon=3, new_data=future, alpha=0.1)
    by_level = fit.forecast(horizon=3, new_data=future, conf_level=0.9)
    pd.testing.assert_series_equal(
        by_alpha[".pred"].reset_index(drop=True),
        by_level[".pred"].reset_index(drop=True),
        check_names=False,
    )


def test_conf_aliases_must_agree():
    fit = _fit_linear(_series())
    with pytest.raises(ValueError, match="same coverage"):
        fit.forecast(horizon=3, new_data=_future(3), conf_level=0.95, alpha=0.2)


def test_nested_forecast_forwards_actual_data_and_conf_interval():
    frames = []
    for name, seed in (("a", 1), ("b", 2)):
        part = _series(n=40, seed=seed)
        part["id"] = name
        frames.append(part)
    panel = pd.concat(frames, ignore_index=True)
    fit = (
        Workflow()
        .add_formula("y ~ x + date")
        .add_model(linear_reg())
        .fit_nested(panel, group_col="id")
    )
    future_parts = []
    for name in ("a", "b"):
        future = _future(3, start="2020-03-01")
        future["id"] = name
        future_parts.append(future)
    future_panel = pd.concat(future_parts, ignore_index=True)
    actual = panel.groupby("id", group_keys=False).head(4)
    result = fit.forecast(
        h=3,
        new_data=future_panel,
        actual_data=actual,
        conf_interval=0.8,
    )
    assert set(result["id"]) == {"a", "b"}
    assert set(result[".key"]) == {"actual", "prediction"}
    counts = result.groupby(["id", ".key"]).size()
    assert counts.loc[("a", "actual")] == 4
    assert counts.loc[("a", "prediction")] == 3
    assert result.loc[result[".key"] == "prediction", ".pred"].notna().all()


def test_resolve_horizon_matching_integers():
    assert resolve_horizon(12, 12, None) == 12


def test_phrase_without_dates_names_the_phrase():
    with pytest.raises(ValueError, match="1 year"):
        resolve_horizon(None, "1 year", None)


@pytest.mark.parametrize("text", ["1 fortnight", "year", "95%"])
def test_rejected_horizon_text_is_in_the_error(text):
    with pytest.raises(ValueError, match=re.escape(text)):
        resolve_horizon(None, text, None)


def test_one_year_phrase_counts_leap_day():
    non_leap = pd.date_range(end="2020-12-31", periods=30, freq="D")
    leap = pd.date_range(end="2023-12-31", periods=30, freq="D")
    assert resolve_horizon(None, "1 year", None, dates=non_leap) == 365
    assert resolve_horizon(None, "1 year", None, dates=leap) == 366


def _fit_intercept(end, n=40):
    dates = pd.date_range(end=end, periods=n, freq="D")
    data = pd.DataFrame({"date": dates, "y": np.arange(n, dtype=float)})
    model = linear_reg().set_engine("statsmodels")
    return Workflow().add_formula("y ~ 1").add_model(model).fit(data)


def test_forecast_one_year_phrase_spans_calendar_window():
    non_leap = _fit_intercept("2020-12-31")
    result = non_leap.forecast(h="1 year")
    assert len(result) == 365
    assert pd.Timestamp(result["date"].iloc[0]) == pd.Timestamp("2021-01-01")
    assert pd.Timestamp(result["date"].iloc[-1]) == pd.Timestamp("2021-12-31")

    leap = _fit_intercept("2023-12-31")
    leap_result = leap.forecast(h="1 year")
    assert len(leap_result) == 366
    assert pd.Timestamp(leap_result["date"].iloc[0]) == pd.Timestamp("2024-01-01")
    assert pd.Timestamp(leap_result["date"].iloc[-1]) == pd.Timestamp("2024-12-31")


def test_forecast_h_12_on_linear_fit_has_no_key():
    fit = _fit_linear(_series())
    result = fit.forecast(h=12, new_data=_future(12))
    assert len(result) == 12
    assert ".key" not in result.columns


def test_workflow_fit_rejects_conf_by_id():
    fit = _fit_linear(_series())
    with pytest.raises(ValueError, match="calibration id"):
        fit.forecast(h=3, new_data=_future(3), conf_by_id="store")


def test_keep_data_false_matches_omitted_columns():
    fit = _fit_linear(_series())
    future = _future(3)
    omitted = fit.forecast(h=3, new_data=future)
    kept_off = fit.forecast(h=3, new_data=future, keep_data=False)
    assert list(kept_off.columns) == list(omitted.columns)
    kept_on = fit.forecast(h=3, new_data=future, keep_data=True)
    assert ".pred" in kept_on.columns
    assert "x" in kept_on.columns


def test_arrange_index_keeps_or_sorts_actual_stack():
    data = _series()
    fit = _fit_linear(data)
    future = _future(3)
    actual = data.iloc[[8, 1, 5]]
    stacked = fit.forecast(h=3, new_data=future, actual_data=actual, arrange_index=False)
    assert stacked["date"].iloc[:3].tolist() == actual["date"].tolist()
    ordered = fit.forecast(h=3, new_data=future, actual_data=actual, arrange_index=True)
    assert list(ordered[".key"].iloc[:3]) == ["actual", "actual", "actual"]
    assert list(ordered[".key"].iloc[3:]) == ["prediction", "prediction", "prediction"]


def test_unknown_conf_method_names_the_supported_values():
    fit = _fit_linear(_series())
    with pytest.raises(ValueError, match="conformal_default"):
        fit.forecast(h=3, new_data=_future(3), conf_method="nope", conf_level=0.9)
