"""Real fitted workflows shared by the optimize-composition tests (no mocks)."""

import warnings

import numpy as np
import pandas as pd

from py_parsnip import arima_reg, linear_reg
from py_recipes import recipe
from py_workflows import workflow

H = 4
DATES = pd.date_range("2024-01-07", periods=60, freq="W")
FUTURE_DATES = pd.date_range(DATES[-1], periods=H + 1, freq="W")[1:]


def linear_fit():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.uniform(0.0, 10.0, n)
    z = rng.uniform(0.0, 5.0, n)
    y = 1.0 + 2.0 * x - 1.5 * z + rng.normal(scale=0.05, size=n)
    data = pd.DataFrame({"x": x, "z": z, "y": y})
    return workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)


def linear_horizon(with_date=True):
    frame = pd.DataFrame({"x": [5.0] * H, "z": [1.0, 2.0, 3.0, 4.0]})
    if with_date:
        frame.insert(0, "date", FUTURE_DATES)
    return frame


def arima_fit():
    rng = np.random.default_rng(3)
    n = len(DATES)
    x = rng.uniform(0.0, 10.0, n)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.5 * noise[t - 1] + rng.normal(scale=0.2)
    data = pd.DataFrame({"date": DATES, "y": 3.0 + 1.5 * x + noise, "x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            workflow().add_formula("y ~ x + date").add_model(arima_reg(non_seasonal_ar=1)).fit(data)
        )


def arima_horizon():
    return pd.DataFrame({"date": FUTURE_DATES, "x": [5.0] * H})


def lag_data():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.0 + 2.0 * x[t] + 0.5 * y[t - 1] + rng.normal(scale=0.1)
    return pd.DataFrame({"x": x, "y": y})


def lag_formula_fit():
    data = lag_data()
    lagged = data.assign(y_lag_1=data["y"].shift(1)).dropna().reset_index(drop=True)
    return workflow().add_formula("y ~ x + y_lag_1").add_model(linear_reg()).fit(lagged), data


def lag_recipe_fit(data):
    rec = recipe(data, "y ~ x").step_lag(["y"], lags=[1]).step_naomit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow().add_recipe(rec).add_model(linear_reg()).fit(data)


def chain_oracle(formula_fit, last_y, path_x):
    """Roll y_lag_1 forward by hand through one-row predict calls."""
    preds, lag = [], float(last_y)
    for xv in path_x:
        frame = pd.DataFrame({"x": [float(xv)], "y_lag_1": [lag]})
        pred = float(formula_fit.predict(frame)[".pred"].iloc[0])
        preds.append(pred)
        lag = pred
    return preds


def nested_quadratic(center_a=1.0, center_b=3.0, column="y"):
    frames = []
    for store, center in (("A", center_a), ("B", center_b)):
        x = np.linspace(-1.0, 5.0, 40)
        frames.append(pd.DataFrame({"store": store, column: -((x - center) ** 2), "x": x}))
    data = pd.concat(frames, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            workflow()
            .add_formula(f"{column} ~ x + I(x**2)")
            .add_model(linear_reg())
            .fit_nested(data, group_col="store", min_group_size=30)
        )


def line_fit(column, slope, intercept=0.0, n=21):
    x = np.linspace(0.0, 10.0, n)
    data = pd.DataFrame({"x": x, column: intercept + slope * x})
    return workflow().add_formula(f"{column} ~ x").add_model(linear_reg()).fit(data)


def ramp_max(value, low, high, s=1.0):
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return ((value - low) / (high - low)) ** s
