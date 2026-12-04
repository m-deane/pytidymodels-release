"""Fit, phrase-forecast, clip, and score with sqlite.

This script uses ``linear_reg`` plus ``step_normalize``, which ``to_sql``
scores on sqlite. The exporter also scores poisson-log ``glm`` and sklearn
``decision_tree``, plus log, sqrt, mutate, poly, interact, mode impute, and
other. This example does not exercise those. The outcome stays out of the
recipe: the selector is ``all_numeric_predictors()``.

Run from the repository root::

    python notebooks/e2e_fit_forecast_postprocess_sql.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows import to_sql, workflow
from py_workflows.forecast_args import resolve_horizon

PHRASE = "6 months"


def build_frame(n=120, seed=0):
    """Daily series with one numeric predictor and a positive outcome."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    price = rng.uniform(1.0, 5.0, size=n)
    sales = 8.0 + 1.2 * price + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"date": dates, "price": price, "sales": sales})


def run_production_path(n=120, seed=0, holdout=20):
    """Return the fit, the phrase forecast, the SQL text, and sqlite scores.

    ``holdout`` rows are scored with ``predict`` and with sqlite. They are
    not part of training. The forecast starts the day after the training
    window and is ``h="6 months"`` long.
    """
    frame = build_frame(n=n, seed=seed)
    train = frame.iloc[:-holdout].reset_index(drop=True)
    holdout_frame = frame.iloc[-holdout:].reset_index(drop=True)
    fit = (
        workflow()
        .add_recipe(recipe(train, "sales ~ .").step_normalize(all_numeric_predictors()))
        .add_model(linear_reg())
        .add_postprocessor(clip=(0, None))
        .fit(train)
    )
    predicted = fit.predict(holdout_frame)
    sql = to_sql(fit, table="scoring", dialect="sqlite")
    connection = sqlite3.connect(":memory:")
    try:
        holdout_frame.to_sql("scoring", connection, index=False)
        sqlite_pred = np.asarray(
            [row[0] for row in connection.execute(sql).fetchall()], dtype=float
        )
    finally:
        connection.close()
    steps = resolve_horizon(None, PHRASE, None, dates=train["date"])
    future = pd.DataFrame(
        {
            "date": pd.date_range(
                train["date"].iloc[-1] + pd.Timedelta(days=1),
                periods=steps,
                freq="D",
            ),
            "price": np.full(steps, float(train["price"].mean())),
        }
    )
    forecast = fit.forecast(h=PHRASE, new_data=future)
    return {
        "fit": fit,
        "post": fit.extract_postprocessor(),
        "predicted": predicted,
        "sql": sql,
        "sqlite_pred": sqlite_pred,
        "forecast": forecast,
        "horizon_steps": steps,
    }


def main():
    result = run_production_path()
    pred = result["predicted"][".pred"].to_numpy(dtype=float)
    if result["post"].get("clip") != (0, None):
        raise SystemExit("clip postprocessor was not attached")
    if len(result["forecast"]) != result["horizon_steps"]:
        raise SystemExit(
            "forecast length {0} != phrase window {1}".format(
                len(result["forecast"]), result["horizon_steps"]
            )
        )
    if not np.allclose(result["sqlite_pred"], pred, rtol=1e-8, atol=1e-8):
        raise SystemExit("sqlite .pred does not match predict")
    if "sales" in result["sql"].lower():
        raise SystemExit("to_sql included the outcome column")
    print(
        "e2e ok: phrase {0!r} -> {1} rows; sqlite matches predict".format(
            PHRASE, result["horizon_steps"]
        )
    )


if __name__ == "__main__":
    main()
