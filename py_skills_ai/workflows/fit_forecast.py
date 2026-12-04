"""Fit a linear model on the past of a dated series and hold out the last horizon."""

import pandas as pd

from py_parsnip import linear_reg
from py_skills_ai.hooks.pit_leak import check as pit_check
from py_workflows import workflow


def run(frame, horizon, date_column, outcome, split="temporal"):
    """Fit on every row except the last horizon. A random fold is refused first."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 12:
        raise ValueError("horizon must be an integer from 1 to 12")
    if split == "random":
        decision = pit_check({"split": "random", "dated": True})
        if not decision["allow"]:
            raise ValueError(decision["reason"])
    if date_column not in frame.columns or outcome not in frame.columns:
        raise ValueError("frame must contain the date column and the outcome")
    ordered = frame.sort_values(date_column).reset_index(drop=True)
    if len(ordered) <= horizon:
        raise ValueError("the frame must be longer than the horizon")
    predictors = [
        column
        for column in ordered.columns
        if column not in {outcome, date_column} and pd.api.types.is_numeric_dtype(ordered[column])
    ]
    if not predictors:
        raise ValueError("the frame needs a numeric predictor besides the outcome")
    train = ordered.iloc[:-horizon]
    formula = outcome + " ~ " + " + ".join(predictors)
    fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
    return {
        "fit": fit,
        "formula": formula,
        "train_rows": len(train),
        "holdout_rows": horizon,
    }
