"""Tune a small grid on a recipe that keeps the outcome out of the predictors."""

import inspect

import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

_MODEL_ARGS = frozenset(inspect.signature(linear_reg).parameters) - {"engine"}


def run(frame, outcome, grid, folds=3, prep="train"):
    """Fit one ``linear_reg(**config)`` per grid config on the training rows, score it on the rows held out.

    The last ``len(frame) // folds`` rows are the assessment rows; the recipe is prepped on the
    training rows only. Each config's keys must be ``linear_reg`` arguments (``penalty``,
    ``mixture``, ``intercept``). Returns ``fits`` (one per config, in grid order), ``scores``
    (``config``, ``rmse``, ``n_assess``), ``best`` (the config with the lowest assessment RMSE;
    ties go to the earlier config), ``formula``, ``train_rows`` and ``configs``.
    """
    if (
        not isinstance(grid, list)
        or not 1 <= len(grid) <= 8
        or not all(isinstance(item, dict) for item in grid)
    ):
        raise ValueError("grid must be a list of 1 to 8 configs")
    unknown = sorted({key for config in grid for key in config} - _MODEL_ARGS)
    if unknown:
        raise ValueError(
            f"grid keys {unknown} are not linear_reg arguments; use {sorted(_MODEL_ARGS)}"
        )
    if isinstance(folds, bool) or not isinstance(folds, int) or not 1 <= folds <= 3:
        raise ValueError("folds must be an integer from 1 to 3")
    if prep == "full":
        raise ValueError("prep on the full frame, including the assessment rows, is refused")
    if prep != "train":
        raise ValueError("prep must be 'train'")
    if outcome not in frame.columns:
        raise ValueError("frame must contain the outcome")
    predictors = [
        column
        for column in frame.columns
        if column != outcome and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not predictors:
        raise ValueError("the frame needs a numeric predictor besides the outcome")
    formula = outcome + " ~ " + " + ".join(predictors)
    if outcome in predictors:
        raise ValueError("the outcome is a predictor")
    chunk = max(1, len(frame) // folds)
    train = frame.iloc[:-chunk].reset_index(drop=True)
    assess = frame.iloc[-chunk:].reset_index(drop=True)
    if train.empty:
        raise ValueError("the training slice is empty")
    prepared = recipe(formula, train)
    fits, rows = [], []
    for index, config in enumerate(grid):
        fit = workflow().add_recipe(prepared).add_model(linear_reg(**config)).fit(train)
        pred = fit.predict(assess)[".pred"].to_numpy()
        rmse = float(np.sqrt(np.mean((assess[outcome].to_numpy() - pred) ** 2)))
        fits.append(fit)
        rows.append({"config": index, "rmse": rmse, "n_assess": len(assess)})
    scores = pd.DataFrame(rows)
    best = dict(grid[int(scores["rmse"].idxmin())])
    return {
        "fits": fits,
        "scores": scores,
        "best": best,
        "formula": formula,
        "train_rows": len(train),
        "configs": len(grid),
    }
