"""Sub-model prediction: many values of one tuning parameter from a single fit.

R's ``parsnip::multi_predict()`` predicts several sub-models (more or fewer
neighbours, fewer boosting trees) from one fitted object instead of refitting.
Supported here, and exact (each result equals refitting with that value):

=================  ======================  ==========================================
model_type         engine                  parameter
=================  ======================  ==========================================
nearest_neighbor   sklearn                 ``neighbors`` (shares the fitted index)
boost_tree         xgboost                 ``trees`` (first ``k`` boosting rounds)
boost_tree         lightgbm                ``trees`` (first ``k`` boosting rounds)
=================  ======================  ==========================================

Everything else raises ``NotImplementedError``. In particular there is no
penalty-path sub-model prediction for ``linear_reg``/``glmnet``-style models.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

_SUPPORTED: Dict[Tuple[str, str], str] = {
    ("nearest_neighbor", "sklearn"): "neighbors",
    ("boost_tree", "xgboost"): "trees",
    ("boost_tree", "lightgbm"): "trees",
    ("linear_reg", "sklearn"): "penalty",
}


class _SubModel:
    """Delegates to a fitted estimator, adding fixed keyword arguments to predict."""

    def __init__(self, estimator: Any, **predict_kwargs: Any):
        self._estimator = estimator
        self._predict_kwargs = predict_kwargs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._estimator, name)

    def predict(self, X, *args, **kwargs):
        return self._estimator.predict(X, *args, **{**self._predict_kwargs, **kwargs})

    def predict_proba(self, X, *args, **kwargs):
        return self._estimator.predict_proba(X, *args, **{**self._predict_kwargs, **kwargs})


def _type_name(obj: Any) -> str:
    return type(obj).__name__


def _fitted_trees(engine: str, model: Any) -> int:
    if engine == "xgboost":
        return int(model.get_booster().num_boosted_rounds())
    return int(model.booster_.current_iteration())


def _penalty_sub_model(model_fit: Any, value: float) -> Any:
    from sklearn.base import clone

    fd = model_fit.fit_data
    sub = clone(fd["model"]).set_params(alpha=value)
    return sub.fit(fd["X_train"], fd["y_train"])


def _sub_model(engine: str, param: str, model: Any, value: int) -> Any:
    if param == "neighbors":
        sub = copy.copy(model)  # shares the fitted index; only k changes
        sub.n_neighbors = value
        return sub
    kwargs = {"iteration_range": (0, value)} if engine == "xgboost" else {"num_iteration": value}
    return _SubModel(model, **kwargs)


def _sub_model_fit(model_fit: Any, param: str, value: Any) -> Any:
    sub = copy.copy(model_fit)
    sub.fit_data = dict(model_fit.fit_data)
    if param == "penalty":
        sub.fit_data["model"] = _penalty_sub_model(model_fit, value)
    else:
        sub.fit_data["model"] = _sub_model(
            model_fit.spec.engine, param, model_fit.fit_data["model"], value
        )
    return sub


def multi_predict(fit: Any, new_data: pd.DataFrame, type: str = "numeric", **grid: Sequence[float]):
    """Predict ``new_data`` from several sub-models of ``fit``.

    Args:
        fit: A ``ModelFit`` or ``WorkflowFit``.
        new_data: Data to predict.
        type: Prediction type passed to ``predict`` (default ``"numeric"``).
        **grid: Exactly one of ``neighbors=[...]``, ``trees=[...]`` or ``penalty=[...]``, matching the model.

    Returns:
        A long DataFrame: the parameter column first, then the usual prediction
        columns, indexed by the predicted rows' labels. Rows are stacked in the
        order the values were given.
    """
    is_workflow = hasattr(fit, "fit") and not hasattr(fit, "fit_data")
    model_fit = fit.fit if is_workflow else fit

    key = (model_fit.spec.model_type, model_fit.spec.engine)
    if key not in _SUPPORTED:
        supported = ", ".join(f"{m}/{e} ({p}=)" for (m, e), p in _SUPPORTED.items())
        raise NotImplementedError(
            f"multi_predict does not support {key[0]}/{key[1]}. Supported: {supported}."
        )
    param = _SUPPORTED[key]
    if len(grid) != 1:
        raise ValueError(f"multi_predict needs exactly one parameter list ({param}=[...]).")
    given = next(iter(grid))
    if given != param:
        raise ValueError(f"{key[0]}/{key[1]} sub-models vary {param!r}, not {given!r}.")

    if param == "penalty":
        values = [float(v) for v in grid[given]]
        if not values:
            raise ValueError(f"{param}= must contain at least one value.")
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"{param} values must be finite and > 0; got {values}.")
        fd = model_fit.fit_data
        if _type_name(fd.get("model")) not in ("Ridge", "Lasso", "ElasticNet"):
            raise NotImplementedError(
                "multi_predict penalty= needs a penalised linear_reg fit "
                "(Ridge/Lasso/ElasticNet); this fit is unpenalised."
            )
        if fd.get("X_train") is None or fd.get("y_train") is None:
            raise NotImplementedError(
                "multi_predict penalty= needs the training matrix in fit_data; not retained."
            )
    else:
        values = [int(v) for v in grid[given]]
        if not values:
            raise ValueError(f"{param}= must contain at least one value.")
        if min(values) < 1:
            raise ValueError(f"{param} values must be >= 1; got {values}.")
    if model_fit.fit_data.get("quantile_models") is not None:
        raise NotImplementedError("multi_predict does not support quantile boost_tree fits.")

    model = model_fit.fit_data["model"]
    if param == "penalty":
        pass
    elif param == "trees":
        n_fit = _fitted_trees(key[1], model)
        if max(values) > n_fit:
            raise ValueError(
                f"trees={max(values)} exceeds the {n_fit} trees this model was fit with; "
                "sub-models can only use the first trees."
            )
    else:
        n_train = int(getattr(model, "n_samples_fit_", np.inf))
        if max(values) > n_train:
            raise ValueError(
                f"neighbors={max(values)} exceeds the {n_train} training rows; "
                "choose smaller neighbors values."
            )

    frames = []
    for value in values:
        sub_model_fit = _sub_model_fit(model_fit, param, value)
        if is_workflow:
            sub = copy.copy(fit)
            sub.fit = sub_model_fit
        else:
            sub = sub_model_fit
        preds = sub.predict(new_data, type=type).copy()
        preds.insert(0, param, value)
        frames.append(preds)
    return pd.concat(frames)
