"""Sklearn engine for logistic regression."""

from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd

from py_hardhat import MoldedData
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame


@register_engine("logistic_reg", "sklearn")
class SklearnLogisticEngine(Engine):
    """
    Sklearn LogisticRegression.

    Parameter mapping:
    - penalty → C (C = 1 / penalty; 0 or missing → light or default penalty)
    - mixture → l1_ratio
    """

    param_map = {
        "penalty": "C",
        "mixture": "l1_ratio",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        from sklearn.linear_model import LogisticRegression

        if spec.mode not in ("classification", "unknown"):
            raise ValueError(
                "logistic_reg only supports mode='classification', got '{}'.".format(spec.mode)
            )

        X = molded.predictors
        y = as_indexed_series(molded.outcomes, X.index if isinstance(X, pd.DataFrame) else None)

        if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        penalty = spec.args.get("penalty")
        mixture = spec.args.get("mixture")
        if penalty is None:
            C = 1.0
        elif float(penalty) <= 0:
            C = 1e6
        else:
            C = 1.0 / float(penalty)

        l1_ratio = 0.0 if mixture is None else float(mixture)
        solver = "saga" if l1_ratio > 0 else "lbfgs"
        logit_kwargs = {"C": C, "solver": solver, "max_iter": 500, "random_state": 42}
        if l1_ratio > 0:
            logit_kwargs["l1_ratio"] = l1_ratio

        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                "Predictors contain NaN values in columns: {}. "
                "Impute or omit missing values before fitting logistic_reg.".format(nan_cols)
            )

        model = LogisticRegression(**logit_kwargs)
        model.fit(X, y)
        fitted = model.predict(X)

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "LogisticRegression",
            "feature_names": list(X.columns) if isinstance(X, pd.DataFrame) else None,
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": None,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        model = fit.fit_data["model"]
        X = molded.predictors
        if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if type == "numeric":
            # Positive-class probability, matching a binomial GLM mean.
            proba = model.predict_proba(X)
            classes = list(model.classes_)
            positive = proba[:, -1] if proba.shape[1] == 2 else proba.max(axis=1)
            index = X.index if isinstance(X, pd.DataFrame) else None
            frame = pd.DataFrame({".pred": positive}, index=index)
            frame.attrs["positive_class"] = classes[-1] if len(classes) == 2 else None
            return frame
        return classification_frame(model, X, type, "logistic_reg")

    def extract_outputs(self, fit: ModelFit):
        model = fit.fit_data["model"]
        y = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        names = fit.fit_data.get("feature_names") or []
        coef = np.asarray(model.coef_)
        if coef.ndim == 2 and coef.shape[0] == 1:
            coef = coef.ravel()
        if coef.ndim == 1 and len(names) == len(coef):
            coefficients = pd.DataFrame({"variable": names, "coefficient": coef})
        else:
            coefficients = pd.DataFrame({"variable": [], "coefficient": []})

        y_arr = np.asarray(y).ravel() if y is not None else np.array([])
        fitted_arr = np.asarray(fitted).ravel() if fitted is not None else np.array([])
        outputs = pd.DataFrame(
            {
                "actuals": y_arr,
                "fitted": fitted_arr,
                "forecast": fitted_arr,
                "residuals": np.nan,
                "split": "train",
                "model": fit.model_name or fit.spec.model_type,
                "model_group_name": fit.model_group_name or "",
                "group": "global",
            }
        )
        stats_rows = [
            {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
            {"metric": "model_class", "value": "LogisticRegression", "split": ""},
        ]
        if len(y_arr) and len(fitted_arr) and len(np.unique(y_arr)) > 1:
            accuracy = float(np.mean(y_arr.astype(str) == fitted_arr.astype(str)))
            stats_rows.append({"metric": "accuracy", "value": accuracy, "split": "train"})  # type: ignore[dict-item]
        stats = pd.DataFrame(stats_rows)
        return outputs, coefficients, stats
