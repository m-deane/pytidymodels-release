"""HistGradientBoosting engine for boost_tree.

Maps the shared boost_tree arguments onto sklearn's
HistGradientBoostingRegressor / HistGradientBoostingClassifier.
Column subsample, row subsample, L1, and quantile loss are not supported
and are recorded in engine_capabilities.UNSUPPORTED_PARAMS.
"""

import warnings
from typing import Any, Dict, Literal, Optional

import pandas as pd

from py_hardhat import MoldedData
from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils.outcome_labels import as_indexed_series, classification_frame


@register_engine("boost_tree", "hist_gradient")
class SklearnHistGradientBoostEngine(Engine):
    """sklearn HistGradientBoostingRegressor and HistGradientBoostingClassifier."""

    param_map = {
        "trees": "max_iter",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "min_n": "min_samples_leaf",
        "reg_lambda": "l2_regularization",
        "stop_iter": "n_iter_no_change",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        classification = spec.mode == "classification"
        model_cls = (
            HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        )

        X = molded.predictors
        if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if classification:
            y = as_indexed_series(molded.outcomes, getattr(X, "index", None))
        else:
            y = molded.outcomes
            if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
                y = y.iloc[:, 0]

        args = spec.args
        ignored = [
            name
            for name in (
                "mtry",
                "sample_size",
                "loss_reduction",
                "reg_alpha",
                "quantile",
                "quantiles",
            )
            if args.get(name) is not None
        ]
        if ignored:
            if classification and ("quantile" in ignored or "quantiles" in ignored):
                raise ValueError(
                    "boost_tree(engine='hist_gradient') quantile arguments are regression-only."
                )
            warnings.warn(
                "boost_tree(engine='hist_gradient') ignores unsupported arguments: {}.".format(
                    ", ".join(ignored)
                ),
                UserWarning,
                stacklevel=2,
            )

        model_args = {"random_state": int(args.get("seed", 42))}
        if "trees" in args and args["trees"] is not None:
            model_args["max_iter"] = int(args["trees"])
        if "tree_depth" in args and args["tree_depth"] is not None:
            model_args["max_depth"] = int(args["tree_depth"])
        if "learn_rate" in args and args["learn_rate"] is not None:
            model_args["learning_rate"] = args["learn_rate"]
        if "min_n" in args and args["min_n"] is not None:
            model_args["min_samples_leaf"] = int(args["min_n"])
        if "reg_lambda" in args and args["reg_lambda"] is not None:
            model_args["l2_regularization"] = args["reg_lambda"]
        if args.get("stop_iter") is not None:
            model_args["early_stopping"] = True
            model_args["n_iter_no_change"] = int(args["stop_iter"])
        else:
            model_args["early_stopping"] = False

        model = model_cls(**model_args)
        model.fit(X, y)
        fitted = model.predict(X)
        residuals = None
        if not classification:
            y_values = y.values if isinstance(y, pd.Series) else y
            residuals = y_values - fitted

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": model_cls.__name__,
            "feature_names": list(X.columns) if isinstance(X, pd.DataFrame) else None,
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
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

        if fit.spec.mode == "classification":
            return classification_frame(model, X, type, "boost_tree")
        if type != "numeric":
            raise ValueError(
                "boost_tree(engine='hist_gradient') only supports type='numeric', got {!r}".format(
                    type
                )
            )
        return pd.DataFrame({".pred": model.predict(X)})

    def extract_outputs(self, fit: ModelFit):
        y = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        y_values = y.values if isinstance(y, pd.Series) else y
        outputs = pd.DataFrame(
            {
                "actuals": y_values,
                "fitted": fitted,
                "forecast": fitted,
                "residuals": residuals,
                "split": "train",
                "model": fit.model_name or fit.spec.model_type,
                "model_group_name": fit.model_group_name or "",
                "group": "global",
            }
        )
        coefficients = pd.DataFrame({"variable": [], "coefficient": []})
        stats = pd.DataFrame(
            [
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "model_class", "value": fit.fit_data.get("model_class"), "split": ""},
            ]
        )
        return outputs, coefficients, stats
