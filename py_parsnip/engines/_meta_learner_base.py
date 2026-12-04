"""
Shared base class for py_causal meta-learner engines (T/S/X/R-Learner).

These engines wrap the pure-Python meta-learners in
``py_causal.meta_learners`` so they can run through py_workflows like any other
regression model. They follow the same standard (mold/forge) path and the same
three-DataFrame ``extract_outputs`` contract as ``econml_causal_forest``.

Like causal_forest, every meta-learner requires a binary ``treatment`` column
in the (original, unpreprocessed) training data. The engine:

- extracts the outcome from ``molded.outcomes`` and the covariates from
  ``molded.predictors`` (dropping any ``treatment`` and patsy ``Intercept``
  columns so the treatment never leaks into the covariate set),
- reassembles a single DataFrame ``[outcome, treatment, *covariates]`` and
  calls ``learner.fit(data, outcome, treatment, covariates)``,
- computes the training-data CATE and the ATE (``mean(cate)``),
- on ``predict`` returns the CATE as the ``.pred`` column.

These models estimate heterogeneous treatment effects, not a standard
regression surface, so ``residuals`` in ``extract_outputs`` are NaN (not
semantically meaningful) and conformal prediction is not appropriate.
"""

from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import Engine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData

_INTERCEPT_NAMES = ("Intercept", "const", "intercept")


def _strip_covariate_frame(X: Any) -> pd.DataFrame:
    """Return predictors as a DataFrame with treatment/intercept columns removed."""
    if not isinstance(X, pd.DataFrame):
        # MoldedData.predictors is expected to be a DataFrame for these engines.
        X = pd.DataFrame(np.asarray(X))
        X.columns = [f"x{i}" for i in range(X.shape[1])]
        return X

    drop_cols = []
    if "treatment" in X.columns:
        drop_cols.append("treatment")
    for col in _INTERCEPT_NAMES:
        if col in X.columns:
            drop_cols.append(col)
    if drop_cols:
        X = X.drop(columns=drop_cols)
    return X


class MetaLearnerEngine(Engine):
    """Base engine for py_causal meta-learners.

    Subclasses set:
      - ``model_type``: the registration model_type (e.g. ``"tlearner_reg"``)
      - ``model_class``: human-readable learner class name (e.g. ``"TLearner"``)
      - ``_make_learner(args)``: construct and return the fitted-able learner.
    """

    model_type: str = ""
    model_class: str = ""

    def _make_learner(self, args: Dict[str, Any]):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Fit the meta-learner.

        Requires ``original_training_data`` to contain a binary ``treatment``
        column. Covariates are the molded predictors with ``treatment`` and any
        patsy ``Intercept`` column removed.
        """
        # Treatment column must be provided in the original (unpreprocessed) data.
        if original_training_data is None or "treatment" not in getattr(
            original_training_data, "columns", []
        ):
            raise ValueError(
                f"{self.model_type} engine requires a 'treatment' column in the "
                "training data. Pass original_training_data with a binary "
                "'treatment' column (0/1)."
            )

        y = molded.outcomes
        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError(
                    f"{self.model_type} requires a single outcome column, got "
                    f"{y.shape[1]} outcome columns."
                )
            outcome_name = str(y.columns[0])
            y_series = y.iloc[:, 0]
        elif isinstance(y, pd.Series):
            outcome_name = str(y.name) if y.name is not None else "outcome"
            y_series = y
        else:
            outcome_name = "outcome"
            y_series = pd.Series(np.asarray(y).ravel(), name=outcome_name)

        X = _strip_covariate_frame(molded.predictors)
        covariates = list(X.columns)
        if len(covariates) == 0:
            raise ValueError(
                f"{self.model_type} requires at least one covariate after removing "
                "the treatment and intercept columns from the predictors."
            )

        # Align treatment to the molded predictors' index where possible.
        treatment = original_training_data["treatment"]
        if isinstance(X.index, pd.Index) and treatment.index.equals(X.index):
            t_values = treatment.values
        elif len(treatment) == len(X):
            t_values = treatment.values
        else:
            raise ValueError(
                f"{self.model_type}: treatment column length ({len(treatment)}) does "
                f"not match the number of predictor rows ({len(X)})."
            )

        # Reassemble a single frame for the learner's fit() signature.
        fit_frame = X.reset_index(drop=True).copy()
        fit_frame[outcome_name] = np.asarray(y_series).ravel()
        fit_frame["treatment"] = np.asarray(t_values).ravel()

        learner = self._make_learner(dict(spec.args))
        learner.fit(fit_frame, outcome_name, "treatment", covariates)

        cate = np.asarray(learner.predict(X.reset_index(drop=True))).ravel()
        ate = float(np.mean(cate)) if len(cate) > 0 else float("nan")

        # Feature importances are not exposed by these learners; surface them
        # only when a single underlying estimator happens to provide them
        # (none do by default), otherwise leave as None.
        feature_importances = getattr(learner, "feature_importances_", None)

        return {
            "model": learner,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": self.model_class,
            "covariates": covariates,
            "X_train": X.reset_index(drop=True),
            "y_train": y_series,
            "T_train": np.asarray(t_values).ravel(),
            "cate": cate,
            "ate": ate,
            "feature_importances": feature_importances,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",
    ) -> pd.DataFrame:
        """Predict CATE on new data. Only ``type='numeric'`` is supported."""
        if type != "numeric":
            raise ValueError(
                f"{self.model_type} only supports type='numeric' (returns CATE), " f"got '{type}'"
            )
        learner = fit.fit_data["model"]
        X = _strip_covariate_frame(molded.predictors)
        cate = np.asarray(learner.predict(X.reset_index(drop=True))).ravel()
        return pd.DataFrame({".pred": cate})

    def extract_outputs(self, fit: ModelFit, **kwargs) -> tuple:
        """Return the (outputs, coefficients, stats) three-DataFrame tuple."""
        fit_data = fit.fit_data
        cate = np.asarray(fit_data.get("cate", np.array([]))).ravel()
        ate = fit_data.get("ate", float("nan"))
        n_obs = fit_data.get("n_obs", 0)

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else ""

        y_train = fit_data.get("y_train")
        if y_train is not None:
            y_values = np.asarray(y_train.values if hasattr(y_train, "values") else y_train).ravel()
        else:
            y_values = np.full(len(cate), np.nan)

        outputs = pd.DataFrame(
            {
                "date": np.arange(len(cate)),
                "actuals": (
                    y_values[: len(cate)]
                    if len(y_values) >= len(cate)
                    else np.full(len(cate), np.nan)
                ),
                "fitted": cate,  # CATE as fitted values for causal models
                "forecast": cate,
                "residuals": np.full(len(cate), np.nan),  # Not meaningful for CATE
                "split": ["train"] * len(cate),
                "model": model_name,
                "model_group_name": model_group_name,
                "group": "global",
            }
        )

        importances = fit_data.get("feature_importances")
        if importances is not None:
            covariates = fit_data.get("covariates")
            if covariates is not None and len(covariates) == len(importances):
                feature_names = list(covariates)
            else:
                feature_names = [f"x{i}" for i in range(len(importances))]
            coef_df = pd.DataFrame(
                {"variable": feature_names, "coefficient": np.asarray(importances)}
            )
        else:
            coef_df = pd.DataFrame(columns=["variable", "coefficient"])

        for col in ("std_error", "t_stat", "p_value", "ci_0.025", "ci_0.975", "vif"):
            if col not in coef_df.columns:
                coef_df[col] = np.nan
        coef_df["model"] = model_name
        coef_df["model_group_name"] = model_group_name
        coef_df["group"] = "global"

        stats = pd.DataFrame(
            {
                "metric": [
                    "ate",
                    "cate_std",
                    "cate_min",
                    "cate_max",
                    "n_obs",
                    "model_type",
                    "model_class",
                ],
                "value": [
                    ate,
                    float(np.std(cate)) if len(cate) > 0 else 0.0,
                    float(np.min(cate)) if len(cate) > 0 else 0.0,
                    float(np.max(cate)) if len(cate) > 0 else 0.0,
                    n_obs,
                    self.model_type,
                    self.model_class,
                ],
                "split": ["", "", "", "", "train", "", ""],
            }
        )
        stats["model"] = model_name
        stats["model_group_name"] = model_group_name
        stats["group"] = "global"

        return outputs, coef_df, stats
