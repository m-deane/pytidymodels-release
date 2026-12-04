"""
econml engine for causal_forest model.

Wraps econml.dml.CausalForestDML for heterogeneous treatment effect estimation.
econml is an optional dependency; the engine raises ImportError at fit time if
it is not installed.

This engine uses the raw path (fit_raw / predict_raw) because causal estimation
requires separate treatment and outcome columns rather than a standard formula.
"""

from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("causal_forest", "econml")
class EconMLCausalForestEngine(Engine):
    """
    econml engine for Causal Forest (CausalForestDML).

    Parameter mapping:
    - n_estimators: Number of trees
    - max_depth: Maximum tree depth
    - min_samples_leaf: Minimum samples per leaf
    """

    param_map = {
        "n_estimators": "n_estimators",
        "max_depth": "max_depth",
        "min_samples_leaf": "min_samples_leaf",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit causal forest model using econml.

        Expects original_training_data to contain a 'treatment' column (binary 0/1).
        The outcome is taken from molded.outcomes and covariates from molded.predictors
        (after excluding the treatment column if present).

        Args:
            spec: ModelSpec with model configuration.
            molded: MoldedData with outcomes and predictors.
            original_training_data: Must contain a 'treatment' column.

        Returns:
            Dict containing fitted model and metadata.
        """
        try:
            from econml.dml import CausalForestDML
        except ImportError:
            raise ImportError(
                "The econml package is required for the causal_forest engine. "
                "Install it with: pip install econml"
            )

        args = spec.args
        n_estimators = args.get("n_estimators", 200)
        max_depth = args.get("max_depth", None)
        min_samples_leaf = args.get("min_samples_leaf", 5)

        # Extract data
        X = molded.predictors
        y = molded.outcomes

        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Treatment column must be provided
        if original_training_data is None or "treatment" not in original_training_data.columns:
            raise ValueError(
                "causal_forest engine requires 'treatment' column in the training data. "
                "Pass original_training_data with a binary 'treatment' column."
            )

        T = original_training_data["treatment"].values

        # Remove treatment from predictors if present
        if isinstance(X, pd.DataFrame) and "treatment" in X.columns:
            X = X.drop(columns=["treatment"])

        # Remove intercept column if present
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        from sklearn.ensemble import GradientBoostingRegressor

        model = CausalForestDML(
            model_y=GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
            model_t=GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
        )
        model.fit(
            y.values if hasattr(y, "values") else y, T, X=X.values if hasattr(X, "values") else X  # type: ignore[union-attr]
        )

        # Compute treatment effects
        X_arr = X.values if hasattr(X, "values") else X
        cate = model.effect(X_arr).ravel()
        ate = float(np.mean(cate))

        feature_importances = None
        if hasattr(model, "feature_importances_"):
            feature_importances = model.feature_importances_

        return {
            "model": model,
            "n_features": X_arr.shape[1],
            "n_obs": X_arr.shape[0],
            "model_class": "CausalForestDML",
            "X_train": X,
            "y_train": y,
            "T_train": T,
            "cate": cate,
            "ate": ate,
            "feature_importances": feature_importances,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",
    ) -> pd.DataFrame:
        """
        Predict treatment effects on new data.

        type="numeric" returns CATE estimates.

        Args:
            fit: ModelFit with fitted model.
            molded: MoldedData with predictors.
            type: Prediction type ("numeric" returns CATE).

        Returns:
            DataFrame with .pred column (CATE values).
        """
        if type != "numeric":
            raise ValueError(
                f"causal_forest only supports type='numeric' (returns CATE), got '{type}'"
            )

        model = fit.fit_data["model"]
        X = molded.predictors

        # Remove treatment and intercept columns if present
        if isinstance(X, pd.DataFrame):
            if "treatment" in X.columns:
                X = X.drop(columns=["treatment"])
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        X_arr = X.values if hasattr(X, "values") else X
        cate = model.effect(X_arr).ravel()

        return pd.DataFrame({".pred": cate})

    def extract_outputs(self, fit: ModelFit, **kwargs) -> tuple:
        """
        Extract standardized three-DataFrame outputs.

        Returns:
            (outputs, coefficients, stats) tuple following the three-DataFrame contract.
        """
        fit_data = fit.fit_data
        cate = fit_data.get("cate", np.array([]))
        ate = fit_data.get("ate", 0.0)
        n_obs = fit_data.get("n_obs", 0)

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else ""

        # W6: outputs must include actuals, fitted, forecast, residuals, model, model_group_name, group
        y_train = fit_data.get("y_train")
        y_values = (
            y_train.values  # type: ignore[union-attr]
            if hasattr(y_train, "values")
            else np.asarray(y_train) if y_train is not None else np.full(len(cate), np.nan)
        )

        # Review 2026-04-17 M-T6: include ``date`` column to match the
        # three-DataFrame outputs contract (consumers iterate by column name
        # and will KeyError without it). Drop ``.pred`` from outputs — the
        # ``.pred`` column belongs on predict() results, not extract_outputs.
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

        # W7: coefficients must include std_error, t_stat, p_value, ci columns, vif, metadata
        importances = fit_data.get("feature_importances")
        if importances is not None:
            X_train = fit_data.get("X_train")
            if hasattr(X_train, "columns"):
                feature_names = list(X_train.columns)  # type: ignore[union-attr]
            else:
                feature_names = [f"x{i}" for i in range(len(importances))]
            coef_df = pd.DataFrame(
                {
                    "variable": feature_names,
                    "coefficient": importances,
                }
            )
        else:
            coef_df = pd.DataFrame(columns=["variable", "coefficient"])

        # Add all standard contract columns
        for col in ("std_error", "t_stat", "p_value", "ci_0.025", "ci_0.975", "vif"):
            if col not in coef_df.columns:
                coef_df[col] = np.nan
        coef_df["model"] = model_name
        coef_df["model_group_name"] = model_group_name
        coef_df["group"] = "global"

        # W8: stats must include model, model_group_name, group columns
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
                    "causal_forest",
                    "CausalForestDML",
                ],
                "split": ["", "", "", "", "train", "", ""],
            }
        )
        stats["model"] = model_name
        stats["model_group_name"] = model_group_name
        stats["group"] = "global"

        return outputs, coef_df, stats
