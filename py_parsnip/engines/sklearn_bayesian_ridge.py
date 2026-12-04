"""
Sklearn engine for Bayesian Ridge regression

Maps bayesian_ridge to sklearn's BayesianRidge.
"""

from typing import Dict, Any, Optional, Literal
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils.metrics_utils import calculate_engine_metrics
from py_parsnip.utils.date_stamp import stamp_train_dates
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval
from py_hardhat import MoldedData


@register_engine("bayesian_ridge", "sklearn")
class SklearnBayesianRidgeEngine(Engine):
    """
    Sklearn engine for Bayesian Ridge regression.

    Parameters pass through directly as sklearn uses same names.
    """

    param_map = {}  # Parameters use same names

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Fit Bayesian Ridge model using sklearn."""
        from sklearn.linear_model import BayesianRidge

        X = molded.predictors
        y = molded.outcomes

        # Handle Intercept column
        has_intercept = "Intercept" in X.columns
        if has_intercept:
            X = X.drop(columns=["Intercept"])

        # Flatten y if needed
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Get parameters
        args = spec.args
        model_args = {
            "alpha_1": args.get("alpha_1", 1e-6),
            "alpha_2": args.get("alpha_2", 1e-6),
            "lambda_1": args.get("lambda_1", 1e-6),
            "lambda_2": args.get("lambda_2", 1e-6),
            "fit_intercept": has_intercept,
        }

        # Create and fit model
        model = BayesianRidge(**model_args)
        model.fit(X, y)

        # Calculate fitted values
        fitted = model.predict(X)

        # Calculate residuals
        y_array = y.values if isinstance(y, pd.Series) else y
        residuals = y_array - fitted

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "BayesianRidge",
            "feature_names": list(X.columns),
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
        """Make predictions from fitted model."""
        model = fit.fit_data["model"]
        X = molded.predictors

        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if wants_interval(type):
            from scipy.stats import norm

            pred, std = model.predict(X, return_std=True)
            z = float(norm.ppf(1.0 - interval_alpha(fit) / 2.0))
            frame = pd.DataFrame(
                {
                    ".pred": pred,
                    ".pred_lower": pred - z * std,
                    ".pred_upper": pred + z * std,
                },
                index=X.index,
            )
            if type == "conf_int":
                # Legacy columns kept for backward compatibility.
                frame["std"] = std
                frame["lower"] = frame[".pred_lower"]
                frame["upper"] = frame[".pred_upper"]
            return frame
        else:
            predictions = model.predict(X)
            return pd.DataFrame({".pred": predictions}, index=X.index)

    def extract_outputs(
        self,
        fit: ModelFit,
        training_data: Optional[pd.DataFrame] = None,
        new_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        """Extract standardized outputs from fitted model."""
        fit_data = fit.fit_data
        model = fit_data["model"]
        model_name = fit.model_name if fit.model_name else fit.spec.model_type

        y_train = fit_data.get("y_train")
        fitted = fit_data.get("fitted")
        residuals = fit_data.get("residuals")

        outputs_list = []

        # Training rows
        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
            fitted_arr = np.asarray(fitted)
            res_arr = np.asarray(residuals) if residuals is not None else y_array - fitted_arr

            train_df = pd.DataFrame(
                {
                    "actuals": y_array,
                    "fitted": fitted_arr,
                    "forecast": y_array,
                    "residuals": res_arr,
                    "split": "train",
                    "model": model_name,
                }
            )

            stamp_train_dates(train_df, fit_data.get("original_training_data"))

            outputs_list.append(train_df)

        # Test rows from evaluate()
        if "test_predictions" in fit.evaluation_data:
            eval_data = fit.evaluation_data
            test_data_df = eval_data["test_data"]
            test_preds = eval_data["test_predictions"]
            outcome_col = eval_data["outcome_col"]

            test_actuals = test_data_df[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": test_actuals,
                    "residuals": test_residuals,
                    "split": "test",
                    "model": model_name,
                }
            )

            dt_cols = [
                c
                for c in test_data_df.columns
                if pd.api.types.is_datetime64_any_dtype(test_data_df[c])
            ]
            if dt_cols:
                test_df.insert(0, "date", test_data_df[dt_cols[0]].values)

            outputs_list.append(test_df)

            # Test metrics
            test_metrics = calculate_engine_metrics(test_actuals, test_predictions)

        outputs_df = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Identity columns required by the three-DataFrame contract; consumers
        # KeyError on outputs without model_group_name / group.
        if not outputs_df.empty:
            outputs_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            outputs_df["group"] = "global"

        # Coefficients: NaN-pad to the canonical schema (std_error / t_stat /
        # p_value / CI / vif). Bayesian ridge does not expose closed-form
        # inference for these, so they are NaN rather than absent.
        coef_rows = []
        feature_names = fit_data.get("feature_names", [])
        coefs = model.coef_

        for i, name in enumerate(feature_names):
            coef_rows.append({"variable": name, "coefficient": coefs[i]})

        if hasattr(model, "intercept_"):
            coef_rows.append({"variable": "(Intercept)", "coefficient": float(model.intercept_)})

        coefficients_df = pd.DataFrame(coef_rows) if coef_rows else pd.DataFrame()
        if not coefficients_df.empty:
            for col in ("std_error", "t_stat", "p_value", "ci_0.025", "ci_0.975", "vif"):
                coefficients_df[col] = np.nan
            coefficients_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            coefficients_df["model_group_name"] = (
                fit.model_group_name if fit.model_group_name else ""
            )
            coefficients_df["group"] = "global"

        # Stats
        stats_rows = [
            {"metric": "n_obs", "value": fit_data.get("n_obs", 0), "split": "train"},
            {"metric": "n_features", "value": fit_data.get("n_features", 0), "split": "train"},
            {"metric": "alpha_", "value": float(model.alpha_), "split": "train"},
            {"metric": "lambda_", "value": float(model.lambda_), "split": "train"},
            {"metric": "model_type", "value": "bayesian_ridge", "split": "train"},
        ]

        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            metrics = self._calculate_metrics(y_array, fitted)
            for metric_name, value in metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            for metric_name, metric_val in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": metric_val, "split": "test"})

        stats_df = pd.DataFrame(stats_rows)

        return outputs_df, coefficients_df, stats_df
