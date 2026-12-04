"""
Hybrid Linear Regression + XGBoost engine

This engine implements a two-stage hybrid model:
1. Stage 1: Fit linear regression to capture linear patterns
2. Stage 2: Fit XGBoost on linear regression residuals to capture non-linear patterns
3. Prediction: linear_pred + xgb_pred

Maps lm_boost parameters to sklearn + xgboost:
- penalty → alpha (regularization strength)
- mixture → l1_ratio (ElasticNet mixing)
- trees → n_estimators
- tree_depth → max_depth
- learn_rate → learning_rate
- min_n → min_child_weight
- loss_reduction → gamma
- sample_size → subsample
- mtry → colsample_bytree
- stop_iter → early_stopping_rounds
"""

import warnings
from typing import Dict, Any, Literal, Optional

import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names


@register_engine("lm_boost", "hybrid_lm_xgboost")
class HybridLMXGBoostEngine(Engine):
    """
    Hybrid Linear Regression + XGBoost engine.

    Parameter mapping:
    Linear: penalty → alpha, mixture → l1_ratio, intercept → fit_intercept
    XGBoost: trees → n_estimators, tree_depth → max_depth, learn_rate → learning_rate,
             min_n → min_child_weight, loss_reduction → gamma, sample_size → subsample,
             mtry → colsample_bytree, stop_iter → early_stopping_rounds
    """

    param_map = {
        "penalty": "alpha",
        "mixture": "l1_ratio",
        "intercept": "fit_intercept",
        "trees": "n_estimators",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "min_n": "min_child_weight",
        "loss_reduction": "gamma",
        "sample_size": "subsample",
        "mtry": "colsample_bytree",
        "stop_iter": "early_stopping_rounds",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit hybrid Linear Regression + XGBoost model.

        Stage 1: Fit linear model (OLS/Ridge/Lasso/ElasticNet)
        Stage 2: Fit XGBoost on residuals from stage 1
        """
        from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
        from xgboost import XGBRegressor

        X = molded.predictors
        y = molded.outcomes

        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Remove intercept column if present (sklearn handles via fit_intercept)
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        # Pre-check for NaN
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), or step_naomit() "
                "in a recipe to handle missing values before fitting."
            )

        # ==================
        # STAGE 1: Fit linear model
        # ==================
        args = spec.args
        penalty = args.get("penalty")
        mixture = args.get("mixture")
        intercept = args.get("intercept", True)

        if penalty is None or penalty == 0:
            model_class = LinearRegression
            model_args = {"fit_intercept": intercept}
        elif mixture is None or mixture == 0.0:
            model_class = Ridge
            model_args = {"alpha": penalty, "fit_intercept": intercept}
        elif mixture == 1.0:
            model_class = Lasso
            model_args = {"alpha": penalty, "fit_intercept": intercept}
        else:
            model_class = ElasticNet
            model_args = {"alpha": penalty, "l1_ratio": mixture, "fit_intercept": intercept}

        linear_model = model_class(**model_args)
        linear_model.fit(X, y)

        linear_fitted = linear_model.predict(X)
        y_array = y.values if isinstance(y, pd.Series) else y
        linear_residuals = y_array - linear_fitted

        # ==================
        # STAGE 2: Fit XGBoost on residuals
        # ==================
        seed = args.get("seed", None)
        stop_iter = args.get("stop_iter", None)

        # Sanitize feature names for XGBoost (disallows [, ], <)
        X_boost = X.copy() if isinstance(X, pd.DataFrame) else X
        if isinstance(X_boost, pd.DataFrame):
            X_boost.columns = sanitize_feature_names(X_boost.columns.tolist())

        # Overfit-safe defaults: read the (already-resolved) spec.args directly — the central
        # resolver fills any unset (None) knob with a conservative freq/length-aware value
        # before this engine runs, so we MUST NOT re-impose a library overfit default here.
        xgb_params = {
            "n_estimators": args.get("trees"),
            "max_depth": args.get("tree_depth"),
            "learning_rate": args.get("learn_rate"),
            "min_child_weight": args.get("min_n"),
            "gamma": args.get("loss_reduction"),
            "subsample": args.get("sample_size"),
            "colsample_bytree": args.get("mtry"),
            "random_state": seed,
            "verbosity": 0,
        }
        xgb_params = {
            k: v
            for k, v in xgb_params.items()
            if v is not None or k in ("random_state", "verbosity")
        }

        if stop_iter is not None:
            xgb_params["early_stopping_rounds"] = stop_iter

        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_boost))

        boost_model = XGBRegressor(**xgb_params)

        if stop_iter is not None and len(X_boost) > 10:
            split_idx = int(len(X_boost) * 0.8)
            X_train_boost = (
                X_boost.iloc[:split_idx]
                if isinstance(X_boost, pd.DataFrame)
                else X_boost[:split_idx]
            )
            X_val_boost = (
                X_boost.iloc[split_idx:]
                if isinstance(X_boost, pd.DataFrame)
                else X_boost[split_idx:]
            )
            y_train_boost = linear_residuals[:split_idx]
            y_val_boost = linear_residuals[split_idx:]
            boost_model.fit(
                X_train_boost,
                y_train_boost,
                eval_set=[(X_val_boost, y_val_boost)],
                verbose=False,
            )
        else:
            boost_model.fit(X_boost, linear_residuals)

        boost_fitted = boost_model.predict(X_boost)

        # ==================
        # Combine predictions
        # ==================
        fitted = linear_fitted + boost_fitted
        residuals = y_array - fitted

        predictor_names = list(X.columns) if isinstance(X, pd.DataFrame) else None

        return {
            "linear_model": linear_model,
            "boost_model": boost_model,
            "linear_fitted": linear_fitted,
            "boost_fitted": boost_fitted,
            "fitted": fitted,
            "residuals": residuals,
            "y_train": y_array,
            "n_obs": len(y_array),  # type: ignore[arg-type]
            "n_features": X.shape[1],
            "model_class": model_class.__name__,
            "predictor_names": predictor_names,
            "boost_params": xgb_params,
            "X_train": X_boost,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """Make predictions using fitted hybrid model."""
        if type != "numeric":
            raise ValueError(f"lm_boost only supports type='numeric', got '{type}'")

        linear_model = fit.fit_data["linear_model"]
        boost_model = fit.fit_data["boost_model"]
        X = molded.predictors

        # Remove intercept column if present
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        # Sanitize feature names for XGBoost (must match training-time sanitization)
        X_boost = X.copy() if isinstance(X, pd.DataFrame) else X
        if isinstance(X_boost, pd.DataFrame):
            X_boost.columns = sanitize_feature_names(X_boost.columns.tolist())

        linear_pred = linear_model.predict(X)
        boost_pred = boost_model.predict(X_boost)
        final_pred = linear_pred + boost_pred

        return pd.DataFrame({".pred": final_pred})

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)
        """
        from scipy import stats as scipy_stats

        linear_model = fit.fit_data["linear_model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        linear_fitted = fit.fit_data.get("linear_fitted")
        boost_fitted = fit.fit_data.get("boost_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            forecast_train = pd.Series(y_train).combine_first(pd.Series(fitted)).values

            train_df = pd.DataFrame(
                {
                    "actuals": y_train,
                    "linear_fitted": linear_fitted,
                    "boost_fitted": boost_fitted,
                    "fitted": fitted,
                    "forecast": forecast_train,
                    "residuals": residuals if residuals is not None else y_train - fitted,
                    "split": "train",
                }
            )

            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test data (if evaluated)
        test_data = None
        test_preds = None
        outcome_col = None

        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "linear_fitted": np.nan,
                    "boost_fitted": np.nan,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        coef_names_no_intercept = list(fit.fit_data.get("predictor_names", []))

        coef_values = linear_model.coef_ if hasattr(linear_model, "coef_") else []
        if isinstance(coef_values, np.ndarray) and coef_values.ndim == 2:
            coef_values = coef_values[0]

        has_intercept = hasattr(linear_model, "fit_intercept") and linear_model.fit_intercept
        coef_names = list(coef_names_no_intercept)

        if has_intercept and hasattr(linear_model, "intercept_"):
            intercept_val = linear_model.intercept_
            if isinstance(intercept_val, np.ndarray):
                intercept_val = (
                    intercept_val[0] if intercept_val.size == 1 else intercept_val.item()
                )
            coef_names = ["Intercept"] + coef_names
            coef_values = np.concatenate([[intercept_val], coef_values])

        n_obs = fit.fit_data.get("n_obs", 0)
        n_features = fit.fit_data.get("n_features", 0)
        X_train = fit.fit_data.get("X_train")

        std_errors = [np.nan] * len(coef_names)
        t_stats = [np.nan] * len(coef_names)
        p_values = [np.nan] * len(coef_names)
        ci_lower = [np.nan] * len(coef_names)
        ci_upper = [np.nan] * len(coef_names)
        vifs = [np.nan] * len(coef_names)

        n_params = len(coef_names)

        # Only calculate inference for OLS (no regularization)
        if (
            fit.fit_data.get("model_class") == "LinearRegression"
            and X_train is not None
            and residuals is not None
            and n_obs > n_params
        ):

            # Use linear residuals for inference (not hybrid residuals)
            linear_resid = (
                y_train - linear_fitted
                if y_train is not None and linear_fitted is not None
                else residuals
            )
            mse = np.sum(linear_resid**2) / (n_obs - n_params)

            with np.errstate(divide="ignore", invalid="ignore"):
                try:
                    if has_intercept:
                        X_with_intercept = np.column_stack([np.ones(X_train.shape[0]), X_train])
                    else:
                        X_with_intercept = (
                            X_train.values if isinstance(X_train, pd.DataFrame) else X_train
                        )

                    XtX_inv = np.linalg.inv(X_with_intercept.T @ X_with_intercept)
                    var_coef = mse * np.diag(XtX_inv)
                    std_errors = np.sqrt(var_coef)

                    t_stats = coef_values / std_errors

                    df = n_obs - n_params
                    p_values = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stats), df))

                    t_crit = scipy_stats.t.ppf(0.975, df)
                    ci_lower = coef_values - t_crit * std_errors
                    ci_upper = coef_values + t_crit * std_errors

                    vifs = [np.nan] * len(coef_names)
                    for i, col_name in enumerate(coef_names):
                        if col_name != "Intercept" and X_train.shape[1] > 1:
                            idx = i - 1 if has_intercept else i
                            X_not_i = (
                                X_train.drop(X_train.columns[idx], axis=1)
                                if isinstance(X_train, pd.DataFrame)
                                else np.delete(X_train, idx, axis=1)
                            )
                            X_i = (
                                X_train.iloc[:, idx]
                                if isinstance(X_train, pd.DataFrame)
                                else X_train[:, idx]
                            )
                            if X_not_i.shape[1] > 0:
                                from sklearn.linear_model import LinearRegression as LR

                                vif_model = LR()
                                vif_model.fit(X_not_i, X_i)
                                r_sq_i = vif_model.score(X_not_i, X_i)
                                if r_sq_i < 0.9999:
                                    vifs[i] = 1 / (1 - r_sq_i)
                except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                    pass

        std_errors = std_errors.tolist() if isinstance(std_errors, np.ndarray) else std_errors
        t_stats = t_stats.tolist() if isinstance(t_stats, np.ndarray) else t_stats
        p_values = p_values.tolist() if isinstance(p_values, np.ndarray) else p_values
        ci_lower = ci_lower.tolist() if isinstance(ci_lower, np.ndarray) else ci_lower
        ci_upper = ci_upper.tolist() if isinstance(ci_upper, np.ndarray) else ci_upper
        coef_values = coef_values.tolist() if isinstance(coef_values, np.ndarray) else coef_values

        coefficients = pd.DataFrame(
            {
                "variable": coef_names,
                "coefficient": coef_values,
                "std_error": std_errors,
                "t_stat": t_stats,
                "p_value": p_values,
                "ci_0.025": ci_lower,
                "ci_0.975": ci_upper,
                "vif": vifs,
            }
        )

        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []
        boost_params = fit.fit_data.get("boost_params", {})

        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train, fitted)
            for metric_name, value in train_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

            if residuals is not None and len(residuals) > 0:
                from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

                resid_diag = calculate_residual_diagnostics(residuals)
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _outcome_col = fit.evaluation_data["outcome_col"]
            _test_preds = fit.evaluation_data["test_predictions"]
            _test_actuals = _test_data[_outcome_col].values
            _test_forecast = _test_preds[".pred"].values
            test_metrics = self._calculate_metrics(_test_actuals, _test_forecast)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "lm_boost", "split": ""},
                {
                    "metric": "model_class",
                    "value": fit.fit_data.get("model_class", ""),
                    "split": "",
                },
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
        )

        for param_name, param_value in boost_params.items():
            if param_name not in ("random_state", "verbosity"):
                stats_rows.append(
                    {"metric": f"boost_{param_name}", "value": param_value, "split": ""}
                )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
