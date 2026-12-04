"""
Statsmodels engine for linear regression (OLS)

Maps linear_reg to statsmodels OLS for classical linear regression
with full statistical inference (p-values, confidence intervals, diagnostics).
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("linear_reg", "statsmodels")
class StatsmodelsLinearEngine(Engine):
    """
    Statsmodels engine for OLS linear regression.

    Provides full statistical inference including:
    - Coefficient p-values
    - Confidence intervals
    - Residual diagnostics
    - Model fit statistics (AIC, BIC, F-statistic)

    Note: Does not support regularization (penalty parameter).
    Use sklearn engine for Ridge/Lasso/ElasticNet.
    """

    param_map = {}  # Statsmodels OLS doesn't need parameter translation

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit OLS linear regression model using statsmodels.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data with date columns

        Returns:
            Dict containing fitted model and metadata
        """
        import statsmodels.api as sm

        # Check for unsupported parameters
        args = spec.args
        if "penalty" in args and args["penalty"] not in (None, 0):
            raise ValueError(
                "statsmodels engine does not support regularization (penalty parameter). "
                "Use sklearn engine for Ridge/Lasso/ElasticNet."
            )

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Flatten y if it's a DataFrame with single column
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Handle intercept parameter
        intercept = args.get("intercept", True)

        # Check if X already has an intercept column (from patsy)
        has_intercept_col = False
        intercept_col_name = None
        if isinstance(X, pd.DataFrame):
            # Check for common intercept column names
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    has_intercept_col = True
                    intercept_col_name = col
                    break

        # Modify X based on intercept parameter
        if not intercept and has_intercept_col:
            # User wants no intercept, but X has one - remove it
            import warnings

            X = X.drop(columns=[intercept_col_name])
            warnings.warn(
                f"intercept=False: Removing '{intercept_col_name}' column from design matrix. "
                f"Note: You can also control intercept via formula (e.g., 'y ~ x + 0').",
                UserWarning,
            )
        elif intercept and not has_intercept_col:
            # User wants intercept, but X doesn't have one - add it
            X = sm.add_constant(X, has_constant="skip")

        # Fit OLS model
        model = sm.OLS(y, X)
        fitted_model = model.fit()

        # Calculate fitted values and residuals
        fitted = fitted_model.fittedvalues.values
        residuals = fitted_model.resid.values

        # Check if there's a date column in outcomes
        date_col = None
        if hasattr(molded, "outcomes_original"):
            # Check if original outcomes DataFrame has date column
            orig = molded.outcomes_original
            if isinstance(orig, pd.DataFrame):
                for col in orig.columns:
                    if pd.api.types.is_datetime64_any_dtype(orig[col]):
                        date_col = col
                        break

        # Return fitted model and metadata
        return {
            "model": fitted_model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "date_col": date_col,
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using fitted statsmodels OLS model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type
                - "numeric": Point predictions
                - "conf_int": Predictions with confidence intervals

        Returns:
            DataFrame with predictions
        """
        import statsmodels.api as sm

        if type not in ("numeric", "conf_int"):
            raise ValueError(
                f"linear_reg with statsmodels supports type='numeric' or 'conf_int', got '{type}'"
            )

        model = fit.fit_data["model"]
        X = molded.predictors

        # Handle intercept parameter (same logic as fit)
        intercept = fit.spec.args.get("intercept", True)

        # Check if X has an intercept column
        has_intercept_col = False
        intercept_col_name = None
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    has_intercept_col = True
                    intercept_col_name = col
                    break

        # Modify X to match training data
        if not intercept and has_intercept_col:
            X = X.drop(columns=[intercept_col_name])
        elif intercept and not has_intercept_col:
            X = sm.add_constant(X, has_constant="skip")

        # Make predictions
        predictions = model.predict(X)

        if type == "numeric":
            return pd.DataFrame({".pred": predictions.values})
        else:  # conf_int
            # Get prediction intervals
            pred_summary = model.get_prediction(X)
            pred_int = pred_summary.conf_int(alpha=0.05)  # 95% CI (returns numpy array)

            return pd.DataFrame(
                {
                    ".pred": predictions.values,
                    ".pred_lower": pred_int[:, 0],
                    ".pred_upper": pred_int[:, 1],
                }
            )

    def _calculate_residual_diagnostics(self, residuals: np.ndarray, model) -> Dict[str, float]:
        """Calculate residual diagnostic statistics"""
        from scipy import stats as scipy_stats
        import statsmodels.stats.diagnostic as sm_diag

        results = {}
        n = len(residuals)

        # Durbin-Watson statistic (available from statsmodels as a property)
        if hasattr(model, "durbin_watson"):
            results["durbin_watson"] = model.durbin_watson
        elif n > 1:
            diff_resid = np.diff(residuals)
            dw = np.sum(diff_resid**2) / np.sum(residuals**2)
            results["durbin_watson"] = dw
        else:
            results["durbin_watson"] = np.nan

        # Shapiro-Wilk test for normality
        if n >= 3:
            shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals)
            results["shapiro_wilk_stat"] = shapiro_stat
            results["shapiro_wilk_p"] = shapiro_p
        else:
            results["shapiro_wilk_stat"] = np.nan
            results["shapiro_wilk_p"] = np.nan

        # Ljung-Box test for autocorrelation (using statsmodels)
        try:
            # Ensure we have enough lags (at least 1, max 10 or n//5)
            n_lags = max(1, min(10, n // 5))
            lb_result = sm_diag.acorr_ljungbox(residuals, lags=n_lags)
            # Returns DataFrame with columns 'lb_stat' and 'lb_pvalue'
            results["ljung_box_stat"] = lb_result["lb_stat"].iloc[-1]  # Last lag statistic
            results["ljung_box_p"] = lb_result["lb_pvalue"].iloc[-1]  # Last lag p-value
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            warnings.warn(f"[statsmodels_linear_reg] Ljung-Box test failed: {e}", stacklevel=3)
            results["ljung_box_stat"] = np.nan
            results["ljung_box_p"] = np.nan

        # Breusch-Pagan test for heteroskedasticity
        try:
            # Requires exogenous variables (X matrix with intercept)
            if hasattr(model, "model") and hasattr(model.model, "exog"):
                bp_result = sm_diag.het_breuschpagan(residuals, model.model.exog)
                results["breusch_pagan_stat"] = bp_result[0]  # LM statistic
                results["breusch_pagan_p"] = bp_result[1]  # p-value
            else:
                results["breusch_pagan_stat"] = np.nan
                results["breusch_pagan_p"] = np.nan
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            warnings.warn(f"[statsmodels_linear_reg] Breusch-Pagan test failed: {e}", stacklevel=3)
            results["breusch_pagan_stat"] = np.nan
            results["breusch_pagan_p"] = np.nan

        # White and Goldfeld-Quandt (same stat/p shape as Breusch-Pagan)
        from py_parsnip.utils.heteroscedasticity import heteroscedasticity_stats

        if hasattr(model, "model") and hasattr(model.model, "exog"):
            results.update(heteroscedasticity_stats(residuals, model.model.exog, model.model.endog))
        else:
            results.update(heteroscedasticity_stats(residuals, np.ones((n, 1)), None))

        return results

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: Full statistical inference from statsmodels
            - Stats: Comprehensive metrics by split + residual diagnostics + model info
        """

        model = fit.fit_data["model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        # Training data
        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            # Create forecast: actuals where they exist, fitted where they don't
            forecast_train = pd.Series(y_train_array).combine_first(pd.Series(fitted)).values

            train_df = pd.DataFrame(
                {
                    "actuals": y_train_array,
                    "fitted": fitted,  # In-sample predictions
                    "forecast": forecast_train,  # Actuals where available, fitted otherwise
                    "residuals": residuals if residuals is not None else y_train_array - fitted,
                    "split": "train",
                }
            )

            # Add model metadata
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test data (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            # Create forecast: actuals where they exist, fitted where they don't
            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,  # Out-of-sample predictions
                    "forecast": forecast_test,  # Actuals where available, fitted otherwise
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            # Add model metadata
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Influence diagnostics (train rows; test rows NaN): leverage, Cook's D,
        # externally studentized residuals via statsmodels get_influence().
        from py_parsnip.utils.influence import (
            append_influence_columns,
            safe_influence,
            statsmodels_ols_influence,
        )

        append_influence_columns(outputs, safe_influence(statsmodels_ols_influence, model))

        # Try to add date column if original data has datetime columns
        try:
            from py_parsnip.utils import _infer_date_column

            # Check if we have original data with datetime
            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"], spec_date_col=None, fit_date_col=None
                )

                # Extract date values for training data
                if date_col == "__index__":
                    train_dates = fit.fit_data["original_training_data"].index.values
                else:
                    train_dates = fit.fit_data["original_training_data"][date_col].values

                # Handle test data if present
                if fit.evaluation_data and "original_test_data" in fit.evaluation_data:
                    test_data_orig = fit.evaluation_data["original_test_data"]
                    if date_col == "__index__":
                        test_dates = test_data_orig.index.values
                    else:
                        test_dates = test_data_orig[date_col].values

                    # Combine train and test dates
                    all_dates = np.concatenate([train_dates, test_dates])
                else:
                    all_dates = train_dates

                # Insert date column at position 0
                outputs.insert(0, "date", all_dates)

        except (ValueError, ImportError):
            # No datetime columns or error - skip date column (backward compat)
            pass

        # ====================
        # 2. COEFFICIENTS DataFrame (with full statsmodels inference)
        # ====================
        # Get coefficient names from the model's fitted parameters
        # (model.params has the actual parameter names after fitting)
        coef_names = list(model.params.index)
        coef_values = model.params.values

        # Get standard errors, t-stats, p-values from statsmodels
        std_errors = model.bse.values
        t_stats = model.tvalues.values
        p_values = model.pvalues.values

        # Get confidence intervals
        conf_int = model.conf_int(alpha=0.05)  # 95% CI
        ci_lower = conf_int.iloc[:, 0].values
        ci_upper = conf_int.iloc[:, 1].values

        # Calculate VIF for each predictor (skip intercept) using shared utility
        X_train = fit.fit_data.get("X_train")
        if X_train is not None and X_train.shape[1] > 1:
            from py_parsnip.utils.vif_utils import calculate_vif_list

            vifs = calculate_vif_list(X_train, coef_names)
        else:
            vifs = [np.nan] * len(coef_names)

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

        # Add model metadata
        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []
        n_obs = fit.fit_data.get("n_obs", 0)
        n_features = fit.fit_data.get("n_features", 0)

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(
                y_train.values if isinstance(y_train, pd.Series) else y_train, fitted
            )

            # Add adjusted R-squared
            r_sq = train_metrics["r_squared"]
            if not np.isnan(r_sq) and n_obs > n_features:
                adj_r_sq = 1 - (1 - r_sq) * (n_obs - 1) / (n_obs - n_features - 1)
                train_metrics["adj_r_squared"] = adj_r_sq
            else:
                train_metrics["adj_r_squared"] = np.nan

            for metric_name, value in train_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Test metrics (if evaluated)
        if "test_predictions" in fit.evaluation_data:
            test_actuals = test_data[outcome_col].values
            test_forecast = test_preds[".pred"].values

            test_metrics = self._calculate_metrics(test_actuals, test_forecast)

            # Add adjusted R-squared for test
            r_sq_test = test_metrics["r_squared"]
            n_test = len(test_actuals)
            if not np.isnan(r_sq_test) and n_test > n_features:
                adj_r_sq_test = 1 - (1 - r_sq_test) * (n_test - 1) / (n_test - n_features - 1)
                test_metrics["adj_r_squared"] = adj_r_sq_test
            else:
                test_metrics["adj_r_squared"] = np.nan

            for metric_name, value in test_metrics.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "test",
                    }
                )

        # Residual diagnostics (on training data)
        if residuals is not None and len(residuals) > 0:
            resid_diag = self._calculate_residual_diagnostics(residuals, model)
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Model-level statistics from statsmodels
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "aic", "value": model.aic, "split": ""},
                {"metric": "bic", "value": model.bic, "split": ""},
                {"metric": "log_likelihood", "value": model.llf, "split": ""},
                {"metric": "f_statistic", "value": model.fvalue, "split": ""},
                {"metric": "f_pvalue", "value": model.f_pvalue, "split": ""},
                {"metric": "condition_number", "value": model.condition_number, "split": ""},
                {"metric": "n_obs_train", "value": n_obs, "split": "train"},
                {"metric": "n_features", "value": n_features, "split": ""},
            ]
        )

        # Additional statsmodels summary statistics
        # Omnibus test for normality (available on OLSResults)
        try:
            from statsmodels.stats.stattools import omni_normtest, jarque_bera

            if residuals is not None and len(residuals) >= 8:
                # Omnibus test (requires at least 8 observations)
                omnibus_stat, omnibus_p = omni_normtest(residuals)
                stats_rows.extend(
                    [
                        {"metric": "omnibus", "value": omnibus_stat, "split": "train"},
                        {"metric": "omnibus_p", "value": omnibus_p, "split": "train"},
                    ]
                )

                # Jarque-Bera test for normality
                jb_stat, jb_p, skew, kurtosis = jarque_bera(residuals)
                stats_rows.extend(
                    [
                        {"metric": "jarque_bera", "value": jb_stat, "split": "train"},
                        {"metric": "jarque_bera_p", "value": jb_p, "split": "train"},
                        {"metric": "skewness", "value": skew, "split": "train"},
                        {"metric": "kurtosis", "value": kurtosis, "split": "train"},
                    ]
                )
        except (ImportError, ValueError, TypeError):
            # Skip if statsmodels stats not available or insufficient data
            pass

        # Store summary text in fit_data for optional retrieval
        try:
            summary_text = str(model.summary())
            fit.fit_data["summary_text"] = summary_text
        except Exception as e:
            warnings.warn(
                f"[statsmodels_linear_reg] Model summary extraction failed: {e}", stacklevel=2
            )

        # Add training date range
        train_dates = None
        try:
            from py_parsnip.utils import _infer_date_column

            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"], spec_date_col=None, fit_date_col=None
                )

                if date_col == "__index__":
                    train_dates = fit.fit_data["original_training_data"].index.values
                else:
                    train_dates = fit.fit_data["original_training_data"][date_col].values
        except (ValueError, ImportError):
            pass

        if train_dates is not None and len(train_dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(train_dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(train_dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)

        # Add model metadata
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
