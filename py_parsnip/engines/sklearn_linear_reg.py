"""
Sklearn engine for linear regression

Maps linear_reg to sklearn's linear models:
- No penalty → LinearRegression
- penalty + mixture=0.0 → Ridge
- penalty + mixture=1.0 → Lasso
- penalty + mixture=(0,1) → ElasticNet
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("linear_reg", "sklearn")
class SklearnLinearEngine(Engine):
    """
    Sklearn engine for linear regression.

    Parameter mapping:
    - penalty → alpha (regularization strength)
    - mixture → l1_ratio (ElasticNet mixing parameter)
    """

    param_map = {
        "penalty": "alpha",
        "mixture": "l1_ratio",
        "intercept": "fit_intercept",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit linear regression model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Original training DataFrame (optional, for date column extraction)

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.linear_model import (
            LinearRegression,
            Ridge,
            Lasso,
            ElasticNet,
        )

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # Flatten y if it's a DataFrame with single column
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Determine which sklearn model to use based on penalty and mixture
        args = spec.args
        penalty = args.get("penalty")
        mixture = args.get("mixture")
        intercept = args.get("intercept", True)  # Default to True

        # Handle intercept: Remove Intercept column from X
        # (patsy adds Intercept column by default, but sklearn will handle it via fit_intercept)
        # Check for common intercept column names: Intercept, const, intercept
        has_intercept_col = False
        intercept_col_name = None

        if isinstance(X, pd.DataFrame):
            # Check for common intercept column names from patsy
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    has_intercept_col = True
                    intercept_col_name = col
                    break

            # Remove the intercept column if found - sklearn handles intercept via fit_intercept parameter
            if intercept_col_name:
                X = X.drop(columns=[intercept_col_name])

        if penalty is None or penalty == 0:
            # No regularization - use LinearRegression
            model_class = LinearRegression
            model_args = {"fit_intercept": intercept}
        elif mixture is None or mixture == 0.0:
            # Pure L2 penalty - use Ridge
            model_class = Ridge
            model_args = {"alpha": penalty, "fit_intercept": intercept}
        elif mixture == 1.0:
            # Pure L1 penalty - use Lasso
            model_class = Lasso
            model_args = {"alpha": penalty, "fit_intercept": intercept}
        else:
            # Mix of L1 and L2 - use ElasticNet
            model_class = ElasticNet
            model_args = {"alpha": penalty, "l1_ratio": mixture, "fit_intercept": intercept}

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        # Create and fit model
        model = model_class(**model_args)
        model.fit(X, y)

        # Calculate fitted values and residuals
        fitted = model.predict(X)
        y_array = y.values if isinstance(y, pd.Series) else y
        residuals = y_array - fitted

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": model_class.__name__,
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
        """
        Make predictions using fitted sklearn model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions
        """
        if type != "numeric":
            raise ValueError(f"linear_reg only supports type='numeric', got '{type}'")

        model = fit.fit_data["model"]
        X = molded.predictors

        # Remove Intercept column if present (patsy adds it, but sklearn handles it internally)
        # Check for common intercept column names: Intercept, const, intercept
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        # Make predictions
        predictions = model.predict(X)

        # Return as DataFrame with standard column name
        return pd.DataFrame({".pred": predictions})

    def _calculate_residual_diagnostics(
        self,
        residuals: np.ndarray,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        fit_intercept: bool = True,
    ) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility, plus Breusch-Pagan."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        results = calculate_residual_diagnostics(residuals)

        # Breusch-Pagan test for heteroskedasticity (linear_reg specific)
        try:
            import statsmodels.stats.diagnostic as sm_diag

            if X is not None and len(X) == len(residuals) and X.shape[1] >= 1:
                X_with_const = np.column_stack([np.ones(len(X)), X])
                bp_result = sm_diag.het_breuschpagan(residuals, X_with_const)
                results["breusch_pagan_stat"] = bp_result[0]
                results["breusch_pagan_p"] = bp_result[1]
            else:
                results["breusch_pagan_stat"] = np.nan
                results["breusch_pagan_p"] = np.nan
        except Exception as e:
            warnings.warn(f"[sklearn_linear_reg] Breusch-Pagan test failed: {e}", stacklevel=2)
            results["breusch_pagan_stat"] = np.nan
            results["breusch_pagan_p"] = np.nan

        # White and Goldfeld-Quandt (same stat/p shape as Breusch-Pagan)
        from py_parsnip.utils.heteroscedasticity import heteroscedasticity_stats

        if X is not None and len(X) == len(residuals) and X.shape[1] >= 1:
            y_arr = None if y is None else np.asarray(y, dtype=float).ravel()
            # Goldfeld-Quandt refits the model, so give it the design as fitted:
            # a constant only when sklearn fitted an intercept.
            design = np.column_stack([np.ones(len(X)), X]) if fit_intercept else np.asarray(X)
            results.update(heteroscedasticity_stats(residuals, design, y_arr))
        else:
            results.update(heteroscedasticity_stats(residuals, np.ones((len(residuals), 1)), None))

        return results

    @staticmethod
    def _influence(fit: ModelFit) -> Dict[str, np.ndarray]:
        """Leverage / Cook's D / externally studentized residuals for the train rows.

        ``LinearRegression`` uses the OLS projection and its rank. ``Ridge``,
        ``Lasso`` and ``ElasticNet`` use the penalised smoother (see
        ``penalized_hat_values``) and pass its trace, the effective degrees of
        freedom, as ``p``. Any other estimator gets NaN columns and a warning.
        """
        from py_parsnip.utils.influence import (
            hat_values_from_design,
            ols_influence,
            penalized_hat_values,
        )

        X_train = fit.fit_data["X_train"]
        model = fit.fit_data["model"]
        fit_intercept = bool(getattr(model, "fit_intercept", True))
        X = np.asarray(X_train, dtype=float)
        residuals = fit.fit_data.get("residuals")
        if residuals is None:
            y = np.asarray(fit.fit_data["y_train"], dtype=float)
            residuals = y - np.asarray(fit.fit_data["fitted"], dtype=float)
        residuals = np.asarray(residuals, dtype=float)

        model_class = type(model).__name__
        if model_class == "LinearRegression":
            if fit_intercept:
                # Rank of the design including the intercept column.
                design = np.column_stack([np.ones(X.shape[0]), X])
            else:
                design = X
            leverage = hat_values_from_design(X, add_intercept=fit_intercept)
            rank = int(np.linalg.matrix_rank(design)) if design.shape[1] else 0
            return ols_influence(leverage, residuals, rank=rank)

        if model_class in ("Ridge", "Lasso", "ElasticNet") and not getattr(
            model, "positive", False
        ):
            leverage = penalized_hat_values(
                X,
                model_class,
                alpha=float(model.alpha),
                l1_ratio=float(getattr(model, "l1_ratio", 0.0)),
                coef=getattr(model, "coef_", None),
                fit_intercept=fit_intercept,
            )
            return ols_influence(leverage, residuals, rank=float(leverage.sum()))

        warnings.warn(
            f"Influence diagnostics are not available for a {model_class} fit "
            "(no exact smoother matrix); leverage/cooks_d/student_resid set to NaN.",
            UserWarning,
            stacklevel=2,
        )
        nan = np.full(residuals.shape[0], np.nan)
        return {"leverage": nan, "cooks_d": nan.copy(), "student_resid": nan.copy()}

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: Enhanced coefficients with p-values, CI, VIF
            - Stats: Comprehensive metrics by split + residual diagnostics
        """
        from scipy import stats as scipy_stats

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

        # Influence diagnostics (train rows; test rows NaN). Leverage is the
        # hat-matrix diagonal of the design (intercept column added when the
        # model fits one); Cook's D and externally studentized residuals use the
        # OLS closed-form leave-one-out identities. For penalized fits
        # (Ridge/Lasso/ElasticNet) these are the OLS-form diagnostics evaluated
        # at the penalized residuals.
        from py_parsnip.utils.influence import append_influence_columns, safe_influence

        append_influence_columns(outputs, safe_influence(self._influence, fit))

        # Add date column if available in original data
        if not outputs.empty:
            try:
                from py_parsnip.utils import _infer_date_column

                # For training data
                original_training_data = fit.fit_data.get("original_training_data")
                if original_training_data is not None:
                    try:
                        date_col = _infer_date_column(
                            original_training_data, spec_date_col=None, fit_date_col=None
                        )

                        # Extract training dates
                        if date_col == "__index__":
                            train_dates = original_training_data.index.values
                        else:
                            train_dates = original_training_data[date_col].values

                        # For test data (if evaluated)
                        test_dates = None
                        original_test_data = fit.evaluation_data.get("original_test_data")
                        if original_test_data is not None:
                            try:
                                # Use same date_col from training
                                if date_col == "__index__":
                                    test_dates = original_test_data.index.values
                                else:
                                    test_dates = original_test_data[date_col].values
                            except (KeyError, AttributeError):
                                pass  # Skip test dates if not available

                        # Combine dates based on split
                        combined_dates = []
                        train_count = (outputs["split"] == "train").sum()
                        test_count = (outputs["split"] == "test").sum()

                        # BUG-002: use a TAIL slice, not a leading one. step_lag +
                        # step_naomit drops rows from the *start* of the data
                        # (NaN-padded lag values), so the baked/surviving rows are
                        # the LAST N of the original data. A leading slice
                        # train_dates[:train_count] would shift every date earlier
                        # by the lag horizon. This matches the tail-alignment used
                        # for truth/prediction at workflow.py:1872.

                        # Add training dates
                        if train_count > 0:
                            combined_dates.extend(train_dates[-train_count:])

                        # Add test dates if they exist
                        if test_count > 0 and test_dates is not None:
                            combined_dates.extend(test_dates[-test_count:])

                        # Add date column (keep as regular column so it survives
                        # pd.concat(ignore_index=True) in workflow_executor)
                        if len(combined_dates) == len(outputs):
                            outputs.insert(0, "date", combined_dates)

                    except ValueError:
                        # No datetime columns or invalid date column - skip date column
                        pass
            except ImportError:
                # time_series_utils not available - skip date column
                pass

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================

        # Get coefficient names from blueprint
        # CRITICAL: For sklearn models, fit.blueprint.column_order includes "Intercept" at the start
        # but model.coef_ does NOT include the intercept (it's in model.intercept_)
        # So we need to remove "Intercept" from column_order before using it
        coef_names_no_intercept = [
            name for name in fit.blueprint.column_order if name != "Intercept"
        ]

        # Get coefficients from model (DOES NOT include intercept for sklearn)
        coef_values = model.coef_ if hasattr(model, "coef_") else []

        # CRITICAL FIX: coef_values may be 1D or 2D depending on model
        # For multi-output models, coef_ is 2D: (n_outputs, n_features)
        # For single-output models, coef_ is 1D: (n_features,)
        # We need 1D array for single target
        if isinstance(coef_values, np.ndarray) and coef_values.ndim == 2:
            # Multi-output: take first row (assuming single target)
            coef_values = coef_values[0]

        # Build coefficient names and values
        # sklearn separates intercept from coef_:
        # - coef_ contains feature coefficients (length = n_features)
        # - intercept_ contains intercept value (scalar or array)
        has_intercept = hasattr(model, "fit_intercept") and model.fit_intercept

        # Start with feature names and coefficients (no intercept)
        coef_names = list(coef_names_no_intercept)  # Create new list to avoid any reference issues

        # Add intercept if the model has one (fit_intercept=True)
        if has_intercept and hasattr(model, "intercept_"):
            intercept_val = model.intercept_
            # Handle both scalar and array intercepts
            if isinstance(intercept_val, np.ndarray):
                intercept_val = (
                    intercept_val[0] if intercept_val.size == 1 else intercept_val.item()
                )

            # Prepend intercept to names and values
            coef_names = ["Intercept"] + coef_names
            coef_values = np.concatenate([[intercept_val], coef_values])

        # Calculate standard errors, t-stats, p-values, CI using OLS formula
        X_train = fit.fit_data.get("X_train")
        n_obs = fit.fit_data.get("n_obs", 0)
        n_features = fit.fit_data.get("n_features", 0)

        std_errors = [np.nan] * len(coef_names)
        t_stats = [np.nan] * len(coef_names)
        p_values = [np.nan] * len(coef_names)
        ci_lower = [np.nan] * len(coef_names)
        ci_upper = [np.nan] * len(coef_names)
        vifs = [np.nan] * len(coef_names)

        # Calculate number of parameters (features + intercept if present)
        n_params = len(coef_names)

        # Only calculate if we have OLS model (no regularization) and enough observations
        if (
            fit.fit_data.get("model_class") == "LinearRegression"
            and X_train is not None
            and residuals is not None
            and n_obs > n_params
        ):

            # Calculate MSE
            mse = np.sum(residuals**2) / (n_obs - n_params)

            # Calculate standard errors
            # Suppress numpy warnings for edge cases (multicollinearity, perfect fit, etc.)
            with np.errstate(divide="ignore", invalid="ignore"):
                try:
                    # Add intercept column if model has intercept
                    if has_intercept:
                        X_with_intercept = np.column_stack([np.ones(X_train.shape[0]), X_train])
                    else:
                        X_with_intercept = (
                            X_train.values if isinstance(X_train, pd.DataFrame) else X_train
                        )

                    XtX_inv = np.linalg.inv(X_with_intercept.T @ X_with_intercept)
                    var_coef = mse * np.diag(XtX_inv)
                    std_errors = np.sqrt(var_coef)

                    # Calculate t-statistics
                    t_stats = coef_values / std_errors

                    # Calculate p-values (two-tailed)
                    df = n_obs - n_params
                    p_values = 2 * (1 - scipy_stats.t.cdf(np.abs(t_stats), df))

                    # Calculate 95% confidence intervals
                    t_crit = scipy_stats.t.ppf(0.975, df)
                    ci_lower = coef_values - t_crit * std_errors
                    ci_upper = coef_values + t_crit * std_errors

                    # Calculate VIF via shared util (aligned to coef_names order)
                    from py_parsnip.utils.vif_utils import calculate_vif_list

                    vifs = calculate_vif_list(X_train, coef_names)
                except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                    pass  # Keep NaN values if calculation fails

        # Ensure all arrays are Python lists for DataFrame construction
        # (must be outside try block to handle partial success)
        std_errors = std_errors.tolist() if isinstance(std_errors, np.ndarray) else std_errors
        t_stats = t_stats.tolist() if isinstance(t_stats, np.ndarray) else t_stats
        p_values = p_values.tolist() if isinstance(p_values, np.ndarray) else p_values
        ci_lower = ci_lower.tolist() if isinstance(ci_lower, np.ndarray) else ci_lower
        ci_upper = ci_upper.tolist() if isinstance(ci_upper, np.ndarray) else ci_upper
        coef_values = coef_values.tolist() if isinstance(coef_values, np.ndarray) else coef_values
        vifs = vifs.tolist() if isinstance(vifs, np.ndarray) else vifs

        # Validate all arrays have the same length before creating DataFrame
        array_lengths = {
            "coef_names": len(coef_names),
            "coef_values": len(coef_values),
            "std_error": len(std_errors),
            "t_stat": len(t_stats),
            "p_value": len(p_values),
            "ci_0.025": len(ci_lower),
            "ci_0.975": len(ci_upper),
            "vif": len(vifs),
        }
        expected_length = array_lengths["coef_names"]
        mismatched = {k: v for k, v in array_lengths.items() if v != expected_length}
        if mismatched:
            raise ValueError(
                f"Array length mismatch when creating coefficients DataFrame. "
                f"Expected length {expected_length}, but got: {mismatched}"
            )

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

        # Check if inference is available (only for OLS, not regularised models)
        is_ols = fit.fit_data.get("model_class") == "LinearRegression"
        inference_available = (
            is_ols and X_train is not None and residuals is not None and n_obs > n_params
        )
        stats_rows.append(
            {
                "metric": "inference_available",
                "value": inference_available,
                "split": "",
            }
        )
        if not inference_available and not is_ols:
            model_class_name = fit.fit_data.get("model_class", "unknown")
            warnings.warn(
                f"[sklearn_linear_reg] Statistical inference (std_error, p_value, CI, VIF) "
                f"is not available for regularised model '{model_class_name}'. "
                f"These columns contain NaN. Use linear_reg() without penalty for OLS inference.",
                stacklevel=2,
            )

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(
                y_train.values if isinstance(y_train, pd.Series) else y_train, fitted
            )

            # Add adjusted R-squared (suppress warnings for edge cases)
            r_sq = train_metrics["r_squared"]
            if not np.isnan(r_sq) and n_obs > n_features:
                with np.errstate(divide="ignore", invalid="ignore"):
                    adj_r_sq = 1 - (1 - r_sq) * (n_obs - 1) / (n_obs - n_features - 1)
                train_metrics["adj_r_squared"] = adj_r_sq if np.isfinite(adj_r_sq) else np.nan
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
            test_actuals = test_data[outcome_col].values  # type: ignore[index]
            test_forecast = test_preds[".pred"].values  # type: ignore[index]

            test_metrics = self._calculate_metrics(test_actuals, test_forecast)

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
            # Get X_train for Breusch-Pagan test
            X_train_for_diag = fit.fit_data.get("X_train")
            if X_train_for_diag is not None:
                # Convert to numpy array if DataFrame
                if isinstance(X_train_for_diag, pd.DataFrame):
                    X_train_for_diag = X_train_for_diag.values
            resid_diag = self._calculate_residual_diagnostics(
                residuals,
                X_train_for_diag,
                fit.fit_data.get("y_train"),
                fit_intercept=bool(getattr(fit.fit_data.get("model"), "fit_intercept", True)),
            )
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # Model information
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {
                    "metric": "model_class",
                    "value": fit.fit_data.get("model_class", ""),
                    "split": "",
                },
                {"metric": "n_obs_train", "value": n_obs, "split": "train"},
            ]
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
