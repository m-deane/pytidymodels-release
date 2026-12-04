"""
Sklearn engine for PLS regression

Maps pls to sklearn's PLSRegression for dimension reduction
and regression on latent components.
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.outcome_labels import as_indexed_series, label_token


@register_engine("pls", "sklearn")
class SklearnPLSEngine(Engine):
    """
    Sklearn engine for PLS regression.

    Parameter mapping:
    - num_comp → n_components (number of PLS components)
    """

    param_map = {
        "num_comp": "n_components",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit PLS regression model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.cross_decomposition import PLSRegression

        # Extract predictors and outcomes
        X = molded.predictors
        y = molded.outcomes

        # PLS doesn't use intercepts - remove Intercept column if present
        if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        classification = spec.mode == "classification"
        class_labels = None
        y_labels = None
        if classification:
            y_labels = as_indexed_series(y, getattr(X, "index", None))
            y = pd.get_dummies(y_labels)
            class_labels = list(y.columns)
            if y.shape[1] < 2:
                raise ValueError("pls classification needs at least two outcome classes.")
        elif isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y = y.iloc[:, 0]

        # Get number of components (cast to int for defense-in-depth)
        args = spec.args
        if args.get("predictor_prop") is not None:
            warnings.warn(
                "pls(predictor_prop=...) is not supported by the sklearn engine; "
                "the parameter has been ignored. Use num_comp to control dimensionality.",
                UserWarning,
                stacklevel=2,
            )
        num_comp = int(args.get("num_comp", 2))  # Default to 2 components

        # Ensure num_comp doesn't exceed limits
        n_samples = X.shape[0]
        n_features = X.shape[1]
        n_targets = y.shape[1] if isinstance(y, pd.DataFrame) else 1
        max_comp = (
            min(n_samples, n_features, n_targets) if classification else min(n_samples, n_features)
        )

        if num_comp > max_comp:
            num_comp = max_comp

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        # Create and fit PLS model
        model = PLSRegression(n_components=num_comp, scale=True)
        model.fit(X, y)

        fitted_raw = np.asarray(model.predict(X))
        if classification:
            fitted = [class_labels[i] for i in np.argmax(fitted_raw, axis=1)]  # type: ignore[index]
            residuals = None
            y = y_labels
        else:
            fitted = fitted_raw.ravel()  # type: ignore[assignment]
            y_array = y.values if isinstance(y, pd.Series) else y
            residuals = y_array - fitted  # type: ignore[operator]

        # Return fitted model and metadata
        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "n_components": num_comp,
            "model_class": "PLSRegression",
            "classes": class_labels,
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
        Make predictions using fitted PLS model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type ("numeric" for regression)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        # PLS doesn't use intercepts - remove Intercept column if present
        if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "classification":
            classes = fit.fit_data.get("classes") or []
            raw = np.asarray(model.predict(X), dtype=float)
            if raw.ndim == 1:
                raw = raw.reshape(-1, 1)
            raw = np.clip(raw, 0.0, None)
            totals = raw.sum(axis=1, keepdims=True)
            totals[totals == 0] = 1.0
            probs = raw / totals
            index = X.index if isinstance(X, pd.DataFrame) else None
            if type == "prob":
                columns = [".pred_{}".format(label_token(cls)) for cls in classes]
                return pd.DataFrame(probs, columns=columns, index=index)
            if type == "class":
                labels = [classes[i] for i in np.argmax(probs, axis=1)]
                return pd.DataFrame({".pred_class": labels}, index=index)
            raise ValueError(
                "pls in classification mode supports type='class' or 'prob', got {!r}".format(type)
            )

        if type != "numeric":
            raise ValueError(f"pls only supports type='numeric', got '{type}'")

        # Make predictions
        predictions = model.predict(X).ravel()

        # Return as DataFrame with standard column name
        return pd.DataFrame({".pred": predictions})

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: PLS coefficients for original predictors
            - Stats: Comprehensive metrics by split + component info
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

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        # PLS coefficients: regression coefficients for original predictors
        # Strip Intercept from column_order since PLS doesn't use it
        coef_names = [c for c in fit.blueprint.column_order if c != "Intercept"]
        n_coef = len(coef_names)

        # PLS coefficient is the product of x_weights and y_loadings;
        # model.coef_ gives the final regression coefficients. Its orientation
        # varies by sklearn version: older versions expose (n_features,
        # n_targets), newer ones (n_targets, n_features), and a single target
        # may also yield a flat (n_features,) array. Resolve the orientation
        # explicitly for the single-target case rather than relying on a blind
        # ravel(), which would silently mis-map names to values (or truncate via
        # zip) if the orientation drifted (F-016).
        if hasattr(model, "coef_"):
            coef_arr = np.asarray(model.coef_)

            if coef_arr.ndim >= 2:
                # Keep the axis whose length matches n_features so the single
                # target's per-feature coefficients are selected.
                if coef_arr.shape[0] == n_coef:
                    coef_values = coef_arr[:, 0] if coef_arr.shape[1] == 1 else coef_arr.ravel()
                elif coef_arr.shape[1] == n_coef:
                    coef_values = coef_arr[0, :] if coef_arr.shape[0] == 1 else coef_arr.ravel()
                else:
                    coef_values = coef_arr.ravel()
            else:
                coef_values = coef_arr.ravel()

            coef_values = np.asarray(coef_values).ravel()

            # Guard against orientation drift / zip-truncation: the number of
            # extracted coefficients must match the number of feature names.
            if coef_values.shape[0] != n_coef:
                raise ValueError(
                    "PLS coefficient extraction shape mismatch: got "
                    f"{coef_values.shape[0]} coefficient(s) from coef_ with shape "
                    f"{coef_arr.shape}, but there are {n_coef} feature name(s) "
                    f"({coef_names}). Cannot reliably map variables to coefficients."
                )
        else:
            coef_values = []  # type: ignore[assignment]

        # PLS doesn't provide standard errors like OLS, so we fill with NaN
        std_errors = [np.nan] * n_coef
        t_stats = [np.nan] * n_coef
        p_values = [np.nan] * n_coef
        ci_lower = [np.nan] * n_coef
        ci_upper = [np.nan] * n_coef
        vifs = [np.nan] * n_coef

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

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(
                y_train.values if isinstance(y_train, pd.Series) else y_train, fitted
            )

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
            resid_diag = self._calculate_residual_diagnostics(residuals)
            for metric_name, value in resid_diag.items():
                stats_rows.append(
                    {
                        "metric": metric_name,
                        "value": value,
                        "split": "train",
                    }
                )

        # PLS-specific information
        n_comp = fit.fit_data.get("n_components", 0)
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
                {"metric": "n_components", "value": n_comp, "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
                {"metric": "n_features", "value": fit.fit_data.get("n_features", 0), "split": ""},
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
        except (ValueError, ImportError, KeyError):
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
