"""
Sklearn engine for quantile regression

Maps quantile_reg to sklearn's QuantileRegressor for linear quantile regression.
"""

from typing import Dict, Any, Optional, Literal
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.quantile_mode import levels_for_mode, quantile_mode_frame
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval
from py_hardhat import MoldedData


@register_engine("quantile_reg", "sklearn")
class SklearnQuantileRegEngine(Engine):
    """
    Sklearn engine for quantile regression.

    Parameter mapping:
    - quantile → quantile
    - penalty → alpha


    Intervals:
        ``type="pred_int"`` / ``"conf_int"`` return residual-quantile intervals:
        ``.pred +/- q`` where ``q`` is the ``1 - alpha`` quantile of the absolute
        TRAINING residuals (``py_parsnip.utils.interval_utils``). They are NOT
        conformal prediction intervals. Coverage guarantee: none that is finite-
        sample valid. The residuals are in-sample, so the band is optimistic
        (too narrow when the model overfits), it has constant width (ignores
        heteroscedasticity) and is symmetric. For distribution-free coverage
        use ``WorkflowFit.conformal_predict()``.
    """

    param_map = {
        "penalty": "alpha",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit quantile regression model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.linear_model import QuantileRegressor

        X = molded.predictors
        y = molded.outcomes

        # Handle Intercept column - sklearn handles intercept separately
        has_intercept = "Intercept" in X.columns
        if has_intercept:
            X = X.drop(columns=["Intercept"])

        # Flatten y if needed
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Translate parameters
        model_args = self.translate_params(spec.args)

        # Handle quantile parameter separately (not in param_map)
        quantile = spec.args.get("quantile", 0.5)

        # Set defaults
        if "alpha" not in model_args:
            model_args["alpha"] = 0.0  # No regularization by default

        mode_levels = levels_for_mode(spec)
        if mode_levels is not None:
            models = {}
            for level in mode_levels:
                level_model = QuantileRegressor(
                    quantile=level,
                    alpha=model_args.get("alpha", 0.0),
                    fit_intercept=has_intercept,
                    solver="highs",
                )
                level_model.fit(X, y)
                models[level] = level_model
            median_level = min(mode_levels, key=lambda level: abs(level - 0.5))
            model = models[median_level]
            fitted = model.predict(X)
            y_array = y.values if isinstance(y, pd.Series) else y
            return {
                "model": model,
                "quantile_models": models,
                "quantiles": list(mode_levels),
                "quantile_column_style": "level",
                "n_features": X.shape[1],
                "n_obs": X.shape[0],
                "model_class": "QuantileRegressor",
                "feature_names": list(X.columns),
                "X_train": X,
                "y_train": y,
                "fitted": fitted,
                "residuals": y_array - fitted,
                "quantile": median_level,
                "original_training_data": original_training_data,
            }

        # Create and fit model
        model = QuantileRegressor(
            quantile=quantile,
            alpha=model_args.get("alpha", 0.0),
            fit_intercept=has_intercept,
            solver="highs",  # Default solver for scipy >= 1.6.0
        )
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
            "model_class": "QuantileRegressor",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "quantile": quantile,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions from fitted quantile regression model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type (only "numeric" supported)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        # Handle Intercept column
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if wants_interval(type) and fit.fit_data.get("quantile_column_style") != "level":
            return with_residual_interval(
                model.predict(X),
                fit.fit_data.get("residuals"),
                interval_alpha(fit),
                index=X.index,
            )

        if fit.fit_data.get("quantile_column_style") == "level":
            level_preds = {
                level: fit.fit_data["quantile_models"][level].predict(X)
                for level in fit.fit_data["quantiles"]
            }
            frame = quantile_mode_frame(level_preds)
            frame.index = X.index
            return frame

        predictions = model.predict(X)
        return pd.DataFrame({".pred": predictions}, index=X.index)

    def extract_outputs(
        self,
        fit: ModelFit,
        training_data: Optional[pd.DataFrame] = None,
        new_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        """
        Extract standardized outputs from fitted quantile regression model.

        Returns:
            Tuple of (outputs_df, coefficients_df, stats_df)
        """
        fit_data = fit.fit_data
        model = fit_data["model"]

        # Build outputs DataFrame (standard 3-DF pattern with model metadata columns)
        outputs_list = []
        y_train = fit_data.get("y_train")
        fitted = fit_data.get("fitted")
        residuals = fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            residuals_arr = residuals if residuals is not None else y_array - fitted
            # forecast: actuals where available, fitted otherwise
            forecast_train = pd.Series(y_array).combine_first(pd.Series(fitted)).values

            train_df = pd.DataFrame(
                {
                    "actuals": y_array,
                    "fitted": fitted,
                    "forecast": forecast_train,
                    "residuals": residuals_arr,
                    "split": "train",
                }
            )

            # Add model metadata columns
            train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            train_df["group"] = "global"

            outputs_list.append(train_df)

        # Test split: rows attached by ModelFit.evaluate() (previously dropped, so
        # evaluate() silently produced a train-only outputs frame).
        eval_data = getattr(fit, "evaluation_data", None) or {}
        test_actuals = test_preds_arr = None
        if "test_predictions" in eval_data:
            test_data_df = eval_data["test_data"]
            test_actuals = np.asarray(test_data_df[eval_data["outcome_col"]].values, dtype=float)
            test_preds_arr = np.asarray(eval_data["test_predictions"][".pred"].values, dtype=float)
            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_preds_arr,
                    "forecast": test_actuals,
                    "residuals": test_actuals - test_preds_arr,
                    "split": "test",
                }
            )
            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"
            dt_cols = [
                c
                for c in test_data_df.columns
                if pd.api.types.is_datetime64_any_dtype(test_data_df[c])
            ]
            if dt_cols:
                test_df.insert(0, "date", test_data_df[dt_cols[0]].values)
            outputs_list.append(test_df)

        outputs_df = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Build coefficients DataFrame
        coef_rows = []
        feature_names = fit_data.get("feature_names", [])
        coefs = model.coef_

        # Use the sklearn coefficient contract (variable / coefficient)
        # shared by the other sklearn engines (e.g. sklearn_linear_reg) so
        # downstream consumers keying on those columns see these rows. The
        # PyMC contract (term / estimate) was previously emitted here, which
        # silently dropped quantile_reg rows for variable/coefficient
        # consumers (F-043).
        coefs_flat = np.asarray(coefs).ravel()
        for i, name in enumerate(feature_names):
            coef_rows.append(
                {
                    "variable": name,
                    "coefficient": float(coefs_flat[i]),
                    "type": "coefficient",
                }
            )

        # Always add the intercept row when the model has one (fit_intercept /
        # intercept_ attribute), regardless of its value. An exact 0.0 is a
        # valid coefficient and must not be conflated with "no intercept"
        # (centered-data fits can yield an exact-0 intercept) (F-013).
        if hasattr(model, "intercept_"):
            coef_rows.append(
                {
                    "variable": "(Intercept)",
                    "coefficient": float(model.intercept_),
                    "type": "intercept",
                }
            )

        coefficients_df = pd.DataFrame(coef_rows) if coef_rows else pd.DataFrame()

        # Build stats DataFrame
        stats_rows = []
        quantile = fit_data.get("quantile", 0.5)

        stats_rows.append({"metric": "quantile", "value": quantile, "split": "train"})
        stats_rows.append({"metric": "n_obs", "value": fit_data.get("n_obs", 0), "split": "train"})
        stats_rows.append(
            {"metric": "n_features", "value": fit_data.get("n_features", 0), "split": "train"}
        )

        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            residuals_arr = y_array - fitted

            # Pinball loss (quantile-specific metric) — kept alongside standard metrics
            pinball_loss = np.mean(
                np.maximum(quantile * residuals_arr, (quantile - 1) * residuals_arr)
            )
            stats_rows.append({"metric": "pinball_loss", "value": pinball_loss, "split": "train"})

            # Standard metrics via shared helper
            metrics = self._calculate_metrics(y_array, fitted)
            for metric_name, value in metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if test_actuals is not None:
            test_res = test_actuals - test_preds_arr
            test_pinball = np.mean(np.maximum(quantile * test_res, (quantile - 1) * test_res))
            stats_rows.append({"metric": "pinball_loss", "value": test_pinball, "split": "test"})
            for metric_name, value in self._calculate_metrics(test_actuals, test_preds_arr).items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        stats_df = pd.DataFrame(stats_rows)

        return outputs_df, coefficients_df, stats_df
