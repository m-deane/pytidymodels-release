"""
Sklearn engine for Extra Trees

Maps extra_trees to sklearn's Extremely Randomized Trees models:
- mode="regression"     → ExtraTreesRegressor
- mode="classification" → ExtraTreesClassifier
"""

from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval, with_residual_interval


@register_engine("extra_trees", "sklearn")
class SklearnExtraTreesEngine(Engine):
    """
    Sklearn engine for Extra Trees (Extremely Randomized Trees).

    Parameter mapping:
    - mtry  → max_features
    - trees → n_estimators
    - min_n → min_samples_split
    """

    param_map = {
        "mtry": "max_features",
        "trees": "n_estimators",
        "min_n": "min_samples_split",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit Extra Trees model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data with date columns

        Returns:
            Dict containing fitted model and metadata
        """
        from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier

        X = molded.predictors
        y = molded.outcomes

        # Extra Trees don't use intercepts
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if spec.mode == "regression":
            model_class = ExtraTreesRegressor
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    y = y.iloc[:, 0]
        elif spec.mode == "classification":
            model_class = ExtraTreesClassifier
            if isinstance(y, pd.DataFrame):
                if y.shape[1] == 1:
                    y = y.iloc[:, 0]
                else:
                    # Multiple columns — convert from one-hot encoding to class labels
                    class_labels = []
                    for col in y.columns:
                        if "[" in col and "]" in col:
                            class_label = col.split("[")[1].split("]")[0]
                        else:
                            class_label = col
                        class_labels.append(class_label)
                    y = pd.Series(
                        [class_labels[i] for i in y.values.argmax(axis=1)],
                        index=y.index,
                    )
        else:
            raise ValueError(
                f"extra_trees mode must be 'regression' or 'classification', "
                f"got '{spec.mode}'. Use .set_mode() to set the mode."
            )

        model_args = self.translate_params(spec.args)

        # OVERFIT-DEFAULT POLICY (frequency-adaptive resolver is the single source
        # of truth — see py_parsnip/utils/default_params.py + ModelSpec.fit()).
        # trees/mtry/min_n are registry-owned: the central resolver fills them at
        # fit time (trees -> 300 constant for a smoother ensemble, mtry -> ~0.5p
        # fraction that decorrelates beyond the random-split randomness, min_n ->
        # conservative leaf-split floor). This engine MUST NOT re-impose the old
        # overfit defaults (n_estimators=100 / min_samples_split=2). Those
        # hard-coded fallbacks are removed; only a last-resort n_estimators floor
        # is kept so the forest is never built with 0 trees on hard failure.
        if model_args.get("n_estimators") is None:
            # Last-resort only (resolver normally supplies 300); not an overfit lever.
            model_args["n_estimators"] = 300

        # Remove None-valued params so sklearn uses its own defaults
        model_args = {k: v for k, v in model_args.items() if v is not None}

        # Sanitise integer params
        model_args["n_estimators"] = max(1, int(model_args["n_estimators"]))

        # Sanitise min_samples_split only when present (resolved min_n).
        if "min_samples_split" in model_args:
            val = model_args["min_samples_split"]
            if isinstance(val, float) and 0 < val < 1:
                model_args["min_samples_split"] = 2
            else:
                model_args["min_samples_split"] = max(2, int(val))

        # Clamp an integer max_features (resolved from the mtry fraction) to the
        # ACTUAL predictor count. The resolver's fit-time n_features may count the
        # formula Intercept column (dropped above); an int max_features >
        # X.shape[1] would make sklearn raise. String / float values are untouched.
        if "max_features" in model_args and isinstance(
            model_args["max_features"], (int, np.integer)
        ):
            n_feat_actual = X.shape[1]
            if n_feat_actual >= 1:
                model_args["max_features"] = max(
                    1, min(int(model_args["max_features"]), n_feat_actual)
                )

        model_args.setdefault("random_state", 42)

        # Large lone fits use every core. Explicit inner_n_jobs still wins, and
        # an outer parallel_map worker stays on one thread.
        model_args = self.apply_ensemble_n_jobs(
            model_args, spec, "sklearn", n_rows=int(X.shape[0]), parallel_when_large=True
        )

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        model = model_class(**model_args)
        model.fit(X, y)

        fitted = model.predict(X)

        if spec.mode == "regression":
            residuals = (y.values if isinstance(y, pd.Series) else y) - fitted
        else:
            residuals = None

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": model_class.__name__,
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
        """
        Make predictions using a fitted Extra Trees model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type
                - "numeric": Numeric predictions (regression)
                - "class":   Class predictions (classification)
                - "prob":    Class probabilities (classification)

        Returns:
            DataFrame with predictions
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if fit.spec.mode == "regression":
            if type != "numeric" and not wants_interval(type):
                raise ValueError(
                    "extra_trees in regression mode supports type='numeric' "
                    "or 'pred_int', got '%s'" % (type,)
                )
            predictions = model.predict(X)
            if wants_interval(type):
                return with_residual_interval(
                    predictions, fit.fit_data.get("residuals"), interval_alpha(fit)
                )
            return pd.DataFrame({".pred": predictions})

        elif fit.spec.mode == "classification":
            if type == "class":
                predictions = model.predict(X)
                return pd.DataFrame({".pred_class": predictions})
            elif type == "prob":
                probs = model.predict_proba(X)
                class_names = model.classes_
                df = pd.DataFrame(
                    probs,
                    columns=[f".pred_{cls}" for cls in class_names],
                )
                return df
            else:
                raise ValueError(
                    f"extra_trees in classification mode supports type='class' or 'prob', "
                    f"got '{type}'"
                )
        else:
            raise ValueError(f"Unknown mode: {fit.spec.mode}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _calculate_residual_diagnostics(
        self, residuals: np.ndarray, X: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    # ------------------------------------------------------------------
    # Three-DataFrame output pattern
    # ------------------------------------------------------------------

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract three-DataFrame output for Extra Trees.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - outputs:      Observation-level (actuals, fitted, forecast, residuals, split)
            - coefficients: Feature importances
            - stats:        Model-level metrics by split
        """
        model = fit.fit_data["model"]

        # ----------------------------------------------------------------
        # 1. OUTPUTS DataFrame
        # ----------------------------------------------------------------
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            y_train_values = y_train.values if isinstance(y_train, pd.Series) else y_train
            fitted_values = fitted.values if isinstance(fitted, pd.Series) else fitted

            forecast_train = (
                pd.Series(y_train_values).combine_first(pd.Series(fitted_values)).values
            )

            train_df = pd.DataFrame(
                {
                    "actuals": y_train_values,
                    "fitted": fitted_values,
                    "forecast": forecast_train,
                    "split": "train",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )

            if fit.spec.mode == "regression":
                if residuals is not None:
                    train_df["residuals"] = residuals
                else:
                    train_df["residuals"] = y_train_values - fitted_values
            else:
                train_df["residuals"] = np.nan

            outputs_list.append(train_df)

        # Test data (populated when fit.evaluate() has been called)
        test_data = None
        test_preds = None
        outcome_col = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = (
                test_preds[".pred"].values
                if ".pred" in test_preds.columns
                else test_preds[".pred_class"].values
            )

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": forecast_test,
                    "split": "test",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )

            if fit.spec.mode == "regression":
                test_df["residuals"] = test_actuals - test_predictions
            else:
                test_df["residuals"] = np.nan

            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Optional date column
        try:
            from py_parsnip.utils import _infer_date_column

            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"],
                    spec_date_col=None,
                    fit_date_col=None,
                )

                if date_col == "__index__":
                    train_dates = fit.fit_data["original_training_data"].index.values
                else:
                    train_dates = fit.fit_data["original_training_data"][date_col].values

                if fit.evaluation_data and "original_test_data" in fit.evaluation_data:
                    test_data_orig = fit.evaluation_data["original_test_data"]
                    test_dates = (
                        test_data_orig.index.values
                        if date_col == "__index__"
                        else test_data_orig[date_col].values
                    )
                    all_dates = np.concatenate([train_dates, test_dates])
                else:
                    all_dates = train_dates

                outputs.insert(0, "date", all_dates)
        except (ValueError, ImportError):
            pass

        # ----------------------------------------------------------------
        # 2. COEFFICIENTS DataFrame (feature importances)
        # ----------------------------------------------------------------
        feature_names = fit.fit_data.get("feature_names", [])
        feature_importances = model.feature_importances_

        coefficients = pd.DataFrame(
            {
                "variable": feature_names,
                "coefficient": feature_importances,
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_0.025": np.nan,
                "ci_0.975": np.nan,
                "vif": np.nan,
                "model": fit.model_name if fit.model_name else fit.spec.model_type,
                "model_group_name": fit.model_group_name if fit.model_group_name else "",
                "group": "global",
            }
        )

        # ----------------------------------------------------------------
        # 3. STATS DataFrame
        # ----------------------------------------------------------------
        stats_rows = []

        if fit.spec.mode == "regression" and y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train_values, fitted_values)

            n = len(y_train_values)
            k = fit.fit_data["n_features"]
            if train_metrics.get("r_squared") is not None and n > k + 1:
                adj_r2 = 1 - ((1 - train_metrics["r_squared"]) * (n - 1) / (n - k - 1))
                train_metrics["adj_r_squared"] = adj_r2
            else:
                train_metrics["adj_r_squared"] = np.nan

            for metric_name, value in train_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if fit.spec.mode == "regression" and "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals_arr = test_data[outcome_col].values
            test_forecast_arr = test_preds[".pred"].values

            test_metrics = self._calculate_metrics(test_actuals_arr, test_forecast_arr)

            n = len(test_actuals_arr)
            k = fit.fit_data["n_features"]
            if test_metrics.get("r_squared") is not None and n > k + 1:
                adj_r2 = 1 - ((1 - test_metrics["r_squared"]) * (n - 1) / (n - k - 1))
                test_metrics["adj_r_squared"] = adj_r2
            else:
                test_metrics["adj_r_squared"] = np.nan

            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        if fit.spec.mode == "regression" and residuals is not None and len(residuals) > 0:
            resid_diag = self._calculate_residual_diagnostics(residuals)
            for metric_name, value in resid_diag.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.formula if hasattr(blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "mode", "value": fit.spec.mode, "split": ""},
                {"metric": "n_trees", "value": model.n_estimators, "split": ""},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
        )

        train_dates = None
        try:
            from py_parsnip.utils import _infer_date_column

            if fit.fit_data.get("original_training_data") is not None:
                date_col = _infer_date_column(
                    fit.fit_data["original_training_data"],
                    spec_date_col=None,
                    fit_date_col=None,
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
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
