"""
Sklearn engine for Naive Bayes

Maps naive_bayes to sklearn's GaussianNB.
Classification only.
"""

from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("naive_bayes", "sklearn")
class SklearnNaiveBayesEngine(Engine):
    """
    Sklearn engine for Gaussian Naive Bayes (classification only).

    Parameter mapping:
    - var_smoothing → var_smoothing
    """

    param_map = {
        "smoothness": "var_smoothing",
        "var_smoothing": "var_smoothing",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit GaussianNB using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data with date columns

        Returns:
            Dict containing fitted model and metadata

        Raises:
            ValueError: If mode is not 'classification'.
        """
        from sklearn.naive_bayes import GaussianNB

        if spec.mode != "classification":
            raise ValueError(
                f"naive_bayes only supports mode='classification', got '{spec.mode}'. "
                "Naive Bayes is a classification-only model."
            )

        X = molded.predictors
        y = molded.outcomes

        # GaussianNB does not use an intercept term
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        # Resolve outcome to a 1-D series
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]
            else:
                # One-hot encoded — decode to class labels
                class_labels = []
                for col in y.columns:
                    if "[" in col and "]" in col:
                        class_labels.append(col.split("[")[1].split("]")[0])
                    else:
                        class_labels.append(col)
                y = pd.Series(
                    [class_labels[i] for i in y.values.argmax(axis=1)],
                    index=y.index,
                )

        model_args = self.translate_params(spec.args)

        # Default smoothing if not provided
        if "var_smoothing" not in model_args:
            model_args["var_smoothing"] = 1e-9

        # Pre-check for NaN in predictors
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        model = GaussianNB(**model_args)
        model.fit(X, y)

        # In-sample predicted classes
        fitted = model.predict(X)

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "GaussianNB",
            "feature_names": list(X.columns),
            "class_names": list(model.classes_),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": None,  # Not meaningful for classification
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using a fitted GaussianNB model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type
                - "class": Predicted class labels  → column '.pred_class'
                - "prob":  Class probabilities     → columns '.pred_<class>'

        Returns:
            DataFrame with predictions

        Raises:
            ValueError: If type is 'numeric' or 'conf_int' (not supported).
        """
        model = fit.fit_data["model"]
        X = molded.predictors

        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        if type == "class":
            predictions = model.predict(X)
            return pd.DataFrame({".pred_class": predictions})

        elif type == "prob":
            probs = model.predict_proba(X)
            class_names = model.classes_
            return pd.DataFrame(
                probs,
                columns=[f".pred_{cls}" for cls in class_names],
            )

        elif type in ("numeric", "conf_int"):
            raise ValueError(
                f"naive_bayes does not support type='{type}'. "
                "Use type='class' for predicted labels or type='prob' for probabilities."
            )
        else:
            raise ValueError(
                f"Unsupported prediction type '{type}' for naive_bayes. "
                "Valid types: 'class', 'prob'."
            )

    # ------------------------------------------------------------------
    # Three-DataFrame output pattern
    # ------------------------------------------------------------------

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract three-DataFrame output for Naive Bayes.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - outputs:      Observation-level (actuals, fitted, split)
            - coefficients: Class log-prior probabilities
            - stats:        Model-level information
        """
        model = fit.fit_data["model"]

        # ----------------------------------------------------------------
        # 1. OUTPUTS DataFrame
        # ----------------------------------------------------------------
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")

        if y_train is not None and fitted is not None:
            y_train_values = y_train.values if isinstance(y_train, pd.Series) else y_train
            fitted_values = fitted

            # For classification the "forecast" column mirrors fitted predictions
            train_df = pd.DataFrame(
                {
                    "actuals": y_train_values,
                    "fitted": fitted_values,
                    "forecast": fitted_values,
                    "residuals": np.nan,
                    "split": "train",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )
            outputs_list.append(train_df)

        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = (
                test_preds[".pred_class"].values
                if ".pred_class" in test_preds.columns
                else test_preds.iloc[:, 0].values
            )

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": test_predictions,
                    "residuals": np.nan,
                    "split": "test",
                    "model": fit.model_name if fit.model_name else fit.spec.model_type,
                    "model_group_name": fit.model_group_name if fit.model_group_name else "",
                    "group": "global",
                }
            )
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
                    orig_test = fit.evaluation_data["original_test_data"]
                    test_dates = (
                        orig_test.index.values
                        if date_col == "__index__"
                        else orig_test[date_col].values
                    )
                    all_dates = np.concatenate([train_dates, test_dates])
                else:
                    all_dates = train_dates

                outputs.insert(0, "date", all_dates)
        except (ValueError, ImportError):
            pass

        # ----------------------------------------------------------------
        # 2. COEFFICIENTS DataFrame (class log-prior probabilities)
        # ----------------------------------------------------------------
        class_names = fit.fit_data.get("class_names", list(model.classes_))
        # GaussianNB exposes class_prior_ (probabilities); convert to log scale
        class_priors = model.class_prior_
        log_priors = np.log(class_priors)

        coefficients = pd.DataFrame(
            {
                "variable": [str(c) for c in class_names],
                "coefficient": log_priors,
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

        # In-sample accuracy
        if y_train is not None and fitted is not None:
            y_vals = y_train.values if isinstance(y_train, pd.Series) else y_train
            accuracy = np.mean(fitted_values == y_vals)
            stats_rows.append({"metric": "accuracy_train", "value": accuracy, "split": "train"})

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
                {"metric": "n_classes", "value": len(class_names), "split": ""},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
                {
                    "metric": "var_smoothing",
                    "value": model.var_smoothing,
                    "split": "",
                },
            ]
        )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
