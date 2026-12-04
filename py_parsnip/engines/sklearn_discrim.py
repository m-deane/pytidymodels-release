"""
Sklearn engines for discriminant analysis.

Maps discrim_linear to sklearn's LinearDiscriminantAnalysis and discrim_quad
to QuadraticDiscriminantAnalysis. Classification only, standard mold/forge path.
"""

from typing import Dict, Any, Literal, Optional, Tuple
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData

_SUPPORTED_REGULARIZATION_METHODS = {"shrink_cov"}


class _BaseSklearnDiscrimEngine(Engine):
    """Shared fit/predict/extract_outputs behaviour for LDA and QDA."""

    model_type: str = ""
    model_class_name: str = ""

    def _build_estimator(self, model_args: Dict[str, Any]):
        raise NotImplementedError

    def _extra_stats_rows(self, model) -> list:
        return []

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit a discriminant analysis model using sklearn.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Optional original training data with date columns

        Returns:
            Dict containing fitted model and metadata

        Raises:
            ValueError: If mode is not 'classification' or predictors contain NaN.
        """
        if spec.mode != "classification":
            raise ValueError(
                f"{self.model_type} only supports mode='classification', got "
                f"'{spec.mode}'. Discriminant analysis is a classification-only model."
            )

        X = molded.predictors
        y = molded.outcomes

        # Discriminant analysis estimates its own class means; an explicit
        # intercept column is constant and would be perfectly collinear.
        if "Intercept" in X.columns:
            X = X.drop(columns=["Intercept"])

        y = _resolve_outcome_series(y)

        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), step_impute_knn(), "
                "or step_naomit() in a recipe to handle missing values before fitting."
            )

        model_args = self.translate_params(spec.args)
        model = self._build_estimator(model_args)
        model.fit(X, y)

        fitted = model.predict(X)

        return {
            "model": model,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": self.model_class_name,
            "feature_names": list(X.columns),
            "class_names": list(model.classes_),
            "X_train": X,
            "y_train": y,
            "fitted": fitted,
            "residuals": None,
            "original_training_data": original_training_data,
        }

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions using a fitted discriminant analysis model.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type
                - "class": Predicted class labels  -> column '.pred_class'
                - "prob":  Class probabilities     -> columns '.pred_<class>'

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
            return pd.DataFrame({".pred_class": model.predict(X)})

        elif type == "prob":
            probs = model.predict_proba(X)
            return pd.DataFrame(
                probs,
                columns=[f".pred_{cls}" for cls in model.classes_],
            )

        elif type in ("numeric", "conf_int"):
            raise ValueError(
                f"{self.model_type} does not support type='{type}'. "
                "Use type='class' for predicted labels or type='prob' for probabilities."
            )
        else:
            raise ValueError(
                f"Unsupported prediction type '{type}' for {self.model_type}. "
                "Valid types: 'class', 'prob'."
            )

    # ------------------------------------------------------------------
    # Three-DataFrame output pattern
    # ------------------------------------------------------------------

    def extract_outputs(self, fit: ModelFit) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract three-DataFrame output for discriminant analysis.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - outputs:      Observation-level (actuals, fitted, split)
            - coefficients: Per-class log-prior probabilities
            - stats:        Model-level classification metrics and metadata
        """
        from py_parsnip.utils.metrics_utils import calculate_classification_metrics

        model = fit.fit_data["model"]
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else ""

        # ----------------------------------------------------------------
        # 1. OUTPUTS
        # ----------------------------------------------------------------
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        y_train_values = None

        if y_train is not None and fitted is not None:
            y_train_values = (
                y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
            )
            outputs_list.append(
                pd.DataFrame(
                    {
                        "actuals": y_train_values,
                        "fitted": fitted,
                        "forecast": fitted,
                        "residuals": np.nan,
                        "split": "train",
                        "model": model_name,
                        "model_group_name": model_group_name,
                        "group": "global",
                    }
                )
            )

        test_actuals = None
        test_predictions = None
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

            outputs_list.append(
                pd.DataFrame(
                    {
                        "actuals": test_actuals,
                        "fitted": test_predictions,
                        "forecast": test_predictions,
                        "residuals": np.nan,
                        "split": "test",
                        "model": model_name,
                        "model_group_name": model_group_name,
                        "group": "global",
                    }
                )
            )

        outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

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
        # 2. COEFFICIENTS (class log-priors)
        # ----------------------------------------------------------------
        class_names = fit.fit_data.get("class_names", list(model.classes_))
        priors = np.asarray(model.priors_)

        coefficients = pd.DataFrame(
            {
                "variable": [str(c) for c in class_names],
                "coefficient": np.log(priors),
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_0.025": np.nan,
                "ci_0.975": np.nan,
                "vif": np.nan,
                "model": model_name,
                "model_group_name": model_group_name,
                "group": "global",
            }
        )

        # ----------------------------------------------------------------
        # 3. STATS
        # ----------------------------------------------------------------
        stats_rows = []

        if y_train_values is not None:
            for metric, value in calculate_classification_metrics(y_train_values, fitted).items():  # type: ignore[arg-type]
                stats_rows.append({"metric": f"{metric}_train", "value": value, "split": "train"})

        if test_actuals is not None:
            for metric, value in calculate_classification_metrics(
                test_actuals, test_predictions  # type: ignore[arg-type]
            ).items():
                stats_rows.append({"metric": f"{metric}_test", "value": value, "split": "test"})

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
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": ""},
            ]
        )
        stats_rows.extend(self._extra_stats_rows(model))

        stats = pd.DataFrame(stats_rows)
        stats["model"] = model_name
        stats["model_group_name"] = model_group_name
        stats["group"] = "global"

        return outputs, coefficients, stats


def _resolve_outcome_series(y) -> pd.Series:
    """Collapse a molded outcome (possibly one-hot encoded) to a 1-D label series."""
    if not isinstance(y, pd.DataFrame):
        return y

    if y.shape[1] == 1:
        return y.iloc[:, 0]

    class_labels = []
    for col in y.columns:
        if "[" in col and "]" in col:
            class_labels.append(col.split("[")[1].split("]")[0])
        else:
            class_labels.append(col)
    return pd.Series(
        [class_labels[i] for i in y.values.argmax(axis=1)],
        index=y.index,
    )


@register_engine("discrim_linear", "sklearn")
class SklearnDiscrimLinearEngine(_BaseSklearnDiscrimEngine):
    """
    Sklearn engine for Linear Discriminant Analysis (classification only).

    Parameter mapping:
    - penalty              -> shrinkage (float in [0, 1])
    - regularization_method -> "shrink_cov" => shrinkage='auto' (Ledoit-Wolf)

    sklearn's default 'svd' solver cannot apply shrinkage, so the solver is
    switched to 'lsqr' whenever shrinkage is requested and no explicit solver
    was supplied.
    """

    model_type = "discrim_linear"
    model_class_name = "LinearDiscriminantAnalysis"

    param_map = {
        "penalty": "shrinkage",
    }

    def _build_estimator(self, model_args: Dict[str, Any]):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        method = model_args.pop("regularization_method", None)
        if method is not None:
            if method not in _SUPPORTED_REGULARIZATION_METHODS:
                raise ValueError(
                    f"discrim_linear regularization_method='{method}' is not "
                    "supported by the sklearn engine. Supported values: "
                    f"{sorted(_SUPPORTED_REGULARIZATION_METHODS)}. "
                    "R's 'diagonal', 'min_distance' and 'shrink_mean' methods "
                    "have no sklearn LinearDiscriminantAnalysis equivalent."
                )
            model_args.setdefault("shrinkage", "auto")

        if model_args.get("shrinkage") is not None:
            model_args.setdefault("solver", "lsqr")

        return LinearDiscriminantAnalysis(**model_args)

    def _extra_stats_rows(self, model) -> list:
        return [
            {"metric": "solver", "value": model.solver, "split": ""},
            {
                "metric": "shrinkage",
                "value": model.shrinkage if model.shrinkage is not None else np.nan,
                "split": "",
            },
        ]


@register_engine("discrim_quad", "sklearn")
class SklearnDiscrimQuadEngine(_BaseSklearnDiscrimEngine):
    """
    Sklearn engine for Quadratic Discriminant Analysis (classification only).

    Parameter mapping:
    - regularization -> reg_param (float in [0, 1])
    """

    model_type = "discrim_quad"
    model_class_name = "QuadraticDiscriminantAnalysis"

    param_map = {
        "regularization": "reg_param",
    }

    def _build_estimator(self, model_args: Dict[str, Any]):
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

        return QuadraticDiscriminantAnalysis(**model_args)

    def _extra_stats_rows(self, model) -> list:
        return [{"metric": "reg_param", "value": model.reg_param, "split": ""}]
