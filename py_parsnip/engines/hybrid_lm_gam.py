"""
Hybrid Linear Model + GAM residuals engine

This engine implements a two-stage hybrid model:
1. Stage 1: Fit a linear model (OLS/Ridge/Lasso/ElasticNet) to capture linear structure
2. Stage 2: Fit a LinearGAM (via pygam) on the linear model residuals to capture
   non-linear/smooth patterns that the linear stage misses
3. Prediction: linear_pred + gam_residual_pred

This is the inverse of gam_boost (which does GAM first, then XGBoost on residuals).
Use lm_gam when:
- You want interpretable linear coefficients as the primary story
- You need to account for smooth non-linear deviations from linearity
- Your domain requires a linear baseline with smooth correction terms

Maps lm_gam parameters:
  Linear stage:
    penalty        → regularization strength (None = OLS, >0 = Ridge/Lasso/ElasticNet)
    mixture        → l1_ratio (0 = Ridge, 1 = Lasso, in-between = ElasticNet)
    intercept      → fit_intercept (default True)
  GAM residual stage:
    n_splines      → number of spline basis functions per term (default 10)
    select_splines → use gridsearch() to tune lambda (default False)
"""

import warnings
from typing import Dict, Any, Literal, Optional

import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.engines.pygam_gam import _import_linear_gam
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("lm_gam", "hybrid_lm_gam")
class HybridLMGAMEngine(Engine):
    """
    Hybrid Linear Model + GAM residuals engine.

    Stage 1: Linear regression (OLS / Ridge / Lasso / ElasticNet) — main signal.
    Stage 2: LinearGAM (pygam) on the linear model's residuals — smooth correction.

    Parameter mapping:
      Linear: penalty → alpha, mixture → l1_ratio, intercept → fit_intercept
      GAM:    n_splines → n_splines, select_splines → gridsearch flag
    """

    param_map = {
        "penalty": "alpha",
        "mixture": "l1_ratio",
        "intercept": "fit_intercept",
        "n_splines": "n_splines",
        "select_splines": "select_splines",
    }

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Fit hybrid Linear Model + GAM-on-residuals.

        Stage 1: linear model on X → y
        Stage 2: LinearGAM on X → (y - linear_pred)
        Combined: linear_pred + gam_residual_correction
        """
        from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

        LinearGAM, s = _import_linear_gam("lm_gam")

        X = molded.predictors
        y = molded.outcomes

        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Drop formulaic intercept column
        if isinstance(X, pd.DataFrame):
            for col in ("Intercept", "const", "intercept"):
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        # NaN guard
        if isinstance(X, pd.DataFrame) and X.isnull().any().any():
            nan_cols = X.columns[X.isnull().any()].tolist()
            raise ValueError(
                f"Predictors contain NaN values in columns: {nan_cols}. "
                "Use step_impute_mean(), step_impute_median(), or step_naomit() "
                "in a recipe to handle missing values before fitting."
            )

        X_array = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        y_array = y.values if isinstance(y, pd.Series) else np.asarray(y)

        predictor_names = list(X.columns) if isinstance(X, pd.DataFrame) else None
        n_features = X_array.shape[1]

        if n_features == 0:
            raise ValueError("No predictor features found in molded data.")

        args = spec.args

        # ==================
        # STAGE 1: Linear model
        # ==================
        penalty = args.get("penalty", None)
        mixture = args.get("mixture", None)
        fit_intercept = args.get("intercept", True)
        if fit_intercept is None:
            fit_intercept = True

        if penalty is None or penalty == 0.0:
            lm_model = LinearRegression(fit_intercept=fit_intercept)
        elif mixture is None or mixture == 0.0:
            lm_model = Ridge(alpha=penalty, fit_intercept=fit_intercept)
        elif mixture == 1.0:
            lm_model = Lasso(alpha=penalty, fit_intercept=fit_intercept, max_iter=10000)
        else:
            lm_model = ElasticNet(
                alpha=penalty, l1_ratio=mixture, fit_intercept=fit_intercept, max_iter=10000
            )

        lm_model.fit(X_array, y_array)
        lm_fitted = lm_model.predict(X_array)
        lm_residuals = y_array - lm_fitted

        # ==================
        # STAGE 2: GAM on residuals
        # ==================
        n_splines = args.get("n_splines", 10)
        if n_splines is None:
            n_splines = 10
        n_splines = int(n_splines)

        select_splines = args.get("select_splines", False)
        if select_splines is None:
            select_splines = False

        # Build spline terms for each predictor
        if n_features == 1:
            terms = s(0, n_splines=n_splines)
        else:
            terms = s(0, n_splines=n_splines)
            for i in range(1, n_features):
                terms = terms + s(i, n_splines=n_splines)

        gam_model = LinearGAM(terms)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if select_splines:
                gam_model.gridsearch(X_array, lm_residuals)
            else:
                gam_model.fit(X_array, lm_residuals)

        gam_correction = gam_model.predict(X_array)

        # ==================
        # Combine predictions
        # ==================
        fitted = lm_fitted + gam_correction
        residuals = y_array - fitted

        # GAM diagnostics
        gam_aic = gam_aicc = gam_gcv = gam_pseudo_r2 = gam_edof = np.nan
        if hasattr(gam_model, "statistics_") and gam_model.statistics_:
            gam_aic = gam_model.statistics_.get("AIC", np.nan)
            gam_aicc = gam_model.statistics_.get("AICc", np.nan)
            gam_gcv = gam_model.statistics_.get("GCV", np.nan)
            pr2 = gam_model.statistics_.get("pseudo_r2", {})
            if isinstance(pr2, dict):
                gam_pseudo_r2 = pr2.get("explained_deviance", np.nan)
            gam_edof = gam_model.statistics_.get("edof", np.nan)

        # Linear model coefficients
        if hasattr(lm_model, "coef_"):
            lm_coefs = lm_model.coef_
        else:
            lm_coefs = np.array([])

        return {
            "lm_model": lm_model,
            "gam_model": gam_model,
            "lm_fitted": lm_fitted,
            "gam_correction": gam_correction,
            "fitted": fitted,
            "residuals": residuals,
            "y_train": y_array,
            "n_obs": len(y_array),
            "n_features": n_features,
            "n_splines": n_splines,
            "predictor_names": predictor_names,
            "lm_coefs": lm_coefs,
            "X_train": X,
            "original_training_data": original_training_data,
            "gam_aic": gam_aic,
            "gam_aicc": gam_aicc,
            "gam_gcv": gam_gcv,
            "gam_pseudo_r2": gam_pseudo_r2,
            "gam_edof": gam_edof,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"lm_gam supports type='numeric' or type='conf_int', got '{type}'")

        lm_model = fit.fit_data["lm_model"]
        gam_model = fit.fit_data["gam_model"]

        X = molded.predictors
        if isinstance(X, pd.DataFrame):
            for col in ("Intercept", "const", "intercept"):
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        X_array = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

        lm_pred = lm_model.predict(X_array)
        gam_correction = gam_model.predict(X_array)
        combined = lm_pred + gam_correction

        if type == "numeric":
            return pd.DataFrame({".pred": combined})

        # conf_int: use GAM prediction intervals for the correction stage
        try:
            gam_intervals = gam_model.prediction_intervals(X_array, width=0.95)
            lm_correction_center = gam_model.predict(X_array)
            lm_correction_lower = gam_intervals[:, 0]
            lm_correction_upper = gam_intervals[:, 1]

            return pd.DataFrame(
                {
                    ".pred": combined,
                    ".pred_lower": lm_pred + lm_correction_lower,
                    ".pred_upper": lm_pred + lm_correction_upper,
                }
            )
        # F-102: re-raise programming errors before the broad catch
        except (NameError, AttributeError, ImportError, SyntaxError):
            raise
        except Exception:
            # Fall back to point prediction if intervals fail
            return pd.DataFrame(
                {
                    ".pred": combined,
                    ".pred_lower": combined,
                    ".pred_upper": combined,
                }
            )

    def extract_outputs(self, fit: ModelFit) -> tuple:
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        y_train = fit.fit_data["y_train"]
        fitted = fit.fit_data["fitted"]
        lm_fitted = fit.fit_data["lm_fitted"]
        gam_correction = fit.fit_data["gam_correction"]
        residuals = fit.fit_data["residuals"]
        predictor_names = fit.fit_data.get("predictor_names") or []
        lm_coefs = fit.fit_data.get("lm_coefs", np.array([]))
        lm_model = fit.fit_data["lm_model"]

        # ==================
        # 1. OUTPUTS
        # ==================
        train_df = pd.DataFrame(
            {
                "actuals": y_train,
                "fitted": fitted,
                "forecast": y_train,  # in-sample: actuals
                "residuals": residuals,
                "split": "train",
                "model": fit.model_name or fit.spec.model_type,
                "model_group_name": fit.model_group_name or "",
                "group": "global",
                "lm_fitted": lm_fitted,
                "gam_correction": gam_correction,
            }
        )

        outputs_list = [train_df]

        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            test_actuals = test_data[outcome_col].values
            test_forecast = test_preds[".pred"].values
            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_forecast,
                    "forecast": test_actuals,
                    "residuals": test_actuals - test_forecast,
                    "split": "test",
                    "model": fit.model_name or fit.spec.model_type,
                    "model_group_name": fit.model_group_name or "",
                    "group": "global",
                }
            )
            outputs_list.append(test_df)

        outputs = pd.concat(outputs_list, ignore_index=True)

        # Add date column if available
        try:
            from py_parsnip.utils import _infer_date_column

            orig = fit.fit_data.get("original_training_data")
            if orig is not None:
                date_col = _infer_date_column(orig, spec_date_col=None, fit_date_col=None)
                train_dates = (
                    orig.index.values if date_col == "__index__" else orig[date_col].values
                )
                if "test_predictions" in fit.evaluation_data:
                    orig_test = fit.evaluation_data.get("original_test_data")
                    if orig_test is not None:
                        test_dates = (
                            orig_test.index.values
                            if date_col == "__index__"
                            else orig_test[date_col].values
                        )
                        all_dates = np.concatenate([train_dates, test_dates])
                    else:
                        all_dates = train_dates
                else:
                    all_dates = train_dates
                outputs.insert(0, "date", all_dates)
        except (ValueError, ImportError, KeyError):
            pass

        # ==================
        # 2. COEFFICIENTS (linear stage)
        # ==================
        intercept = lm_model.intercept_ if hasattr(lm_model, "intercept_") else np.nan
        if np.isscalar(intercept):
            intercept = float(intercept)  # type: ignore[arg-type]
        else:
            intercept = float(intercept[0]) if len(intercept) > 0 else np.nan  # type: ignore[arg-type,index]

        coef_rows = []
        if len(lm_coefs) == len(predictor_names):
            for name, coef in zip(predictor_names, lm_coefs):
                coef_rows.append(
                    {
                        "variable": name,
                        "coefficient": float(coef),
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )
        coef_rows.insert(
            0,
            {
                "variable": "(Intercept)",
                "coefficient": intercept,
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_0.025": np.nan,
                "ci_0.975": np.nan,
                "vif": np.nan,
            },
        )

        coefficients = pd.DataFrame(coef_rows)
        coefficients["model"] = fit.model_name or fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name or ""
        coefficients["group"] = "global"

        # ==================
        # 3. STATS
        # ==================
        stats_rows = []

        train_metrics = calculate_engine_metrics(y_train, fitted)
        for metric, value in train_metrics.items():
            stats_rows.append({"metric": metric, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            test_actuals_s = test_data[outcome_col].values
            test_forecast_s = test_preds[".pred"].values
            test_metrics = calculate_engine_metrics(test_actuals_s, test_forecast_s)
            for metric, value in test_metrics.items():
                stats_rows.append({"metric": metric, "value": value, "split": "test"})

        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.formula if hasattr(blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_features", "value": fit.fit_data["n_features"], "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data["n_obs"], "split": "train"},
                {"metric": "n_splines", "value": fit.fit_data["n_splines"], "split": ""},
                {"metric": "gam_aic", "value": fit.fit_data["gam_aic"], "split": ""},
                {"metric": "gam_gcv", "value": fit.fit_data["gam_gcv"], "split": ""},
                {"metric": "gam_pseudo_r2", "value": fit.fit_data["gam_pseudo_r2"], "split": ""},
            ]
        )

        stats = pd.DataFrame(stats_rows)
        stats["model"] = fit.model_name or fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name or ""
        stats["group"] = "global"

        return outputs, coefficients, stats
