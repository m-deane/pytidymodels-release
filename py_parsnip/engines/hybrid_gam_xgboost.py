"""
Hybrid GAM + XGBoost engine

This engine implements a two-stage hybrid model:
1. Stage 1: Fit a LinearGAM (via pygam) to capture smooth non-linear patterns
2. Stage 2: Fit XGBoost on the GAM residuals to capture remaining structure
3. Prediction: gam_pred + xgb_pred

Maps gam_boost parameters:
GAM stage:
  select_splines → gridsearch() for regularisation (True) or plain fit() (False)
  adjust_deg_free → n_splines (number of spline basis functions per term)

XGBoost stage:
  trees          → n_estimators
  tree_depth     → max_depth
  learn_rate     → learning_rate
  min_n          → min_child_weight
  loss_reduction → gamma
  sample_size    → subsample
  mtry           → colsample_bytree
  stop_iter      → early_stopping_rounds
"""

import warnings
from typing import Dict, Any, Literal, Optional

import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.engines.pygam_gam import _import_linear_gam
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData


@register_engine("gam_boost", "hybrid_gam_xgboost")
class HybridGAMXGBoostEngine(Engine):
    """
    Hybrid GAM + XGBoost engine.

    Parameter mapping:
    GAM:    select_splines → gridsearch flag, adjust_deg_free → n_splines
    XGBoost: trees → n_estimators, tree_depth → max_depth,
             learn_rate → learning_rate, min_n → min_child_weight,
             loss_reduction → gamma, sample_size → subsample,
             mtry → colsample_bytree, stop_iter → early_stopping_rounds
    """

    param_map = {
        "select_splines": "gridsearch",
        "adjust_deg_free": "n_splines",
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
        Fit hybrid GAM + XGBoost model.

        Stage 1: Fit LinearGAM with spline terms for every predictor.
        Stage 2: Fit XGBoost on the residuals from Stage 1.

        Args:
            spec: ModelSpec with gam_boost configuration
            molded: MoldedData with outcomes and predictors
            original_training_data: Original training DataFrame (optional,
                stored for downstream date-column extraction)

        Returns:
            Dict containing both fitted models and all metadata needed by
            predict() and extract_outputs()
        """
        LinearGAM, s = _import_linear_gam("gam_boost")

        from xgboost import XGBRegressor

        X = molded.predictors
        y = molded.outcomes

        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Remove formulaic intercept column if present
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        # Pre-check for NaN values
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

        # ==================
        # STAGE 1: Fit GAM
        # ==================
        args = spec.args

        # Overfit-safe default: the GAM flexibility knob. The spec arg is ``n_splines``;
        # the legacy engine alias was ``adjust_deg_free`` — accept both. The central resolver
        # fills ``n_splines`` (scaled to series length, kept >=4) when unset; explicit user
        # values win. A still-None value (e.g. freq could not be inferred) falls back to 10.
        n_splines = args.get("n_splines", args.get("adjust_deg_free", None))
        if n_splines is None:
            n_splines = 10
        n_splines = int(n_splines)

        # Build spline terms: s(0) + s(1) + ... + s(n_features-1)
        if n_features == 1:
            terms = s(0, n_splines=n_splines)
        else:
            terms = s(0, n_splines=n_splines)
            for i in range(1, n_features):
                terms = terms + s(i, n_splines=n_splines)

        gam_model = LinearGAM(terms)

        # Overfit-safe default: GAM gridsearch lambda selection. The spec arg is
        # ``select_features``; the legacy engine alias was ``select_splines`` — accept both.
        # The central resolver fills ``select_features`` (ON for short/low-frequency buckets)
        # when unset; explicit user values win. A still-None value falls back to False.
        select_splines = args.get("select_features", args.get("select_splines", None))
        if select_splines is None:
            select_splines = False

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if select_splines:
                # gridsearch tunes the lambda regularisation parameter
                gam_model.gridsearch(X_array, y_array)
            else:
                gam_model.fit(X_array, y_array)

        gam_fitted = gam_model.predict(X_array)
        gam_residuals = y_array - gam_fitted

        # ==================
        # STAGE 2: Fit XGBoost on residuals
        # ==================
        seed = args.get("seed", None)
        stop_iter = args.get("stop_iter", None)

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

        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_array))

        boost_model = XGBRegressor(**xgb_params)

        if stop_iter is not None and len(X_array) > 10:
            # Use 20% of training data as an internal validation set for early stopping
            split_idx = int(len(X_array) * 0.8)
            X_tr = X_array[:split_idx]
            X_val = X_array[split_idx:]
            y_tr_res = gam_residuals[:split_idx]
            y_val_res = gam_residuals[split_idx:]
            boost_model.set_params(early_stopping_rounds=stop_iter)
            boost_model.fit(
                X_tr,
                y_tr_res,
                eval_set=[(X_val, y_val_res)],
                verbose=False,
            )
        else:
            boost_model.fit(X_array, gam_residuals)

        boost_fitted = boost_model.predict(X_array)

        # ==================
        # Combine predictions
        # ==================
        fitted = gam_fitted + boost_fitted
        residuals = y_array - fitted

        # Collect GAM-level statistics (if available)
        gam_aic = np.nan
        gam_aicc = np.nan
        gam_gcv = np.nan
        gam_pseudo_r2 = np.nan
        gam_edof = np.nan

        if hasattr(gam_model, "statistics_") and gam_model.statistics_:
            gam_aic = gam_model.statistics_.get("AIC", np.nan)
            gam_aicc = gam_model.statistics_.get("AICc", np.nan)
            gam_gcv = gam_model.statistics_.get("GCV", np.nan)
            pr2 = gam_model.statistics_.get("pseudo_r2", {})
            if isinstance(pr2, dict):
                gam_pseudo_r2 = pr2.get("explained_deviance", np.nan)
            gam_edof = gam_model.statistics_.get("edof", np.nan)

        return {
            "gam_model": gam_model,
            "boost_model": boost_model,
            "gam_fitted": gam_fitted,
            "boost_fitted": boost_fitted,
            "fitted": fitted,
            "residuals": residuals,
            "y_train": y_array,
            "n_obs": len(y_array),
            "n_features": n_features,
            "n_splines": n_splines,
            "predictor_names": predictor_names,
            "boost_params": xgb_params,
            "X_train": X,
            "original_training_data": original_training_data,
            # GAM diagnostics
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
        """
        Make predictions using the fitted hybrid GAM + XGBoost model.

        Args:
            fit: ModelFit with fitted gam_boost model
            molded: MoldedData with new predictors (forged)
            type: Prediction type.
                - "numeric": Combined point predictions (GAM + XGBoost)
                - "conf_int": Prediction intervals using GAM stage only.
                  XGBoost point correction is applied to the mean;
                  intervals are GAM-only (XGBoost has no distributional output).

        Returns:
            DataFrame with .pred (and optionally .pred_lower / .pred_upper)
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"gam_boost supports type='numeric' or type='conf_int', got '{type}'")

        gam_model = fit.fit_data["gam_model"]
        boost_model = fit.fit_data["boost_model"]

        X = molded.predictors
        if isinstance(X, pd.DataFrame):
            for col in ["Intercept", "const", "intercept"]:
                if col in X.columns:
                    X = X.drop(columns=[col])
                    break

        X_array = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

        gam_pred = gam_model.predict(X_array)
        boost_pred = boost_model.predict(X_array)
        final_pred = gam_pred + boost_pred

        if type == "numeric":
            return pd.DataFrame({".pred": final_pred})

        # type == "conf_int": use GAM prediction intervals, shift by XGBoost correction
        try:
            intervals = gam_model.prediction_intervals(X_array, width=0.95)
            # XGBoost correction shifts both mean and bounds by the same amount
            return pd.DataFrame(
                {
                    ".pred": final_pred,
                    ".pred_lower": intervals[:, 0] + boost_pred,
                    ".pred_upper": intervals[:, 1] + boost_pred,
                }
            )
        # F-102: re-raise programming errors before the broad catch
        except (NameError, AttributeError, ImportError, SyntaxError):
            raise
        except Exception:
            # Fall back to point prediction only if intervals fail
            warnings.warn(
                "[gam_boost] Could not compute GAM prediction intervals; "
                "returning point predictions only.",
                UserWarning,
                stacklevel=2,
            )
            return pd.DataFrame({".pred": final_pred})

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - outputs: Observation-level results with actuals, gam_fitted,
              boost_fitted, fitted, forecast, residuals, split
            - coefficients: GAM partial-dependence effect ranges per predictor
              (interpreted as feature importance)
            - stats: Comprehensive metrics by split + GAM diagnostics +
              XGBoost hyperparameters
        """
        gam_model = fit.fit_data["gam_model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        gam_fitted = fit.fit_data.get("gam_fitted")
        boost_fitted = fit.fit_data.get("boost_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")

        if y_train is not None and fitted is not None:
            # Align arrays: fitted values drive the length
            n = len(fitted)
            y_arr = np.asarray(y_train)
            if len(y_arr) > n:
                y_arr = y_arr[-n:]

            res = np.asarray(residuals) if residuals is not None else y_arr - np.asarray(fitted)
            if len(res) > n:
                res = res[-n:]

            gam_arr = np.asarray(gam_fitted) if gam_fitted is not None else np.full(n, np.nan)
            boost_arr = np.asarray(boost_fitted) if boost_fitted is not None else np.full(n, np.nan)
            if len(gam_arr) > n:
                gam_arr = gam_arr[-n:]
            if len(boost_arr) > n:
                boost_arr = boost_arr[-n:]

            train_df = pd.DataFrame(
                {
                    "actuals": y_arr,
                    "gam_fitted": gam_arr,
                    "boost_fitted": boost_arr,
                    "fitted": fitted,
                    "forecast": fitted,
                    "residuals": res,
                    "split": "train",
                }
            )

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

            n_test = len(test_predictions)
            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "gam_fitted": np.full(n_test, np.nan),
                    "boost_fitted": np.full(n_test, np.nan),
                    "fitted": test_predictions,
                    "forecast": test_predictions,
                    "residuals": test_residuals,
                    "split": "test",
                }
            )

            test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            test_df["group"] = "global"

            outputs_list.append(test_df)

        if outputs_list:
            # Cast float columns to float64 explicitly to avoid pandas FutureWarning
            # about dtype inference when concatenating frames with all-NaN columns.
            float_cols = [
                "actuals",
                "gam_fitted",
                "boost_fitted",
                "fitted",
                "forecast",
                "residuals",
            ]
            for _df in outputs_list:
                for _col in float_cols:
                    if _col in _df.columns:
                        _df[_col] = _df[_col].astype(float)
            outputs = pd.concat(outputs_list, ignore_index=True)
        else:
            outputs = pd.DataFrame()

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        # For GAMs the "coefficient" column reports partial-dependence effect range
        # per predictor — this serves as a model-interpretable feature importance.
        predictor_names = fit.fit_data.get("predictor_names") or []
        n_features = fit.fit_data.get("n_features", 0)
        X_train = fit.fit_data.get("X_train")

        coef_rows = []

        if hasattr(gam_model, "coef_") and X_train is not None:
            X_array = X_train.values if isinstance(X_train, pd.DataFrame) else np.asarray(X_train)

            for i in range(min(n_features, len(predictor_names))):
                feature_name = predictor_names[i]
                effect_range = np.nan

                try:
                    x_min = float(X_array[:, i].min())
                    x_max = float(X_array[:, i].max())
                    grid = np.linspace(x_min, x_max, 100)
                    partial_pred = gam_model.partial_dependence(term=i, X=grid)
                    effect_range = float(partial_pred.max() - partial_pred.min())
                except (NameError, ImportError, SyntaxError):
                    raise
                except Exception:
                    # Older pygam API fallback
                    try:
                        x_min = float(X_array[:, i].min())
                        x_max = float(X_array[:, i].max())
                        XX = np.tile(X_array.mean(axis=0), (100, 1))
                        XX[:, i] = np.linspace(x_min, x_max, 100)
                        partial_pred = gam_model.partial_dependence(i, XX)
                        effect_range = float(partial_pred.max() - partial_pred.min())
                    except (NameError, ImportError, SyntaxError):
                        raise
                    except Exception:
                        effect_range = np.nan

                coef_rows.append(
                    {
                        "variable": feature_name,
                        "coefficient": effect_range,
                        "std_error": np.nan,
                        "t_stat": np.nan,
                        "p_value": np.nan,
                        "ci_0.025": np.nan,
                        "ci_0.975": np.nan,
                        "vif": np.nan,
                    }
                )

        if coef_rows:
            coefficients = pd.DataFrame(coef_rows)
        else:
            coefficients = pd.DataFrame(
                columns=[
                    "variable",
                    "coefficient",
                    "std_error",
                    "t_stat",
                    "p_value",
                    "ci_0.025",
                    "ci_0.975",
                    "vif",
                ]
            )

        if not coefficients.empty:
            coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
            coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
            coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []
        boost_params = fit.fit_data.get("boost_params", {})
        n_obs = fit.fit_data.get("n_obs", 0)

        # Training metrics
        if y_train is not None and fitted is not None:
            y_for_metrics = np.asarray(y_train)
            fit_for_metrics = np.asarray(fitted)
            if len(y_for_metrics) > len(fit_for_metrics):
                y_for_metrics = y_for_metrics[-len(fit_for_metrics) :]

            train_metrics = self._calculate_metrics(y_for_metrics, fit_for_metrics)
            for metric_name, value in train_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

            # Residual diagnostics
            if residuals is not None and len(residuals) > 0:
                from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

                resid_diag = calculate_residual_diagnostics(np.asarray(residuals))
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # Test metrics (if evaluated) — always re-fetch from evaluation_data
        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _outcome_col = fit.evaluation_data["outcome_col"]
            _test_preds = fit.evaluation_data["test_predictions"]
            _test_actuals = _test_data[_outcome_col].values
            _test_forecast = _test_preds[".pred"].values
            test_metrics = self._calculate_metrics(_test_actuals, _test_forecast)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        # Model metadata rows
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "gam_boost", "split": ""},
                {"metric": "n_obs_train", "value": n_obs, "split": "train"},
                {"metric": "n_features", "value": fit.fit_data.get("n_features", 0), "split": ""},
                {"metric": "n_splines", "value": fit.fit_data.get("n_splines", 0), "split": ""},
            ]
        )

        # GAM-specific diagnostics
        gam_diag_metrics = {
            "gam_aic": fit.fit_data.get("gam_aic", np.nan),
            "gam_aicc": fit.fit_data.get("gam_aicc", np.nan),
            "gam_gcv": fit.fit_data.get("gam_gcv", np.nan),
            "gam_pseudo_r2": fit.fit_data.get("gam_pseudo_r2", np.nan),
            "gam_edof": fit.fit_data.get("gam_edof", np.nan),
        }
        for metric_name, value in gam_diag_metrics.items():
            stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # XGBoost hyperparameters (excluded internal / noise params)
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
