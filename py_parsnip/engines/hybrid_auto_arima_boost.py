"""
Hybrid Auto ARIMA + XGBoost engine

This engine implements a two-stage hybrid forecasting model:
1. Stage 1: Fit Auto ARIMA (pmdarima) to automatically select optimal (p,d,q)(P,D,Q)[m]
   and capture linear patterns and autocorrelation
2. Stage 2: Fit XGBoost on ARIMA residuals to capture non-linear patterns
3. Prediction: base_pred (ARIMA) + residual_pred (XGBoost)

This combines the automatic order selection of auto_arima with the non-linear
residual correction of XGBoost, eliminating the need to manually specify ARIMA orders.
"""

import warnings
from typing import Dict, Any, List, Literal, Optional, Union

import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import _parse_ts_formula, _expand_dot_notation, ensure_dates_for_fit


@register_engine("arima_boost", "hybrid_auto_arima_xgboost")
class HybridAutoARIMABoostEngine(TimeSeriesEngine):
    """
    Hybrid Auto ARIMA + XGBoost engine for time series forecasting.

    Stage 1 uses pmdarima's auto_arima to automatically select optimal ARIMA orders.
    Stage 2 fits XGBoost on ARIMA residuals to capture non-linear patterns.

    ARIMA parameter mapping (used as max search bounds):
    - non_seasonal_ar -> max_p (default 5)
    - non_seasonal_differences -> max_d (default 2)
    - non_seasonal_ma -> max_q (default 5)
    - seasonal_ar -> max_P (default 2)
    - seasonal_differences -> max_D (default 1)
    - seasonal_ma -> max_Q (default 2)
    - seasonal_period -> m

    XGBoost parameter mapping:
    - trees -> n_estimators
    - tree_depth -> max_depth
    - learn_rate -> learning_rate
    - min_n -> min_child_weight
    - loss_reduction -> gamma
    - sample_size -> subsample
    - mtry -> colsample_bytree
    """

    param_map = {
        # ARIMA params (used as max search bounds for auto_arima)
        "non_seasonal_ar": "max_p",
        "non_seasonal_differences": "max_d",
        "non_seasonal_ma": "max_q",
        "seasonal_ar": "max_P",
        "seasonal_differences": "max_D",
        "seasonal_ma": "max_Q",
        "seasonal_period": "m",
        # XGBoost params
        "trees": "n_estimators",
        "tree_depth": "max_depth",
        "learn_rate": "learning_rate",
        "min_n": "min_child_weight",
        "loss_reduction": "gamma",
        "sample_size": "subsample",
        "mtry": "colsample_bytree",
    }

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit hybrid Auto ARIMA + XGBoost model using raw data.

        Strategy:
        1. Run pmdarima auto_arima to find optimal ARIMA orders
        2. Calculate ARIMA residuals
        3. Fit XGBoost on residuals with same predictors (if any)
        4. Store both models

        Args:
            spec: ModelSpec with hybrid configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ date + x1 + x2")
            date_col: Name of date column, or '__index__' for DatetimeIndex
            original_training_data: Original training data before recipe preprocessing

        Returns:
            Tuple of (fit_data dict, blueprint)
        """
        try:
            from pmdarima import auto_arima
        except ValueError as e:
            if "numpy.dtype size changed" in str(e):
                raise ImportError(
                    "pmdarima has a numpy compatibility issue with numpy 2.x. "
                    "Solutions:\n"
                    "1. Use the manual hybrid engine instead: "
                    "arima_boost().set_engine('hybrid_arima_xgboost')\n"
                    "2. Downgrade numpy to 1.26.x: pip install 'numpy<2.0'\n"
                    "3. Wait for pmdarima to release numpy 2.x compatible wheels"
                ) from e
            raise
        from xgboost import XGBRegressor

        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # Parse formula to get outcome and exogenous variables
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(
            exog_vars, data, outcome_name, inferred_date_col, numeric_only=True
        )

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        if not exog_vars:
            warnings.warn(
                "arima_boost fitted without exogenous variables. XGBoost residual "
                "correction trains on time index only, which is unreliable for "
                "out-of-sample forecasting. Consider using arima_reg instead for "
                "pure ARIMA.",
                UserWarning,
                stacklevel=2,
            )

        # Handle __index__ case
        if inferred_date_col == "__index__":
            y = data[outcome_name]
            exog = data[exog_vars] if exog_vars else None
        else:
            y = data.set_index(inferred_date_col)[outcome_name]
            exog = data.set_index(inferred_date_col)[exog_vars] if exog_vars else None

        # ==================
        # STAGE 1: Fit Auto ARIMA
        # ==================
        args = spec.args

        # Seasonal period
        seasonal_period = args.get("seasonal_period", 0)
        if seasonal_period is None:
            seasonal_period = 0
        seasonal = seasonal_period > 1

        # Max orders: 0 means "use pmdarima defaults"
        raw_max_p = args.get("non_seasonal_ar", 0)
        raw_max_d = args.get("non_seasonal_differences", 0)
        raw_max_q = args.get("non_seasonal_ma", 0)
        raw_max_P = args.get("seasonal_ar", 0)
        raw_max_D = args.get("seasonal_differences", 0)
        raw_max_Q = args.get("seasonal_ma", 0)

        max_p = raw_max_p if raw_max_p > 0 else 5
        max_d = raw_max_d if raw_max_d > 0 else 2
        max_q = raw_max_q if raw_max_q > 0 else 5
        max_P = (raw_max_P if raw_max_P > 0 else 2) if seasonal else 0
        max_D = (raw_max_D if raw_max_D > 0 else 1) if seasonal else 0
        max_Q = (raw_max_Q if raw_max_Q > 0 else 2) if seasonal else 0

        start_p = min(2, max_p)
        start_q = min(2, max_q)
        start_P = min(1, max_P)
        start_Q = min(1, max_Q)

        # Run auto_arima to find optimal parameters
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arima_model = auto_arima(
                y,
                X=exog,
                seasonal=seasonal,
                m=seasonal_period if seasonal else 1,
                start_p=start_p,
                max_p=max_p,
                max_d=max_d,
                start_q=start_q,
                max_q=max_q,
                start_P=start_P,
                max_P=max_P,
                max_D=max_D,
                start_Q=start_Q,
                max_Q=max_Q,
                trace=False,
                error_action="ignore",
                suppress_warnings=True,
                stepwise=True,
                information_criterion="aic",
                n_fits=50,
            )

        # Get selected orders
        selected_order = arima_model.order
        selected_seasonal_order = arima_model.seasonal_order

        # Get ARIMA fitted values and residuals (convert to numpy to prevent DatetimeIndex propagation)
        arima_fitted = np.asarray(arima_model.predict_in_sample(X=exog))
        actuals = y.values if isinstance(y, pd.Series) else np.asarray(y)
        arima_residuals = actuals - arima_fitted

        # =======================
        # STAGE 2: Fit XGBoost on residuals
        # =======================
        if exog is not None:
            X_boost = exog.values
        else:
            X_boost = np.arange(len(y)).reshape(-1, 1)

        y_boost = arima_residuals

        seed = args.get("seed", None)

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
        xgb_params = self.apply_ensemble_n_jobs(xgb_params, spec, "xgboost", n_rows=len(X_boost))

        # Handle early stopping
        stop_iter = args.get("stop_iter", 0) or 0
        if stop_iter and stop_iter > 0:
            xgb_params["early_stopping_rounds"] = stop_iter
            # Use last 20% as eval set for early stopping
            split_idx = max(1, int(len(y_boost) * 0.8))
            X_train, X_eval = X_boost[:split_idx], X_boost[split_idx:]
            y_train, y_eval = y_boost[:split_idx], y_boost[split_idx:]
            xgb_model = XGBRegressor(**xgb_params)
            xgb_model.fit(X_train, y_train, eval_set=[(X_eval, y_eval)], verbose=False)
        else:
            xgb_model = XGBRegressor(**xgb_params)
            xgb_model.fit(X_boost, y_boost)

        # Get XGBoost predictions on training data
        xgb_fitted = xgb_model.predict(X_boost)

        # ==================
        # Combine predictions
        # ==================
        final_fitted = arima_fitted + xgb_fitted
        final_residuals = actuals - final_fitted

        # Extract dates
        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        # Create blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": selected_order,
            "seasonal_order": selected_seasonal_order,
            "xgb_params": xgb_params,
        }

        # Return fit data
        fit_data = {
            "arima_model": arima_model,
            "xgb_model": xgb_model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": selected_order,
            "seasonal_order": selected_seasonal_order,
            "n_obs": len(y),
            "y_train": actuals,
            "arima_fitted": arima_fitted,
            "xgb_fitted": xgb_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "dates": dates,
            "xgb_params": xgb_params,
            "engine": "hybrid_auto_arima_xgboost",
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for hybrid Auto ARIMA+XGBoost - use fit_raw() instead"""
        raise NotImplementedError("Hybrid Auto ARIMA+XGBoost uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for hybrid Auto ARIMA+XGBoost - use predict_raw() instead"""
        raise NotImplementedError(
            "Hybrid Auto ARIMA+XGBoost uses predict_raw() instead of predict()"
        )

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted hybrid Auto ARIMA+XGBoost model.

        Strategy:
        1. Get Auto ARIMA predictions (via pmdarima predict)
        2. Get XGBoost predictions (on same features)
        3. Combine: arima_pred + xgb_pred

        Args:
            fit: ModelFit with fitted hybrid model
            new_data: DataFrame with same structure as training
            type: Prediction type
                - "numeric": Point forecasts
                - "conf_int": Confidence intervals (ARIMA-only intervals with
                  XGBoost point correction applied)
            alpha: Significance level for conf_int (default 0.05)

        Returns:
            DataFrame with predictions
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(
                f"arima_boost supports type='numeric' and type='conf_int', got '{type}'"
            )

        arima_model = fit.fit_data["arima_model"]
        xgb_model = fit.fit_data["xgb_model"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]

        n_periods = len(new_data)

        # Get exogenous variables for predictions
        if exog_vars:
            missing = [v for v in exog_vars if v not in new_data.columns]
            if missing:
                raise ValueError(
                    f"Exogenous variables {missing} not found in new_data. "
                    f"Required: {exog_vars}"
                )
            exog = new_data[exog_vars].values
        else:
            exog = None

        # Prepare XGBoost features
        if exog is not None:
            X_boost = exog
        else:
            last_train_idx = fit.fit_data["n_obs"]
            X_boost = np.arange(last_train_idx, last_train_idx + n_periods).reshape(-1, 1)

        # Get date index
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col in new_data.columns:
            date_index = new_data[date_col]
        else:
            date_index = None

        # In-sample short-circuit: pmdarima's auto_arima (and the XGBoost residual
        # model layered on top of it) only forecasts forward from the end of the
        # training window, so when every requested date falls within that window
        # return the DATE-MATCHED combined (ARIMA + XGBoost) fitted values instead
        # of silently continuing the forward forecast under mislabeled dates.
        in_sample_result = self._maybe_in_sample(fit, new_data, date_index, type, alpha)
        if in_sample_result is not None:
            return in_sample_result

        if type == "conf_int":
            ci_alpha = alpha if alpha is not None else 0.05

            # pmdarima returns forecast + conf_int together
            arima_forecast, conf_int_arr = arima_model.predict(
                n_periods=n_periods, X=exog, return_conf_int=True, alpha=ci_alpha
            )
            arima_mean = np.asarray(arima_forecast)
            arima_lower = conf_int_arr[:, 0]
            arima_upper = conf_int_arr[:, 1]

            xgb_correction = xgb_model.predict(X_boost)

            result = pd.DataFrame(
                {
                    ".pred": arima_mean + xgb_correction,
                    ".pred_lower": arima_lower + xgb_correction,
                    ".pred_upper": arima_upper + xgb_correction,
                }
            )

            if date_index is not None:
                result.index = date_index
            return result

        # type == "numeric"
        arima_forecast = arima_model.predict(n_periods=n_periods, X=exog)
        xgb_forecast = xgb_model.predict(X_boost)

        final_forecast = np.asarray(arima_forecast) + xgb_forecast

        result = pd.DataFrame({".pred": final_forecast})
        if date_index is not None:
            result.index = date_index
        return result

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)

            - Outputs: Observation-level results with actuals, fitted, residuals
            - Coefficients: ARIMA fitted parameters (from auto-selected model)
            - Stats: Comprehensive metrics by split + model info + XGBoost hyperparameters
        """
        arima_model = fit.fit_data["arima_model"]
        xgb_model = fit.fit_data["xgb_model"]

        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        arima_fitted = fit.fit_data.get("arima_fitted")
        xgb_fitted = fit.fit_data.get("xgb_fitted")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")

        if y_train is not None and fitted is not None:
            forecast_train = (
                pd.Series(np.asarray(y_train)).combine_first(pd.Series(np.asarray(fitted))).values
            )
            train_dates = dates if dates is not None else np.arange(len(y_train))

            train_df = pd.DataFrame(
                {
                    "date": train_dates,
                    "actuals": y_train,
                    "arima_fitted": arima_fitted,
                    "xgb_fitted": xgb_fitted,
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
            date_col = fit.fit_data["date_col"]
            exog_vars = fit.fit_data.get("exog_vars", [])

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            test_dates = None
            if date_col == "__index__" and isinstance(test_data.index, pd.DatetimeIndex):
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                for col in test_data.columns:
                    if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                        test_dates = test_data[col].values
                        break

            if test_dates is None:
                test_dates = np.arange(len(test_actuals))

            # Calculate component predictions for test data
            test_arima_fitted = None
            test_xgb_fitted = None

            try:
                n_periods = len(test_data)

                if exog_vars:
                    missing = [v for v in exog_vars if v not in test_data.columns]
                    if not missing:
                        exog_test = test_data[exog_vars].values
                        test_arima_fitted = np.asarray(
                            arima_model.predict(n_periods=n_periods, X=exog_test)
                        )
                else:
                    test_arima_fitted = np.asarray(arima_model.predict(n_periods=n_periods))

                if exog_vars and not missing:
                    X_boost_test = exog_test
                else:
                    last_train_idx = fit.fit_data["n_obs"]
                    X_boost_test = np.arange(last_train_idx, last_train_idx + n_periods).reshape(
                        -1, 1
                    )

                test_xgb_fitted = xgb_model.predict(X_boost_test)

            # F-102: re-raise programming errors before the broad catch
            except (NameError, AttributeError, ImportError, SyntaxError):
                raise
            except Exception as e:
                warnings.warn(
                    f"[arima_boost/auto] Component recomputation failed: {e}",
                    UserWarning,
                    stacklevel=2,
                )

            forecast_test = (
                pd.Series(test_actuals).combine_first(pd.Series(test_predictions)).values
            )

            test_df = pd.DataFrame(
                {
                    "date": test_dates,
                    "actuals": test_actuals,
                    "arima_fitted": test_arima_fitted if test_arima_fitted is not None else np.nan,
                    "xgb_fitted": test_xgb_fitted if test_xgb_fitted is not None else np.nan,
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

        if "date" in outputs.columns and len(outputs) > 0:
            try:
                outputs["date"] = pd.to_datetime(outputs["date"])
            except (ValueError, TypeError):
                pass

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        coef_rows = []

        # Extract coefficients from pmdarima's underlying statsmodels result
        if hasattr(arima_model, "arima_res_") and arima_model.arima_res_ is not None:
            arima_res = arima_model.arima_res_
            param_names = list(arima_res.param_names) if hasattr(arima_res, "param_names") else []

            if param_names:
                params = (
                    arima_res.params.values
                    if hasattr(arima_res.params, "values")
                    else arima_res.params
                )
                std_errors = (
                    arima_res.bse.values
                    if hasattr(arima_res, "bse")
                    else [np.nan] * len(param_names)
                )
                t_stats = (
                    arima_res.tvalues.values
                    if hasattr(arima_res, "tvalues")
                    else [np.nan] * len(param_names)
                )
                p_values = (
                    arima_res.pvalues.values
                    if hasattr(arima_res, "pvalues")
                    else [np.nan] * len(param_names)
                )

                try:
                    ci = arima_res.conf_int()
                    ci_lower = ci.iloc[:, 0].values
                    ci_upper = ci.iloc[:, 1].values
                except (NameError, AttributeError, ImportError, SyntaxError):
                    raise
                except Exception:
                    ci_lower = [np.nan] * len(param_names)
                    ci_upper = [np.nan] * len(param_names)

                for i, param_name in enumerate(param_names):
                    coef_rows.append(
                        {
                            "variable": f"arima_{param_name}",
                            "coefficient": params[i],
                            "std_error": std_errors[i],
                            "t_stat": t_stats[i],
                            "p_value": p_values[i],
                            "ci_0.025": ci_lower[i],
                            "ci_0.975": ci_upper[i],
                            "vif": np.nan,
                        }
                    )

        coefficients = pd.DataFrame(coef_rows)

        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []
        xgb_params = fit.fit_data.get("xgb_params", {})

        # Training metrics
        if y_train is not None and fitted is not None:
            train_metrics = self._calculate_metrics(y_train, fitted)
            for metric_name, value in train_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

            if residuals is not None and len(residuals) > 0:
                resid_diag = self._calculate_residual_diagnostics(residuals)
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # Test metrics
        if "test_predictions" in fit.evaluation_data:
            _test_data = fit.evaluation_data["test_data"]
            _outcome_col = fit.evaluation_data["outcome_col"]
            _test_preds = fit.evaluation_data["test_predictions"]
            _test_actuals = _test_data[_outcome_col].values
            _test_forecast = _test_preds[".pred"].values

            test_metrics = self._calculate_metrics(_test_actuals, _test_forecast)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        # Model information
        order = fit.fit_data.get("order", (0, 0, 0))
        seasonal_order = fit.fit_data.get("seasonal_order", (0, 0, 0, 0))
        blueprint = fit.blueprint

        # Get AIC/BIC from pmdarima model
        aic = (
            arima_model.aic()
            if hasattr(arima_model, "aic") and callable(arima_model.aic)
            else np.nan
        )
        bic = (
            arima_model.bic()
            if hasattr(arima_model, "bic") and callable(arima_model.bic)
            else np.nan
        )

        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": "arima_boost", "split": ""},
                {"metric": "engine", "value": "hybrid_auto_arima_xgboost", "split": ""},
                {"metric": "arima_order", "value": str(order), "split": ""},
                {"metric": "arima_seasonal_order", "value": str(seasonal_order), "split": ""},
                {"metric": "arima_order_selection", "value": "auto (pmdarima)", "split": ""},
                {"metric": "arima_aic", "value": aic, "split": ""},
                {"metric": "arima_bic", "value": bic, "split": ""},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
        )

        # XGBoost hyperparameters in stats
        for param_name, param_value in xgb_params.items():
            if param_name not in ("random_state", "verbosity"):
                stats_rows.append(
                    {"metric": f"xgb_{param_name}", "value": param_value, "split": ""}
                )

        # Add dates if available
        if dates is not None and len(dates) > 0:
            stats_rows.extend(
                [
                    {"metric": "train_start_date", "value": str(dates[0]), "split": "train"},
                    {"metric": "train_end_date", "value": str(dates[-1]), "split": "train"},
                ]
            )

        stats = pd.DataFrame(stats_rows)

        stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        stats["group"] = "global"

        return outputs, coefficients, stats
