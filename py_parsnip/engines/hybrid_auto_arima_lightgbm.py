"""
Hybrid Auto ARIMA + LightGBM engine (and the shared base for the CatBoost variant).

Same two-stage strategy as ``hybrid_auto_arima_xgboost``:

1. Stage 1: fit Auto ARIMA to capture linear/temporal structure.
2. Stage 2: fit a gradient-boosted regressor on the stage-1 residuals using the
   exogenous predictors.
3. Prediction: base forecast + booster correction.

Only the stage-2 regressor differs from the XGBoost engine; ``predict_raw()`` and
``extract_outputs()`` are inherited (stage-2 artefacts are relabelled
``lgbm_*`` / ``catboost_*`` in the outputs). See ``_hybrid_ts_boosters`` for the
parameter mapping.
"""

import warnings  # noqa: F401  (used by the stage-1 code path)
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.hybrid_auto_arima_boost import HybridAutoARIMABoostEngine
from py_parsnip.engines._hybrid_ts_boosters import fit_residual_booster, relabel_outputs
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils import (
    _parse_ts_formula,
    _expand_dot_notation,
    ensure_dates_for_fit,
)  # noqa: F401


class _HybridAutoARIMAAltBoostEngine(HybridAutoARIMABoostEngine):
    """Auto ARIMA + non-XGBoost residual booster (abstract; see subclasses)."""

    _booster: str = ""
    _engine_name: str = ""

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> tuple[Dict[str, Any], Any]:
        """Fit the base model (stage 1) then the residual booster (stage 2)."""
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

        # ==================================================
        # STAGE 2: Fit the residual booster (LightGBM / CatBoost)
        # ==================================================
        if exog is not None:
            X_boost = exog.values
        else:
            X_boost = np.arange(len(y)).reshape(-1, 1)
        y_boost = arima_residuals
        seed = args.get("seed", None)

        # Early stopping on the last 20% when stop_iter > 0 (same as the XGBoost variant).
        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        thread_params = self.apply_ensemble_n_jobs({}, spec, self._booster, n_rows=len(X_boost))
        boost_model, boost_params, boost_fitted = fit_residual_booster(
            self._booster,
            args,
            X_boost,
            y_boost,
            seed=seed,
            early_stopping=True,
            thread_params=thread_params,
        )

        final_fitted = arima_fitted + boost_fitted
        final_residuals = actuals - final_fitted

        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": selected_order,
            "seasonal_order": selected_seasonal_order,
            "xgb_params": boost_params,
            "booster": self._booster,
        }

        # NOTE: the stage-2 model is stored under the legacy ``xgb_*`` keys because the
        # inherited predict_raw()/extract_outputs() read them; ``booster_model`` /
        # ``booster`` name the actual backend.
        fit_data = {
            "arima_model": arima_model,
            "xgb_model": boost_model,
            "booster_model": boost_model,
            "booster": self._booster,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": selected_order,
            "seasonal_order": selected_seasonal_order,
            "n_obs": len(y),
            "y_train": actuals,
            "arima_fitted": arima_fitted,
            "xgb_fitted": boost_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "dates": dates,
            "xgb_params": boost_params,
            "engine": self._engine_name,
        }

        return fit_data, blueprint

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Three-DataFrame output with stage-2 artefacts labelled by the real booster."""
        outputs, coefficients, stats = super().extract_outputs(fit)
        return relabel_outputs(self._booster, self._engine_name, outputs, coefficients, stats)


@register_engine("arima_boost", "hybrid_auto_arima_lightgbm")
class HybridAutoARIMALightGBMEngine(_HybridAutoARIMAAltBoostEngine):
    """
    Hybrid Auto ARIMA + LightGBM engine.

    Parameter mapping (stage 2, ``lightgbm.LGBMRegressor``):
    trees -> n_estimators, tree_depth -> max_depth, learn_rate -> learning_rate,
    min_n -> min_child_samples, loss_reduction -> min_split_gain,
    sample_size -> subsample (with subsample_freq=1), mtry -> colsample_bytree.
    """

    _booster = "lightgbm"
    _engine_name = "hybrid_auto_arima_lightgbm"
