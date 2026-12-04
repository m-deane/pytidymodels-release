"""
Hybrid ARIMA + LightGBM engine (and the shared base for the CatBoost variant).

Same two-stage strategy as ``hybrid_arima_xgboost``:

1. Stage 1: fit ARIMA to capture linear/temporal structure.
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
from py_parsnip.engines.hybrid_arima_boost import HybridARIMABoostEngine
from py_parsnip.engines._hybrid_ts_boosters import fit_residual_booster, relabel_outputs
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils import (
    _parse_ts_formula,
    _expand_dot_notation,
    ensure_dates_for_fit,
)  # noqa: F401


class _HybridARIMAAltBoostEngine(HybridARIMABoostEngine):
    """ARIMA + non-XGBoost residual booster (abstract; see subclasses)."""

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
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # Parse formula to get outcome and exogenous variables
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # HYBRID-C1: Warn when no exogenous variables are supplied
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
            # Use DatetimeIndex
            y = data[outcome_name]

            # Get exogenous variables if present
            if exog_vars:
                exog = data[exog_vars] if len(exog_vars) > 1 else data[[exog_vars[0]]]
            else:
                exog = None
        else:
            # Use date column as index
            y = data.set_index(inferred_date_col)[outcome_name]

            # Get exogenous variables if present (excluding date column)
            if exog_vars:
                exog = data.set_index(inferred_date_col)[exog_vars]
            else:
                exog = None

        # ==================
        # STAGE 1: Fit ARIMA
        # ==================
        args = spec.args

        # Build ARIMA order tuples
        order = (
            args.get("non_seasonal_ar", 0),
            args.get("non_seasonal_differences", 0),
            args.get("non_seasonal_ma", 0),
        )

        seasonal_period = args.get("seasonal_period", 0)
        if seasonal_period is None:
            seasonal_period = 0

        seasonal_order = (
            args.get("seasonal_ar", 0),
            args.get("seasonal_differences", 0),
            args.get("seasonal_ma", 0),
            seasonal_period,
        )

        # Create and fit SARIMAX model
        arima_model = SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        # Fit with minimal output
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted_arima = arima_model.fit(disp=False)

        # Get ARIMA fitted values and residuals
        arima_fitted = fitted_arima.fittedvalues.values
        arima_residuals = fitted_arima.resid.values

        # ==================================================
        # STAGE 2: Fit the residual booster (LightGBM / CatBoost)
        # ==================================================
        if exog is not None:
            X_boost = exog.values
        else:
            X_boost = np.arange(len(y)).reshape(-1, 1)
        y_boost = arima_residuals
        seed = args.get("seed", None)

        # One thread inside an outer parallel_map worker, like arima_boost's XGBoost stage.
        thread_params = self.apply_ensemble_n_jobs({}, spec, self._booster, n_rows=len(X_boost))
        boost_model, boost_params, boost_fitted = fit_residual_booster(
            self._booster,
            args,
            X_boost,
            y_boost,
            seed=seed,
            early_stopping=False,
            thread_params=thread_params,
        )

        final_fitted = arima_fitted + boost_fitted
        actuals = y.values if isinstance(y, pd.Series) else y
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
            "order": order,
            "seasonal_order": seasonal_order,
            "xgb_params": boost_params,
            "booster": self._booster,
        }

        # NOTE: the stage-2 model is stored under the legacy ``xgb_*`` keys because the
        # inherited predict_raw()/extract_outputs() read them; ``booster_model`` /
        # ``booster`` name the actual backend.
        fit_data = {
            "arima_model": fitted_arima,
            "xgb_model": boost_model,
            "booster_model": boost_model,
            "booster": self._booster,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "order": order,
            "seasonal_order": seasonal_order,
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


@register_engine("arima_boost", "hybrid_arima_lightgbm")
class HybridARIMALightGBMEngine(_HybridARIMAAltBoostEngine):
    """
    Hybrid ARIMA + LightGBM engine.

    Parameter mapping (stage 2, ``lightgbm.LGBMRegressor``):
    trees -> n_estimators, tree_depth -> max_depth, learn_rate -> learning_rate,
    min_n -> min_child_samples, loss_reduction -> min_split_gain,
    sample_size -> subsample (with subsample_freq=1), mtry -> colsample_bytree.
    """

    _booster = "lightgbm"
    _engine_name = "hybrid_arima_lightgbm"
