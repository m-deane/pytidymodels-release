"""
Hybrid Prophet + LightGBM engine (and the shared base for the CatBoost variant).

Same two-stage strategy as ``hybrid_prophet_xgboost``:

1. Stage 1: fit Prophet to capture linear/temporal structure.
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

import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.hybrid_prophet_boost import HybridProphetBoostEngine
from py_parsnip.engines._hybrid_ts_boosters import fit_residual_booster, relabel_outputs
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils import (
    _parse_ts_formula,
    _expand_dot_notation,
    ensure_dates_for_fit,
)  # noqa: F401


class _HybridProphetAltBoostEngine(HybridProphetBoostEngine):
    """Prophet + non-XGBoost residual booster (abstract; see subclasses)."""

    _booster: str = ""
    _engine_name: str = ""

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple[Dict[str, Any], Any]:
        """Fit the base model (stage 1) then the residual booster (stage 2)."""
        from prophet import Prophet

        data, inferred_date_col = ensure_dates_for_fit(
            data,
            original_training_data,
            spec.args.get("date_col") if spec.args else None,
            date_col,
        )

        # Parse formula to extract outcome and exogenous regressors
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)

        # Expand "." notation to all columns except outcome and date
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        # Validate outcome exists
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Initialize exogenous regressor state before any conditional blocks
        label_encoders = {}
        use_exog = False
        X_boost_cols = None

        if exog_vars:
            # Validate all exogenous variables exist
            missing_vars = [v for v in exog_vars if v not in data.columns]
            if missing_vars:
                raise ValueError(
                    f"Exogenous variables {missing_vars} not found in data. "
                    f"Available columns: {list(data.columns)}"
                )

            # Extract exogenous variables for XGBoost
            X_boost_data = data[exog_vars].copy()

            # Handle categorical variables
            from sklearn.preprocessing import LabelEncoder

            for col in X_boost_data.columns:
                if (
                    X_boost_data[col].dtype == "object"
                    or X_boost_data[col].dtype.name == "category"
                ):
                    le = LabelEncoder()
                    X_boost_data[col] = le.fit_transform(X_boost_data[col].astype(str))
                    label_encoders[col] = le

            use_exog = True
            X_boost_cols = exog_vars

        # ==================
        # STAGE 1: Fit Prophet
        # ==================
        # Get date series
        if inferred_date_col == "__index__":
            date_series = data.index
        else:
            date_series = data[inferred_date_col]

        # Create Prophet-format DataFrame
        prophet_df = pd.DataFrame(
            {
                "ds": date_series,
                "y": data[outcome_name],
            }
        )

        # Extract Prophet parameters
        args = spec.args
        # Overfit-safe defaults: changepoint_prior_scale / seasonality_prior_scale /
        # n_changepoints / changepoint_range are the dominant base-model overfit knobs and
        # are read straight from the (already-resolved) spec.args — the central resolver
        # fills any unset (None) value before this engine runs, so we MUST NOT re-impose
        # Prophet's library default here. Drop any still-None so Prophet uses its own default
        # only as a last resort. growth / seasonality_mode / toggles keep non-overfit defaults.
        prophet_params = {
            "growth": args.get("growth", "linear"),
            "changepoint_prior_scale": args.get("changepoint_prior_scale"),
            "seasonality_prior_scale": args.get("seasonality_prior_scale"),
            "seasonality_mode": args.get("seasonality_mode", "additive"),
            "n_changepoints": args.get("n_changepoints"),
            "changepoint_range": args.get("changepoint_range"),
            "yearly_seasonality": args.get("yearly_seasonality", "auto"),
            "weekly_seasonality": args.get("weekly_seasonality", "auto"),
            "daily_seasonality": args.get("daily_seasonality", "auto"),
        }
        prophet_params = {k: v for k, v in prophet_params.items() if v is not None}

        # Create and fit Prophet model
        prophet_model = Prophet(**prophet_params)

        # Suppress Prophet logging
        import logging

        logging.getLogger("prophet").setLevel(logging.ERROR)
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

        prophet_model.fit(prophet_df)

        # Get Prophet fitted values on training data
        prophet_forecast = prophet_model.predict(prophet_df[["ds"]])
        prophet_fitted = prophet_forecast["yhat"].values

        # Calculate Prophet residuals
        actuals = prophet_df["y"].values
        prophet_residuals = actuals - prophet_fitted

        # ==================================================
        # STAGE 2: Fit the residual booster (LightGBM / CatBoost)
        # ==================================================
        if use_exog:
            X_boost = X_boost_data.values
        else:
            warnings.warn(
                "No exogenous regressors provided in formula. "
                "Using auto-generated cyclical time features as fallback. "
                "For better performance, provide exogenous variables: "
                "e.g., 'y ~ date + feature1 + feature2'",
                UserWarning,
            )
            dates = pd.to_datetime(prophet_df["ds"])
            X_boost = self._create_xgb_features(dates)

        y_boost = prophet_residuals
        seed = int(args.get("random_state", 42))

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

        final_fitted = prophet_fitted + boost_fitted
        final_residuals = actuals - final_fitted

        dates_values = prophet_df["ds"].values
        date_min_val = pd.to_datetime(prophet_df["ds"]).min()

        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "date_col": inferred_date_col,
            "prophet_params": prophet_params,
            "xgb_params": boost_params,
            "booster": self._booster,
            "use_exog": use_exog,
            "exog_cols": X_boost_cols,
        }

        # NOTE: the stage-2 model is stored under the legacy ``xgb_*`` keys because the
        # inherited predict_raw()/extract_outputs() read them; ``booster_model`` /
        # ``booster`` name the actual backend.
        fit_data = {
            "prophet_model": prophet_model,
            "xgb_model": boost_model,
            "booster_model": boost_model,
            "booster": self._booster,
            "n_obs": len(prophet_df),
            "date_col": inferred_date_col,
            "outcome_name": outcome_name,
            "prophet_df": prophet_df,
            "y_train": actuals,
            "prophet_fitted": prophet_fitted,
            "xgb_fitted": boost_fitted,
            "fitted": final_fitted,
            "residuals": final_residuals,
            "dates": dates_values,
            "prophet_params": prophet_params,
            "xgb_params": boost_params,
            "date_min": date_min_val,
            "use_exog": use_exog,
            "exog_cols": X_boost_cols,
            "label_encoders": label_encoders if use_exog else None,
            "engine": self._engine_name,
        }

        return fit_data, blueprint

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Three-DataFrame output with stage-2 artefacts labelled by the real booster."""
        outputs, coefficients, stats = super().extract_outputs(fit)
        return relabel_outputs(self._booster, self._engine_name, outputs, coefficients, stats)


@register_engine("prophet_boost", "hybrid_prophet_lightgbm")
class HybridProphetLightGBMEngine(_HybridProphetAltBoostEngine):
    """
    Hybrid Prophet + LightGBM engine.

    Parameter mapping (stage 2, ``lightgbm.LGBMRegressor``):
    trees -> n_estimators, tree_depth -> max_depth, learn_rate -> learning_rate,
    min_n -> min_child_samples, loss_reduction -> min_split_gain,
    sample_size -> subsample (with subsample_freq=1), mtry -> colsample_bytree.
    """

    _booster = "lightgbm"
    _engine_name = "hybrid_prophet_lightgbm"
