"""
Statsforecast engine for Croston regression

Croston's method for intermittent demand forecasting, with three variants:
- Classic: Original Croston method
- Optimized: Fitted smoothing parameters
- SBA: Syntetos-Boylan Approximation (bias-corrected)

Uses raw path (fit_raw/predict_raw) for time series models.
"""

import warnings
from typing import Dict, Any, Literal, Optional
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import _infer_date_column, _parse_ts_formula, _expand_dot_notation


def _croston_classic_alpha(
    y: np.ndarray, h: int, fitted: bool, alpha: float
) -> Dict[str, np.ndarray]:
    """Same demand/interval decomposition + SES as statsforecast's internal
    ``_croston_classic``, but with a caller-supplied smoothing alpha in place of
    the hardcoded 0.1."""
    from statsforecast.models import (
        _ensure_float,
        _demand,
        _naive,
        _ses_forecast,
        _intervals,
        _repeat_val,
        _expand_fitted_demand,
        _expand_fitted_intervals,
    )

    y = _ensure_float(y)
    yd = _demand(y)
    if not yd.size:  # no demand at all
        # Bind through an annotated local so mypy 1.x (Python 3.9's checker)
        # and mypy 2.x agree. A cast is redundant on 2.x and a bare return of
        # the untyped helper is no-any-return on 1.x.
        naive: Dict[str, np.ndarray] = _naive(y=y, h=h, fitted=fitted)
        return naive
    ydp, ydf = _ses_forecast(yd, alpha)

    yi = _intervals(y)
    yip, yif = _ses_forecast(yi, alpha)

    mean = ydp / yip if yip != 0.0 else ydp
    out = {"mean": _repeat_val(val=mean, h=h)}
    if fitted:
        ydf = _expand_fitted_demand(np.append(ydf, ydp), y)
        yif = _expand_fitted_intervals(np.append(yif, yip), y)
        out["fitted"] = ydf / yif
    return out


def _croston_sba_alpha(y: np.ndarray, h: int, fitted: bool, alpha: float) -> Dict[str, np.ndarray]:
    out = _croston_classic_alpha(y=y, h=h, fitted=fitted, alpha=alpha)
    out["mean"] = out["mean"] * 0.95
    if fitted:
        out["fitted"] = out["fitted"] * 0.95
    return out


class _AlphaCrostonModel:
    """Minimal statsforecast-model-shaped wrapper (fit/predict/predict_in_sample)
    driving Croston classic/SBA with a caller-supplied SES alpha instead of
    statsforecast's hardcoded 0.1."""

    def __init__(self, method: str, alpha: float):
        self.method = method
        self.alpha = alpha
        self.alias = f"Croston{'SBA' if method == 'sba' else 'Classic'}(alpha={alpha})"

    def fit(self, y: np.ndarray, X=None):
        from statsforecast.models import _ensure_float, _calculate_sigma

        y = _ensure_float(y)
        compute = _croston_sba_alpha if self.method == "sba" else _croston_classic_alpha
        self.model_ = compute(y=y, h=1, fitted=True, alpha=self.alpha)
        self.model_["sigma"] = _calculate_sigma(y - self.model_["fitted"], y.size)
        return self

    def predict(self, h: int, X=None, level=None):
        from statsforecast.models import _repeat_val

        return {"mean": _repeat_val(val=self.model_["mean"][0], h=h)}

    def predict_in_sample(self, level=None):
        return {"fitted": self.model_["fitted"]}


@register_engine("croston_reg", "statsforecast")
class StatsforecastCrostonEngine(TimeSeriesEngine):
    """
    Statsforecast engine for Croston models.

    Uses CrostonClassic, CrostonOptimized, or CrostonSBA from statsforecast
    depending on the method parameter.

    Parameter mapping: tidymodels -> statsforecast
    - method -> selects CrostonClassic/CrostonOptimized/CrostonSBA
    """

    param_map = {
        "method": "method",
    }

    def _get_model_class(self, method: str):
        """Get the appropriate Croston model class."""
        from statsforecast.models import CrostonClassic, CrostonOptimized, CrostonSBA

        method_map = {
            "classic": CrostonClassic,
            "optimized": CrostonOptimized,
            "sba": CrostonSBA,
        }
        if method == "tsb":  # built in _build_model
            return None

        if method not in method_map:
            raise ValueError(
                f"Unknown Croston method '{method}'. " f"Must be one of: {list(method_map.keys())}"
            )

        return method_map[method]

    def _build_model(self, method: str, alpha: Optional[float]):
        """Instantiate the Croston model, honoring a caller-supplied SES alpha.

        alpha only affects method='classic'/'sba' (fixed-alpha SES, hardcoded to
        0.1 by statsforecast). method='optimized' (CrostonOptimized) already fits
        its own per-component optimal alphas, so a user-supplied alpha there is
        ignored (with a warning).

        Returns (model_instance, alpha_used) where alpha_used is the alpha
        actually applied (None if not applicable / not supplied).
        """
        if alpha is not None and not (0 < alpha <= 1):
            raise ValueError(f"croston_reg alpha must be in (0, 1], got {alpha}")

        if method == "tsb":
            # Teunter-Syntetos-Babai: SES on demand SIZE (non-zero values) and on
            # demand PROBABILITY (every period), so the forecast decays when demand
            # stops arriving. statsforecast ships TSB; alpha feeds both components.
            from statsforecast.models import TSB

            a = 0.1 if alpha is None else alpha
            return TSB(alpha_d=a, alpha_p=a), a

        if method == "optimized":
            if alpha is not None:
                warnings.warn(
                    "croston_reg(alpha=...) is ignored for method='optimized': "
                    "CrostonOptimized fits its own per-component optimal smoothing "
                    "parameters.",
                    UserWarning,
                    stacklevel=3,
                )
            ModelClass = self._get_model_class(method)
            return ModelClass(), None

        if alpha is not None:
            return _AlphaCrostonModel(method=method, alpha=alpha), alpha

        ModelClass = self._get_model_class(method)
        return ModelClass(), None

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit Croston model using raw data (bypasses hardhat molding).

        Args:
            spec: ModelSpec with Croston configuration
            data: Training data DataFrame (should contain intermittent demand)
            formula: Formula string (e.g., "demand ~ date")
            date_col: Inferred date column name
            original_training_data: Original training data before recipe preprocessing

        Returns:
            Tuple of (fit_data dict, blueprint)
        """
        # Infer date column
        if date_col is None:
            try:
                inferred_date_col = _infer_date_column(data, spec_date_col=None, fit_date_col=None)
            except ValueError:
                if original_training_data is not None:
                    inferred_date_col = _infer_date_column(
                        original_training_data, spec_date_col=None, fit_date_col=None
                    )
                    if inferred_date_col != "__index__" and inferred_date_col not in data.columns:
                        data = data.copy()
                        if len(data) == len(original_training_data):
                            data[inferred_date_col] = original_training_data[
                                inferred_date_col
                            ].values
                        else:
                            data[inferred_date_col] = (
                                original_training_data[inferred_date_col].iloc[-len(data) :].values
                            )
                else:
                    raise
        else:
            inferred_date_col = date_col

        # Parse formula
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Croston does not support exogenous variables
        if exog_vars:
            warnings.warn(
                "Croston method does not support exogenous variables. " f"Ignoring: {exog_vars}",
                UserWarning,
                stacklevel=2,
            )

        # Extract time series
        y = data[outcome_name].values.astype(float)

        # Extract dates
        if inferred_date_col == "__index__":
            dates = data.index.values
        else:
            dates = data[inferred_date_col].values

        # Build model
        args = spec.args
        method = args.get("method", "classic")
        alpha = args.get("alpha")

        model, alpha_used = self._build_model(method, alpha)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(y)

        # Get in-sample fitted values
        try:
            in_sample = model.predict_in_sample()
            fitted = in_sample.get("fitted", np.full_like(y, np.nan))
        except Exception as e:
            warnings.warn(
                f"[croston_reg] In-sample prediction failed: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            fitted = np.full_like(y, np.nan)

        residuals = y - fitted

        # Create blueprint
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": [],
            "date_col": inferred_date_col,
            "method": method,
            "alpha": alpha,
        }

        # Return fit data
        fit_data = {
            "model": model,
            "outcome_name": outcome_name,
            "exog_vars": [],
            "date_col": inferred_date_col,
            "method": method,
            "alpha": alpha_used,
            "alpha_requested": alpha,
            "n_obs": len(y),
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for Croston - use fit_raw() instead"""
        raise NotImplementedError("Croston uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for Croston - use predict_raw() instead"""
        raise NotImplementedError("Croston uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int"] = "numeric",  # type: ignore[override]
        alpha: float = 0.05,  # type: ignore[override]
    ) -> pd.DataFrame:
        """
        Make predictions using fitted Croston model.

        Args:
            fit: ModelFit with fitted Croston model
            new_data: DataFrame indicating forecast horizon
            type: Prediction type. "numeric" for point forecasts, "conf_int" for
                point forecasts plus prediction intervals.
            alpha: Significance level for type="conf_int" (default 0.05 -> 95%
                interval). Croston produces a flat point forecast for intermittent
                demand, so the interval is built from the in-sample residual std as
                pred +/- z * resid_std (statsforecast exposes no native intervals).

        Returns:
            DataFrame with predictions. For type="conf_int", also includes
            .pred_lower and .pred_upper columns.
        """
        if type not in ("numeric", "conf_int"):
            raise ValueError(f"croston_reg supports type='numeric' or 'conf_int', got '{type}'")

        model = fit.fit_data["model"]
        fit_date_col = fit.fit_data.get("date_col")

        n_periods = len(new_data)

        # Infer date column
        inferred_date_col = _infer_date_column(
            new_data, spec_date_col=None, fit_date_col=fit_date_col
        )

        if inferred_date_col == "__index__":
            date_index = new_data.index
        else:
            date_index = new_data[inferred_date_col]

        # Make predictions
        forecast = model.predict(h=n_periods)
        pred_values = np.asarray(forecast["mean"], dtype=float)

        result = pd.DataFrame({".pred": pred_values})

        # F-085 fix: intermittent-demand Croston has no native prediction
        # intervals. Build a residual-std-based interval (mirrors how
        # statsmodels_exp_smoothing builds pred +/- z * resid_std) so uncertainty
        # is not silently unavailable.
        if type == "conf_int":
            from scipy.stats import norm

            residuals = fit.fit_data.get("residuals")
            if residuals is not None:
                residuals = np.asarray(residuals, dtype=float)
                valid_resid = residuals[~np.isnan(residuals)]
            else:
                valid_resid = np.array([])

            if valid_resid.size > 1:
                resid_std = float(np.std(valid_resid, ddof=1))
            else:
                # Fallback: scale off the forecast magnitude when residuals are
                # unavailable (e.g. in-sample prediction failed during fit).
                resid_std = float(np.abs(pred_values).mean() * 0.1)

            # Two-sided interval: z for the upper tail of the (1 - alpha) interval.
            z = norm.ppf(1 - alpha / 2)
            margin = z * resid_std
            result[".pred_lower"] = pred_values - margin
            result[".pred_upper"] = pred_values + margin

        if date_index is not None:
            result.index = date_index
        return result

    # _calculate_metrics and _calculate_residual_diagnostics inherited from TimeSeriesEngine

    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame output.

        Returns:
            Tuple of (outputs, coefficients, stats)
        """
        # ====================
        # 1. OUTPUTS DataFrame
        # ====================
        outputs_list = []

        y_train = fit.fit_data.get("y_train")
        fitted = fit.fit_data.get("fitted")
        residuals = fit.fit_data.get("residuals")
        dates = fit.fit_data.get("dates")

        if y_train is not None and fitted is not None:
            forecast_train = np.array(fitted)

            train_df = pd.DataFrame(
                {
                    "date": dates if dates is not None else np.arange(len(y_train)),
                    "actuals": y_train,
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

        # Test data
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]

            test_actuals = test_data[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            date_col = fit.fit_data.get("date_col")
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))

            forecast_test = np.array(test_predictions)

            test_df = pd.DataFrame(
                {
                    "date": test_dates,
                    "actuals": test_actuals,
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
            outputs["date"] = pd.to_datetime(outputs["date"])

        # ====================
        # 2. COEFFICIENTS DataFrame
        # ====================
        method = fit.fit_data.get("method", "classic")
        coefficients = pd.DataFrame(
            {
                "variable": ["method"],
                "coefficient": [method],
                "std_error": [np.nan],
                "t_stat": [np.nan],
                "p_value": [np.nan],
                "ci_0.025": [np.nan],
                "ci_0.975": [np.nan],
                "vif": [np.nan],
            }
        )
        coefficients["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        coefficients["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        coefficients["group"] = "global"

        # ====================
        # 3. STATS DataFrame
        # ====================
        stats_rows = []

        if y_train is not None and fitted is not None:
            valid = ~(np.isnan(y_train) | np.isnan(fitted))
            if valid.any():
                train_metrics = self._calculate_metrics(y_train[valid], fitted[valid])
                for metric_name, value in train_metrics.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            test_metrics = self._calculate_metrics(test_actuals, test_predictions)
            for metric_name, value in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "test"})

        if residuals is not None and len(residuals) > 0:
            valid_resid = residuals[~np.isnan(residuals)]
            if len(valid_resid) > 0:
                resid_diag = self._calculate_residual_diagnostics(valid_resid)
                for metric_name, value in resid_diag.items():
                    stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        # Count zeros in training data (useful for intermittent demand analysis)
        zero_fraction = float(np.mean(y_train == 0)) if y_train is not None else np.nan

        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "method", "value": method, "split": ""},
                {
                    "metric": "alpha",
                    "value": (
                        fit.fit_data.get("alpha")
                        if fit.fit_data.get("alpha") is not None
                        else np.nan
                    ),
                    "split": "",
                },
                {"metric": "zero_fraction", "value": zero_fraction, "split": "train"},
                {"metric": "n_obs_train", "value": fit.fit_data.get("n_obs", 0), "split": "train"},
            ]
        )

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
