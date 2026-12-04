"""
Statsforecast engine for TBATS regression

TBATS (Trigonometric seasonality, Box-Cox transformation, ARMA errors,
Trend, and Seasonal components) via the statsforecast library.
Uses raw path (fit_raw/predict_raw) for time series models.
"""

import warnings
from typing import Dict, Any, List, Literal, Optional, Union
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import (
    TimeSeriesEngine,
    _normalize_alpha,
    _alpha_to_col_name,
    _alpha_to_level,
)
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_hardhat import MoldedData
from py_parsnip.utils import _infer_date_column, _parse_ts_formula, _expand_dot_notation


def _coerce_season_lengths(value: Any) -> List[int]:
    """Normalize an int or sequence of ints to the list TBATS expects."""
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(value)]


def _resolve_season_length(args: Dict[str, Any]) -> tuple[List[int], bool]:
    """Resolve TBATS season lengths from spec args.

    The factory stores ``seasonal_period``. ``seasonal_periods`` remains a
    plural alias (dashboard ``ENGINE_EXTRA_ARGS`` still sets it). When both
    are set to a non-None value, the singular key wins and the caller warns.
    Neither set (or both None) keeps the historical engine default ``[7]``.
    """
    singular = args.get("seasonal_period", None)
    plural = args.get("seasonal_periods", None)
    singular_set = singular is not None
    plural_set = plural is not None
    if singular_set and plural_set:
        return _coerce_season_lengths(singular), True
    if singular_set:
        return _coerce_season_lengths(singular), False
    if plural_set:
        return _coerce_season_lengths(plural), False
    return [7], False


@register_engine("tbats_reg", "statsforecast")
class StatsforecastTBATSEngine(TimeSeriesEngine):
    """
    Statsforecast engine for TBATS models.

    Uses the direct API of statsforecast's TBATS class.

    Parameter mapping: tidymodels -> statsforecast
    - seasonal_period -> season_length (plural seasonal_periods kept as an alias)
    - use_box_cox -> use_boxcox
    - use_trend -> use_trend
    - use_damped_trend -> use_damped_trend
    - use_arma_errors -> use_arma_errors
    """

    param_map = {
        "seasonal_period": "season_length",
        "seasonal_periods": "season_length",
        "use_box_cox": "use_boxcox",
        "use_trend": "use_trend",
        "use_damped_trend": "use_damped_trend",
        "use_arma_errors": "use_arma_errors",
    }

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple[Dict[str, Any], Any]:
        """
        Fit TBATS model using raw data (bypasses hardhat molding).

        Args:
            spec: ModelSpec with TBATS configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "sales ~ date" or "sales ~ 1")
            date_col: Inferred date column name
            original_training_data: Original training data before recipe preprocessing

        Returns:
            Tuple of (fit_data dict, blueprint)
        """
        from statsforecast.models import TBATS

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

        # TBATS does not support exogenous variables
        if exog_vars:
            warnings.warn(
                "TBATS does not support exogenous variables. " f"Ignoring: {exog_vars}",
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

        # Factory key is seasonal_period. seasonal_periods is the plural alias
        # still written by ENGINE_EXTRA_ARGS["tbats_reg"]. Singular wins.
        args = spec.args
        seasonal_periods, both_season_keys = _resolve_season_length(args)  # type: ignore[arg-type]
        if both_season_keys:
            warnings.warn(
                "tbats_reg received both seasonal_period and seasonal_periods; "
                "using seasonal_period and ignoring seasonal_periods.",
                UserWarning,
                stacklevel=2,
            )

        use_trend = args.get("use_trend", True)
        use_damped_trend = args.get("use_damped_trend", None)
        # statsforecast raises "Can't use damped trend without trend" when
        # use_damped_trend is True and use_trend is None, because `not None`
        # is True and that guard runs before the None-means-auto grid.
        # An unset trend plus requested damping is a damped trend.
        if use_damped_trend is True and use_trend is None:
            use_trend = True

        model_kwargs = {
            "season_length": seasonal_periods,
            "use_boxcox": args.get("use_box_cox", True),
            "use_trend": use_trend,
            "use_damped_trend": use_damped_trend,
            "use_arma_errors": args.get("use_arma_errors", False),
        }

        # Create and fit model
        model = TBATS(**model_kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(y)

        # Get in-sample fitted values
        try:
            in_sample = model.predict_in_sample()
            fitted = in_sample.get("fitted", np.full_like(y, np.nan))
        except Exception as e:
            warnings.warn(
                f"[tbats_reg] In-sample prediction failed: {e}",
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
            "seasonal_periods": seasonal_periods,
        }

        # Return fit data
        fit_data = {
            "model": model,
            "outcome_name": outcome_name,
            "exog_vars": [],
            "date_col": inferred_date_col,
            "seasonal_periods": seasonal_periods,
            "n_obs": len(y),
            "y_train": y,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """Not used for TBATS - use fit_raw() instead"""
        raise NotImplementedError("TBATS uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        """Not used for TBATS - use predict_raw() instead"""
        raise NotImplementedError("TBATS uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """
        Make predictions using fitted TBATS model.

        Args:
            fit: ModelFit with fitted TBATS model
            new_data: DataFrame indicating forecast horizon
            type: Prediction type ("numeric", "conf_int", or "quantile")
            alpha: Quantile level(s) for type="quantile". Float or list of floats.

        Returns:
            DataFrame with predictions
        """
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(
                f"tbats_reg supports type='numeric', 'conf_int', or 'quantile', got '{type}'"
            )

        model = fit.fit_data["model"]
        fit_date_col = fit.fit_data.get("date_col")

        # Determine forecast horizon
        n_periods = len(new_data)

        # Infer date column from new_data
        inferred_date_col = _infer_date_column(
            new_data, spec_date_col=None, fit_date_col=fit_date_col
        )

        # Extract date index
        if inferred_date_col == "__index__":
            date_index = new_data.index
        else:
            date_index = new_data[inferred_date_col]

        # In-sample short-circuit: statsforecast models only forecast forward, so when
        # all requested dates fall within the training window return DATE-MATCHED fitted
        # values (CV/backtest interior windows) instead of a forward forecast.
        in_sample_result = self._maybe_in_sample(fit, new_data, date_index, type, alpha)
        if in_sample_result is not None:
            return in_sample_result

        # Make predictions
        if type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")

            # Collect unique levels needed for statsforecast
            levels_needed = set()
            for a in alphas:
                lev = _alpha_to_level(a)
                if lev > 0:
                    levels_needed.add(int(round(lev)))

            if levels_needed:
                forecast = model.predict(h=n_periods, level=sorted(levels_needed))
            else:
                forecast = model.predict(h=n_periods)

            pred_values = forecast["mean"]
            result = pd.DataFrame({".pred": pred_values})

            for a in alphas:
                col_name = _alpha_to_col_name(a)
                if a == 0.5:
                    result[col_name] = pred_values
                elif a < 0.5:
                    lev = int(round(_alpha_to_level(a)))
                    result[col_name] = forecast.get(f"lo-{lev}", pred_values)
                else:
                    lev = int(round(_alpha_to_level(a)))
                    result[col_name] = forecast.get(f"hi-{lev}", pred_values)

            # Single alpha: also add .pred_lower/.pred_upper
            if len(alphas) == 1:
                a = alphas[0]
                if a < 0.5:
                    lev = int(round(_alpha_to_level(a)))
                    result[".pred_lower"] = forecast.get(f"lo-{lev}", pred_values)
                    result[".pred_upper"] = forecast.get(f"hi-{lev}", pred_values)
                elif a > 0.5:
                    lev = int(round(_alpha_to_level(a)))
                    result[".pred_lower"] = forecast.get(f"lo-{lev}", pred_values)
                    result[".pred_upper"] = forecast.get(f"hi-{lev}", pred_values)

        elif type == "conf_int":
            forecast = model.predict(h=n_periods, level=[90])
            pred_values = forecast["mean"]
            result = pd.DataFrame(
                {
                    ".pred": pred_values,
                    ".pred_lower": forecast.get("lo-90", pred_values),
                    ".pred_upper": forecast.get("hi-90", pred_values),
                }
            )
        else:
            forecast = model.predict(h=n_periods)
            pred_values = forecast["mean"]
            result = pd.DataFrame({".pred": pred_values})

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
        coefficients = pd.DataFrame(
            {
                "variable": ["seasonal_periods"],
                "coefficient": [str(fit.fit_data.get("seasonal_periods", []))],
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

        blueprint = fit.blueprint
        stats_rows.extend(
            [
                {
                    "metric": "formula",
                    "value": blueprint.get("formula", "") if isinstance(blueprint, dict) else "",
                    "split": "",
                },
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {
                    "metric": "seasonal_periods",
                    "value": str(fit.fit_data.get("seasonal_periods", [])),
                    "split": "",
                },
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
