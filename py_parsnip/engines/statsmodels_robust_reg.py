"""
Statsmodels engine for Robust Regression

Maps robust_reg to statsmodels' RLM (Robust Linear Model) with various M-estimators.
"""

from typing import Dict, Any, Optional, Literal
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils.metrics_utils import calculate_engine_metrics
from py_parsnip.utils.date_stamp import stamp_train_dates
from py_hardhat import MoldedData


@register_engine("robust_reg", "statsmodels")
class StatsmodelsRobustRegEngine(Engine):
    """
    Statsmodels engine for Robust Regression.

    Supports various M-estimators for robust estimation.
    """

    param_map = {}

    def _get_m_estimator(self, m_estimator: str):
        """Get statsmodels M-estimator norm."""
        import statsmodels.api as sm

        estimators = {
            "huber": sm.robust.norms.HuberT(),
            "bisquare": sm.robust.norms.TukeyBiweight(),
            "hampel": sm.robust.norms.Hampel(),
            "andrews": sm.robust.norms.AndrewWave(),
            "ramsay": sm.robust.norms.RamsayE(),
            "trimmed_mean": sm.robust.norms.TrimmedMean(),
        }

        norm = estimators.get(m_estimator.lower())
        if norm is None:
            raise ValueError(
                f"Unknown M-estimator: {m_estimator}. Available: {list(estimators.keys())}"
            )
        return norm

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Fit robust regression using statsmodels RLM."""
        import statsmodels.api as sm

        X = molded.predictors
        y = molded.outcomes

        # Flatten y if needed
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Get M-estimator
        m_estimator = spec.args.get("m_estimator", "huber")
        norm = self._get_m_estimator(m_estimator)

        # Fit model
        model = sm.RLM(y, X, M=norm)
        result = model.fit()

        # Calculate fitted values
        fitted = result.fittedvalues

        # Calculate residuals
        y_array = y.values if isinstance(y, pd.Series) else y
        residuals = y_array - fitted.values

        return {
            "model": result,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "RLM",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted.values,
            "residuals": residuals,
            "m_estimator": m_estimator,
            "summary_text": str(result.summary()),
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """Make predictions from fitted robust regression."""
        model = fit.fit_data["model"]
        X = molded.predictors

        predictions = model.predict(X)
        return pd.DataFrame({".pred": predictions}, index=X.index)

    def extract_outputs(
        self,
        fit: ModelFit,
        training_data: Optional[pd.DataFrame] = None,
        new_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        """Extract standardized outputs from fitted robust regression."""
        fit_data = fit.fit_data
        model = fit_data["model"]
        model_name = fit.model_name if fit.model_name else fit.spec.model_type

        y_train = fit_data.get("y_train")
        fitted = fit_data.get("fitted")
        residuals = fit_data.get("residuals")

        outputs_list = []

        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
            fitted_arr = np.asarray(fitted)
            res_arr = np.asarray(residuals) if residuals is not None else y_array - fitted_arr

            train_df = pd.DataFrame(
                {
                    "actuals": y_array,
                    "fitted": fitted_arr,
                    "forecast": y_array,
                    "residuals": res_arr,
                    "split": "train",
                    "model": model_name,
                }
            )

            stamp_train_dates(train_df, fit_data.get("original_training_data"))

            outputs_list.append(train_df)

        if "test_predictions" in fit.evaluation_data:
            eval_data = fit.evaluation_data
            test_data_df = eval_data["test_data"]
            test_preds = eval_data["test_predictions"]
            outcome_col = eval_data["outcome_col"]

            test_actuals = test_data_df[outcome_col].values
            test_predictions = test_preds[".pred"].values
            test_residuals = test_actuals - test_predictions

            test_df = pd.DataFrame(
                {
                    "actuals": test_actuals,
                    "fitted": test_predictions,
                    "forecast": test_actuals,
                    "residuals": test_residuals,
                    "split": "test",
                    "model": model_name,
                }
            )

            dt_cols = [
                c
                for c in test_data_df.columns
                if pd.api.types.is_datetime64_any_dtype(test_data_df[c])
            ]
            if dt_cols:
                test_df.insert(0, "date", test_data_df[dt_cols[0]].values)

            outputs_list.append(test_df)
            test_metrics = calculate_engine_metrics(test_actuals, test_predictions)

        outputs_df = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

        # Coefficients
        # Canonical three-DataFrame contract: CI columns are named
        # ``ci_0.025``/``ci_0.975`` (NOT conf_low/conf_high) and the frame
        # carries ``t_stat`` and ``vif`` so py_visualize/py_story/dashboard
        # populate those columns. statsmodels RLM exposes ``tvalues``.
        params = model.params
        bse = model.bse
        pvalues = model.pvalues
        tvalues = model.tvalues
        conf_int = model.conf_int()

        # VIF aligned to coefficient order (intercept -> NaN). X_train already
        # includes the formula intercept column, so it is multicollinearity-aware.
        from py_parsnip.utils.vif_utils import calculate_vif_list

        X_train = fit_data.get("X_train")
        coef_names = list(params.index)
        if X_train is not None:
            vifs = calculate_vif_list(X_train, coef_names)
        else:
            vifs = [np.nan] * len(coef_names)

        coef_rows = []
        for idx, name in enumerate(coef_names):
            coef_rows.append(
                {
                    "variable": name,
                    "coefficient": params[name],
                    "std_error": bse[name],
                    "t_stat": tvalues[name],
                    "p_value": pvalues[name],
                    "ci_0.025": conf_int.loc[name, 0],
                    "ci_0.975": conf_int.loc[name, 1],
                    "vif": vifs[idx],
                }
            )

        coefficients_df = pd.DataFrame(coef_rows) if coef_rows else pd.DataFrame()

        # Stats
        stats_rows = [
            {"metric": "n_obs", "value": fit_data.get("n_obs", 0), "split": "train"},
            {"metric": "n_features", "value": fit_data.get("n_features", 0), "split": "train"},
            {
                "metric": "m_estimator",
                "value": fit_data.get("m_estimator", "huber"),
                "split": "train",
            },
            {"metric": "scale", "value": float(model.scale), "split": "train"},
            {"metric": "model_type", "value": "robust_reg", "split": "train"},
        ]

        if y_train is not None and fitted is not None:
            y_array = y_train.values if isinstance(y_train, pd.Series) else y_train
            metrics = self._calculate_metrics(np.asarray(y_array), np.asarray(fitted))
            for metric_name, value in metrics.items():
                stats_rows.append({"metric": metric_name, "value": value, "split": "train"})

        if "test_predictions" in fit.evaluation_data:
            for metric_name, metric_val in test_metrics.items():
                stats_rows.append({"metric": metric_name, "value": metric_val, "split": "test"})

        stats_df = pd.DataFrame(stats_rows)

        return outputs_df, coefficients_df, stats_df
