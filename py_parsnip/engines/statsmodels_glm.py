"""
Statsmodels engine for Generalized Linear Models

Maps glm to statsmodels' GLM with various families and links.
"""

from typing import Dict, Any, Optional, Literal
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils.metrics_utils import calculate_engine_metrics
from py_parsnip.utils.outcome_labels import label_token
from py_parsnip.utils.date_stamp import stamp_train_dates
from py_hardhat import MoldedData
from py_parsnip.utils.interval_utils import interval_alpha, wants_interval


@register_engine("glm", "statsmodels")
class StatsmodelsGLMEngine(Engine):
    """
    Statsmodels engine for GLM.

    Supports various families and link functions.
    """

    param_map = {}

    def _get_family(self, family_name: str, link_name: Optional[str] = None):
        """Get statsmodels family object."""
        import statsmodels.api as sm

        families = {
            "gaussian": sm.families.Gaussian,
            "poisson": sm.families.Poisson,
            "gamma": sm.families.Gamma,
            "binomial": sm.families.Binomial,
            "inverse_gaussian": sm.families.InverseGaussian,
            "negative_binomial": sm.families.NegativeBinomial,
            "tweedie": sm.families.Tweedie,
        }

        links = {
            "identity": sm.families.links.Identity(),
            "log": sm.families.links.Log(),
            "logit": sm.families.links.Logit(),
            "inverse": sm.families.links.InversePower(),
            "sqrt": sm.families.links.Sqrt(),
            "probit": sm.families.links.Probit(),
            "cloglog": sm.families.links.CLogLog(),
            "inverse_squared": sm.families.links.InverseSquared(),
        }

        family_class = families.get(family_name.lower())
        if family_class is None:
            raise ValueError(f"Unknown family: {family_name}. Available: {list(families.keys())}")

        if link_name:
            link = links.get(link_name.lower())
            if link is None:
                raise ValueError(f"Unknown link: {link_name}. Available: {list(links.keys())}")
            return family_class(link=link)
        else:
            return family_class()

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Fit GLM using statsmodels."""
        import statsmodels.api as sm

        X = molded.predictors
        y = molded.outcomes

        # Flatten y if needed
        if isinstance(y, pd.DataFrame):
            if y.shape[1] == 1:
                y = y.iloc[:, 0]

        # Get family and link
        family_name = spec.args.get("family", "gaussian")
        link_name = spec.args.get("link", None)
        family = self._get_family(family_name, link_name)

        # Fit model
        model = sm.GLM(y, X, family=family)
        result = model.fit()

        # Calculate fitted values
        fitted = result.fittedvalues

        # Calculate residuals
        y_array = y.values if isinstance(y, pd.Series) else y
        residuals = y_array - fitted.values

        binomial_classes = None
        if str(family_name).lower() == "binomial":
            values = pd.unique(np.asarray(y_array).ravel())
            numeric = []
            for value in values:
                try:
                    numeric.append((float(value), value))
                except (TypeError, ValueError):
                    numeric = None  # type: ignore[assignment]
                    break
            if numeric is not None and len(numeric) == 2:
                numeric.sort(key=lambda item: item[0])
                binomial_classes = (numeric[0][1], numeric[1][1])
            elif len(values) == 2:
                binomial_classes = (values[0], values[1])
            else:
                binomial_classes = (0, 1)

        return {
            "model": result,
            "n_features": X.shape[1],
            "n_obs": X.shape[0],
            "model_class": "GLM",
            "feature_names": list(X.columns),
            "X_train": X,
            "y_train": y,
            "fitted": fitted.values,
            "residuals": residuals,
            "family": family_name,
            "binomial_classes": binomial_classes,
            "link": link_name or "canonical",
            "summary_text": str(result.summary()),
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """Make predictions from fitted GLM."""
        model = fit.fit_data["model"]
        X = molded.predictors

        if type == "conf_int" or wants_interval(type):
            pred = model.get_prediction(X)
            summary = pred.summary_frame(alpha=interval_alpha(fit))
            lower = summary["mean_ci_lower"]
            upper = summary["mean_ci_upper"]
            return pd.DataFrame(
                {
                    ".pred": summary["mean"],
                    "lower": lower,
                    "upper": upper,
                    ".pred_lower": lower,
                    ".pred_upper": upper,
                },
                index=X.index,
            )
        predictions = np.asarray(model.predict(X), dtype=float).ravel()
        family_name = str(fit.fit_data.get("family", "")).lower()
        if type in ("class", "prob"):
            if family_name != "binomial":
                raise ValueError(
                    "glm type={!r} requires family='binomial'. Gaussian and other "
                    "families stay on the probability/mean scale via type='numeric'.".format(type)
                )
            negative, positive = fit.fit_data.get("binomial_classes") or (0, 1)
            if type == "class":
                labels = np.where(predictions >= 0.5, positive, negative)
                return pd.DataFrame({".pred_class": labels}, index=X.index)
            return pd.DataFrame(
                {
                    ".pred_{}".format(label_token(negative)): 1.0 - predictions,
                    ".pred_{}".format(label_token(positive)): predictions,
                },
                index=X.index,
            )
        return pd.DataFrame({".pred": predictions}, index=X.index)

    def extract_outputs(
        self,
        fit: ModelFit,
        training_data: Optional[pd.DataFrame] = None,
        new_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        """Extract standardized outputs from fitted GLM."""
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

        # Influence diagnostics (train rows; test rows NaN): leverage and Cook's D
        # from statsmodels GLMInfluence, externally studentized residuals per
        # R's rstudent.glm.
        from py_parsnip.utils.influence import (
            append_influence_columns,
            safe_influence,
            statsmodels_glm_influence,
        )

        append_influence_columns(outputs_df, safe_influence(statsmodels_glm_influence, model))

        # Coefficients
        # Canonical three-DataFrame contract: CI columns are named
        # ``ci_0.025``/``ci_0.975`` (NOT conf_low/conf_high) and the frame
        # carries ``t_stat`` and ``vif`` so py_visualize/py_story/dashboard
        # populate those columns. For a GLM statsmodels exposes ``tvalues``
        # (asymptotic z; reported as ``t_stat`` for contract uniformity).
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
            {"metric": "family", "value": fit_data.get("family", "gaussian"), "split": "train"},
            {"metric": "link", "value": fit_data.get("link", "canonical"), "split": "train"},
            {"metric": "deviance", "value": float(model.deviance), "split": "train"},
            {"metric": "pearson_chi2", "value": float(model.pearson_chi2), "split": "train"},
            {"metric": "aic", "value": float(model.aic), "split": "train"},
            {"metric": "bic", "value": float(model.bic), "split": "train"},
            {"metric": "llf", "value": float(model.llf), "split": "train"},
            {"metric": "model_type", "value": "glm", "split": "train"},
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
