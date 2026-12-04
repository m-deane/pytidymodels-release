"""``nhits`` engine for :func:`py_parsnip.neural_forecast_reg` (Nixtla ``neuralforecast``).

Raw-path time series engine (like ``arima_reg``/``prophet_reg``/``adam_reg``):
N-HiTS is a window-to-window model whose training windows are carved out of a
date-ordered series, so the data must be sorted by the date column before
fitting; the standard mold/forge path does not guarantee that ordering.

``neuralforecast`` speaks a long ("tidy") frame with fixed column names
``unique_id`` / ``ds`` / ``y``; this engine translates the repo's
``date_col`` + formula convention into that frame and back.
"""

import warnings
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula

#: Settings forwarded verbatim to ``NHITS`` when present on the spec.
_ENGINE_PASSTHROUGH = (
    "n_blocks",
    "mlp_units",
    "stack_types",
    "dropout_prob_theta",
    "activation",
    "interpolation_mode",
    "pooling_mode",
    "batch_size",
    "windows_batch_size",
    "inference_windows_batch_size",
    "val_check_steps",
    "early_stop_patience_steps",
    "start_padding_enabled",
    "step_size",
    "num_lr_decays",
)

#: Single series id used for the long frame -- this engine fits one series per
#: ``fit_raw`` call (panel data goes through ``fit_nested``/``fit_global``).
_SERIES_ID = "series"


def _import_neuralforecast():
    """Lazy import so registering this engine does not hard-require neuralforecast."""
    try:
        # neuralforecast imports torch: load LightGBM/XGBoost's libomp first so a
        # later LightGBM fit in this process does not segfault (macOS OMP clash).
        from py_core.torch_import import import_torch

        import_torch()
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MQLoss
        from neuralforecast.models import NHITS
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "neuralforecast is required for neural_forecast_reg. "
            'Install with: pip install "py-tidymodels[neural]" '
            '(or: pip install "neuralforecast>=3.2,<4"). Note this pulls in '
            "torch + pytorch-lightning (~1.4 GB CPU-only)."
        ) from exc
    return NeuralForecast, NHITS, MQLoss


def _infer_freq(dates) -> str:
    """Infer a pandas offset alias from the training dates; fall back to daily."""
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)))
    except (TypeError, ValueError):
        return "D"
    if len(idx) < 3:
        return "D"
    freq = pd.infer_freq(idx)
    if freq is not None:
        return freq  # type: ignore[no-any-return]
    median_days = float(np.median(np.diff(idx.values).astype("timedelta64[s]").astype(float)))
    median_days /= 86400.0
    for days, alias in ((1.5, "D"), (10.0, "W"), (45.0, "MS"), (120.0, "QS"), (450.0, "YS")):
        if median_days <= days:
            return alias
    return "D"


@register_engine("neural_forecast_reg", "nhits")
class NeuralForecastNHITSEngine(TimeSeriesEngine):
    """``neuralforecast`` N-HiTS engine.

    N-HiTS maps a length-``input_size`` lookback window directly onto the whole
    ``horizon``-step forecast vector, using multi-rate input pooling and
    hierarchical interpolation of the output. Prediction intervals come from
    the network's multi-quantile loss (``MQLoss``) -- the model is trained to
    emit the requested quantiles -- not from a Normal approximation.
    """

    # ------------------------------------------------------------------ fit

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        NeuralForecast, NHITS, MQLoss = _import_neuralforecast()

        inferred_date_col = (
            date_col if date_col is not None else _infer_date_column(data, spec.date_col, None)
        )

        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Training windows are carved out in date order, so row order must be date order.
        if inferred_date_col == "__index__":
            data = data.sort_index()
            dates = pd.to_datetime(pd.Series(data.index.values)).to_numpy()
        else:
            data = data.sort_values(inferred_date_col).reset_index(drop=True)
            dates = pd.to_datetime(data[inferred_date_col]).to_numpy()

        args = spec.args
        horizon = int(args.get("horizon", 12))
        input_size = int(args.get("input_size", 3 * horizon))
        levels = [int(v) for v in args.get("levels", (80, 90, 95, 99))]

        y_train = data[outcome_name].to_numpy(dtype=float)
        n_obs = len(y_train)
        if n_obs < input_size + horizon:
            raise ValueError(
                f"neural_forecast_reg needs at least input_size + horizon = "
                f"{input_size + horizon} observations to form one training window, "
                f"got {n_obs}. Lower horizon= or input_size=."
            )

        long_df = pd.DataFrame(
            {
                "unique_id": _SERIES_ID,
                "ds": pd.to_datetime(dates),
                "y": y_train,
            }
        )
        for var in exog_vars:
            long_df[var] = data[var].to_numpy(dtype=float)

        freq = args.get("freq") or _infer_freq(dates)

        model_kwargs: Dict[str, Any] = {
            "h": horizon,
            "input_size": input_size,
            "max_steps": int(args.get("max_steps", 200)),
            "learning_rate": float(args.get("learn_rate", 1e-3)),
            "scaler_type": args.get("scaler_type", "standard"),
            "random_seed": int(args.get("random_seed", 1)),
            "loss": MQLoss(level=levels),
            "enable_progress_bar": False,
            "enable_checkpointing": False,
            "logger": False,
            "accelerator": args.get("accelerator", "cpu"),
        }
        if exog_vars:
            model_kwargs["hist_exog_list"] = list(exog_vars)
        if args.get("n_pool_kernel_size") is not None:
            model_kwargs["n_pool_kernel_size"] = list(args["n_pool_kernel_size"])
        if args.get("n_freq_downsample") is not None:
            model_kwargs["n_freq_downsample"] = list(args["n_freq_downsample"])
        for key in _ENGINE_PASSTHROUGH:
            if args.get(key) is not None:
                model_kwargs[key] = args[key]

        model = NHITS(**model_kwargs)
        nf = NeuralForecast(models=[model], freq=freq)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nf.fit(df=long_df, verbose=False)

        median_col, interval_cols = self._resolve_output_columns(nf, levels)

        # In-sample fitted values. The first `input_size` observations have no
        # complete lookback window, so they carry no honest fitted value and are
        # left as NaN rather than being filled from a zero-padded window.
        fitted = np.full(n_obs, np.nan)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                insample = nf.predict_insample(step_size=horizon)
        except Exception:  # pragma: no cover - library-version dependent
            insample = None
        if insample is not None and len(insample) > 0:
            insample = insample.drop_duplicates(subset="ds", keep="last")
            mapped = (
                pd.DataFrame({"ds": pd.to_datetime(long_df["ds"])})
                .merge(
                    insample[["ds", median_col]].assign(ds=pd.to_datetime(insample["ds"])),
                    on="ds",
                    how="left",
                )[median_col]
                .to_numpy(dtype=float)
            )
            fitted = mapped
        if input_size > 0:
            fitted[:input_size] = np.nan

        residuals = y_train - fitted

        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }

        fit_data = {
            "model": nf,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "y_train": y_train,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "horizon": horizon,
            "input_size": input_size,
            "levels": levels,
            "freq": freq,
            "max_steps": int(args.get("max_steps", 200)),
            "learn_rate": float(args.get("learn_rate", 1e-3)),
            "scaler_type": args.get("scaler_type", "standard"),
            "n_pool_kernel_size": model_kwargs.get("n_pool_kernel_size"),
            "n_freq_downsample": model_kwargs.get("n_freq_downsample"),
            "median_col": median_col,
            "interval_cols": interval_cols,
            "n_parameters": int(sum(p.numel() for p in model.parameters())),
            "warmup": input_size,
        }

        return fit_data, blueprint

    @staticmethod
    def _resolve_output_columns(nf, levels: List[int]):
        """Work out the prediction column names ``neuralforecast`` will emit.

        ``MQLoss(level=[...])`` names its outputs ``<alias>-median`` and
        ``<alias>-lo-<level>`` / ``<alias>-hi-<level>``.
        """
        alias = nf.models[0].alias or type(nf.models[0]).__name__
        interval_cols = {
            int(level): (f"{alias}-lo-{level}", f"{alias}-hi-{level}") for level in levels
        }
        return f"{alias}-median", interval_cols

    # -------------------------------------------------- unsupported std path

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError(
            "neural_forecast_reg uses the raw time series path (fit_raw); the "
            "mold/forge path cannot preserve the date ordering the network's "
            "lookback windows are carved from."
        )

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError(
            "neural_forecast_reg uses the raw time series path (predict_raw); the "
            "mold/forge path cannot preserve the date ordering the network's "
            "lookback windows are carved from."
        )

    # -------------------------------------------------------------- predict

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        fit_data = fit.fit_data
        nf = fit_data["model"]
        date_col = fit_data["date_col"]
        horizon = fit_data["horizon"]

        if date_col == "__index__":
            new_data = new_data.sort_index()
            requested_dates = new_data.index.values
        else:
            if date_col not in new_data.columns:
                raise ValueError(
                    f"new_data is missing the date column '{date_col}' used during training"
                )
            new_data = new_data.sort_values(date_col).reset_index(drop=True)
            requested_dates = new_data[date_col].values

        in_sample_mu, out_of_sample_mask = self._split_in_out(
            requested_dates, fit_data["dates"], fit_data["fitted"]
        )
        oos_positions = np.flatnonzero(out_of_sample_mask)

        want_interval = type == "conf_int"
        level = None
        if want_interval:
            if alpha is None:
                a = 0.05
            elif isinstance(alpha, (list, tuple)):
                a = float(alpha[0])
            else:
                a = float(alpha)
            if not (0.0 < a < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {a}")
            level = int(round(100.0 * (1.0 - a)))
            if level not in fit_data["interval_cols"]:
                raise ValueError(
                    f"neural_forecast_reg was trained to emit interval levels "
                    f"{sorted(fit_data['interval_cols'])}, so alpha={a} (level {level}) "
                    f"is not available. Quantile-loss intervals cannot be produced for a "
                    f"level the network was never trained on -- refit with "
                    f"neural_forecast_reg(levels=[..., {level}, ...])."
                )

        mu = np.asarray(in_sample_mu, dtype=float).copy()
        lower = np.full(len(mu), np.nan)
        upper = np.full(len(mu), np.nan)

        if len(oos_positions) > 0:
            needed = int(oos_positions.max()) + 1 - int(oos_positions.min())
            if needed > horizon:
                raise ValueError(
                    f"neural_forecast_reg was built for horizon={horizon}, but {needed} "
                    f"out-of-sample steps were requested. The horizon is structural for a "
                    f"window-to-window neural forecaster -- refit with "
                    f"neural_forecast_reg(horizon={needed})."
                )
            start = int(oos_positions.min())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast = nf.predict()
            fc_mean = forecast[fit_data["median_col"]].to_numpy(dtype=float)
            mu[oos_positions] = fc_mean[oos_positions - start]
            if want_interval:
                lo_col, hi_col = fit_data["interval_cols"][level]
                lower[oos_positions] = forecast[lo_col].to_numpy(dtype=float)[oos_positions - start]
                upper[oos_positions] = forecast[hi_col].to_numpy(dtype=float)[oos_positions - start]

        result = pd.DataFrame({".pred": mu})

        if want_interval:
            in_positions = np.flatnonzero(~out_of_sample_mask)
            if len(in_positions) > 0:
                # In-sample rows are reconstructions, not forecasts, and carry no
                # forecast distribution of their own; use the fitted residual scale
                # at the same interval level.
                from scipy.stats import norm

                z = float(norm.ppf(1.0 - (1.0 - level / 100.0) / 2.0))  # type: ignore[operator]
                sigma = float(np.nanstd(fit_data["residuals"]))
                lower[in_positions] = mu[in_positions] - z * sigma
                upper[in_positions] = mu[in_positions] + z * sigma
            result[".pred_lower"] = lower
            result[".pred_upper"] = upper

        return result

    # ------------------------------------------------------------- outputs

    def extract_outputs(self, fit: ModelFit) -> tuple:
        """Three-DataFrame output.

        ``coefficients`` is **deliberately sparse**. N-HiTS is a neural network
        with on the order of a million weights and no identified, interpretable
        per-predictor coefficients; there is no honest ``estimate`` /
        ``std_error`` / confidence interval to report for it. Rather than
        fabricating coefficient-like numbers (permutation importances, first-
        layer weights, gradient attributions) and presenting them in a table
        whose other rows -- for ``linear_reg``, ``arima_reg``, ``adam_reg`` --
        mean "maximum-likelihood parameter estimate", this engine reports one
        row per **hyperparameter of record**: ``input_size``, ``max_steps`` and
        the per-stack ``n_pool_kernel_size``. ``estimate`` carries the value;
        ``std_error``, ``lower_ci`` and ``upper_ci`` are NaN by construction,
        because a hyperparameter has no sampling distribution.

        For variable-importance style answers use
        ``fit.sensitivity(method='pfi')`` or ``method='pdp'`` instead.

        The first ``input_size`` training observations have no complete lookback
        window, so their fitted values (and residuals) are NaN; ``stats`` are
        computed over the remaining rows with NaN-aware reductions.
        """
        fit_data = fit.fit_data
        y_train = fit_data["y_train"]
        fitted = fit_data["fitted"]
        residuals = fit_data["residuals"]
        dates = fit_data["dates"]

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else fit.spec.engine

        outputs = self._build_outputs_df(
            dates,
            y_train,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        test_residuals = test_actuals = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            date_col = fit_data.get("date_col")

            test_actuals = test_data[outcome_col].to_numpy(dtype=float)
            test_predictions = test_preds[".pred"].to_numpy(dtype=float)
            test_residuals = test_actuals - test_predictions
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))

            outputs = pd.concat(
                [
                    outputs,
                    self._build_outputs_df(
                        test_dates,
                        test_actuals,
                        test_predictions,
                        test_residuals,
                        split="test",
                        model_name=model_name,
                        model_group_name=model_group_name,
                    ),
                ],
                ignore_index=True,
            )

        coefficients = self._build_sparse_coefficients(fit, fit_data)

        finite = np.isfinite(residuals)
        rmse = float(np.sqrt(np.nanmean(residuals[finite] ** 2))) if finite.any() else float("nan")
        mae = float(np.nanmean(np.abs(residuals[finite]))) if finite.any() else float("nan")
        y_var = float(np.var(y_train[finite])) if finite.any() else 0.0
        r_squared = float(1 - np.var(residuals[finite]) / y_var) if y_var > 0 else float("nan")

        metrics: Dict[str, float] = {
            "rmse": rmse,
            "mae": mae,
            "r_squared": r_squared,
            "n_parameters": float(fit_data["n_parameters"]),
            "input_size": float(fit_data["input_size"]),
            "horizon": float(fit_data["horizon"]),
            "max_steps": float(fit_data["max_steps"]),
            "n_fitted_obs": float(int(finite.sum())),
        }

        stats = self._build_stats_df(
            metrics,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        if test_residuals is not None:
            test_var = float(np.var(test_actuals))  # type: ignore[arg-type]
            stats = pd.concat(
                [
                    stats,
                    self._build_stats_df(
                        {
                            "rmse": float(np.sqrt(np.nanmean(test_residuals**2))),
                            "mae": float(np.nanmean(np.abs(test_residuals))),
                            "r_squared": (
                                float(1 - np.nanvar(test_residuals) / test_var)
                                if test_var > 0
                                else float("nan")
                            ),
                        },
                        split="test",
                        model_name=model_name,
                        model_group_name=model_group_name,
                    ),
                ],
                ignore_index=True,
            )

        return outputs, coefficients, stats

    @staticmethod
    def _build_sparse_coefficients(fit: ModelFit, fit_data: Dict[str, Any]) -> pd.DataFrame:
        """One row per hyperparameter of record; no fabricated coefficients."""
        rows = []

        def _add(term: str, value: float) -> None:
            rows.append(
                {
                    "term": term,
                    "estimate": float(value),
                    "std_error": float("nan"),
                    "lower_ci": float("nan"),
                    "upper_ci": float("nan"),
                    "component": "hyperparameter",
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )

        _add("input_size", fit_data["input_size"])
        _add("max_steps", fit_data["max_steps"])

        pool = fit_data.get("n_pool_kernel_size")
        if pool is None:
            # Not user-specified: report the values the network actually used.
            try:
                pool = list(fit_data["model"].models[0].hparams["n_pool_kernel_size"])
            except Exception:  # pragma: no cover - library-version dependent
                pool = None
        if pool is not None:
            for i, value in enumerate(pool):
                _add(f"n_pool_kernel_size[{i}]", value)

        return pd.DataFrame(
            rows,
            columns=[
                "term",
                "estimate",
                "std_error",
                "lower_ci",
                "upper_ci",
                "component",
                "model",
                "model_group_name",
                "group",
            ],
        )
