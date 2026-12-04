"""Signals jobs: per-forecast-date fair values, divergence panel, assessment, backtest.

Fair values are point-in-time. For each forecast date the model is refit on the
rows published by that date and predicts from the driver forecasts issued on
it, and ``data_vintage`` is the latest publication date among the rows passed to
``fit()`` and ``predict()``.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from py_signals.analysis.bayesian import collect_convergence_trials
from py_signals.assessment.reporting import create_signal_report
from py_signals.tidymodels import (
    convergence_hit_rate,
    signal_ic,
    signals_from_workflow,
    vintaged_forecast_from_predictions,
)
from services.signals_serializer import SIGNAL_LABEL

FAIR_VALUE_MODELS = ("linear_reg", "rand_forest")
FIGURE_KINDS = (
    "divergence_heatmap",
    "coverage_heatmap",
    "divergence_timeseries",
    "divergence_distribution",
)
MIN_FORECAST_DATES = 6


@dataclass
class SignalsDataset:
    """Three registered tables and the column roles needed to use them."""

    fundamentals: pd.DataFrame  # long vintage table
    forwards: pd.DataFrame  # observation_date, target_period, forward_value
    settlements: pd.DataFrame  # settlement_period, settlement_value
    target: str
    drivers: List[str]
    product_type: str = "outright"


_FUNDAMENTAL_COLUMNS = {"as_of_date", "date", "variable", "value", "value_type", "publication_date"}
_FORWARD_COLUMNS = {"observation_date", "target_period", "forward_value"}
_SETTLEMENT_COLUMNS = {"settlement_period", "settlement_value"}


def _need(df: pd.DataFrame, columns: set, label: str) -> None:
    missing = sorted(columns - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def build_dataset(
    fundamentals: pd.DataFrame,
    forwards: pd.DataFrame,
    settlements: pd.DataFrame,
    target: str,
    drivers: List[str],
    product_type: str = "outright",
) -> SignalsDataset:
    _need(fundamentals, _FUNDAMENTAL_COLUMNS, "fundamentals")
    _need(forwards, _FORWARD_COLUMNS, "forwards")
    _need(settlements, _SETTLEMENT_COLUMNS, "settlements")
    if not drivers:
        raise ValueError("choose at least one driver variable")
    if target in drivers:
        raise ValueError("the target cannot also be a driver")
    known = set(fundamentals["variable"].unique())
    unknown = sorted(({target} | set(drivers)) - known)
    if unknown:
        raise ValueError(f"variables not found in fundamentals: {unknown}")
    f = fundamentals.copy()
    for col in ("as_of_date", "date", "publication_date"):
        f[col] = pd.to_datetime(f[col])
    w = forwards.copy()
    w["observation_date"] = pd.to_datetime(w["observation_date"])
    w["target_period"] = w["target_period"].astype(str)
    s = settlements.copy()
    s["settlement_period"] = s["settlement_period"].astype(str)
    return SignalsDataset(f, w, s, target, list(drivers), product_type)


def list_vintages(ds: SignalsDataset) -> List[pd.Timestamp]:
    """Forecast dates that have both driver forecasts and a forward curve."""
    fc = ds.fundamentals
    have_fc = set(fc[fc.value_type == "fundamental_forecast"].as_of_date.unique())
    have_fwd = set(ds.forwards.observation_date.unique())
    return sorted(have_fc & have_fwd)


def _vintage_frames(ds: SignalsDataset, vintage: pd.Timestamp) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cols = [ds.target] + ds.drivers
    vt = ds.fundamentals[ds.fundamentals.as_of_date == vintage]
    act = vt[(vt.value_type == "vintage_actual") & vt.variable.isin(cols)]
    values = act.pivot_table(index="date", columns="variable", values="value", aggfunc="first")
    values = values.reindex(columns=cols).dropna()
    pub = act.pivot_table(index="date", columns="variable", values="publication_date", aggfunc="first")
    fit = values.assign(publication_date=pub.loc[values.index, cols].max(axis=1)).reset_index()
    fc = vt[(vt.value_type == "fundamental_forecast") & vt.variable.isin(ds.drivers)]
    pred = fc.pivot_table(index="date", columns="variable", values="value", aggfunc="first")
    pred = pred.reindex(columns=ds.drivers).dropna()
    # Driver forecasts are issued on the forecast date and carry no publication date.
    pred = pred.assign(publication_date=vintage).reset_index()
    return fit, pred


def _workflow(ds: SignalsDataset, model: str):
    from py_parsnip import linear_reg, rand_forest
    from py_workflows import workflow

    if model not in FAIR_VALUE_MODELS:
        raise ValueError(f"model must be one of {FAIR_VALUE_MODELS}")
    spec = linear_reg() if model == "linear_reg" else rand_forest(trees=100).set_mode("regression")
    return workflow().add_formula(f"{ds.target} ~ {' + '.join(ds.drivers)}").add_model(spec)


def _signals(ds: SignalsDataset, vintages: List[pd.Timestamp], model: str,
             fit_at: Optional[pd.Timestamp] = None, assess: bool = True):
    """Point-in-time refit, align, assess and score through ``signals_from_workflow``."""
    return signals_from_workflow(
        _workflow(ds, model),
        vintages,
        lambda v: _vintage_frames(ds, v),
        ds.forwards,
        ds.settlements,
        predictors=ds.drivers,
        outcome=ds.target,
        product_type=ds.product_type,
        fit_at=fit_at,
        restrict_forwards=True,
        assess=assess,
    )


def _check_vintages(ds: SignalsDataset, vintages: List[str]) -> List[pd.Timestamp]:
    chosen = sorted(pd.Timestamp(v) for v in vintages)
    allowed = set(list_vintages(ds))
    bad = [f"{v:%Y-%m-%d}" for v in chosen if v not in allowed]
    if bad:
        raise ValueError(f"no driver forecasts and forward curve for forecast dates: {bad[:5]}")
    if len(chosen) < MIN_FORECAST_DATES:
        raise ValueError(f"need at least {MIN_FORECAST_DATES} forecast dates, got {len(chosen)}")
    return chosen


def validate_run(ds: SignalsDataset, vintages: List[str], model: str,
                 n_folds: Optional[int] = None) -> List[pd.Timestamp]:
    """Synchronous request checks, so bad input is a 4xx instead of a failed job.

    Raises ``ValueError`` for a bad model, unparseable or unavailable forecast dates, too few
    dates or folds, and ``VintageIntegrityError`` (via the library adapter, the single source
    of truth) when any input row was published after its forecast date.
    """
    if model not in FAIR_VALUE_MODELS:
        raise ValueError(f"model must be one of {FAIR_VALUE_MODELS}")
    try:
        parsed = [pd.Timestamp(v) for v in vintages]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"forecast_dates must be ISO dates: {exc}")
    chosen = _check_vintages(ds, [f"{v:%Y-%m-%d}" for v in parsed])
    if n_folds is not None and (n_folds < 2 or len(chosen) // n_folds < 3):
        raise ValueError("n_folds must be >= 2 with at least 3 forecast dates per fold")
    per_vintage = {}
    for v in chosen:
        fit_frame, pred_frame = _vintage_frames(ds, v)
        per_vintage[v] = (fit_frame, pred_frame, np.zeros(len(pred_frame)))
    vintaged_forecast_from_predictions(per_vintage, product_type=ds.product_type)
    return chosen


def _metric_record(row) -> Dict[str, Any]:
    """JSON-ready metric row with ``defined``, true when the value is a finite number.

    ``n`` counts the cohorts scored. A value that is NaN while ``n`` is positive is an
    undefined statistic (for example a constant divergence), not missing data, so the
    UI can say ``undefined`` instead of showing a blank.
    """
    value = row["value"]
    defined = bool(value is not None and np.isfinite(value))
    record = {
        "metric": row["metric"],
        "value": float(value) if defined else float("nan"),
        "n": int(row["n"]),
        "defined": defined,
    }
    if "horizon" in row and row["horizon"] is not None:
        record["horizon"] = int(row["horizon"])
    return record


_REPORT_RECOMMENDATION_PREFIX = "Signal recommendation:"


def _key_findings(findings: List[str], assessment: Dict[str, Any], target_period: str) -> List[str]:
    """The report's findings, with its recommendation line restated from ``assessment``.

    ``create_signal_report`` assesses the nearest-horizon cohort of the latest forecast date
    (the month that is settling), while the job shows the assessment of the month after it.
    Left as it is, the finding would state a recommendation and confidence for a different
    period than the summary above it.
    """
    line = (f"Signal recommendation for {target_period}: "
            f"{str(assessment['recommendation']).upper().replace('_', ' ')} "
            f"(confidence: {assessment['confidence']})")
    return [line if f.startswith(_REPORT_RECOMMENDATION_PREFIX) else f for f in findings]


def run_signals(ds: SignalsDataset, vintages: List[str], model: str) -> Tuple[Any, Dict[str, Any]]:
    """Fair values, divergence panel and the assessment of the month after the latest forecast date."""
    vs = _check_vintages(ds, vintages)
    result = _signals(ds, vs, model)
    panel, assessment, metrics = result.panel, result.assessment, result.metrics
    # SignalsMetricRow (frontend/src/api/signals.ts) has no ``group`` field. A dashboard
    # dataset is one series, so the metric frame has a single group: drop that column.
    if "group" in metrics.columns and metrics["group"].nunique() <= 1:
        metrics = metrics.drop(columns="group")
    metrics = metrics.assign(defined=np.isfinite(metrics["value"].astype(float)).astype(bool))
    pdf = panel.to_dataframe()
    complete = panel.as_cohorts().filter_complete()
    latest = pdf[pdf.observation_date == pdf.observation_date.max()]
    target_period = latest[latest.relative_horizon == 1].target_period.iloc[0]
    report = create_signal_report(panel)
    assessed = assessment.to_dict()
    trials = sum(
        t.success is not None
        for h in range(1, 6)
        for t in collect_convergence_trials(complete, h, 0.5)
    )
    keep = ["observation_date", "target_period", "relative_horizon", "fundamental_value",
            "forward_value", "divergence", "data_vintage"]
    return panel, {
        "label": SIGNAL_LABEL,
        "model": model,
        "n_forecast_dates": len(vs),
        "n_rows": len(pdf),
        "n_complete_cohorts": len(list(complete)),
        "uncensored_trials": int(trials),
        "assessed_period": target_period,
        "assessment": {**assessed, "key_factors": assessment.key_factors,
                       "warnings": assessment.warnings},
        "overall_verdict": report.overall_verdict,
        "key_findings": _key_findings(report.key_findings, assessed, target_period),
        "metrics": metrics,
        "panel": pdf[[c for c in keep if c in pdf.columns]],
    }


def split_folds(vs: List[pd.Timestamp], n_folds: int) -> List[List[pd.Timestamp]]:
    """Contiguous folds of ``len // n_folds`` dates; the last absorbs the remainder."""
    size = len(vs) // n_folds
    return [vs[i * size:(i + 1) * size if i < n_folds - 1 else len(vs)] for i in range(n_folds)]


def run_backtest(ds: SignalsDataset, vintages: List[str], model: str,
                 n_folds: int) -> Tuple[None, Dict[str, Any]]:
    vs = _check_vintages(ds, vintages)
    if n_folds < 2 or len(vs) // n_folds < 3:
        raise ValueError("n_folds must be >= 2 with at least 3 forecast dates per fold")
    out: List[Dict[str, Any]] = []
    for i, fold in enumerate(split_folds(vs, n_folds)):
        origin = fold[0]
        # One refit per fold, at the fold origin; later dates reuse it on their own driver forecasts.
        panel = _signals(ds, fold, model, fit_at=origin, assess=False).panel
        # pooled=True: score every group's cohorts together, not just the first group.
        for frame in (convergence_hit_rate(panel, pooled=True), signal_ic(panel, pooled=True)):
            metric = frame.loc[frame["group"] == "(pooled)"].iloc[0]
            rec = _metric_record(metric)
            out.append({"fold": i + 1, "origin": origin, "metric": rec["metric"],
                        "value": rec["value"], "n": rec["n"], "defined": rec["defined"]})
    return None, {"label": SIGNAL_LABEL, "model": model, "n_folds": n_folds, "per_fold": out}


def make_figure(panel, kind: str):
    from py_signals.visualization.distribution import plot_divergence_distribution
    from py_signals.visualization.heatmaps import plot_coverage_heatmap, plot_divergence_heatmap
    from py_signals.visualization.timeseries import plot_divergence_timeseries

    plots: Dict[str, Callable] = {
        "divergence_heatmap": plot_divergence_heatmap,
        "coverage_heatmap": plot_coverage_heatmap,
        "divergence_timeseries": plot_divergence_timeseries,
        "divergence_distribution": plot_divergence_distribution,
    }
    if kind not in plots:
        raise KeyError(kind)
    # Always per call: set_config() is a process-global singleton.
    return plots[kind](panel, backend="plotly")
