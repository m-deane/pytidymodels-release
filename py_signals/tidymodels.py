"""Bridge between py-tidymodels workflows and py_signals.

Builds point-in-time fair values from a workflow refit at each forecast date,
and scores the resulting divergence panel with yardstick-shaped metrics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from py_signals.analysis.inference import (
    block_bootstrap_ci,
    block_bootstrap_pvalue,
    effective_sample_size,
)
from py_signals.assessment.signal_assessor import AssessmentResult, assess_signal
from py_signals.core.alignment import align
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import VintageIntegrityError
from py_signals.utils.horizon import parse_period, period_ordinal
from py_yardstick import register_metric_direction

__all__ = [
    "SignalResult",
    "SignalResultSet",
    "convergence_hit_rate",
    "entry_exit_pairs",
    "signal_ic",
    "signals_from_workflow",
    "signals_from_workflow_set",
    "vintaged_forecast_from_backtest",
    "vintaged_forecast_from_predictions",
]

# Both metrics improve as they grow, so ranking must treat them as maximise.
register_metric_direction("signal_ic", "maximize")
register_metric_direction("convergence_hit_rate", "maximize")


def _check_point_in_time(
    forecast_date: pd.Timestamp,
    fit_frame: pd.DataFrame,
    pred_frame: pd.DataFrame,
    pub_col: str,
) -> pd.Timestamp:
    """Return the ``data_vintage`` for one forecast date, or raise if it cannot be verified.

    Raises :class:`VintageIntegrityError` when a frame has no rows, no publication
    column, a missing publication date, or a row published after ``forecast_date``.
    """
    stamps = []
    for label, frame in (("fit", fit_frame), ("predict", pred_frame)):
        if pub_col not in frame.columns:
            raise VintageIntegrityError(
                f"Unknown publication date: {label} frame has no column '{pub_col}' "
                f"for forecast date {forecast_date:%Y-%m-%d}; point-in-time use "
                "cannot be verified",
                violations=[
                    {
                        "forecast_date": forecast_date,
                        "column": pub_col,
                        "frame": label,
                        "published": pd.NaT,
                    }
                ],
            )
        pub = pd.to_datetime(frame[pub_col])
        if len(pub) == 0 or pub.isna().any():
            raise VintageIntegrityError(
                f"Unknown publication date: {label} frame column '{pub_col}' has "
                f"{int(pub.isna().sum()) if len(pub) else 0} missing value(s) "
                f"(or no rows) for forecast date {forecast_date:%Y-%m-%d}; "
                "point-in-time use cannot be verified",
                violations=[
                    {
                        "forecast_date": forecast_date,
                        "column": pub_col,
                        "frame": label,
                        "published": pd.NaT,
                    }
                ],
            )
        latest = pd.Timestamp(pub.max())
        if latest > forecast_date:
            raise VintageIntegrityError(
                f"Look-ahead: {label} frame column '{pub_col}' has rows published "
                f"{latest:%Y-%m-%d}, after forecast date {forecast_date:%Y-%m-%d}",
                violations=[
                    {
                        "forecast_date": forecast_date,
                        "column": pub_col,
                        "frame": label,
                        "published": latest,
                    }
                ],
            )
        stamps.append(latest)
    return max(stamps)


_PERIOD_FORMS = (
    "'YYYY-MM', 'MMM-YY', 'YYYYMM', 'YYYYMmm', 'YYYYQn', or the pandas period "
    "aliases 'M' (monthly, YYYY-MM) and 'Q' (quarterly, YYYYQn)"
)


def _period_formatter(target_period_format: str) -> Callable[[pd.Timestamp], str]:
    """Return ``date -> target_period string`` for a ``target_period_format``.

    A value containing ``%`` is a strftime format; any other value must be the pandas
    period alias ``"M"`` (``YYYY-MM``) or ``"Q"`` (``YYYYQn``). Every string the
    formatter produces is checked with ``parse_period`` before it is returned, so a
    format the library cannot read fails here and not later inside ``align()``.
    """
    if not isinstance(target_period_format, str) or not target_period_format:
        raise ValueError(
            f"target_period_format must be a non-empty string; supported forms: {_PERIOD_FORMS}"
        )
    if "%" in target_period_format:

        def fmt(d: pd.Timestamp) -> str:
            return pd.Timestamp(d).strftime(target_period_format)

    elif target_period_format in ("M", "Q"):

        def fmt(d: pd.Timestamp) -> str:
            return str(pd.Period(pd.Timestamp(d), target_period_format))

    else:
        raise ValueError(
            f"unsupported target_period_format {target_period_format!r}; "
            f"supported forms: {_PERIOD_FORMS}"
        )

    def checked(d: pd.Timestamp) -> str:
        label = fmt(d)
        try:
            parse_period(label)
        except ValueError as exc:
            raise ValueError(
                f"target_period_format {target_period_format!r} produced {label!r}, "
                f"which py_signals cannot parse; supported forms: {_PERIOD_FORMS}"
            ) from exc
        return label

    return checked


def vintaged_forecast_from_predictions(
    per_vintage: Dict[pd.Timestamp, Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]],
    *,
    date_col: str = "date",
    pub_col: str = "publication_date",
    product_type: str = "spread",
    target_period_format: str = "%Y-%m",
    group_col: str | None = None,
) -> VintagedForecast:
    """Build a VintagedForecast from per-forecast-date (fit_frame, predict_frame, predictions).

    ``data_vintage`` is the latest publication date among the rows actually passed
    to ``fit()`` and ``predict()``. Any input row published after its forecast date
    raises :class:`VintageIntegrityError`.

    Parameters
    ----------
    per_vintage : dict
        ``{forecast_date: (fit_frame, predict_frame, predictions)}``.
    date_col, pub_col : str
        Target-date and publication-date columns of the frames.
    product_type : str, default "spread"
        Product type of the forecast.
    target_period_format : str, default "%Y-%m"
        How each prediction date becomes a ``target_period`` string. A value
        containing ``%`` is a strftime format (``"%Y-%m"``, ``"%YM%m"``,
        ``"%b-%y"``). Otherwise it is a pandas period alias: ``"M"`` gives
        ``YYYY-MM`` and ``"Q"`` gives ``YYYYQn``, a quarterly product whose
        ``relative_horizon`` :func:`align` counts in quarters. Every formatted
        period must be readable by ``parse_period`` (``YYYY-MM``, ``MMM-YY``,
        ``YYYYMM``, ``YYYYMmm``, ``YYYYQn``); any other alias (``"W"``, ``"D"``,
        ``"Y"``) raises ``ValueError``. Two predictions for one forecast date
        (and group) that map to the same period also raise ``ValueError``: a
        coarser format does not aggregate.
    group_col : str, optional
        Column of each predict frame naming the series (hub, region, product) a row
        belongs to. Each prediction is tagged with its row's value, stored as the
        ``group`` column of the result.
    """
    to_period = _period_formatter(target_period_format)
    rows: List[dict] = []
    for forecast_date, (fit_frame, pred_frame, preds) in per_vintage.items():
        forecast_date = pd.Timestamp(forecast_date)
        stamp = _check_point_in_time(forecast_date, fit_frame, pred_frame, pub_col)
        preds = np.asarray(preds, dtype=float).ravel()
        if len(pred_frame) != len(preds):
            raise ValueError(
                f"forecast date {forecast_date:%Y-%m-%d}: {len(preds)} predictions for "
                f"{len(pred_frame)} predict-frame rows"
            )
        if group_col is not None and group_col not in pred_frame.columns:
            raise ValueError(
                f"forecast date {forecast_date:%Y-%m-%d}: predict frame has no "
                f"group_col column '{group_col}'"
            )
        groups = (
            pred_frame[group_col].to_numpy()
            if group_col is not None
            else [None] * len(preds)
        )
        seen = set()
        for d, g, yhat in zip(pd.to_datetime(pred_frame[date_col]), groups, preds):
            period = to_period(d)
            if (g, period) in seen:
                raise ValueError(
                    f"Duplicate rows: forecast date {forecast_date:%Y-%m-%d} has more than one "
                    f"prediction for target period {period!r}"
                    + (f" for group {g!r}" if group_col is not None else "")
                    + f" under target_period_format={target_period_format!r}; use a finer "
                    "format or one prediction per period"
                )
            seen.add((g, period))
            row = {
                "observation_date": forecast_date,
                "target_period": period,
                "fundamental_value": float(yhat),
                "data_vintage": stamp,
            }
            if group_col is not None:
                row["group"] = g
            rows.append(row)
    return VintagedForecast.from_long_dataframe(
        pd.DataFrame(rows),
        observation_date="observation_date",
        target_period="target_period",
        value_col="fundamental_value",
        data_vintage="data_vintage",
        validate=True,
        product_type=product_type,
        group_col="group" if group_col is not None else None,
    )


def vintaged_forecast_from_backtest(
    results,
    *,
    wflow_id: Optional[str] = None,
    product_type: str = "spread",
    target_period_format: str = "%Y-%m",
) -> VintagedForecast:
    """Build a VintagedForecast from a point-in-time backtest's predictions.

    ``results`` is a ``BacktestResults`` (duck-typed: ``collect_predictions()`` and
    ``date_col`` are all that is read). Per row, ``vintage_date`` becomes
    ``observation_date`` and ``data_vintage``, the date column becomes
    ``target_period`` (by default its month) and ``.pred`` becomes the forecast value
    (``value`` in ``to_dataframe()``). ``data_vintage``
    is the vintage date: the latest publication date the fold's model could have seen.

    ``wflow_id`` selects one workflow; it is required when ``results`` holds several.
    A vintage contributes one target month per assessed observation, so M+3 signals
    need a backtest with ``assess >= 4``.

    ``target_period_format`` is a strftime format (it contains ``%``) or the pandas
    period alias ``'M'`` (``YYYY-MM``) or ``'Q'`` (``YYYYQn``); see
    :func:`vintaged_forecast_from_predictions`.
    """
    to_period = _period_formatter(target_period_format)
    preds = results.collect_predictions()
    date_col = results.date_col
    available = list(pd.unique(preds["wflow_id"]))
    if wflow_id is None:
        if len(available) != 1:
            raise ValueError(
                f"results holds {len(available)} workflows; pass wflow_id= one of {available}"
            )
        wflow_id = available[0]
    elif wflow_id not in available:
        raise ValueError(f"unknown wflow_id {wflow_id!r}; available: {available}")
    sub = preds[preds["wflow_id"] == wflow_id]
    vintage = pd.to_datetime(sub["vintage_date"])
    dates = pd.to_datetime(sub[date_col])
    labels = {d: to_period(d) for d in dates.unique()}
    frame = pd.DataFrame(
        {
            "observation_date": vintage.to_numpy(),
            "target_period": dates.map(labels).to_numpy(),
            "fundamental_value": sub[".pred"].astype(float).to_numpy(),
            "data_vintage": vintage.to_numpy(),
        }
    )
    return VintagedForecast.from_long_dataframe(
        frame,
        observation_date="observation_date",
        target_period="target_period",
        value_col="fundamental_value",
        data_vintage="data_vintage",
        validate=True,
        product_type=product_type,
    )


def _period_sort_key(period: str) -> float:
    """Chronological key of a target period; unparsable periods sort last."""
    try:
        return float(period_ordinal(str(period))[1])
    except ValueError:
        return float("inf")


def _group_entry_exit(df: pd.DataFrame, horizon: int):
    """(divergence, move) for one group's observation frame, one pair per target period.

    Both series are indexed by ``target_period`` in chronological order.
    """
    df = df.sort_values("observation_date", kind="stable")
    entry = df[df.relative_horizon == horizon].drop_duplicates(
        "target_period", keep="first"
    )
    exit_ = df[df.relative_horizon == 0].drop_duplicates("target_period", keep="last")
    entry = entry.set_index("target_period")
    exit_ = exit_.set_index("target_period")
    common = entry.index.intersection(exit_.index)
    common = common[np.argsort([_period_sort_key(p) for p in common], kind="stable")]
    move = exit_.loc[common, "forward_value"] - entry.loc[common, "forward_value"]
    div = entry.loc[common, "divergence"].astype(float)
    # Rows with an undefined divergence or move are not observations: drop them
    # so they are neither counted as misses nor inflate ``n``.
    ok = div.notna() & move.notna()
    return div[ok], move[ok], int(ok.sum())


def _entry_exit_by_group(panel: DivergencePanel, horizon: int) -> dict:
    """``{group: (div, move, n)}`` sorted by group.

    Cohorts are keyed on ``(group, target_period)``. A panel without a ``group``
    column is a single group named ``"all"`` (the ``analysis.trading`` convention).
    """
    df = panel.to_dataframe()
    if "group" not in df.columns:
        return {"all": _group_entry_exit(df, horizon)}
    out = {
        g: _group_entry_exit(sub, horizon) for g, sub in df.groupby("group", sort=True)
    }
    return out or {"all": _group_entry_exit(df, horizon)}


def _entry_exit(panel: DivergencePanel, horizon: int):
    """One (divergence, move) pair per ``(group, target_period)`` cohort.

    A target month can appear on many observation dates at the same horizon
    (weekly or daily forward curves). The entry is its earliest observation at
    ``horizon``; the exit is its latest observation at M+0. With one row per
    target and horizon (monthly data) this is that row. The result pools every
    group, so ``n`` counts every group's cohorts.
    """
    parts = list(_entry_exit_by_group(panel, horizon).values())
    div = pd.concat([p[0] for p in parts])
    move = pd.concat([p[1] for p in parts])
    return div, move, int(sum(p[2] for p in parts))


def entry_exit_pairs(panel: DivergencePanel, horizon: int = 1) -> pd.DataFrame:
    """The ``(divergence, move)`` pairs that :func:`signal_ic` scores, one row per cohort.

    A cohort is one ``(group, target_period)``. Its ``divergence`` is the divergence
    at its earliest observation at M+``horizon`` and ``move`` is the forward's change
    from that entry to its latest M+0 observation. Cohorts with an undefined
    divergence or move are left out, so ``len(entry_exit_pairs(panel, h))`` equals the
    summed ``n`` of ``signal_ic(panel, h)``.

    Parameters
    ----------
    panel : DivergencePanel
        Aligned panel. A panel without a ``group`` column is one group named
        ``"all"``.
    horizon : int, default 1
        Entry horizon (months, or quarters for a quarterly panel).

    Returns
    -------
    pandas.DataFrame
        Columns ``group, target_period, divergence, move``, sorted by group and then
        chronologically by target period.
    """
    frames = []
    for g, (div, move, _) in _entry_exit_by_group(panel, horizon).items():
        frames.append(
            pd.DataFrame(
                {
                    "group": g,
                    "target_period": div.index.to_numpy(),
                    "divergence": div.to_numpy(dtype=float),
                    "move": move.to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[
        ["group", "target_period", "divergence", "move"]
    ]


def _ic_row(div: pd.Series, move: pd.Series, n: int) -> tuple:
    if n > 2 and div.nunique() > 1 and move.nunique() > 1:
        value = float(
            pd.Series(div.values).corr(pd.Series(move.values), method="spearman")
        )
    else:
        value = np.nan
    return value, n


def _hit_row(div: pd.Series, move: pd.Series, n: int) -> tuple:
    valid = (div != 0) & (move != 0)
    div, move = div[valid], move[valid]
    n = int(valid.sum())
    value = float((np.sign(div) == np.sign(move)).mean()) if n else np.nan
    return value, n


def _spearman_stat(z: np.ndarray) -> float:
    return float(pd.Series(z[:, 0]).corr(pd.Series(z[:, 1]), method="spearman"))


def _mean_stat(z: np.ndarray) -> float:
    return float(np.mean(z))


def _ic_sample(div: pd.Series, move: pd.Series, n: int):
    """(sample, statistic, null) for the IC bootstrap; the sample is an ``(n, 2)`` array."""
    return (
        np.column_stack([div.to_numpy(float), move.to_numpy(float)]),
        _spearman_stat,
        0.0,
    )


def _hit_sample(div: pd.Series, move: pd.Series, n: int):
    """(sample, statistic, null) for the hit-rate bootstrap; the sample is the 0/1 hit vector."""
    valid = (div != 0) & (move != 0)
    hits = (np.sign(div[valid]) == np.sign(move[valid])).to_numpy(float)
    return hits, _mean_stat, 0.5


_INFERENCE_COLUMNS = ["p_value", "conf_low", "conf_high", "n_eff"]


def _inference_cells(
    sample_fn, div, move, n, value, horizon, alpha, n_resamples, seed
) -> dict:
    """Overlap-aware p-value, CI and effective n for one metric row (NaN when undefined)."""
    nan = {"p_value": np.nan, "conf_low": np.nan, "conf_high": np.nan, "n_eff": np.nan}
    if not np.isfinite(value) or n < 1:
        return nan
    sample, stat, null_value = sample_fn(div, move, n)
    block_length = max(1, int(horizon))
    p = block_bootstrap_pvalue(
        sample,
        stat,
        null_value=null_value,
        alternative="two-sided",
        n_resamples=n_resamples,
        block_length=block_length,
        rng=seed,
    )
    lo, hi = block_bootstrap_ci(
        sample,
        stat,
        alpha=alpha,
        n_resamples=n_resamples,
        block_length=block_length,
        rng=seed,
    )
    return {
        "p_value": float(p),
        "conf_low": float(lo),
        "conf_high": float(hi),
        "n_eff": float(effective_sample_size(len(sample), block_length)),
    }


def _metric_frame(
    panel,
    horizon: int,
    pooled: bool,
    name: str,
    row_fn,
    sample_fn=None,
    inference: bool = False,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    by_group = _entry_exit_by_group(panel, horizon)
    rows = []

    def add(group, div, move, n):
        value, n = row_fn(div, move, n)
        row = {
            "group": group,
            "metric": name,
            "value": value,
            "n": n,
            "horizon": horizon,
        }
        if inference:
            row.update(
                _inference_cells(
                    sample_fn, div, move, n, value, horizon, alpha, n_resamples, seed
                )
            )
        rows.append(row)

    for g, (div, move, n) in by_group.items():
        add(g, div, move, n)
    if pooled:
        parts = list(by_group.values())
        add(
            "(pooled)",
            pd.concat([p[0] for p in parts]),
            pd.concat([p[1] for p in parts]),
            int(sum(p[2] for p in parts)),
        )
    columns = ["group", "metric", "value", "n", "horizon"]
    return pd.DataFrame(
        rows, columns=columns + (_INFERENCE_COLUMNS if inference else [])
    )


def signal_ic(
    panel: DivergencePanel,
    horizon: int = 1,
    pooled: bool = False,
    *,
    inference: bool = False,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Spearman correlation between divergence at M+``horizon`` and the forward's later move to M+0.

    Positive values mean forwards moved toward the fair value. Each
    ``(group, target_period)`` cohort counts once, even when the panel has several
    observation dates per month. Rows with an undefined divergence or move are
    excluded. ``n`` is the number of cohorts used. The value is NaN, with ``n``
    unchanged, when ``n`` is 2 or less or when divergence or move is constant across
    the remaining rows (the rank correlation is undefined). A NaN value with a
    positive ``n`` therefore means "scored, but undefined", not "no data".

    Returns one row per group with columns ``group, metric, value, n, horizon``,
    sorted by group; each row applies the rules above inside its group. A panel
    without a ``group`` column is one group named ``"all"``. With ``pooled=True`` a
    final ``"(pooled)"`` row applies the same rules to every group's cohorts
    together, so its ``n`` is the sum of the per-group cohort counts.

    Parameters
    ----------
    panel : DivergencePanel
        Aligned panel with settlements.
    horizon : int, default 1
        Entry horizon.
    pooled : bool, default False
        Add the ``"(pooled)"`` row.
    inference : bool, default False
        Add the columns ``p_value, conf_low, conf_high, n_eff``. A cohort scored at
        M+h spans h months, so neighbouring cohorts share h-1 months of forward moves
        and the pairs overlap: they are serially dependent, and an i.i.d. Spearman
        p-value would be anti-conservative. The columns therefore come from the
        stationary block bootstrap in :mod:`py_signals.analysis.inference` with mean
        block length ``max(1, horizon)``, never from a naive Spearman test.
        ``p_value`` is the two-sided bootstrap p-value against an IC of 0
        (``block_bootstrap_pvalue``), ``conf_low`` / ``conf_high`` the percentile
        interval (``block_bootstrap_ci``), and ``n_eff`` the effective number of
        independent cohorts (``effective_sample_size``). The cohort pairs are taken
        in :func:`entry_exit_pairs` order, chronological within each group; the
        ``"(pooled)"`` row bootstraps the groups' pairs concatenated in group order.
        The columns are NaN wherever ``value`` is NaN.
    alpha : float, default 0.05
        Significance level of the interval (``1 - alpha`` coverage).
    n_resamples : int, default 2000
        Bootstrap resamples.
    seed : int, default 0
        Seed of the bootstrap generator, so repeated calls agree.
    """
    return _metric_frame(
        panel,
        horizon,
        pooled,
        "signal_ic",
        _ic_row,
        _ic_sample,
        inference,
        alpha,
        n_resamples,
        seed,
    )


def convergence_hit_rate(
    panel: DivergencePanel,
    horizon: int = 1,
    pooled: bool = False,
    *,
    inference: bool = False,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Share of complete cohorts whose forward moved in the direction of the divergence.

    Each ``(group, target_period)`` cohort counts once, even when the panel has
    several observation dates per month (earliest entry at ``horizon``, latest M+0
    exit).

    Only rows with a defined direction count: rows where the divergence or the
    move is NaN or exactly zero are excluded, and ``n`` is the number of rows
    used. When no row remains the value is NaN.

    Returns one row per group with columns ``group, metric, value, n, horizon``,
    sorted by group. A panel without a ``group`` column is one group named
    ``"all"``. With ``pooled=True`` a final ``"(pooled)"`` row scores every
    group's cohorts together (``n`` is the sum of the per-group counts).

    Parameters
    ----------
    panel : DivergencePanel
        Aligned panel with settlements.
    horizon : int, default 1
        Entry horizon.
    pooled : bool, default False
        Add the ``"(pooled)"`` row.
    inference : bool, default False
        Add the columns ``p_value, conf_low, conf_high, n_eff``. Cohorts scored at
        M+h overlap in time, so the hits are serially dependent and a binomial test
        against 0.5 would be anti-conservative. The columns come from the stationary
        block bootstrap in :mod:`py_signals.analysis.inference` with mean block
        length ``max(1, horizon)`` over the 0/1 hit indicator: ``p_value`` is the
        two-sided bootstrap p-value of the hit rate against 0.5, ``conf_low`` /
        ``conf_high`` the percentile interval of the hit rate, and ``n_eff`` the
        effective number of independent cohorts. The hits are taken in
        :func:`entry_exit_pairs` order and the ``"(pooled)"`` row concatenates the
        groups' hits in group order. The columns are NaN wherever ``value`` is NaN.
    alpha : float, default 0.05
        Significance level of the interval (``1 - alpha`` coverage).
    n_resamples : int, default 2000
        Bootstrap resamples.
    seed : int, default 0
        Seed of the bootstrap generator.
    """
    return _metric_frame(
        panel,
        horizon,
        pooled,
        "convergence_hit_rate",
        _hit_row,
        _hit_sample,
        inference,
        alpha,
        n_resamples,
        seed,
    )


@dataclass
class SignalResult:
    panel: DivergencePanel
    assessment: Optional[AssessmentResult]
    metrics: pd.DataFrame
    fits: Optional[dict] = None


@dataclass
class SignalResultSet:
    """Per-workflow :class:`SignalResult` objects from :func:`signals_from_workflow_set`.

    ``results`` maps ``wflow_id`` to its result, in the order of the workflow set.
    """

    results: Dict[str, SignalResult]

    def collect_metrics(self) -> pd.DataFrame:
        """Every workflow's metrics as one long frame.

        Columns ``wflow_id, group, metric, value, n, horizon``, followed by
        ``p_value, conf_low, conf_high, n_eff`` when the set was built with
        ``inference=True``. Rows keep the workflow-set order, then each workflow's
        own metric order.
        """
        frames = []
        for wid, res in self.results.items():
            frames.append(res.metrics.assign(wflow_id=wid))
        if not frames:
            return pd.DataFrame(
                columns=["wflow_id", "group", "metric", "value", "n", "horizon"]
            )
        out = pd.concat(frames, ignore_index=True)
        lead = ["wflow_id"]
        return out[lead + [c for c in out.columns if c not in lead]]


_FORWARD_COLUMN_KEYS = ("observation_date", "target_period", "value")
_SETTLEMENT_COLUMN_KEYS = ("settlement_period", "value")


def _resolve_column_map(
    given: Optional[dict], defaults: dict, label: str, group_col: Optional[str]
) -> dict:
    """Merge a user column map over ``defaults``; an unknown key raises ``ValueError``."""
    allowed = dict(defaults)
    if group_col is not None:
        allowed["group"] = group_col
    given = dict(given or {})
    unknown = sorted(set(given) - set(allowed))
    if unknown:
        raise ValueError(
            f"{label} has unknown key(s) {unknown}; allowed keys: {sorted(allowed)}"
            + ("" if group_col is not None else " ('group' needs group_col=)")
        )
    allowed.update(given)
    return allowed


def signals_from_workflow(
    wf,
    vintages: Iterable[pd.Timestamp],
    frames_for: Callable[[pd.Timestamp], Tuple[pd.DataFrame, pd.DataFrame]],
    forwards: pd.DataFrame,
    settlements: pd.DataFrame,
    *,
    predictors: list,
    outcome: str,
    target_period: str | None = None,
    product_type: str = "spread",
    fit_at: pd.Timestamp | None = None,
    restrict_forwards: bool = False,
    assess: bool = True,
    horizons: Iterable[int] = (1,),
    date_col: str = "date",
    pub_col: str = "publication_date",
    keep_fits: bool = False,
    forward_columns: dict | None = None,
    settlement_columns: dict | None = None,
    target_period_format: str = "%Y-%m",
    group_col: str | None = None,
    inference: bool = False,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> SignalResult:
    """Refit ``wf`` at each forecast date on point-in-time frames, then align, assess and score.

    ``wf`` is one fitted-on-demand workflow with ``fit()``. A ``WorkflowSet`` is
    refused with ``TypeError``: use :func:`signals_from_workflow_set`, which runs
    this function once per workflow.

    Optional extensions (defaults keep the original behaviour):

    - ``fit_at``: fit once on ``frames_for(fit_at)[0]`` and reuse that fit for every
      vintage, each predicting from its own predict frame.
    - ``restrict_forwards``: keep only forward-curve rows whose ``observation_date``
      is one of ``vintages``.
    - ``assess``: when False skip ``assess_signal`` and return ``assessment=None``.
    - ``horizons``: horizons scored by ``signal_ic`` and ``convergence_hit_rate``
      (default ``(1,)``); ``metrics`` has one pair of rows per horizon.
    - ``date_col`` / ``pub_col``: names of the target-month and publication-date
      columns in the predict (and fit) frames returned by ``frames_for``.
    - ``keep_fits``: when True, ``SignalResult.fits`` is ``{vintage: fitted workflow}`` in
      vintage order (with ``fit_at`` every vintage maps to the one shared fit); when False
      it is ``None``.
    - ``forward_columns``: names of the forward-curve columns, as
      ``{"observation_date": ..., "target_period": ..., "value": ...}`` (defaults
      ``observation_date``, ``target_period``, ``forward_value``) plus ``"group"``
      when ``group_col`` is set. ``settlement_columns``: the same for settlements,
      ``{"settlement_period": ..., "value": ...}`` (defaults ``settlement_period``,
      ``settlement_value``) plus ``"group"``. Omitted keys keep their defaults and an
      unknown key raises ``ValueError``. ``restrict_forwards`` reads the mapped
      observation-date column.
    - ``target_period_format``: how prediction dates become target periods. A
      strftime format (default ``"%Y-%m"``) or the pandas aliases ``'M'`` and
      ``'Q'``; with ``'Q'`` the forwards and settlements use ``YYYYQn`` periods and
      ``relative_horizon`` counts quarters. See
      :func:`vintaged_forecast_from_predictions`.
    - ``group_col``: name of a column of the predict frames, forwards and settlements
      that identifies the series (hub, region, product). The workflow is still fit
      once per vintage on all rows; each prediction is tagged with its row's group,
      the panel gains a ``group`` column and the metrics score per group. Forwards
      and settlements carry the same column unless the column maps rename it. Without
      it the data is one ungrouped series, exactly as before. ``group_col`` needs
      ``assess=False`` (checked before any refit, ``ValueError`` otherwise);
      assess each series with ``assess_signal(result.panel, tp, group=<name>)``.
    - ``inference`` / ``alpha`` / ``n_resamples`` / ``seed``: forwarded to
      :func:`signal_ic` and :func:`convergence_hit_rate`; ``inference=True`` adds
      the overlap-aware ``p_value, conf_low, conf_high, n_eff`` columns (block
      bootstrap, not a naive test).

    The look-ahead check runs on each pair of frames before that vintage is
    refit, so a leaky ``frames_for`` fails on its first bad vintage.
    """
    if not callable(getattr(wf, "fit", None)) and isinstance(
        getattr(wf, "workflows", None), Mapping
    ):
        raise TypeError(
            f"signals_from_workflow takes one workflow, got a {type(wf).__name__} of "
            f"{len(wf.workflows)} workflows; use signals_from_workflow_set to run each "
            "workflow of a WorkflowSet"
        )
    if group_col is not None and assess:
        raise ValueError(
            "group_col requires assess=False: assess_signal scores one series at a "
            "time. Pass assess=False, then call assess_signal(result.panel, "
            "target_period, group=<name>) for each group"
        )
    fwd_map = _resolve_column_map(
        forward_columns,
        {
            "observation_date": "observation_date",
            "target_period": "target_period",
            "value": "forward_value",
        },
        "forward_columns",
        group_col,
    )
    set_map = _resolve_column_map(
        settlement_columns,
        {"settlement_period": "settlement_period", "value": "settlement_value"},
        "settlement_columns",
        group_col,
    )
    vintages = [pd.Timestamp(v) for v in vintages]
    fixed_fit = frames_for(pd.Timestamp(fit_at))[0] if fit_at is not None else None
    per_vintage = {}
    fits: Dict[pd.Timestamp, object] = {}
    shared_fit = None
    for v in vintages:
        fit_frame, pred_frame = frames_for(v)
        if fixed_fit is not None:
            fit_frame = fixed_fit
        _check_point_in_time(v, fit_frame, pred_frame, pub_col)
        if fixed_fit is None:
            fitted = wf.fit(fit_frame[[outcome] + predictors])
        else:
            if shared_fit is None:  # fit once, after the first vintage passes the check
                shared_fit = wf.fit(fit_frame[[outcome] + predictors])
            fitted = shared_fit
        preds = fitted.predict(pred_frame[predictors])[".pred"].to_numpy()
        per_vintage[v] = (fit_frame, pred_frame, preds)
        if keep_fits:
            fits[v] = fitted
    vf = vintaged_forecast_from_predictions(
        per_vintage,
        date_col=date_col,
        pub_col=pub_col,
        product_type=product_type,
        target_period_format=target_period_format,
        group_col=group_col,
    )
    if restrict_forwards:
        forwards = forwards[
            pd.to_datetime(forwards[fwd_map["observation_date"]]).isin(set(vintages))
        ]
    fc = ForwardCurve.from_dataframe(
        forwards,
        observation_date=fwd_map["observation_date"],
        target_period=fwd_map["target_period"],
        value_col=fwd_map["value"],
        product_type=product_type,
        group_col=fwd_map["group"] if group_col is not None else None,
    )
    st = Settlements.from_dataframe(
        settlements,
        settlement_period=set_map["settlement_period"],
        value_col=set_map["value"],
        product_type=product_type,
        group_col=set_map["group"] if group_col is not None else None,
    )
    panel = align(vf, fc, st)
    assessment = None
    if assess:
        df = panel.to_dataframe()
        if target_period is None:
            latest = df[df.observation_date == df.observation_date.max()]
            h1 = latest[latest.relative_horizon == 1]
            if h1.empty:
                raise ValueError("the latest forecast date has no M+1 row to assess")
            target_period = h1.target_period.iloc[0]
        assessment = assess_signal(panel, target_period)
    scored = []
    stats_kw = dict(
        inference=inference, alpha=alpha, n_resamples=n_resamples, seed=seed
    )
    for h in horizons:
        scored += [
            signal_ic(panel, h, **stats_kw),
            convergence_hit_rate(panel, h, **stats_kw),
        ]
    metrics = pd.concat(scored, ignore_index=True)
    return SignalResult(
        panel=panel,
        assessment=assessment,
        metrics=metrics,
        fits=fits if keep_fits else None,
    )


def signals_from_workflow_set(
    ws,
    vintages: Iterable[pd.Timestamp],
    frames_for: Callable[[pd.Timestamp], Tuple[pd.DataFrame, pd.DataFrame]],
    forwards: pd.DataFrame,
    settlements: pd.DataFrame,
    **kwargs,
) -> SignalResultSet:
    """Run :func:`signals_from_workflow` once for every workflow of a ``WorkflowSet``.

    ``ws`` is a ``WorkflowSet`` (anything with a ``workflows`` mapping of
    ``wflow_id`` to workflow). Every keyword argument of
    :func:`signals_from_workflow` (``predictors``, ``outcome``, ``horizons``,
    ``group_col``, ``inference`` and the rest) is forwarded unchanged, and every
    workflow sees the same vintages, point-in-time frames, forwards and settlements.
    An exception raised for one workflow propagates; no workflow is skipped.

    Returns
    -------
    SignalResultSet
        ``.results`` is ``{wflow_id: SignalResult}`` in workflow-set order and
        ``.collect_metrics()`` is the long frame
        ``[wflow_id, group, metric, value, n, horizon]`` (plus the inference columns
        when ``inference=True``).
    """
    workflows = getattr(ws, "workflows", None)
    if not isinstance(workflows, Mapping):
        raise TypeError(
            f"signals_from_workflow_set takes a WorkflowSet (an object with a "
            f"'workflows' mapping), got {type(ws).__name__}; for a single workflow use "
            "signals_from_workflow"
        )
    vintages = list(vintages)
    results = {
        wid: signals_from_workflow(
            wf, vintages, frames_for, forwards, settlements, **kwargs
        )
        for wid, wf in workflows.items()
    }
    return SignalResultSet(results=results)
