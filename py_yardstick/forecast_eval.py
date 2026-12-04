"""
Forecast-evaluation metrics: Diebold-Mariano test, quantile-grid CRPS,
newsvendor (asymmetric linear) cost, bias / tracking signal, and PIT /
reliability data for quantile forecasts.

All functions return DataFrames in the library style (``metric``, ``value``
columns) unless they return distribution data (PIT histogram, reliability).
"""

from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


# Self-contained copy of the 1-D coercion helper so this module does not depend on a
# private helper in metrics.py.
def _as_1d(values, name, metric, dtype=None):
    """Coerce a metric input to a 1-D array, rejecting genuine multi-target input.

    Boolean-mask indexing an ``(n, k)`` array flattens it to ``(n * k,)``, so a
    2-D truth/estimate would be silently pooled into a single, wrong number by
    every metric here (the output schema has one row and no target column). An
    ``(n, 1)`` column vector is a single target with a spare axis and is squeezed.
    """
    arr = np.asarray(values) if dtype is None else np.asarray(values, dtype=dtype)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr.reshape(-1)
    if arr.ndim > 1:
        raise ValueError(
            f"{metric}(): '{name}' has shape {arr.shape}, but py_yardstick metrics are "
            f"single-target and return a single row. A multi-target array would be "
            f"flattened and pooled into one meaningless number. Compute the metric once "
            f"per target instead, passing column j of each argument "
            f"(j = 0..{arr.shape[1] - 1})."
        )
    return arr


def _col_for_alpha(a: float) -> str:
    pct = a * 100
    return f".pred_q{int(round(pct)):02d}" if abs(pct - round(pct)) < 1e-9 else f".pred_q{pct:g}"


def _resolve_quantiles(quantile_preds, alphas, name):
    """Return (alphas sorted ascending, array of shape (n, k)) from a quantile frame."""
    import re

    if isinstance(quantile_preds, pd.DataFrame):
        cols = list(quantile_preds.columns)
        if alphas is None:
            pattern = re.compile(r"^\.pred_q(\d+\.?\d*)$")
            found = [(float(m.group(1)) / 100.0, c) for c in cols if (m := pattern.match(c))]
            if not found:
                raise ValueError(
                    f"{name}: could not infer quantile levels; pass alphas= or use "
                    "'.pred_qXX' column names"
                )
            alphas_l = [a for a, _ in found]
            use = [c for _, c in found]
        else:
            alphas_l = [float(a) for a in alphas]
            named = [_col_for_alpha(a) for a in alphas_l]
            if all(c in cols for c in named):
                use = named
            elif len(alphas_l) == len(cols):
                use = cols
            else:
                raise ValueError(f"{name}: alphas do not match quantile_preds columns")
        arr = quantile_preds[use].to_numpy(dtype=float)
    else:
        arr = np.asarray(quantile_preds, dtype=float)
        if arr.ndim != 2 or alphas is None or arr.shape[1] != len(alphas):
            raise ValueError(f"{name}: array input needs shape (n, k) and matching alphas=")
        alphas_l = [float(a) for a in alphas]
    if any(not 0 < a < 1 for a in alphas_l):
        raise ValueError(f"{name}: quantile levels must be in (0, 1)")
    order = np.argsort(alphas_l)
    return np.asarray(alphas_l)[order], arr[:, order]


def _pinball_per_level(truth, alphas, qarr):
    diff = truth[:, None] - qarr
    a = alphas[None, :]
    return np.where(diff >= 0, a * diff, (a - 1.0) * diff)


# ----------------------------------------------------------------------------
# L-1 Diebold-Mariano
# ----------------------------------------------------------------------------


def dm_test(
    e1,
    e2,
    h: int = 1,
    loss: Union[str, Callable] = "squared",
    hln: bool = True,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Diebold-Mariano test of equal predictive accuracy.

    The loss differential is ``d = L(e1) - L(e2)``; a negative statistic means
    forecast 1 is more accurate. The long-run variance uses Newey-West
    (rectangular kernel, ``h - 1`` lags). With ``hln=True`` the Harvey-Leybourne-
    Newbold small-sample correction is applied and a t(n-1) reference used;
    otherwise a standard normal reference.

    Args:
        e1, e2: Forecast errors (actual - forecast) of the two models.
        h: Forecast horizon (>= 1).
        loss: ``"squared"``, ``"absolute"`` or a callable applied to the errors.
        hln: Apply the HLN correction.
        alternative: ``"two-sided"``, ``"less"`` (model 1 better) or ``"greater"``.

    Returns:
        DataFrame with columns ``metric``, ``value`` (dm_statistic, p_value, n, h,
        mean_loss_diff).
    """
    a = _as_1d(e1, "e1", "dm_test", dtype=float)
    b = _as_1d(e2, "e2", "dm_test", dtype=float)
    if a.shape != b.shape:
        raise ValueError("dm_test: e1 and e2 must have the same length")
    if h < 1 or int(h) != h:
        raise ValueError("dm_test: h must be a positive integer")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("dm_test: alternative must be 'two-sided', 'less' or 'greater'")
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = len(a)
    if callable(loss):
        la, lb = np.asarray(loss(a), dtype=float), np.asarray(loss(b), dtype=float)
    elif loss == "squared":
        la, lb = a**2, b**2
    elif loss == "absolute":
        la, lb = np.abs(a), np.abs(b)
    else:
        raise ValueError("dm_test: loss must be 'squared', 'absolute' or a callable")
    d = la - lb
    h = int(h)
    nan = float("nan")
    if n < 2 * h or n < 3:
        stat, p = nan, nan
    else:
        dbar = d.mean()
        gam = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
        v = (gam[0] + 2.0 * sum(gam[1:])) / n
        if v <= 0:
            stat, p = nan, nan
        else:
            stat = dbar / np.sqrt(v)
            if hln:
                stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
                dist = stats.t(n - 1)
            else:
                dist = stats.norm()
            if alternative == "two-sided":
                p = 2.0 * (1.0 - dist.cdf(abs(stat)))
            elif alternative == "less":
                p = dist.cdf(stat)
            else:
                p = 1.0 - dist.cdf(stat)
    return pd.DataFrame(
        {
            "metric": ["dm_statistic", "p_value", "n", "h", "mean_loss_diff"],
            "value": [stat, p, float(n), float(h), float(d.mean()) if n else nan],
        }
    )


# ----------------------------------------------------------------------------
# L-2 CRPS from quantiles
# ----------------------------------------------------------------------------


def quantile_score_grid(truth, quantile_preds, alphas: Optional[Sequence[float]] = None):
    """Mean pinball loss at each quantile level.

    Returns:
        DataFrame with columns ``quantile``, ``metric`` (``pinball_loss``), ``value``.
    """
    y = _as_1d(truth, "truth", "quantile_score_grid", dtype=float)
    al, q = _resolve_quantiles(quantile_preds, alphas, "quantile_score_grid")
    mask = ~(np.isnan(y) | np.isnan(q).any(axis=1))
    loss = _pinball_per_level(y[mask], al, q[mask]).mean(axis=0)
    return pd.DataFrame({"quantile": al, "metric": "pinball_loss", "value": loss})


def crps_from_quantiles(truth, quantile_preds, alphas: Optional[Sequence[float]] = None):
    """CRPS approximated from a quantile grid: ``2 * mean_alpha pinball(alpha)``.

    This is the quantile-score representation of the CRPS (exact in the limit of
    a dense grid), so it equals twice ``quantile_score``.
    """
    grid = quantile_score_grid(truth, quantile_preds, alphas)
    return pd.DataFrame({"metric": ["crps"], "value": [2.0 * float(grid["value"].mean())]})


# ----------------------------------------------------------------------------
# L-4 newsvendor cost
# ----------------------------------------------------------------------------


def newsvendor_cost(truth, quantile_forecasts, cu: float, co: float) -> pd.DataFrame:
    """Average asymmetric linear (newsvendor) cost of nominations.

    ``cost = cu * max(y - q, 0) + co * max(q - y, 0)``: ``cu`` per unit of
    shortfall (underage), ``co`` per unit of surplus (overage). The cost-optimal
    nomination is the ``cu / (cu + co)`` quantile.

    Args:
        truth: Realised demand.
        quantile_forecasts: 1-D nominations, or a DataFrame/2-D array with one
            column per candidate nomination.
        cu, co: Unit underage / overage costs (> 0).

    Returns:
        ``metric``, ``value`` columns (``newsvendor_cost``); one row per column
        of a DataFrame input, with a ``forecast`` column naming it. Also reports
        ``service_level`` (share of periods with ``y <= q``).
    """
    if cu <= 0 or co <= 0:
        raise ValueError("newsvendor_cost: cu and co must be positive")
    y = _as_1d(truth, "truth", "newsvendor_cost", dtype=float)
    is_frame = isinstance(quantile_forecasts, pd.DataFrame)
    if is_frame:
        names, arr = list(quantile_forecasts.columns), quantile_forecasts.to_numpy(dtype=float)
    else:
        arr = np.asarray(quantile_forecasts, dtype=float)
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
            arr = arr.reshape(-1, 1)
        names = list(range(arr.shape[1]))
        is_frame = arr.shape[1] > 1
    if arr.shape[0] != len(y):
        raise ValueError("newsvendor_cost: truth and forecasts must have the same length")
    rows = []
    for j, nm in enumerate(names):
        q = arr[:, j]
        m = ~(np.isnan(y) | np.isnan(q))
        c = cu * np.maximum(y[m] - q[m], 0.0) + co * np.maximum(q[m] - y[m], 0.0)
        for metric, val in (
            ("newsvendor_cost", float(c.mean()) if m.any() else np.nan),
            ("service_level", float(np.mean(y[m] <= q[m])) if m.any() else np.nan),
        ):
            row = {"metric": metric, "value": val}
            if is_frame:
                row = {"forecast": nm, **row}
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# L-11 bias, tracking signal
# ----------------------------------------------------------------------------


def _err(truth, estimate, name):
    y = _as_1d(truth, "truth", name, dtype=float)
    f = _as_1d(estimate, "estimate", name, dtype=float)
    m = ~(np.isnan(y) | np.isnan(f))
    return (f - y)[m]


def bias(truth, estimate, **kwargs) -> pd.DataFrame:
    """Mean forecast error ``mean(estimate - truth)``; positive = over-forecasting."""
    e = _err(truth, estimate, "bias")
    return pd.DataFrame({"metric": ["bias"], "value": [float(e.mean()) if len(e) else np.nan]})


def tracking_signal(truth, estimate, **kwargs) -> pd.DataFrame:
    """Tracking signal ``sum(estimate - truth) / MAD`` (cumulative error in MADs).

    Sustained values beyond roughly +/-4 indicate a biased forecast. Returns NaN
    if the mean absolute deviation is zero.
    """
    e = _err(truth, estimate, "tracking_signal")
    mad = np.mean(np.abs(e)) if len(e) else np.nan
    val = float(e.sum() / mad) if len(e) and mad > 0 else np.nan
    return pd.DataFrame({"metric": ["tracking_signal"], "value": [val]})


# ----------------------------------------------------------------------------
# L-12 PIT and reliability
# ----------------------------------------------------------------------------


def pit_values(truth, quantile_preds, alphas: Optional[Sequence[float]] = None) -> np.ndarray:
    """PIT value per observation by linear interpolation of the quantile function.

    Outside the outermost quantile levels the PIT is clipped to 0 / 1.
    """
    y = _as_1d(truth, "truth", "pit_values", dtype=float)
    al, q = _resolve_quantiles(quantile_preds, alphas, "pit_values")
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        if np.isnan(y[i]) or np.isnan(q[i]).any():
            continue
        out[i] = np.interp(y[i], np.sort(q[i]), al, left=0.0, right=1.0)
    return out


def pit_histogram(
    truth, quantile_preds, alphas: Optional[Sequence[float]] = None, bins: int = 10
) -> pd.DataFrame:
    """PIT histogram data: ``bin_lower``, ``bin_upper``, ``count``, ``density``.

    A calibrated forecast gives density ~ 1 in every bin.
    """
    p = pit_values(truth, quantile_preds, alphas)
    p = p[~np.isnan(p)]
    counts, edges = np.histogram(p, bins=bins, range=(0.0, 1.0))
    dens = counts / max(len(p), 1) * bins
    return pd.DataFrame(
        {"bin_lower": edges[:-1], "bin_upper": edges[1:], "count": counts, "density": dens}
    )


def reliability_data(
    truth, quantile_preds, alphas: Optional[Sequence[float]] = None
) -> pd.DataFrame:
    """Reliability data: nominal level vs observed frequency ``mean(y <= q_alpha)``."""
    y = _as_1d(truth, "truth", "reliability_data", dtype=float)
    al, q = _resolve_quantiles(quantile_preds, alphas, "reliability_data")
    m = ~(np.isnan(y) | np.isnan(q).any(axis=1))
    obs = (y[m][:, None] <= q[m]).mean(axis=0)
    return pd.DataFrame({"nominal": al, "observed": obs})
