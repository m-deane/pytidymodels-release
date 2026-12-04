"""Alt text and key statistics for model-output charts.

``chart_fact_sheet`` turns the ``outputs`` frame from ``extract_outputs()`` into
the few numbers a chart is meant to show, plus a one-sentence ``alt_text``, so an
agent or a screen reader can use a chart without seeing pixels. Deterministic,
no plotting dependency.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

RESIDUAL_PLOTS = ("residuals", "acf", "pacf", "diagnostics")
SUPPORTED = RESIDUAL_PLOTS + ("forecast",)


def _residual_col(df: pd.DataFrame) -> Optional[str]:
    for name in ("residual", "residuals"):
        if name in df.columns:
            return name
    return None


def _acf1(x: np.ndarray) -> float:
    d = x - x.mean()
    denom = float((d**2).sum())
    return float((d[:-1] * d[1:]).sum() / denom) if denom > 0 and len(x) > 2 else float("nan")


def _durbin_watson(x: np.ndarray) -> float:
    denom = float((x**2).sum())
    return float((np.diff(x) ** 2).sum() / denom) if denom > 0 and len(x) > 1 else float("nan")


def _num(v: float) -> Optional[float]:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def chart_fact_sheet(
    plot_type: str, outputs: pd.DataFrame, split: Optional[str] = "train"
) -> Dict[str, Any]:
    """Key statistics and alt text for ``plot_type`` drawn from ``outputs``.

    Args:
        plot_type: ``residuals``, ``acf``, ``pacf``, ``diagnostics`` or ``forecast``.
        outputs: First frame returned by ``extract_outputs()``.
        split: Residual plots use this split when a ``split`` column exists
            (default ``"train"``); ``None`` uses every row.

    Returns:
        ``{"plot_type", "alt_text", ...stats}``. Residual plots report ``n``,
        ``mean``, ``std``, ``min``, ``max``, ``skew``, ``excess_kurtosis``,
        ``acf_lag1`` and ``durbin_watson``; ``forecast`` reports counts and the
        forecast range.

    Raises:
        ValueError: unsupported ``plot_type`` or required columns missing.
    """
    if plot_type not in SUPPORTED:
        raise ValueError(f"No fact sheet for plot_type '{plot_type}'. Supported: {list(SUPPORTED)}")

    if plot_type in RESIDUAL_PLOTS:
        frame = outputs
        if split is not None and "split" in frame.columns and (frame["split"] == split).any():
            frame = frame[frame["split"] == split]
        col = _residual_col(frame)
        if col is None:
            raise ValueError("outputs has no 'residual'/'residuals' column")
        r = frame[col].dropna().to_numpy(dtype=float)
        if len(r) == 0:
            raise ValueError("no residuals available")
        s = pd.Series(r)
        acf1, dw = _acf1(r), _durbin_watson(r)
        sheet = {
            "plot_type": plot_type,
            "split": split if (split is not None and "split" in outputs.columns) else "all",
            "n": int(len(r)),
            "mean": float(r.mean()),
            "std": float(r.std(ddof=1)) if len(r) > 1 else 0.0,
            "min": float(r.min()),
            "max": float(r.max()),
            "skew": _num(float(s.skew())),
            "excess_kurtosis": _num(float(s.kurtosis())),
            "acf_lag1": _num(acf1),
            "durbin_watson": _num(dw),
        }
        auto = "no strong lag-1 autocorrelation"
        if acf1 == acf1 and abs(acf1) >= 0.3:
            auto = f"{'positive' if acf1 > 0 else 'negative'} lag-1 autocorrelation of {acf1:.2f}"
        sheet["alt_text"] = (
            f"{plot_type} of {len(r)} residuals: mean {r.mean():.3g}, std {sheet['std']:.3g}, "
            f"range {r.min():.3g} to {r.max():.3g}; {auto}."
        )
        return sheet

    # forecast
    fc_col = next((c for c in ("forecast", ".pred", "fitted") if c in outputs.columns), None)
    act_col = next((c for c in ("actuals", "actual") if c in outputs.columns), None)
    if fc_col is None:
        raise ValueError("outputs has no 'forecast'/'fitted' column")
    fc = pd.to_numeric(outputs[fc_col], errors="coerce").dropna()
    sheet = {
        "plot_type": "forecast",
        "n_forecast": int(len(fc)),
        "forecast_min": _num(float(fc.min())) if len(fc) else None,
        "forecast_max": _num(float(fc.max())) if len(fc) else None,
        "forecast_last": _num(float(fc.iloc[-1])) if len(fc) else None,
    }
    if act_col is not None:
        act = pd.to_numeric(outputs[act_col], errors="coerce").dropna()
        sheet.update(
            n_actual=int(len(act)), actual_last=_num(float(act.iloc[-1])) if len(act) else None
        )
    sheet["alt_text"] = (
        f"Forecast of {len(fc)} points ranging {sheet['forecast_min']:.3g} to "
        f"{sheet['forecast_max']:.3g}, ending at {sheet['forecast_last']:.3g}."
        if len(fc)
        else "Forecast chart with no forecast values."
    )
    return sheet
