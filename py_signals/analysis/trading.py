"""
Trade simulator for divergence signals (fair value vs forward, settled at M+0).

``optimal_timing`` (timing.py) is a per-horizon statistical summary of convergence; it
has no ledger, costs, stops or drawdown. This module adds a small, point-in-time trade
simulator on top of the same long-format panel (``DivergencePanel.to_dataframe()``).

Rules (all parameters editable; defaults from :func:`default_trade_params` are
ASSUMPTIONS, not market facts):

* One position per (group, target period), entered at ``entry_horizon`` months before
  settlement when ``|divergence| > entry_threshold``. Long if fair > forward, else short.
* At each later monthly mark the forward is the only price observed. Exit at the first of
  stop (adverse forward move >= ``stop_multiple`` x entry |divergence|), convergence
  (favourable forward move >= ``exit_fraction`` x entry |divergence|), or settlement.
  The stop is tested before convergence (conservative).
* PnL = direction x (exit - entry) - cost_per_trade; slippage worsens both fills by
  ``slippage_frac`` x entry |divergence|.
* Targets whose later marks or settlement are missing are NOT traded and are counted in
  ``skipped_incomplete`` (never silently dropped).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from py_signals.exceptions import ConfigurationError

_REQUIRED = ("target_period", "observation_date", "relative_horizon", "forward_value")


def _as_frame(panel) -> pd.DataFrame:
    """Return the long-format DataFrame of a ``DivergencePanel`` or DataFrame."""
    if isinstance(panel, pd.DataFrame):
        return panel
    to_df = getattr(panel, "to_dataframe", None)
    if callable(to_df):
        return to_df()
    raise ConfigurationError(
        f"panel must be a DivergencePanel or a DataFrame, got {type(panel).__name__}"
    )


def _deprecated_panel_alias(old_name: str):
    """Keep ``old_name=`` working as a deprecated keyword alias of ``panel=``.

    Passing both the new and the old name raises ``TypeError``.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if old_name in kwargs:
                if args or "panel" in kwargs:
                    raise TypeError(
                        f"{fn.__name__}() got both 'panel' and the deprecated "
                        f"'{old_name}'; pass only panel="
                    )
                warnings.warn(
                    f"{fn.__name__}({old_name}=...) is deprecated; pass panel= instead",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs["panel"] = kwargs.pop(old_name)
            return fn(*args, **kwargs)

        return wrapper

    return decorate


@dataclass
class TradeResult:
    """Output of :func:`simulate_trades`."""

    ledger: pd.DataFrame
    metrics: dict
    params: dict
    skipped_incomplete: int = 0
    n_candidates: int = 0
    _paths: list = field(default_factory=list, repr=False)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"metric": list(self.metrics), "value": list(self.metrics.values())}
        )


@_deprecated_panel_alias("df")
def split_as_of_dates(panel, tuning_fraction: float = 0.75):
    """Return ``(cutoff, tuning_mask)``: the first ``tuning_fraction`` of distinct as-of dates
    are the tuning slice (``observation_date <= cutoff``); the rest is the holdout.

    Parameters
    ----------
    panel : DivergencePanel or DataFrame
        A ``DivergencePanel`` or its ``to_dataframe()`` frame; only ``observation_date``
        is read. The keyword ``df=`` is a deprecated alias of ``panel=``
        (``DeprecationWarning``).
    tuning_fraction : float, default 0.75
        Share of distinct as-of dates in the tuning slice.

    Returns
    -------
    tuple
        ``(cutoff, tuning_mask)``; the mask is indexed like the frame.
    """
    df = _as_frame(panel)
    dates = np.sort(pd.to_datetime(df["observation_date"]).unique())
    if len(dates) == 0:
        return pd.NaT, pd.Series(False, index=df.index)
    k = max(1, int(np.floor(len(dates) * tuning_fraction)))
    cutoff = pd.Timestamp(dates[k - 1])
    return cutoff, pd.to_datetime(df["observation_date"]) <= cutoff


@_deprecated_panel_alias("panel_df")
def default_trade_params(
    panel,
    tuning_fraction: float = 0.75,
    entry_horizon: int | None = None,
) -> dict:
    """Data-scaled default parameters computed on the TUNING slice only.

    ``panel`` is a ``DivergencePanel`` or its ``to_dataframe()`` frame; the keyword
    ``panel_df=`` is a deprecated alias (``DeprecationWarning``).

    entry_threshold = 1 std of divergence (at ``entry_horizon`` if given, else all
    pre-settlement rows); cost_per_trade = 5% of the std of settlement values;
    exit_fraction = 0.5; stop_multiple = 2.0; slippage_frac = 0.0.
    All are assumptions, flagged under ``"assumptions"``.
    """
    df = _prepare(_as_frame(panel))
    cutoff, tune = split_as_of_dates(df, tuning_fraction)
    t = df[tune]
    pre = t[t["relative_horizon"] > 0]
    if entry_horizon is not None:
        pre = pre[pre["relative_horizon"] == entry_horizon]
    div_std = float(pre["divergence"].std(ddof=1)) if len(pre) > 1 else float("nan")
    sv = df.loc[df["relative_horizon"] == 0, "settlement_value"].dropna()
    # tuning slice for settlement std: settlements observed (as-of) within tuning dates
    sv_t = t.loc[t["relative_horizon"] == 0, "settlement_value"].dropna()
    target_std = float(sv_t.std(ddof=1)) if len(sv_t) > 1 else float(sv.std(ddof=1))
    return {
        "entry_threshold": div_std,
        "cost_per_trade": 0.05 * target_std,
        "exit_fraction": 0.5,
        "stop_multiple": 2.0,
        "slippage_frac": 0.0,
        "tuning_fraction": tuning_fraction,
        "tuning_cutoff": cutoff,
        "assumptions": [
            "entry_threshold = 1 std of divergence on the tuning slice",
            "cost_per_trade = 5% of settlement std on the tuning slice",
            "exit_fraction = 0.5 of entry divergence closed",
            "stop_multiple = 2.0 x entry divergence",
            "slippage_frac = 0 of entry divergence",
        ],
    }


def _prepare(panel_df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _REQUIRED if c not in panel_df.columns]
    if missing:
        raise ConfigurationError(f"panel is missing required columns: {missing}")
    df = panel_df.copy()
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    if "divergence" not in df.columns:
        if "fundamental_value" not in df.columns:
            raise ConfigurationError("panel needs 'divergence' or 'fundamental_value'")
        df["divergence"] = df["fundamental_value"] - df["forward_value"]
    if "settlement_value" not in df.columns:
        raise ConfigurationError(
            "panel needs 'settlement_value' (non-null at relative_horizon 0)"
        )
    if "group" not in df.columns:
        df["group"] = "all"
    return df


def _candidates(df: pd.DataFrame, entry_horizon: int):
    """Per (group, target): entry row + later marks. Returns list of dicts (+ incomplete count)."""
    out, incomplete = [], 0
    for (grp, tp), g in df.groupby(["group", "target_period"], sort=True):
        h = g.set_index("relative_horizon")
        if entry_horizon not in h.index:
            continue
        e = h.loc[entry_horizon]
        need = list(range(entry_horizon - 1, 0, -1))
        settle = h["settlement_value"].get(0, np.nan) if 0 in h.index else np.nan
        marks = [
            (k, h.loc[k, "observation_date"], float(h.loc[k, "forward_value"]))
            for k in need
            if k in h.index
        ]
        if (
            len(marks) != len(need)
            or not np.isfinite(settle)
            or not np.isfinite(e["divergence"])
        ):
            incomplete += 1
            continue
        settle_date = h.loc[0, "observation_date"]
        out.append(
            {
                "group": grp,
                "target_period": tp,
                "entry_date": e["observation_date"],
                "entry_forward": float(e["forward_value"]),
                "divergence": float(e["divergence"]),
                "marks": marks,
                "settlement": float(settle),
                "settle_date": settle_date,
            }
        )
    return out, incomplete


def _run_one(c, direction, p):
    d0 = abs(c["divergence"])
    slip = p["slippage_frac"] * d0
    entry = c["entry_forward"] + direction * slip
    exit_reason, exit_price, exit_h, exit_date = (
        "settlement",
        c["settlement"],
        0,
        c["settle_date"],
    )
    for k, date, fwd in c["marks"]:
        move = direction * (fwd - c["entry_forward"])
        if move <= -p["stop_multiple"] * d0:
            exit_reason, exit_price, exit_h, exit_date = "stop", fwd, k, date
            break
        if move >= p["exit_fraction"] * d0:
            exit_reason, exit_price, exit_h, exit_date = "convergence", fwd, k, date
            break
    if exit_reason != "settlement":
        exit_price = exit_price - direction * slip
    gross = direction * (exit_price - entry)
    return exit_reason, exit_price, exit_h, exit_date, entry, gross


def _metrics(ledger: pd.DataFrame, n_asof_months: int, skipped: int) -> dict:
    n = len(ledger)
    nan = float("nan")
    if n == 0:
        return {
            "n_trades": 0,
            "total_pnl": 0.0,
            "mean_pnl": nan,
            "hit_rate": nan,
            "sharpe_per_trade": nan,
            "sharpe_monthly": nan,
            "max_drawdown": 0.0,
            "avg_holding_months": nan,
            "trades_per_asof_month": 0.0,
            "skipped_incomplete": skipped,
        }
    pnl = ledger["net_pnl"]
    sd = pnl.std(ddof=1) if n > 1 else nan
    by_m = ledger.groupby(pd.to_datetime(ledger["exit_date"]).dt.to_period("M"))[
        "net_pnl"
    ].sum()
    full = by_m.reindex(
        pd.period_range(by_m.index.min(), by_m.index.max(), freq="M"), fill_value=0.0
    )
    msd = full.std(ddof=1) if len(full) > 1 else nan
    cum = ledger.sort_values(["exit_date", "entry_date"])["net_pnl"].cumsum()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum.to_numpy()]))
    dd = float((peak[1:] - cum.to_numpy()).max())
    return {
        "n_trades": n,
        "total_pnl": float(pnl.sum()),
        "mean_pnl": float(pnl.mean()),
        "hit_rate": float((pnl > 0).mean()),
        "sharpe_per_trade": float(pnl.mean() / sd) if sd and sd > 0 else nan,
        "sharpe_monthly": (
            float(full.mean() / msd * np.sqrt(12)) if msd and msd > 0 else nan
        ),
        "max_drawdown": dd,
        "avg_holding_months": float(ledger["holding_months"].mean()),
        "trades_per_asof_month": float(n / n_asof_months) if n_asof_months else 0.0,
        "skipped_incomplete": skipped,
    }


@_deprecated_panel_alias("panel_df")
def simulate_trades(
    panel,
    entry_horizon: int,
    entry_threshold: float,
    cost_per_trade: float = 0.0,
    exit_fraction: float = 0.5,
    stop_multiple: float = 2.0,
    slippage_frac: float = 0.0,
    entry_date_range: tuple | None = None,
) -> TradeResult:
    """
    Simulate one spread position per (group, target period).

    Parameters
    ----------
    panel : DivergencePanel or DataFrame
        A ``DivergencePanel`` or its ``to_dataframe()`` frame (optionally with a ``group``
        column and stacked across groups). The keyword ``panel_df=`` is a deprecated alias
        of ``panel=`` (``DeprecationWarning``). Needs ``target_period, observation_date, relative_horizon,
        forward_value, settlement_value`` (non-null at ``relative_horizon == 0``) and
        ``divergence`` (= fair - forward; computed from ``fundamental_value`` if absent).
    entry_horizon : int
        Months before settlement at which entry is evaluated (>= 1).
    entry_threshold : float
        Trade only if ``|divergence| > entry_threshold`` (absolute units).
    cost_per_trade, exit_fraction, stop_multiple, slippage_frac
        See module docstring.
    entry_date_range : (start, end), optional
        Restrict trades to entry as-of dates in ``[start, end]`` (use to score the tuning
        slice and the holdout separately). Candidate construction still uses the full
        panel, which only supplies marks AFTER entry.

    Returns
    -------
    TradeResult
        ``.ledger`` columns: ``group, target_period, entry_date, exit_date, entry_horizon,
        exit_horizon, direction, entry_divergence, entry_price, exit_price, exit_reason,
        gross_pnl, cost, net_pnl, holding_months``. ``.metrics``: n_trades, total_pnl,
        mean_pnl, hit_rate, sharpe_per_trade, sharpe_monthly (annualised), max_drawdown,
        avg_holding_months, trades_per_asof_month, skipped_incomplete.
    """
    if entry_horizon < 1:
        raise ConfigurationError("entry_horizon must be >= 1")
    df = _prepare(_as_frame(panel))
    params = {
        "entry_horizon": entry_horizon,
        "entry_threshold": entry_threshold,
        "cost_per_trade": cost_per_trade,
        "exit_fraction": exit_fraction,
        "stop_multiple": stop_multiple,
        "slippage_frac": slippage_frac,
    }
    cands, incomplete = _candidates(df, entry_horizon)
    if entry_date_range is not None:
        lo, hi = (pd.Timestamp(x) for x in entry_date_range)
        cands = [c for c in cands if lo <= c["entry_date"] <= hi]
    rows = []
    for c in cands:
        if abs(c["divergence"]) <= entry_threshold:
            continue
        direction = 1.0 if c["divergence"] > 0 else -1.0
        reason, xp, xh, xd, entry, gross = _run_one(c, direction, params)
        rows.append(
            {
                "group": c["group"],
                "target_period": c["target_period"],
                "entry_date": c["entry_date"],
                "exit_date": xd,
                "entry_horizon": entry_horizon,
                "exit_horizon": xh,
                "direction": int(direction),
                "entry_divergence": c["divergence"],
                "entry_price": entry,
                "exit_price": xp,
                "exit_reason": reason,
                "gross_pnl": gross,
                "cost": cost_per_trade,
                "net_pnl": gross - cost_per_trade,
                "holding_months": entry_horizon - xh,
            }
        )
    cols = [
        "group",
        "target_period",
        "entry_date",
        "exit_date",
        "entry_horizon",
        "exit_horizon",
        "direction",
        "entry_divergence",
        "entry_price",
        "exit_price",
        "exit_reason",
        "gross_pnl",
        "cost",
        "net_pnl",
        "holding_months",
    ]
    ledger = pd.DataFrame(rows, columns=cols)
    n_asof = len({c["entry_date"] for c in cands})
    return TradeResult(
        ledger=ledger,
        metrics=_metrics(ledger, n_asof, incomplete),
        params=params,
        skipped_incomplete=incomplete,
        n_candidates=len(cands),
        _paths=cands,
    )


def random_entry_baseline(
    result: TradeResult,
    n_sims: int = 1000,
    seed: int | None = 0,
) -> dict:
    """
    Compare a simulation to random entries with the same trade count.

    Each simulation draws ``n_trades`` of the same candidate target periods (all
    candidates, not only those above threshold) with random direction, applies identical
    exit rules, stop and costs, and records total net PnL. Returns
    ``{"actual_total_pnl", "baseline_mean", "baseline_std", "percentile", "p_value", "n_sims"}``
    where ``percentile`` is the share of random totals strictly below the actual total (ties
    counted half) and ``p_value`` is the share >= actual (plus-one corrected).
    """
    cands = result._paths
    n = len(result.ledger)
    if n == 0 or not cands:
        return {
            "actual_total_pnl": 0.0,
            "baseline_mean": float("nan"),
            "baseline_std": float("nan"),
            "percentile": float("nan"),
            "p_value": float("nan"),
            "n_sims": 0,
        }
    rng = np.random.default_rng(seed)
    p = result.params
    k = min(n, len(cands))
    totals = np.empty(n_sims)
    for s in range(n_sims):
        idx = rng.choice(len(cands), size=k, replace=False)
        dirs = rng.choice([-1.0, 1.0], size=k)
        tot = 0.0
        for i, d in zip(idx, dirs, strict=True):
            tot += _run_one(cands[i], d, p)[5] - p["cost_per_trade"]
        totals[s] = tot
    actual = float(result.ledger["net_pnl"].sum())
    pct = float((totals < actual).mean() + 0.5 * (totals == actual).mean())
    return {
        "actual_total_pnl": actual,
        "baseline_mean": float(totals.mean()),
        "baseline_std": float(totals.std(ddof=1)),
        "percentile": pct,
        "p_value": float((np.sum(totals >= actual) + 1) / (n_sims + 1)),
        "n_sims": n_sims,
    }
