"""As-of signal workflow: candidate backtests -> selection -> signal EDA -> validation -> trades.

One job runs stages 2-5 of ``.claude_plans/gdist_asof_signal_workflow.md`` on generated
(planted or null) or uploaded data. Every number comes from a real fit on the supplied
data; nothing is hard-coded or filled in. Point-in-time rules:

* Fits only see rows published by their as-of (vintage) date. Driver values for future
  months are taken as each month's first release, stamped as a forecast issued at the as-of
  date (``VintageCV(future_predictors="first_release")`` in the backtest); this is an
  assumption of near-perfect driver foresight and is flagged in the result.
* ``vintaged_forecast_from_predictions`` raises ``VintageIntegrityError`` on look-ahead and
  is never bypassed.
* Models are selected, and the signal horizon and trade defaults are set, on the first 75%
  of as-of dates only. The remaining 25% (holdout) is scored once per job with the frozen
  choices; ``holdout_scored_count`` records how often a given configuration was scored.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from services.signals_serializer import SIGNAL_LABEL

# Resolved on use, never at import. The HuggingFace image copies the backend
# flat into ``/app``, and ``Path(__file__).parents[3]`` raises ``IndexError``
# there (``/app/services/<module>.py`` has only three parents).
_GENERATOR_RELATIVE = Path("_md") / "__data" / "generate_gdist_fvm_synthetic.py"
_GENERATOR_ENV = "ASOF_SIGNAL_GENERATOR_PATH"
GENERATOR_MISSING = (
    "The synthetic generator is not available in this deployment. "
    "Set ASOF_SIGNAL_GENERATOR_PATH or place "
    "_md/__data/generate_gdist_fvm_synthetic.py beside the backend, "
    "or upload a CSV instead."
)
TARGET_COLUMN = "target_gasoil_spread_m2m3"
MAX_HORIZON = 6
HORIZONS = tuple(range(1, MAX_HORIZON + 1))
TUNING_FRACTION = 0.75
VARIANTS = ("planted", "null")
DATA_SOURCES = ("generated", "upload")

CANDIDATES: Dict[str, Dict[str, str]] = {
    "baseline": {"label": "Single-variable baseline", "family": "linear"},
    "ridge": {"label": "Multivariate ridge", "family": "linear"},
    "forest": {"label": "Random forest", "family": "tree"},
    "arima_boost": {"label": "ARIMA + XGBoost", "family": "time series"},
}

FIGURE_KINDS = (
    "error_by_horizon",
    "direction_by_horizon",
    "divergence_paths",
    "convergence_paths",
    "ic_by_horizon",
    "hit_rate_by_horizon",
    "equity_curve",
    "drawdown",
)

TRADE_PARAM_KEYS = ("entry_threshold", "cost_per_trade", "exit_fraction", "stop_multiple", "slippage_frac")

# ``random_entry_baseline`` reports ``percentile`` as a 0-1 share of random-entry totals
# below the simulated total, so the 95th-percentile gate is a share of 0.95.
RANDOM_ENTRY_GATE = 0.95

_holdout_lock = threading.Lock()
_holdout_scores: Dict[str, int] = {}


class GeneratorUnavailable(RuntimeError):
    """The synthetic-data generator script is not shipped in this deployment."""


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def resolve_generator_path() -> Optional[Path]:
    """Locate the synthetic generator script. Never raises.

    Search order:

    1. ``ASOF_SIGNAL_GENERATOR_PATH`` when it is set (that path only;
       a missing override does not fall through to another file).
    2. Walk this file's parents for
       ``_md/__data/generate_gdist_fvm_synthetic.py``. No fixed depth, so
       both the repo checkout and the flat ``/app`` image work.
    3. The same relative path beside the backend root
       (``/app/_md/__data/...`` in the image,
       ``react-dashboard/backend/_md/__data/...`` in a checkout).
    """
    override = os.environ.get(_GENERATOR_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if _is_file(candidate) else None

    module_file = Path(__file__).resolve()
    seen = set()
    candidates = [parent / _GENERATOR_RELATIVE for parent in module_file.parents]
    if len(module_file.parents) >= 2:
        backend_root = module_file.parents[1]
        candidates.append(backend_root / _GENERATOR_RELATIVE)
        candidates.append(backend_root.parent / _GENERATOR_RELATIVE)

    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if _is_file(candidate):
            return candidate
    return None


# --------------------------------------------------------------------------- inputs


@dataclass
class AsofInputs:
    """Monthly fundamentals per group plus forward curve and settlements."""

    monthly: Dict[str, pd.DataFrame]  # group -> date (month start), features, settlement
    forwards: pd.DataFrame  # group, observation_date, target_period, relative_horizon, forward_value
    settlements: pd.DataFrame  # group, target_period, settlement
    features: List[str]
    source: str
    notes: List[str] = field(default_factory=list)


def load_generator():
    path = resolve_generator_path()
    if path is None:
        raise GeneratorUnavailable(GENERATOR_MISSING)
    spec = importlib.util.spec_from_file_location("gdist_fvm_generator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generate_daily(n_samples: int, seed: int, n_groups: int) -> pd.DataFrame:
    return load_generator().generate_synthetic_data(n_samples=n_samples, random_seed=seed, n_groups=n_groups)


def _month_start(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def _monthly_frames(daily: pd.DataFrame, settlements: pd.DataFrame, features: List[str],
                    date_col: str, group_col: str) -> Dict[str, pd.DataFrame]:
    d = daily.copy()
    d["date"] = _month_start(d[date_col])
    out: Dict[str, pd.DataFrame] = {}
    for grp, g in d.groupby(group_col, sort=True):
        m = g.groupby("date")[features].mean().reset_index()
        s = settlements[settlements["group"] == grp].copy()
        s["date"] = pd.PeriodIndex(s["target_period"], freq="M").to_timestamp()
        m = m.merge(s[["date", "settlement"]], on="date", how="inner").sort_values("date")
        out[str(grp)] = m.reset_index(drop=True)
    return out


GENERATED_DATA_NOTE = (
    "Generated data is synthetic: a planted signal exists by construction, and a recovered signal says nothing "
    "about real-market edge."
)


def inputs_from_generator(variant: str, planted_strength: float, seed: int, n_samples: int,
                          n_groups: int, noise_scale: float, daily: Optional[pd.DataFrame] = None) -> AsofInputs:
    """Real generator output. The ``expectation`` audit column is dropped and never used."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    gen = load_generator()
    daily = daily if daily is not None else generate_daily(n_samples, seed, n_groups)
    fwd, sett = gen.generate_forward_settlement(
        daily, variant, planted_strength=planted_strength, noise_scale=noise_scale,
        max_horizon=MAX_HORIZON, random_seed=seed)
    features = [c for c in daily.columns if c not in ("date", "group", TARGET_COLUMN)]
    forwards = fwd.rename(columns={"forward_price": "forward_value"})[
        ["group", "observation_date", "target_period", "relative_horizon", "forward_value"]]
    settlements = sett[["group", "target_period", "settlement"]].copy()
    monthly = _monthly_frames(daily, settlements, features, "date", "group")
    return AsofInputs(monthly, forwards, settlements, features, f"generated:{variant}",
                      [GENERATED_DATA_NOTE])


UPLOAD_CURVE_COLUMNS = {"observation_date", "target_period", "forward_price", "settlement"}


def inputs_from_upload(fundamentals: pd.DataFrame, curve: pd.DataFrame, date_col: str = "date",
                       group_col: Optional[str] = None) -> AsofInputs:
    """Uploaded CSVs: a fundamentals table (date, optional group, numeric drivers) and a curve table.

    The curve table needs ``observation_date`` (as-of), ``target_period`` (YYYY-MM),
    ``forward_price`` and ``settlement`` (repeated per target period) and, optionally, the same
    group column. A forward at settlement (horizon 0) is added where missing because the forward
    at settlement equals the settlement by definition.
    """
    missing = sorted(UPLOAD_CURVE_COLUMNS - set(curve.columns))
    if missing:
        raise ValueError(f"curve file is missing columns: {missing}")
    if date_col not in fundamentals.columns:
        raise ValueError(f"fundamentals file has no '{date_col}' column")
    f = fundamentals.copy()
    c = curve.copy()
    gcol = group_col if group_col and group_col in f.columns else None
    if gcol is None and "group" in f.columns:
        gcol = "group"
    f["group"] = f[gcol].astype(str) if gcol else "all"
    if gcol and gcol in c.columns:
        c["group"] = c[gcol].astype(str)
    elif "group" in c.columns:
        c["group"] = c["group"].astype(str)
    else:
        if f["group"].nunique() > 1:
            raise ValueError("fundamentals has several groups but the curve file has no group column")
        c["group"] = f["group"].iloc[0]
    c["observation_date"] = _month_start(c["observation_date"])
    c["target_period"] = c["target_period"].astype(str)
    c["target_ts"] = pd.PeriodIndex(c["target_period"], freq="M").to_timestamp()
    c["relative_horizon"] = ((c["target_ts"].dt.year - c["observation_date"].dt.year) * 12
                             + (c["target_ts"].dt.month - c["observation_date"].dt.month)).astype(int)
    settlements = c.groupby(["group", "target_period"], as_index=False)["settlement"].first()
    forwards = c.rename(columns={"forward_price": "forward_value"})[
        ["group", "observation_date", "target_period", "relative_horizon", "forward_value"]]
    forwards = forwards[(forwards.relative_horizon >= 0) & (forwards.relative_horizon <= MAX_HORIZON)]
    zero = settlements.assign(
        observation_date=pd.PeriodIndex(settlements["target_period"], freq="M").to_timestamp(),
        relative_horizon=0).rename(columns={"settlement": "forward_value"})
    have0 = set(map(tuple, forwards.loc[forwards.relative_horizon == 0, ["group", "target_period"]].to_numpy()))
    zero = zero[[(g, t) not in have0 for g, t in zip(zero["group"], zero["target_period"])]]
    forwards = pd.concat([forwards, zero[forwards.columns]], ignore_index=True)
    features = [c_ for c_ in f.columns
                if c_ not in (date_col, "group", gcol) and pd.api.types.is_numeric_dtype(f[c_])]
    if not features:
        raise ValueError("fundamentals file has no numeric driver columns")
    monthly = _monthly_frames(f, settlements, features, date_col, "group")
    return AsofInputs(monthly, forwards.reset_index(drop=True), settlements, features, "upload",
                      ["Uploaded data: fundamentals are averaged to months and the supplied "
                       "settlement is the outcome."])


# ------------------------------------------------------------------- vintage table


def build_vintage_table(monthly: pd.DataFrame, features: List[str], seed: int,
                        n_revisions: int = 2, revision_std: float = 0.02) -> pd.DataFrame:
    """Vintage rows for one group from ``create_vintage_data``, published one month after month end.

    The first release carries revision noise (2% of the value, shrinking to none at the final
    revision), so a row's earliest release is what was known when it first appeared.
    """
    from py_backtest.vintage_utils import create_vintage_data

    final = monthly[["date", *features, "settlement"]].copy()
    table = create_vintage_data(final, date_column="date", n_revisions=n_revisions,
                                revision_std=revision_std, revision_lag="1 month", seed=seed)
    table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)  # publication lag
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)


def _frames_for(table: pd.DataFrame, v: pd.Timestamp,
                max_horizon: int = MAX_HORIZON) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Point-in-time (fit, predict) frames at as-of month ``v`` with ``publication_date`` stamps.

    Fit rows are the latest release of each month published by ``v``. Predict rows cover
    months ``v..v+max_horizon`` using each month's earliest release as the driver forecast,
    stamped as published at ``v`` (assumption: drivers are forecast at their first-release value).
    """
    pub = table[table["as_of_date"] <= v]
    fit = pub.loc[pub.groupby("date")["as_of_date"].idxmax()].rename(columns={"as_of_date": "publication_date"})
    fit = fit.sort_values("date").reset_index(drop=True)
    horizon_end = v + pd.DateOffset(months=max_horizon)
    fut = table[(table["date"] >= v) & (table["date"] <= horizon_end)]
    pred = fut.loc[fut.groupby("date")["as_of_date"].idxmin()].drop(columns=["as_of_date", "settlement"])
    pred = pred.assign(publication_date=v).sort_values("date").reset_index(drop=True)
    return fit, pred


# ----------------------------------------------------------------------- candidates


class _DropMissingOutcome:
    """Workflow wrapper: drop rows with a missing outcome before fitting (point-in-time table).

    The vintage table holds forecast rows (no outcome yet) for the newest month; they must not
    reach a model as training rows.
    """

    def __init__(self, wf, outcome: str):
        self._wf = wf
        self._outcome = outcome

    def __getattr__(self, name):
        return getattr(self._wf, name)

    def fit(self, data: pd.DataFrame, **_unused):
        return self._wf.fit(data.dropna(subset=[self._outcome]).reset_index(drop=True))


def top_features(monthly: pd.DataFrame, features: List[str], n_rows: int, k: int = 5) -> List[str]:
    """Features most correlated with the settlement in the first ``n_rows`` months (first training window)."""
    head = monthly.head(n_rows)
    corr = head[features].apply(lambda s: abs(s.corr(head["settlement"]))).fillna(0.0)
    return list(corr.sort_values(ascending=False).index[:k])


def candidate_workflows(features: List[str], baseline_var: str, top: List[str]) -> Dict[str, Any]:
    from py_parsnip import arima_boost, linear_reg, rand_forest
    from py_recipes import recipe
    from py_workflows import workflow

    all_f = " + ".join(features)
    sample = pd.DataFrame(columns=[*features, "settlement"])
    ridge_recipe = recipe(f"settlement ~ {all_f}", sample).step_normalize()
    return {
        "baseline": workflow().add_formula(f"settlement ~ {baseline_var}").add_model(linear_reg()),
        "ridge": workflow().add_recipe(ridge_recipe).add_model(linear_reg(penalty=1.0, mixture=0.0)),
        "forest": workflow().add_formula(f"settlement ~ {all_f}").add_model(
            rand_forest(trees=200, min_n=3).set_mode("regression")),
        "arima_boost": workflow().add_formula(f"settlement ~ date + {' + '.join(top)}").add_model(
            arima_boost()),
    }


# ----------------------------------------------------------------------- statistics


def wilson(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    from py_backtest.backtest_results import wilson_interval

    return wilson_interval(successes, n, confidence)


def holm(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    m = int(np.isfinite(p).sum())
    adj = np.full(len(p), np.nan)
    run = 0.0
    for rank, i in enumerate(order[:m]):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return list(adj)


class _FrameView:
    """Minimal stand-in for a DivergencePanel: ``signal_ic`` / ``convergence_hit_rate`` only call ``to_dataframe``."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def to_dataframe(self) -> pd.DataFrame:
        return self._frame


def _slice_view(panel_df: pd.DataFrame, cutoff: pd.Timestamp, which: str) -> _FrameView:
    obs = pd.to_datetime(panel_df["observation_date"])
    keep = (panel_df["relative_horizon"] == 0) | ((obs <= cutoff) if which == "tuning" else (obs > cutoff))
    return _FrameView(panel_df[keep])


def _pooled_row(frame: pd.DataFrame) -> pd.Series:
    """The ``"(pooled)"`` row of a ``pooled=True`` signal_ic / convergence_hit_rate frame."""
    return frame.loc[frame["group"] == "(pooled)"].iloc[0]


def signal_table(panel_df: pd.DataFrame, cutoff: pd.Timestamp, which: str) -> List[Dict[str, Any]]:
    """IC and convergence hit rate per entry horizon with Spearman p, Holm adjustment and Wilson interval."""
    from scipy.stats import spearmanr

    from py_signals.tidymodels import _entry_exit, convergence_hit_rate, signal_ic

    view = _slice_view(panel_df, cutoff, which)
    rows = []
    for h in HORIZONS:
        # Pooled rows, so IC / hit rate / n describe the same rows as the pooled
        # Spearman p-value from _entry_exit (signal_ic returns one row per group).
        ic = _pooled_row(signal_ic(view, h, pooled=True))
        hr = _pooled_row(convergence_hit_rate(view, h, pooled=True))
        div, move, n = _entry_exit(view, h)
        p = float("nan")
        if n > 3:
            p = float(spearmanr(div.to_numpy(), move.to_numpy())[1])
        n_i = int(hr["n"])
        rate = float(hr["value"]) if n_i else float("nan")
        hits = int(round(rate * n_i)) if n_i else 0
        lo, hi = wilson(hits, n_i) if n_i else (float("nan"), float("nan"))
        rows.append({"slice": which, "horizon": h, "ic": float(ic["value"]), "p_value": p,
                     "hit_rate": rate, "ci_lower": lo, "ci_upper": hi, "n": n_i})
    adj = holm([r["p_value"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows


# --------------------------------------------------------------------- backtest stage


def make_cv(table: pd.DataFrame, initial: int, n_folds: int):
    """Monthly as-of VintageCV: a growing window, one fold per as-of month, 6 months assessed.

    ``step=1`` advances the origin one month per fold, so consecutive folds overlap.
    ``n_folds`` is the number of tuning as-of dates: the folds are exactly those months and
    no fold has an as-of date after the tuning cutoff.
    """
    from py_backtest import VintageCV

    return VintageCV(data=table, as_of_col="as_of_date", date_column="date", initial=initial,
                     assess=MAX_HORIZON, expanding=True, outcome_col="settlement",
                     future_predictors="first_release", step=1, slice_limit=n_folds)


def _reference(forwards: pd.DataFrame, group: str) -> pd.DataFrame:
    f = forwards[forwards["group"] == group]
    ref = f[f["relative_horizon"] > 0].copy()
    ref["vintage_date"] = pd.to_datetime(ref["observation_date"])
    ref["date"] = pd.PeriodIndex(ref["target_period"], freq="M").to_timestamp()
    return ref[["vintage_date", "date", "forward_value"]].rename(columns={"forward_value": "forward_price"})


def _pmap(func, items, n_jobs: int):
    """``parallel_map`` (loky processes); where processes cannot be spawned, threads; else a serial loop."""
    from concurrent.futures import ThreadPoolExecutor

    from py_workflows.parallel_utils import parallel_map

    items = list(items)

    def safe(item):
        try:
            return func(item)
        except Exception as exc:  # same contract as return_exceptions=True
            return exc

    if n_jobs > 1 and len(items) > 1:
        try:
            return parallel_map(func, items, n_jobs=n_jobs, return_exceptions=True)
        except (PermissionError, OSError):
            with ThreadPoolExecutor(max_workers=min(n_jobs, len(items))) as pool:
                return list(pool.map(safe, items))
    return [safe(i) for i in items]


def _backtest_task(args):
    """Worker (runs in a loky process): backtest the candidates for one group."""
    from py_workflowsets import WorkflowSet
    from py_yardstick import mae, metric_set, rmse

    label, table, features, baseline_var, top, initial, n_folds, ref = args
    base = candidate_workflows(features, baseline_var, top)
    mset = metric_set(rmse, mae)
    cv = make_cv(table, initial, n_folds)
    ws = WorkflowSet.from_workflows(list(base.items()))
    for i in base:
        ws.workflows[i] = _DropMissingOutcome(base[i], "settlement")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = ws.fit_backtests(cv, metrics=mset, suppress_warnings=True)
        preds = bt.collect_predictions_by_horizon(zero_based=True)
        out = {"errors": dict(bt.errors), "preds": None, "dir": None, "asof": None, "metrics": None}
        if not preds.empty:
            preds["group"] = label
            m = bt.collect_metrics(by_vintage=True)
            m["group"] = label
            out.update(preds=preds, dir=bt.compute_directional_accuracy(ref, by="horizon"),
                       asof=bt.compute_directional_accuracy(ref, by="asof"), metrics=m)
    return out


def run_backtests(inputs: AsofInputs, tables: Dict[str, pd.DataFrame], initial: int, n_folds: int,
                  baseline_var: str, top: List[str], seed: int,
                  progress: Callable[[str], None] = lambda s: None, n_jobs: int = 1):
    """Backtest every candidate on the tuning as-of dates (groups run in parallel).

    Returns (predictions, direction parts, as-of direction parts, fold metrics, errors).
    """
    groups = sorted(tables)
    tasks = [(g, tables[g], inputs.features, baseline_var, top, initial, n_folds,
              _reference(inputs.forwards, g)) for g in groups]
    errors: Dict[str, str] = {}
    progress(f"Backtesting candidates on {len(groups)} groups")
    results = _pmap(_backtest_task, tasks, min(n_jobs, len(tasks)))
    parts = []
    for task, res in zip(tasks, results):
        if isinstance(res, BaseException):
            errors[f"group {task[0]}"] = f"{type(res).__name__}: {res}"
            continue
        errors.update(res["errors"])
        if res["preds"] is not None:
            parts.append(res)
    if not parts:
        raise ValueError("no candidate produced backtest predictions: " + "; ".join(errors.values()))
    preds = pd.concat([r["preds"] for r in parts], ignore_index=True)
    preds["horizon"] = preds["relative_horizon"].str.extract(r"(\d+)")[0].astype(int)
    return (preds, [r["dir"] for r in parts], [r["asof"] for r in parts],
            [r["metrics"] for r in parts], errors)


def error_table(preds: pd.DataFrame) -> pd.DataFrame:
    p = preds.assign(sq=(preds["actual"] - preds[".pred"]) ** 2, ab=(preds["actual"] - preds[".pred"]).abs())
    g = p.groupby(["wflow_id", "horizon"]).agg(rmse=("sq", lambda s: float(np.sqrt(s.mean()))),
                                               mae=("ab", "mean"), n=("sq", "size")).reset_index()
    return g.rename(columns={"wflow_id": "candidate"})


def pool_direction(parts: List[pd.DataFrame], by_asof: bool = False) -> pd.DataFrame:
    d = pd.concat([x for x in parts if len(x)], ignore_index=True) if parts else pd.DataFrame()
    if d.empty:
        return d
    d = d.assign(horizon=d["relative_horizon"].str.extract(r"(\d+)")[0].astype(int))
    keys = ["wflow_id", "horizon"] + (["vintage_date"] if by_asof else [])
    g = d.groupby(keys).agg(n=("n", "sum"), n_hits=("n_hits", "sum"), n_asof=("n_asof", "max")).reset_index()
    g["hit_rate"] = g["n_hits"] / g["n"]
    ci = [wilson(int(k), int(n)) for k, n in zip(g["n_hits"], g["n"])]
    g["ci_lower"] = [c[0] for c in ci]
    g["ci_upper"] = [c[1] for c in ci]
    return g.rename(columns={"wflow_id": "candidate"})


def select_candidates(fold_metrics: List[pd.DataFrame], asof_dir: pd.DataFrame, direction: pd.DataFrame,
                      sigma: float, ids: List[str]) -> Dict[str, Any]:
    """Pareto (rmse down, hit rate up) over the tuning folds, then desirability with explicit bounds."""
    from py_workflowsets import WorkflowSet
    from py_workflowsets.workflowset import WorkflowSetResults

    fm = pd.concat(fold_metrics, ignore_index=True)
    fm = fm[fm["metric"] == "rmse"][["wflow_id", "vintage_date", "value"]].rename(columns={"value": "rmse"})
    fm = fm.groupby(["wflow_id", "vintage_date"], as_index=False)["rmse"].mean()
    per_fold = asof_dir.groupby(["candidate", "vintage_date"], as_index=False).agg(
        hits=("n_hits", "sum"), n=("n", "sum"))
    per_fold["hit_rate"] = per_fold["hits"] / per_fold["n"]
    results = []
    present = sorted(set(fm["wflow_id"]) & set(per_fold["candidate"]))
    for cid in present:
        m1 = fm[fm["wflow_id"] == cid][["rmse"]].rename(columns={"rmse": "value"}).assign(metric="rmse")
        m2 = per_fold[per_fold["candidate"] == cid][["hit_rate"]].rename(
            columns={"hit_rate": "value"}).assign(metric="hit_rate")
        results.append({"wflow_id": cid, "metrics": pd.concat([m1, m2], ignore_index=True)})
    ws = WorkflowSet.from_workflows([(i, _InfoOnly(i)) for i in present])
    wsr = WorkflowSetResults(results=results, workflow_set=ws, metrics=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pareto = wsr.pareto({"rmse": "minimize", "hit_rate": "maximize"}, return_all=True)
        targets = {"rmse": {"goal": "minimize", "low": 0.35 * sigma, "high": 1.0 * sigma},
                   "hit_rate": {"goal": "maximize", "low": 0.5, "high": 0.75}}
        des = wsr.desirability(targets)
    front = set(pareto.loc[pareto["pareto_rank"] == 0, "wflow_id"])
    ranked = des[des["wflow_id"].isin(front)].sort_values(["desirability"], ascending=False)
    pooled = direction.groupby("candidate").agg(n=("n", "sum"), n_hits=("n_hits", "sum")).reset_index()
    pooled["hit_rate"] = pooled["n_hits"] / pooled["n"]
    pooled["ci_lower"] = [wilson(int(k), int(n))[0] for k, n in zip(pooled["n_hits"], pooled["n"])]
    base_rate = float(pooled.loc[pooled["candidate"] == "baseline", "hit_rate"].iloc[0]) \
        if (pooled["candidate"] == "baseline").any() else float("nan")
    beats = {r.candidate: bool(r.ci_lower > base_rate) if r.candidate != "baseline" else None
             for r in pooled.itertuples()}
    chosen = str(ranked["wflow_id"].iloc[0]) if len(ranked) else (present[0] if present else None)
    keep = ["wflow_id", "pareto_rank", "rmse", "hit_rate"]
    return {
        "pareto": json.loads(pareto[keep].to_json(orient="records")),
        "desirability": json.loads(des[["rank", "wflow_id", "desirability", "d_rmse", "d_hit_rate"]]
                                   .to_json(orient="records")),
        "chosen": chosen,
        "beats_baseline": beats,
        "targets": targets,
        "pooled_direction": json.loads(pooled.to_json(orient="records")),
    }


class _InfoOnly:
    """Placeholder carrying only what ``WorkflowSet.from_workflows`` reads for its info table."""

    def __init__(self, name: str):
        self.preprocessor = "formula"
        self.spec = type("S", (), {"model_type": CANDIDATES.get(name, {}).get("family", name)})()


# ---------------------------------------------------------------------- panel stage


def _fair_task(args):
    """Worker: refit the chosen candidate at one as-of month for every group; return predictions."""
    chosen, features, baseline_var, top, v, frames = args
    wf = candidate_workflows(features, baseline_var, top)[chosen]
    groups = sorted(frames)
    out: Dict[str, np.ndarray] = {}
    drop = lambda df: df.drop(columns=["publication_date"])  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in groups:
            fitted = wf.fit(drop(frames[g][0]))
            out[g] = fitted.predict(drop(frames[g][1]))[".pred"].to_numpy()
    return v, out


def fair_value_panels(inputs: AsofInputs, tables: Dict[str, pd.DataFrame], chosen: str,
                      baseline_var: str, top: List[str], vintages: List[pd.Timestamp], cutoff: pd.Timestamp,
                      progress: Callable[[str], None] = lambda s: None, n_jobs: int = 1):
    """Refit the chosen candidate at every as-of month; align fair values with forwards and settlements.

    Returns (full_panel_df, tuning_panels {group: DivergencePanel}). ``VintageIntegrityError`` propagates.
    """
    from py_signals import ForwardCurve, Settlements, align
    from py_signals.tidymodels import vintaged_forecast_from_predictions
    groups = sorted(tables)
    all_frames = {v: {g: _frames_for(tables[g], v) for g in groups} for v in vintages}
    progress(f"Refitting {chosen} at {len(vintages)} as-of dates")
    tasks = [(chosen, inputs.features, baseline_var, top, v, all_frames[v]) for v in vintages]
    results = _pmap(_fair_task, tasks, n_jobs)
    per_vintage: Dict[str, Dict[pd.Timestamp, Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]]] = {g: {} for g in groups}
    for task, res in zip(tasks, results):
        if isinstance(res, BaseException):
            raise res
        v, preds = res
        for g in groups:
            per_vintage[g][v] = (all_frames[v][g][0], all_frames[v][g][1], preds[g])

    def build(g: str, keep: List[pd.Timestamp]):
        pv = {v: per_vintage[g][v] for v in keep}
        vf = vintaged_forecast_from_predictions(pv, product_type="spread")
        fwd = inputs.forwards[(inputs.forwards["group"] == g) & (inputs.forwards["observation_date"].isin(keep))]
        fc = ForwardCurve.from_dataframe(fwd, observation_date="observation_date",
                                         target_period="target_period", value_col="forward_value",
                                         product_type="spread")
        st = Settlements.from_dataframe(inputs.settlements[inputs.settlements["group"] == g],
                                        settlement_period="target_period", value_col="settlement",
                                        product_type="spread")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return align(vf, fc, st)

    full_parts, tuning_panels = [], {}
    tuning_v = [v for v in vintages if v <= cutoff]
    for g in groups:
        full_parts.append(build(g, list(vintages)).to_dataframe().assign(group=g))
        tuning_panels[g] = build(g, tuning_v)
    return pd.concat(full_parts, ignore_index=True), tuning_panels


def divergence_summary(panel_df: pd.DataFrame, cutoff: pd.Timestamp) -> List[Dict[str, Any]]:
    """Mean absolute divergence, forward error and fair-value error by months to settlement (tuning slice)."""
    d = panel_df[(pd.to_datetime(panel_df["observation_date"]) <= cutoff)
                 | (panel_df["relative_horizon"] == 0)].copy()
    settle = panel_df.loc[panel_df["relative_horizon"] == 0].groupby(["group", "target_period"])[
        "settlement_value"].first().rename("settle")
    d = d.join(settle, on=["group", "target_period"])
    d = d[(d["relative_horizon"] > 0) & d["settle"].notna()]
    rows = []
    for h, g in d.groupby("relative_horizon"):
        rows.append({"horizon": int(h), "n": int(len(g)),
                     "mean_abs_divergence": float(g["divergence"].abs().mean()),
                     "mean_abs_forward_error": float((g["forward_value"] - g["settle"]).abs().mean()),
                     "mean_abs_fair_error": float((g["fundamental_value"] - g["settle"]).abs().mean())})
    return rows


def validation_report(tuning_panels: Dict[str, Any]) -> Dict[str, Any]:
    """py_signals ``validate_signal`` per group on the tuning panel; failures are reported, never hidden."""
    from services.signals_serializer import to_jsonable

    out: Dict[str, Any] = {}
    for g, panel in tuning_panels.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = panel.validate_signal(tests=["predictive_power", "stability", "walk_forward"])
            out[g] = {"verdict": to_jsonable(getattr(res, "overall_verdict", None)),
                      "summary": to_jsonable(res.summary()) if hasattr(res, "summary") else None}
        except Exception as exc:  # reported to the user
            out[g] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


# ----------------------------------------------------------------------- trading


def _equity(ledger: pd.DataFrame) -> Dict[str, List[Any]]:
    if ledger.empty:
        return {"date": [], "cum_pnl": [], "drawdown": []}
    led = ledger.sort_values(["exit_date", "entry_date"])
    cum = led["net_pnl"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return {"date": [f"{d:%Y-%m-%d}" for d in pd.to_datetime(led["exit_date"])],
            "cum_pnl": [float(x) for x in cum], "drawdown": [float(x) for x in (peak - cum)]}


def _ledger_records(ledger: pd.DataFrame) -> List[Dict[str, Any]]:
    from services.signals_serializer import to_jsonable

    return to_jsonable(ledger)


def trade_stage(panel_df: pd.DataFrame, cutoff: pd.Timestamp, entry_horizon: Optional[int],
                overrides: Dict[str, Optional[float]], config_key: str, seed: int) -> Dict[str, Any]:
    from py_signals.analysis.trading import default_trade_params, random_entry_baseline, simulate_trades
    from services.signals_serializer import to_jsonable

    if entry_horizon is None:
        return {"status": "no_entry_horizon",
                "message": "No horizon passes the pre-registered rule on the tuning slice "
                           "(highest IC whose hit-rate interval excludes 0.5), so no trades are simulated."}
    obs = pd.to_datetime(panel_df["observation_date"])
    tuning_df = panel_df[obs <= cutoff]
    defaults = default_trade_params(tuning_df, tuning_fraction=1.0, entry_horizon=entry_horizon)
    params = {k: defaults[k] for k in TRADE_PARAM_KEYS}
    edited = []
    for k, v in (overrides or {}).items():
        if k in params and v is not None and not (isinstance(v, float) and np.isnan(v)):
            if abs(float(v) - float(params[k])) > 1e-12:
                edited.append(k)
            params[k] = float(v)
    if not params["entry_threshold"] or not np.isfinite(params["entry_threshold"]):
        raise ValueError("entry threshold could not be derived on the tuning slice")
    start, end = obs.min(), obs.max()
    tune = simulate_trades(panel_df, entry_horizon, params["entry_threshold"], params["cost_per_trade"],
                           params["exit_fraction"], params["stop_multiple"], params["slippage_frac"],
                           entry_date_range=(start, cutoff))
    hold = simulate_trades(panel_df, entry_horizon, params["entry_threshold"], params["cost_per_trade"],
                           params["exit_fraction"], params["stop_multiple"], params["slippage_frac"],
                           entry_date_range=(cutoff + pd.Timedelta(days=1), end))
    with _holdout_lock:
        _holdout_scores[config_key] = _holdout_scores.get(config_key, 0) + 1
        scored = _holdout_scores[config_key]
    base_h = random_entry_baseline(hold, n_sims=1000, seed=seed) if len(hold.ledger) else None
    base_t = random_entry_baseline(tune, n_sims=1000, seed=seed) if len(tune.ledger) else None
    gates = {
        "holdout_pnl_positive": bool(hold.metrics.get("total_pnl", 0) > 0),
        "above_random_p95": bool(base_h is not None and base_h["percentile"] >= RANDOM_ENTRY_GATE),
    }
    notes = [f"Holdout scored {scored} time(s) for this configuration."]
    if scored > 1:
        notes.append("The holdout has been scored more than once for this configuration; treat it as "
                     "no longer a clean out-of-sample test.")
    return {
        "status": "ok",
        "entry_horizon": entry_horizon,
        "params": to_jsonable(params),
        "defaults": to_jsonable({k: defaults[k] for k in TRADE_PARAM_KEYS}),
        "edited": edited,
        "assumptions": defaults["assumptions"] + (["User-edited: " + ", ".join(edited)] if edited else []),
        "tuning": {"metrics": to_jsonable(tune.metrics), "equity": _equity(tune.ledger),
                   "baseline": to_jsonable(base_t), "ledger": _ledger_records(tune.ledger)},
        "holdout": {"metrics": to_jsonable(hold.metrics), "equity": _equity(hold.ledger),
                    "baseline": to_jsonable(base_h), "ledger": _ledger_records(hold.ledger)},
        "gates": gates,
        "holdout_scored_count": scored,
        "notes": notes,
    }


# ----------------------------------------------------------------------- figures


def build_figures(res: Dict[str, Any], panel_df: pd.DataFrame, cutoff: pd.Timestamp) -> Dict[str, Dict[str, Any]]:
    import plotly.graph_objects as go

    figs: Dict[str, Any] = {}

    def done(kind: str, fig: "go.Figure", title: str, x: str, y: str):
        # The legend docks at the bottom of the figure and the x axis reserves room for its
        # title above it, so the two never share a line whatever the legend's height.
        fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, margin=dict(l=50, r=20, t=50, b=40),
                          legend=dict(orientation="h", yref="container", y=0, yanchor="bottom",
                                      x=0, xanchor="left"))
        fig.update_xaxes(automargin=True)
        figs[kind] = json.loads(fig.to_json())

    fig = go.Figure()
    for cid, g in pd.DataFrame(res["error_by_horizon"]).groupby("candidate"):
        fig.add_scatter(x=g["horizon"], y=g["rmse"], mode="lines+markers",
                        name=CANDIDATES.get(cid, {}).get("label", cid))
    done("error_by_horizon", fig, "Settlement forecast error by months ahead (tuning folds)", "Months ahead", "RMSE")

    d = pd.DataFrame(res["direction_by_horizon"])
    fig = go.Figure()
    for cid, g in d.groupby("candidate"):
        fig.add_scatter(x=g["horizon"], y=g["hit_rate"], mode="lines+markers", name=CANDIDATES.get(cid, {}).get("label", cid),
                        error_y=dict(type="data", symmetric=False, array=(g["ci_upper"] - g["hit_rate"]),
                                     arrayminus=(g["hit_rate"] - g["ci_lower"])))
    fig.add_hline(y=0.5, line_dash="dot")
    done("direction_by_horizon", fig, "Direction hit rate (fair value vs forward), Wilson 95%", "Months ahead", "Hit rate")

    obs = pd.to_datetime(panel_df["observation_date"])
    tuning = panel_df[(obs <= cutoff) | (panel_df["relative_horizon"] == 0)]
    fig = go.Figure()
    coh = tuning.groupby(["group", "target_period"])
    shown = 0
    for (_, _), g in coh:
        gg = g.sort_values("relative_horizon", ascending=False)
        if gg["relative_horizon"].nunique() == MAX_HORIZON + 1 and shown < 25:
            fig.add_scatter(x=gg["relative_horizon"], y=gg["divergence"], mode="lines",
                            line=dict(width=1), opacity=0.35, showlegend=False)
            shown += 1
    ds = pd.DataFrame(res["divergence_summary"])
    if len(ds):
        fig.add_scatter(x=ds["horizon"], y=ds["mean_abs_divergence"], mode="lines+markers",
                        name="Mean |divergence|", line=dict(width=3))
    fig.update_xaxes(autorange="reversed")
    done("divergence_paths", fig, "Divergence (fair value - forward) by months to settlement", "Months to settlement", "Divergence")

    fig = go.Figure()
    if len(ds):
        fig.add_scatter(x=ds["horizon"], y=ds["mean_abs_forward_error"], mode="lines+markers", name="|forward - settlement|")
        fig.add_scatter(x=ds["horizon"], y=ds["mean_abs_fair_error"], mode="lines+markers", name="|fair value - settlement|")
    fig.update_xaxes(autorange="reversed")
    done("convergence_paths", fig, "Convergence to settlement (tuning slice)", "Months to settlement", "Mean absolute error")

    sig = pd.DataFrame(res["signal_by_horizon"])
    fig = go.Figure()
    for sl, g in sig.groupby("slice"):
        fig.add_bar(x=g["horizon"], y=g["ic"], name=sl)
    done("ic_by_horizon", fig, "Signal IC by entry horizon", "Entry horizon (months ahead)", "Spearman IC")
    fig = go.Figure()
    for sl, g in sig.groupby("slice"):
        fig.add_scatter(x=g["horizon"], y=g["hit_rate"], mode="lines+markers", name=sl,
                        error_y=dict(type="data", symmetric=False, array=(g["ci_upper"] - g["hit_rate"]),
                                     arrayminus=(g["hit_rate"] - g["ci_lower"])))
    fig.add_hline(y=0.5, line_dash="dot")
    done("hit_rate_by_horizon", fig, "Convergence hit rate by entry horizon", "Entry horizon (months ahead)", "Hit rate")

    trade = res.get("trade") or {}
    for kind, key, title, ylab in (("equity_curve", "cum_pnl", "Cumulative net PnL", "Net PnL"),
                                   ("drawdown", "drawdown", "Drawdown", "Drawdown")):
        fig = go.Figure()
        for sl in ("tuning", "holdout"):
            eq = (trade.get(sl) or {}).get("equity") or {"date": [], key: []}
            if eq["date"]:
                fig.add_scatter(x=eq["date"], y=eq[key], mode="lines", line_shape="hv", name=sl)
        done(kind, fig, title, "Exit date", ylab)
    return figs


# --------------------------------------------------------------------------- job


@dataclass
class AsofConfig:
    data_source: str = "generated"
    planted_strength: float = 1.0
    seed: int = 42
    n_samples: int = 1800
    n_groups: int = 2
    noise_scale: float = 0.35
    min_train_months: int = 18
    n_jobs: int = 4
    variants: Tuple[str, ...] = VARIANTS
    trade_overrides: Dict[str, Optional[float]] = field(default_factory=dict)

    def fingerprint(self, variant: str) -> str:
        key = {k: v for k, v in self.__dict__.items() if k not in ("trade_overrides", "variants", "n_jobs")}
        key["variant"] = variant
        return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_variant(inputs: AsofInputs, cfg: AsofConfig, variant_label: str,
                progress: Callable[[str], None] = lambda s: None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    groups = sorted(inputs.monthly)
    n_months = min(len(m) for m in inputs.monthly.values())
    initial = cfg.min_train_months
    months = list(inputs.monthly[groups[0]]["date"])[:n_months]
    n_all = len(months) - MAX_HORIZON - initial + 1
    if n_all < 8:
        raise ValueError(f"need more months: {n_months} months give {max(n_all, 0)} as-of dates "
                         f"with a {initial}-month first training window and {MAX_HORIZON}-month horizon (min 8)")
    vintages = months[initial - 1: initial - 1 + n_all]
    k = max(1, int(np.floor(len(vintages) * TUNING_FRACTION)))
    cutoff = vintages[k - 1]

    tables = {g: build_vintage_table(inputs.monthly[g].head(n_months), inputs.features, cfg.seed + i)
              for i, g in enumerate(groups)}
    pooled_first = pd.concat([inputs.monthly[g].head(initial) for g in groups], ignore_index=True)
    corr = pooled_first[inputs.features].apply(lambda s: abs(s.corr(pooled_first["settlement"]))).fillna(0.0)
    baseline_var = str(corr.idxmax())
    top = list(corr.sort_values(ascending=False).index[:5])
    sigma = float(pd.concat([inputs.monthly[g]["settlement"].head(initial + k) for g in groups]).std(ddof=1))

    progress("Stage 2: candidate backtests on the tuning as-of dates")
    preds, dir_parts, asof_parts, fold_metrics, errors = run_backtests(
        inputs, tables, initial, k, baseline_var, top, cfg.seed, progress, cfg.n_jobs)
    err = error_table(preds)
    direction = pool_direction(dir_parts)
    asof_dir = pool_direction(asof_parts, by_asof=True)

    progress("Stage 2: Pareto and desirability selection")
    sel = select_candidates(fold_metrics, asof_dir, direction, sigma, sorted(set(err["candidate"])))
    chosen = sel["chosen"]

    progress(f"Stage 3: fair values for {chosen} at {len(vintages)} as-of dates")
    panel_df, tuning_panels = fair_value_panels(inputs, tables, chosen, baseline_var, top, vintages, cutoff, progress, cfg.n_jobs)

    progress("Stage 3/4: signal strength, validation")
    tuning_sig = signal_table(panel_df, cutoff, "tuning")
    entry = None
    for r in sorted(tuning_sig, key=lambda r: -(r["ic"] if np.isfinite(r["ic"]) else -9)):
        if np.isfinite(r["ic"]) and r["ic"] > 0 and r["ci_lower"] > 0.5:
            entry = r["horizon"]
            break
    detected = any(np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05 and r["ic"] > 0 for r in tuning_sig)
    holdout_sig = signal_table(panel_df, cutoff, "holdout")
    validation = validation_report(tuning_panels)

    progress("Stage 5: trade simulation")
    trade = trade_stage(panel_df, cutoff, entry, cfg.trade_overrides, cfg.fingerprint(variant_label), cfg.seed)

    res: Dict[str, Any] = {
        "variant": variant_label,
        "source": inputs.source,
        "groups": groups,
        "n_months": n_months,
        "n_asof_dates": len(vintages),
        "n_tuning_asof": k,
        "n_holdout_asof": len(vintages) - k,
        "tuning_cutoff": f"{cutoff:%Y-%m-%d}",
        "baseline_variable": baseline_var,
        "top_features": top,
        "candidates": [{"id": c, **CANDIDATES[c]} for c in CANDIDATES],
        "candidate_errors": errors,
        "error_by_horizon": json.loads(err.to_json(orient="records")),
        "direction_by_horizon": json.loads(
            direction[["candidate", "horizon", "n", "n_hits", "hit_rate", "ci_lower", "ci_upper", "n_asof"]]
            .to_json(orient="records")),
        "selection": sel,
        "signal_by_horizon": tuning_sig + holdout_sig,
        "entry_horizon": entry,
        "entry_rule": "highest tuning-slice signal IC whose hit-rate Wilson interval excludes 0.5",
        "signal_detected": bool(detected),
        "n_trials": len(HORIZONS),
        "validation": validation,
        "divergence_summary": divergence_summary(panel_df, cutoff),
        "trade": trade,
    }
    from services.signals_serializer import to_jsonable

    res = to_jsonable(res)
    figures = build_figures(res, panel_df, cutoff)
    return res, figures


ASSUMPTIONS = [
    "Driver values for future months are their first release (realised monthly mean plus 2% first-release "
    "noise), treated as forecasts issued at the as-of month: near-perfect driver foresight, not strictly "
    "point-in-time for the drivers. Fits and outcomes are strictly point-in-time.",
    "Actuals are published one month after month end, with revisions from create_vintage_data (2% first-release noise).",
    "Models, signal horizon and trade defaults use the first 75% of as-of dates only; targets of the last "
    "tuning as-of dates settle up to 6 months after the cutoff.",
    "Selection bounds for desirability: RMSE 0.35 to 1.0 settlement std, hit rate 0.5 to 0.75.",
    "Trade parameters (entry threshold, cost, exit fraction, stop, slippage) are assumptions, not market facts.",
]


def run_job(cfg: AsofConfig, fundamentals: Optional[pd.DataFrame] = None, curve: Optional[pd.DataFrame] = None,
            progress: Callable[[str], None] = lambda s: None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run all requested variants. Returns (result_json, {variant: {kind: plotly figure json}}).

    ``assumptions`` is the source-independent list plus the notes of the inputs that were run.
    """
    out: Dict[str, Any] = {}
    figs: Dict[str, Any] = {}
    notes: List[str] = []
    if cfg.data_source == "upload":
        if fundamentals is None or curve is None:
            raise ValueError("upload mode needs a fundamentals file and a curve file")
        progress("Reading uploaded data")
        inputs = inputs_from_upload(fundamentals, curve)
        notes.extend(inputs.notes)
        out["uploaded"], figs["uploaded"] = run_variant(inputs, cfg, "uploaded", progress)
    else:
        if cfg.planted_strength < 0:
            raise ValueError("planted_strength must be >= 0")
        daily = generate_daily(cfg.n_samples, cfg.seed, cfg.n_groups)
        for variant in cfg.variants:
            progress(f"Generating {variant} data")
            inputs = inputs_from_generator(variant, cfg.planted_strength, cfg.seed, cfg.n_samples,
                                           cfg.n_groups, cfg.noise_scale, daily=daily)
            notes.extend(n for n in inputs.notes if n not in notes)
            out[variant], figs[variant] = run_variant(inputs, cfg, variant, progress)
    comparison = compare_variants(out)
    return {"label": SIGNAL_LABEL, "config": _config_json(cfg), "variants": out, "comparison": comparison,
            "assumptions": ASSUMPTIONS + notes}, figs


def compare_variants(variants: Dict[str, Any]) -> Dict[str, Any]:
    if "planted" not in variants or "null" not in variants:
        return {"available": False}
    p, n = variants["planted"], variants["null"]

    def pnl(v):
        t = v["trade"]
        return t["holdout"]["metrics"].get("total_pnl") if t.get("status") == "ok" else None

    survives = bool(p["signal_detected"]) and not bool(n["signal_detected"])
    if p["signal_detected"] and not n["signal_detected"]:
        verdict = "The planted signal is detected and the null variant shows no Holm-significant horizon."
    elif p["signal_detected"] and n["signal_detected"]:
        verdict = ("Both variants show a Holm-significant horizon. The null result is a false positive "
                   "(Spearman p ignores overlap dependence); do not trust the planted result without a block "
                   "bootstrap.")
    elif n["signal_detected"]:
        verdict = "Only the null variant shows a signal: the pipeline is not trustworthy on this configuration."
    else:
        verdict = "No variant shows a Holm-significant horizon; the planted effect may be too weak for this sample."
    return {"available": True, "signal_survives_null": survives, "planted_detected": p["signal_detected"],
            "null_detected": n["signal_detected"], "planted_holdout_pnl": pnl(p), "null_holdout_pnl": pnl(n),
            "verdict": verdict}


def _config_json(cfg: AsofConfig) -> Dict[str, Any]:
    d = {k: v for k, v in cfg.__dict__.items()}
    d["variants"] = list(cfg.variants)
    return d
