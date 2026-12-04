"""Shared data, vintage cache, and belief-state I/O for the gdist notebooks.

Modeling steps stay in the notebooks. This module only loads the synthetic
panel, freezes one vintage draw, and records each notebook's posterior.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

# fcntl is POSIX-only; msvcrt is Windows-only. Importing either unconditionally
# breaks collection of the gdist helper tests on the other platform.
try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
DATA_CSV = REPO / "_md" / "__data" / "gdist_fvm_synthetic.csv"
STATE = Path(__file__).resolve().parent / "_state"
VINTAGE_PATH = STATE / "gdist_vintage.parquet"
BACKTEST_PATH = STATE / "small_backtest.pkl"
FIGURES = STATE / "figures"

TARGET_RAW = "target_gasoil_spread_m2m3"
TARGET = "target"

# Structural mean in generate_gdist_fvm_synthetic._one_series. Noise is N(0, 8).
PARENTS = [
    "diesel_crack",
    "brent",
    "crude_inventory_days",
    "refinery_utilization",
    "seasonal_factor",
    "winter_indicator",
    "product_inventory_days",
    "demand_index",
    "supply_index",
]
NON_PARENTS = [
    "wti",
    "dubai",
    "gasoline_crack",
    "jet_crack",
    "temperature",
    "economic_growth",
    "industrial_production",
    "shipping_cost",
    "port_congestion",
    "volatility_index",
    "speculation_ratio",
]
FORMULA_TRUE = (
    "target ~ diesel_crack + brent + crude_inventory_days + refinery_utilization "
    "+ seasonal_factor + winter_indicator + product_inventory_days + demand_index "
    "+ supply_index"
)
FORMULA_CORE = "target ~ diesel_crack + brent + refinery_utilization"


def ensure_csv() -> Path:
    """Write the synthetic CSV if it is missing. The generator is the only row source."""
    if DATA_CSV.exists():
        return DATA_CSV
    import runpy

    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    runpy.run_path(str(GENERATOR), run_name="__main__")
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Generator did not write {DATA_CSV}")
    return DATA_CSV


def load_gdist(group: Optional[str] = None) -> pd.DataFrame:
    """Load the panel, rename the outcome to ``target``, optionally filter one group.

    The CSV keeps ``target_gasoil_spread_m2m3`` for the dashboard harness.
    Leaving that column beside ``target`` makes ``target ~ .`` train on a
    copy of the outcome. The alias is dropped after the rename.
    """
    ensure_csv()
    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    df[TARGET] = df[TARGET_RAW]
    df = df.drop(columns=[TARGET_RAW])
    df = df.sort_values(["date", "group"]).reset_index(drop=True)
    if group is not None:
        df = df.loc[df["group"] == group].reset_index(drop=True)
    return df


def one_series(group: str = "GOE_NW", rows: Optional[int] = None) -> pd.DataFrame:
    """One plant's daily series, optionally the last ``rows`` observations."""
    df = load_gdist(group)
    if rows is not None:
        df = df.tail(int(rows)).reset_index(drop=True)
    return df


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Month-start means. Shortens raw-path time-series fits without changing the DGP."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if "group" in frame.columns and frame["group"].nunique() > 1:
        parts = []
        for name, part in frame.groupby("group", sort=True):
            agg = part.set_index("date").resample("MS").mean(numeric_only=True)
            agg["group"] = name
            parts.append(agg.reset_index())
        out = pd.concat(parts, ignore_index=True)
    else:
        group_name = frame["group"].iloc[0] if "group" in frame.columns else None
        out = frame.set_index("date").resample("MS").mean(numeric_only=True).reset_index()
        if group_name is not None:
            out["group"] = group_name
    return out.sort_values(["date"] + (["group"] if "group" in out.columns else [])).reset_index(
        drop=True
    )


def score_pred(truth: pd.Series, estimate: pd.Series) -> pd.DataFrame:
    """RMSE, MAE, and R-squared on aligned positional values."""
    from py_yardstick import mae, r_squared, rmse

    y = pd.Series(truth).reset_index(drop=True).astype(float)
    yhat = pd.Series(estimate).reset_index(drop=True).astype(float)
    mask = y.notna() & yhat.notna()
    y, yhat = y[mask], yhat[mask]
    frames = [fn(y, yhat) for fn in (rmse, mae, r_squared)]
    return pd.concat(frames, ignore_index=True)


def metric_rows(frame: pd.DataFrame, split: str) -> list[dict[str, Any]]:
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {"metric": str(row["metric"]), "split": split, "value": float(row["value"])}
        )
    return rows


def parent_recovery(selected: list[str]) -> dict[str, list[str]]:
    chosen = set(selected)
    return {
        "selected_features": list(selected),
        "true_positive_parents": [name for name in PARENTS if name in chosen],
        "false_positive_non_parents": [name for name in NON_PARENTS if name in chosen],
    }


def ensure_vintage(force: bool = False) -> pd.DataFrame:
    """One seeded vintage draw for the whole as-of track."""
    if VINTAGE_PATH.exists() and not force:
        cached = pd.read_parquet(VINTAGE_PATH)
        # Caches written before load_gdist dropped the outcome alias still carry
        # it; a copy of the target beside ``target`` leaks into ``target ~ .``.
        return cached.drop(columns=[TARGET_RAW], errors="ignore")
    from py_backtest import create_vintage_data, validate_vintage_data

    final = load_gdist()
    vintage = create_vintage_data(
        final_data=final,
        date_column="date",
        n_revisions=3,
        revision_std=0.05,
        revision_lag="1 month",
        as_of_col="as_of_date",
        seed=42,
    )
    validate_vintage_data(vintage, as_of_col="as_of_date", date_column="date")
    STATE.mkdir(parents=True, exist_ok=True)
    vintage.to_parquet(VINTAGE_PATH, index=False)
    return vintage


def record_belief(track: str, notebook: str, payload: dict[str, Any]) -> Path:
    """Write one shard and merge it into the track belief file."""
    if track not in {"final", "asof", "e2e"}:
        raise ValueError(f"track must be 'final', 'asof' or 'e2e', got {track!r}")
    shard_dir = STATE / "shards" / track
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / f"{notebook}.json"
    body = dict(payload)
    body["notebook"] = notebook
    shard.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    return _merge_beliefs(track)


def _acquire_belief_lock(lock) -> None:
    """Exclusive lock. POSIX uses flock; Windows locks one byte via msvcrt."""
    if fcntl is not None:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return
    lock.seek(0, os.SEEK_END)
    if lock.tell() == 0:
        lock.write(b"\0")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)


def _release_belief_lock(lock) -> None:
    if fcntl is not None:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        return
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _merge_beliefs(track: str) -> Path:
    shard_dir = STATE / "shards" / track
    dest = STATE / f"belief_{track}.json"
    lock_path = STATE / f"belief_{track}.lock"
    STATE.mkdir(parents=True, exist_ok=True)
    # Binary mode: msvcrt.locking refuses a text-mode file.
    with open(lock_path, "a+b") as lock:
        _acquire_belief_lock(lock)
        try:
            merged: dict[str, Any] = {}
            for path in sorted(shard_dir.glob("*.json")):
                merged[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            dest.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
        finally:
            _release_belief_lock(lock)
    return dest


def _plotly_axes_layout(fig: Any) -> tuple[int, int, dict[tuple[str, str], tuple[int, int]]]:
    """Map each (xaxis, yaxis) pair of a ``make_subplots`` figure to its grid cell."""
    grid = getattr(fig, "_grid_ref", None)
    cells: dict[tuple[str, str], tuple[int, int]] = {}
    if not grid:
        return 1, 1, cells
    for r, row in enumerate(grid):
        for c, refs in enumerate(row):
            for ref in refs or ():
                keys = getattr(ref, "layout_keys", ())
                if len(keys) == 2:
                    cells[(keys[0].replace("axis", ""), keys[1].replace("axis", ""))] = (r, c)
    return len(grid), len(grid[0]), cells


def _to_float(values: Any) -> Any:
    """Coerce a sequence with None/NaN gaps to a float array (gaps become NaN)."""
    import pandas as pd

    return pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)


def _draw_plotly_with_matplotlib(fig: Any, stem: str, png_path: Path) -> None:
    """Redraw ``fig`` with matplotlib, one matplotlib axes per plotly subplot cell."""
    import warnings

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    nrows, ncols, cells = _plotly_axes_layout(fig)
    fig_mpl, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 4 * nrows), squeeze=False)
    for trace in getattr(fig, "data", []):
        kind = getattr(trace, "type", None) or "scatter"
        name = str(getattr(trace, "name", "") or "series")
        key = ((getattr(trace, "xaxis", None) or "x"), (getattr(trace, "yaxis", None) or "y"))
        r, c = cells.get(key, (0, 0))
        plt.sca(axes[r][c])
        x = getattr(trace, "x", None)
        y = getattr(trace, "y", None)
        if kind == "bar":
            horizontal = getattr(trace, "orientation", None) == "h"
            values, cats = (x, y) if horizontal else (y, x)
            if values is None or len(list(values)) == 0:
                continue
            heights = _to_float(values)
            labels = list(cats) if cats is not None else list(range(len(heights)))
            draw = plt.barh if horizontal else plt.bar
            try:
                draw(labels, heights, label=name)
            except Exception:  # category/unit clash on a shared axes: position instead
                draw(list(range(len(heights))), heights, label=name)
        elif kind == "heatmap":
            z = getattr(trace, "z", None)
            if z is None or len(z) == 0:
                continue
            plt.imshow(
                pd.DataFrame(list(z)).apply(pd.to_numeric, errors="coerce").to_numpy(float),
                aspect="auto",
            )
        elif kind in ("scatter", "scattergl"):
            if x is None or y is None or len(list(y)) == 0:
                continue
            try:
                plt.plot(list(x), list(y), label=name)
            except Exception:  # x unit type clashes with the axes: plot positionally
                plt.plot(np.arange(len(list(y))), _to_float(y), label=name)
        else:
            warnings.warn(
                f"save_plotly: trace type {kind!r} in {stem!r} is not drawn in the PNG",
                UserWarning,
                stacklevel=3,
            )
    fig_mpl.suptitle(stem)
    fig_mpl.tight_layout()
    fig_mpl.savefig(png_path, dpi=100)
    plt.close(fig_mpl)


def save_plotly(fig: Any, stem: str) -> dict[str, str]:
    """Write a Plotly figure to HTML and a PNG that shows the same traces.

    The PNG comes from ``fig.write_image`` (kaleido) when that works. Otherwise it is
    drawn with matplotlib per trace type: ``bar`` with ``plt.bar``, ``heatmap`` with
    ``plt.imshow``, scatter-like traces with ``plt.plot``, each plotly subplot cell on its
    own matplotlib axes; ``orientation='h'`` bars use ``plt.barh`` and None gaps become
    NaN. A trace of any other type is
    skipped with a warning rather than redrawn as a line.
    """
    import logging

    import matplotlib

    matplotlib.use("Agg")

    FIGURES.mkdir(parents=True, exist_ok=True)
    html_path = FIGURES / f"{stem}.html"
    png_path = FIGURES / f"{stem}.png"
    if hasattr(fig, "write_html"):
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        if hasattr(fig, "write_image"):
            try:
                fig.write_image(str(png_path))
                return {"html": str(html_path), "png": str(png_path)}
            except Exception as exc:  # kaleido missing or no browser: use matplotlib
                logging.getLogger(__name__).debug("write_image unavailable: %s", exc)
        _draw_plotly_with_matplotlib(fig, stem, png_path)
    else:
        fig.savefig(png_path)
        html_path = png_path
    return {"html": str(html_path), "png": str(png_path)}


def load_or_fit_backtest(force: bool = False):
    """Small per-group linear backtest shared by the plot notebooks.

    Returns ``list[(group, BacktestResults)]`` built from one group-aware
    ``VintageCV`` and ``WorkflowSet.fit_backtests_grouped``.
    """
    import pickle

    if BACKTEST_PATH.exists() and not force:
        with open(BACKTEST_PATH, "rb") as handle:
            return pickle.load(handle)

    from py_backtest import VintageCV
    from py_parsnip import linear_reg
    from py_workflowsets import WorkflowSet
    from py_yardstick import mae, metric_set, rmse

    vintage = ensure_vintage()
    vcv = VintageCV(
        data=vintage.reset_index(drop=True),
        as_of_col="as_of_date",
        date_column="date",
        initial="6 months",
        assess="1 month",
        slice_limit=2,
        vintage_selection="latest",
        outcome_col=TARGET,
        future_predictors="persistence",
        group_col="group",
    )
    wf_set = WorkflowSet.from_cross(
        formulas=[FORMULA_CORE],
        models={"linear": linear_reg().set_engine("sklearn")},
    )
    grouped = wf_set.fit_backtests_grouped(
        vcv, group_col="group", metrics=metric_set(rmse, mae), n_jobs=1, verbose=False
    )
    pieces = [(group, grouped.get_group_results(group)) for group in sorted(grouped.groups)]
    STATE.mkdir(parents=True, exist_ok=True)
    with open(BACKTEST_PATH, "wb") as handle:
        pickle.dump(pieces, handle)
    return pieces


def repo_on_path() -> None:
    """Insert the repo root so notebook kernels can import py_* and gdistlib."""
    import sys

    root = str(REPO)
    here = str(Path(__file__).resolve().parent)
    for entry in (root, here):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def env_flag(name: str) -> str:
    return os.environ.get(name, "")
