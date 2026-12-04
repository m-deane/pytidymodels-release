"""Derringer-Suich desirability ramp for a single metric.

LIB-GOD-WFSET slice 2: extracted from ``workflowset.py``. The public
``WorkflowSetResults.desirability()`` / ``pareto()`` methods stay on that
dataclass and call this helper. ``workflowset.py`` re-exports the name so
``WorkflowSetResults._derringer_desirability`` (and in-tree private helper
imports) stay valid.

This module owns only the pure Series transform:

* ``_derringer_desirability`` — piecewise 0-1 ramp for one metric

``desirability()`` / ``pareto()`` method bodies and the
``_tune_workflows_parallel`` results-constructing orchestrator stay in
``workflowset.py`` (circular-import risk if moved). Tune fan-out
helpers that do not construct results live in ``tune_fanout.py``
(slice 4). Backtest alignment lives in ``backtest_align.py`` (slice 3).

The public WorkflowSet API is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from py_recipes.selection.desirability import derringer_desirability as _derringer_desirability

# ---------------------------------------------------------------------------
# External metrics with uncertainty (judge / dimension scores)
# ---------------------------------------------------------------------------

_Z95 = 1.959963984540054


def _merge_extra_metrics(wide: pd.DataFrame, extra_metrics: pd.DataFrame, id_col: str = "wflow_id"):
    """Merge a long ``wflow_id, metric, value[, lower_ci, upper_ci]`` frame into ``wide``.

    Returns ``(wide, ci)`` where ``ci`` maps each uncertain metric to an
    ``(lower, upper)`` pair of Series aligned to ``wide.index``. A metric present
    in both ``wide`` and ``extra_metrics`` is overridden by ``extra_metrics`` with a
    ``UserWarning``. Workflows absent from ``extra_metrics`` get NaN (which the
    Derringer ramp treats as unacceptable, and ``pareto()`` as worst-possible).
    """
    import warnings

    required = {id_col, "metric", "value"}
    if not required.issubset(extra_metrics.columns):
        raise ValueError(
            f"extra_metrics must have columns {sorted(required)} (optionally lower_ci/upper_ci); "
            f"got {list(extra_metrics.columns)}"
        )
    has_ci = {"lower_ci", "upper_ci"}.issubset(extra_metrics.columns)
    val = extra_metrics.pivot_table(index=id_col, columns="metric", values="value", aggfunc="first")
    overlap = [m for m in val.columns if m in wide.columns]
    if overlap:
        warnings.warn(
            f"extra_metrics overrides metrics already present in collect_metrics(): {overlap}.",
            UserWarning,
            stacklevel=3,
        )
    wide = wide.copy()
    ids = wide[id_col]
    for m in val.columns:
        wide[m] = ids.map(val[m]).astype(float).values
    ci = {}
    if has_ci:
        lo = extra_metrics.pivot_table(
            index=id_col, columns="metric", values="lower_ci", aggfunc="first"
        )
        hi = extra_metrics.pivot_table(
            index=id_col, columns="metric", values="upper_ci", aggfunc="first"
        )
        for m in val.columns:
            if m in lo.columns and m in hi.columns and lo[m].notna().any():
                ci[m] = (
                    pd.Series(ids.map(lo[m]).astype(float).values, index=wide.index),
                    pd.Series(ids.map(hi[m]).astype(float).values, index=wide.index),
                )
    return wide, ci


def _sample_uncertain(wide: pd.DataFrame, ci: dict, metrics, n_draws: int, seed: int):
    """Yield ``n_draws`` copies of ``wide[metrics]`` with uncertain metrics resampled.

    Each uncertain metric is drawn ``N(value, (upper - lower) / (2 * 1.96))`` and clipped
    to ``[lower, upper]``; certain metrics are repeated. Draw ``k`` uses the same RNG
    stream across metrics so composites are computed on paired samples.
    """
    rng = np.random.default_rng(seed)
    base = wide[list(metrics)].astype(float)
    for _ in range(n_draws):
        sample = base.copy()
        for m in metrics:
            if m in ci:
                lo, hi = ci[m]
                sd = ((hi - lo) / (2 * _Z95)).clip(lower=0.0).fillna(0.0)
                drawn = rng.normal(base[m].values, sd.values)
                sample[m] = np.clip(drawn, lo.fillna(-np.inf).values, hi.fillna(np.inf).values)
        yield sample
