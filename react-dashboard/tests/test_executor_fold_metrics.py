"""Unit tests for the executor's genuine per-fold CV collector (I9).

``_collect_fold_level_metrics_safe`` is the SOLE source of real per-fold series
for the leaderboard sparklines. It must:
  * extract per-fold rows from the LONG (tune / fit_resamples) shape that carries
    a ``.resample`` fold label,
  * extract per-fold rows from the WIDE (nested / global resamples) shape that
    carries a ``fold`` index column and one column per metric,
  * return ``None`` (NOT a fabricated/averaged trajectory) when the frame is
    already summarized and has no genuine fold identifier.

These tests drive the collector with the exact frame shapes the py-tidymodels
stack produces (long format from TuneResults.collect_metrics, wide format from
WorkflowSetNestedResamplesResults.collect_metrics(summarize=False)).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import _collect_fold_level_metrics_safe  # noqa: E402


class _LongObj:
    """Mimics _TuneResultsCollection: long format, ignores summarize kwarg."""

    def __init__(self, df):
        self._df = df

    def collect_metrics(self, summarize: bool = True):
        # The real collection returns the same un-summarized long frame for
        # summarize=False; for summarize=True it would aggregate (not exercised
        # here — the collector always asks for summarize=False).
        return self._df


class _WideObj:
    """Mimics WorkflowSetNestedResamplesResults: wide format per-metric columns."""

    def __init__(self, df):
        self._df = df

    def collect_metrics(self, by_group: bool = True, summarize: bool = True):
        return self._df


class _SummarizedOnlyObj:
    """A frame that has already been aggregated — no per-fold identifier."""

    def __init__(self, df):
        self._df = df

    def collect_metrics(self, summarize: bool = True):
        return self._df


def test_long_format_preserves_per_fold_series():
    df = pd.DataFrame(
        {
            "metric": ["rmse", "rmse", "rmse"],
            "value": [0.62, 0.55, 0.48],
            ".resample": ["Fold01", "Fold02", "Fold03"],
            ".config": ["Config01", "Config01", "Config01"],
            "wflow_id": ["wfA", "wfA", "wfA"],
        }
    )
    out = _collect_fold_level_metrics_safe(_LongObj(df))
    assert out is not None
    assert list(out["fold"]) == ["Fold01", "Fold02", "Fold03"]
    assert list(out["value"]) == [0.62, 0.55, 0.48]
    assert set(out["metric"]) == {"rmse"}
    # config carried through for same-config restriction downstream
    assert list(out[".config"]) == ["Config01", "Config01", "Config01"]


def test_wide_format_melts_to_per_fold_rows():
    df = pd.DataFrame(
        {
            "fold": [0, 1, 2],
            "rmse": [0.5, 0.45, 0.55],
            "mae": [0.4, 0.35, 0.42],
            "wflow_id": ["wfA", "wfA", "wfA"],
            "group": ["north", "north", "north"],
        }
    )
    out = _collect_fold_level_metrics_safe(_WideObj(df))
    assert out is not None
    rmse_rows = out[out["metric"] == "rmse"].sort_values("fold")
    assert list(rmse_rows["value"]) == [0.5, 0.45, 0.55]
    mae_rows = out[out["metric"] == "mae"].sort_values("fold")
    assert list(mae_rows["value"]) == [0.4, 0.35, 0.42]
    assert set(out["group"]) == {"north"}


def test_summarized_frame_without_fold_returns_none():
    # mean/std/n with no .resample or fold column => no genuine per-fold series.
    df = pd.DataFrame(
        {
            "wflow_id": ["wfA", "wfA"],
            "metric": ["rmse", "mae"],
            "mean": [0.5, 0.4],
            "std": [0.05, 0.04],
            "n": [3, 3],
        }
    )
    assert _collect_fold_level_metrics_safe(_SummarizedOnlyObj(df)) is None


def test_empty_frame_returns_none():
    assert _collect_fold_level_metrics_safe(_LongObj(pd.DataFrame())) is None


def test_non_finite_values_dropped_not_fabricated():
    df = pd.DataFrame(
        {
            "metric": ["rmse", "rmse", "rmse"],
            "value": [0.5, np.nan, 0.48],
            ".resample": ["Fold01", "Fold02", "Fold03"],
            "wflow_id": ["wfA", "wfA", "wfA"],
        }
    )
    out = _collect_fold_level_metrics_safe(_LongObj(df))
    assert out is not None
    # The NaN fold is dropped — never replaced with an interpolated value.
    assert list(out["value"]) == [0.5, 0.48]
    assert "Fold02" not in list(out["fold"])


def test_object_without_collect_metrics_returns_none():
    assert _collect_fold_level_metrics_safe(object()) is None


def test_real_tune_results_collection_yields_per_fold_series():
    """End-to-end through the REAL _TuneResultsCollection (no mock collector).

    Proves the collector extracts genuine per-fold rows from the actual
    summarize=False path the executor uses, with the exact fold values stored on
    the source TuneResults — never aggregated.
    """
    from unittest.mock import MagicMock

    from services.workflow_executor import _TuneResultsCollection

    # A real TuneResults-shaped object: long-format metrics with .resample folds.
    fold_values = [0.61, 0.57, 0.49]
    metrics_df = pd.DataFrame(
        {
            ".config": ["Config01", "Config01", "Config01"],
            ".resample": ["Fold1", "Fold2", "Fold3"],
            "metric": ["rmse", "rmse", "rmse"],
            "value": fold_values,
        }
    )
    tr = MagicMock()
    tr.grid = pd.DataFrame({".config": ["Config01"], "penalty": [0.01]})
    tr.collect_metrics = MagicMock(return_value=metrics_df)
    tr._wflow_id = "wf_lm"

    collection = _TuneResultsCollection([tr])
    out = _collect_fold_level_metrics_safe(collection)

    assert out is not None
    rmse = out[out["metric"] == "rmse"].sort_values("fold")
    # Exact per-fold values, in fold order — genuine, not a mean/std summary.
    assert list(rmse["value"]) == fold_values
    assert list(rmse["wflow_id"]) == ["wf_lm", "wf_lm", "wf_lm"]
    # The summarized path (mean across folds) would collapse to ONE row; the
    # per-fold path must keep all three.
    assert len(rmse) == 3


def test_long_format_with_fold_column_is_per_fold():
    """WorkflowSet.fit_global_resamples returns LONG rows keyed by ``fold``
    (no ``.resample``): wflow_id, group, fold, metric, value, preprocessor,
    model. Melting that as the wide shape used to raise; it must yield one row
    per (group, fold, metric) with the exact values."""
    df = pd.DataFrame(
        {
            "wflow_id": ["formula_1_linear_reg"] * 6,
            "group": ["Algeria", "Algeria", "Algeria", "Denmark", "Denmark", "Denmark"],
            "fold": [0, 1, 0, 0, 1, 0],
            "metric": ["rmse", "rmse", "mae", "rmse", "rmse", "mae"],
            "value": [12.5, 14.0, 9.1, 30.2, 28.7, 22.3],
            "preprocessor": ["formula"] * 6,
            "model": ["linear_reg"] * 6,
        }
    )
    out = _collect_fold_level_metrics_safe(_WideObj(df))
    assert out is not None
    assert {"metric", "value", "fold", "wflow_id", "group", ".config"} <= set(out.columns)
    assert "preprocessor" not in out.columns and "model" not in out.columns
    rmse = out[out["metric"] == "rmse"].sort_values(["group", "fold"])
    assert list(rmse["group"]) == ["Algeria", "Algeria", "Denmark", "Denmark"]
    assert list(rmse["fold"]) == [0, 1, 0, 1]
    assert list(rmse["value"]) == [12.5, 14.0, 30.2, 28.7]
    mae = out[out["metric"] == "mae"]
    assert sorted(mae["value"]) == [9.1, 22.3]
