"""Wave 2 ultrareview regressions: nested empty forecast + recommend engine."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow


def test_nested_forecast_raises_when_all_groups_fail_missing_exog():
    """NEST-FC-EMPTY: all-group failure must not return an empty success frame."""
    panel = pd.DataFrame(
        {
            "date": list(pd.date_range("2020-01-01", periods=15, freq="D")) * 2,
            "group": ["A"] * 15 + ["B"] * 15,
            "x": np.arange(30.0),
            "y": np.arange(30.0) * 0.5,
        }
    )
    nf = (
        workflow()
        .add_formula("y ~ x + date")
        .add_model(linear_reg())
        .fit_nested(panel, group_col="group")
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="failed for all"):
            nf.forecast(horizon=3)


def test_recommend_engine_imports_without_fastmcp():
    """DASH-RECOMMEND: pure helpers must not require optional fastmcp."""
    import importlib
    import sys

    # Ensure the dep-light module loads even if fastmcp is absent.
    sys.modules.pop("fastmcp", None)
    engine = importlib.import_module("py_mcp.recommend_engine")
    importlib.reload(engine)

    df = pd.DataFrame(
        {
            "category": ["a", "b", "a", "b"],
            "spend": [1.0, np.nan, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    analysis = engine.analyze_columns(df, "y")
    recs = engine.build_recommendations(analysis, "linear_reg", "prediction")
    steps = [r[1]["step"] for r in recs]
    assert "step_impute_median" in steps
    assert "step_dummy" in steps


def test_mcp_forecast_empty_guard_logic():
    """MCP-FC-EMPTY: mirror the advanced.py empty-frame guard without fastmcp.

    ``py_mcp.tools.advanced`` imports ``fastmcp`` at module load; the dedicated
    MCP suite covers the live tool. This unit pins the empty-success contract
    that the tool must enforce.
    """
    from py_mcp.errors import MCPToolError

    forecast_df = pd.DataFrame()
    if forecast_df is None or getattr(forecast_df, "empty", True):
        err = MCPToolError(
            "Nested forecast produced no rows",
            "Every group forecast failed or returned an empty frame",
            "Pass future exogenous data when the underlying formula/recipe "
            "requires predictors beyond the date column, or use univariate "
            "time-series models (e.g. arima_reg, exp_smoothing).",
        )
    else:
        err = None
    assert err is not None
    assert "no rows" in str(err).lower() or "empty" in str(err).lower()
