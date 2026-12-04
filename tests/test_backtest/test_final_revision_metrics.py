"""BT1 helper — exec the function so py_backtest/__init__ is not imported."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd


def _load_fn():
    src = Path(__file__).resolve().parents[2] / "py_backtest" / "vintage_utils.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "final_revision_metrics",
            "get_latest_vintage_data",
            "select_vintage",
            "_resolve_date_column",
            "_resolve_renamed_arg",
            "_normalize_group_by",
        }
    ]
    names = {n.name for n in wanted}
    assert "final_revision_metrics" in names
    ns = {
        "pd": pd,
        "np": np,
        "List": list,
        "Optional": type(None),
        "Union": object,
        "warnings": __import__("warnings"),
    }
    # Optional/Union only used as annotations; provide dummies.
    from typing import List, Optional, Union

    ns.update({"List": List, "Optional": Optional, "Union": Union})
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(src), "exec"), ns)
    return ns["final_revision_metrics"]


final_revision_metrics = _load_fn()


def test_final_revision_metrics_one_row_per_metric():
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    # One revision per date (already latest).
    vintage = pd.DataFrame(
        {
            "date": dates,
            "as_of_date": dates,
            "y": np.arange(10.0),
            "pred": np.arange(10.0),
        }
    )
    metrics = final_revision_metrics(vintage, actual_col="y", pred_col="pred")
    assert set(metrics["metric"]) == {"rmse", "mae"}
    assert float(metrics.loc[metrics["metric"] == "rmse", "value"].iloc[0]) == 0.0
