"""Interval metrics must receive lower/upper from prediction frames.

Imports the helper functions from ``py_tune/tune.py`` by AST so this file
does not pull the full tune → workflows → parsnip → formulaic → scipy
import chain (broken scipy wheels must not hide a helper regression).
"""

import ast
from pathlib import Path

import pandas as pd


def _load_helpers():
    src_path = Path(__file__).resolve().parents[2] / "py_tune" / "tune.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_extract_interval_bounds", "_compute_fold_metrics"}
    ]
    names = {node.name for node in wanted}
    assert names == {"_extract_interval_bounds", "_compute_fold_metrics"}
    ns = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(src_path), "exec"), ns)
    return ns["_extract_interval_bounds"], ns["_compute_fold_metrics"]


_extract_interval_bounds, _compute_fold_metrics = _load_helpers()


def test_extract_interval_bounds_pred_lower_upper():
    preds = pd.DataFrame(
        {".pred": [1.0, 2.0], ".pred_lower": [0.5, 1.5], ".pred_upper": [1.5, 2.5]}
    )
    lower, upper = _extract_interval_bounds(preds)
    assert list(lower) == [0.5, 1.5]
    assert list(upper) == [1.5, 2.5]


def test_extract_interval_bounds_missing():
    preds = pd.DataFrame({".pred": [1.0, 2.0]})
    assert _extract_interval_bounds(preds) == (None, None)


def test_compute_fold_metrics_threads_interval_bounds():
    truth = pd.Series([1.0, 2.0, 3.0])
    estimate = pd.Series([1.1, 1.9, 3.2])
    lower = pd.Series([0.5, 1.5, 2.5])
    upper = pd.Series([1.5, 2.5, 3.5])

    def metric_fn(truth, estimate, lower=None, upper=None, **kwargs):
        assert lower is not None and upper is not None
        covered = float(((truth >= lower) & (truth <= upper)).mean())
        return pd.DataFrame({"metric": ["rmse", "interval_coverage"], "value": [0.1, covered]})

    result = _compute_fold_metrics(metric_fn, truth, estimate, lower=lower, upper=upper)
    names = set(result["metric"])
    assert "interval_coverage" in names
    coverage = float(result.loc[result["metric"] == "interval_coverage", "value"].iloc[0])
    assert coverage == 1.0
