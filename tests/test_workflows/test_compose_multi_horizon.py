"""compose_direct_multi_horizon_forecast — AST-load to skip Recipe/parsnip imports."""

import ast
from pathlib import Path

import pandas as pd


def _load_compose():
    src = Path(__file__).resolve().parents[2] / "py_workflows" / "multi_horizon.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "compose_direct_multi_horizon_forecast"
    ]
    assert wanted
    from typing import Any, Dict, Iterable, Optional

    ns = {"pd": pd, "Any": Any, "Dict": Dict, "Iterable": Iterable, "Optional": Optional}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(src), "exec"), ns)
    return ns["compose_direct_multi_horizon_forecast"]


compose_direct_multi_horizon_forecast = _load_compose()


class _Fit:
    def __init__(self, value):
        self.value = value

    def predict(self, new_data, type="numeric"):
        return pd.DataFrame({".pred": [self.value] * len(new_data)})


def test_compose_direct_multi_horizon_forecast():
    new = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "x": [1, 2]})
    out = compose_direct_multi_horizon_forecast({1: _Fit(10), 2: _Fit(20)}, new)
    assert set(out["horizon"]) == {1, 2}
    assert list(out.loc[out["horizon"] == 1, ".pred"]) == [10, 10]
    assert "date" in out.columns
