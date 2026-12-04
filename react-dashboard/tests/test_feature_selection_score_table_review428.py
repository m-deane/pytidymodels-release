"""Review 428: the feature-selection score table for ``step_predictor_retain``.

The step publishes ``variable``, one column per filter score and a boolean
``retained`` flag (no ``rank``/``selected``), so the backend used to return
``score_table=None`` for it. It must now map ``retained`` onto ``selected``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from services.feature_selection_service import _execute_method  # noqa: E402


def _frame(n: int = 200, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = 3.0 * x1 + 0.4 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": noise, "y": y})


def _run(expression: str):
    data = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _execute_method(
            "step_predictor_retain",
            {"expression": expression},
            data,
            ["x1", "x2", "noise"],
            "y",
            None,
        )


def test_predictor_retain_single_score_table_rows():
    from py_recipes import Recipe

    result = _run("cor_pearson > 0.3")
    assert result["status"] == "ok", result["error"]
    table = result["score_table"]
    assert table is not None, "predictor_retain must publish a score table"
    by_var = {row["variable"]: row for row in table}
    assert set(by_var) == {"x1", "x2", "noise"}

    # Compare against the library step directly.
    data = _frame()
    rec = Recipe(formula="y ~ .", template=data).step_predictor_retain(
        expression="cor_pearson > 0.3", outcome="y"
    )
    step = rec.prep(data).prepared_steps[-1]
    scores = step.scores_.set_index("variable")
    for var, row in by_var.items():
        assert row["selected"] is bool(scores.loc[var, "retained"])
        assert row["retained"] is bool(scores.loc[var, "retained"])
        assert row["rank"] is None
        assert row["score"] == pytest.approx(
            float(scores.loc[var, "cor_pearson"]), rel=1e-4, abs=1e-6
        )
        assert row["cor_pearson"] == pytest.approx(row["score"])
    assert by_var["x1"]["selected"] is True
    assert by_var["noise"]["selected"] is False
    assert sorted(v for v, r in by_var.items() if r["selected"]) == sorted(result["kept"])


def test_predictor_retain_multi_score_table_keeps_each_score():
    result = _run("cor_pearson > 0.3 | cor_spearman > 0.3")
    assert result["status"] == "ok", result["error"]
    table = result["score_table"]
    assert table is not None
    for row in table:
        # Two scores: no single "score"; each score column is passed through.
        assert row["score"] is None
        assert isinstance(row["cor_pearson"], float)
        assert isinstance(row["cor_spearman"], float)
        assert isinstance(row["selected"], bool)
    assert sorted(r["variable"] for r in table if r["selected"]) == sorted(result["kept"])
