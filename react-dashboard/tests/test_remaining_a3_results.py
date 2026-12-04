"""A3 regressions for the dashboard results routes.

1. PDP linear fallback must not invent a 0..100 x grid when the test-data
   parquet was not persisted (pyarrow missing): derive it from real training
   data or answer 404.
2. /summary must list every group of a nested job (rows keyed by
   (model_id, group); model_id excludes the group).
"""

import asyncio
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.results as results_mod
from api.routes.results import get_pdp_data, get_summary_stats


def _patch(monkeypatch, results, fitted=None, test_data=None):
    monkeypatch.setattr(results_mod, "_load_results", lambda job_id: results)
    monkeypatch.setattr(results_mod, "_load_fitted_workflows", lambda job_id: fitted)
    monkeypatch.setattr(results_mod, "_load_test_data", lambda job_id: test_data)


def _real_linear_fit():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.uniform(100, 200, 80)})
    df["y"] = 3.0 * df["x1"] + rng.normal(size=80)
    return workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(df), df


def _coefs(model_id):
    return [
        {"model_id": model_id, "term": "x1", "estimate": 3.0},
        {"model_id": model_id, "term": "(Intercept)", "estimate": 0.0},
    ]


def test_pdp_fallback_grid_comes_from_real_training_data(monkeypatch):
    fit, df = _real_linear_fit()
    model_id = "wf1 | linear_reg"
    # Nested pickles are keyed by wflow_id (+ "__group"), not by model_id.
    _patch(monkeypatch, {"outputs": [], "coefficients": _coefs(model_id)}, fitted={"wf1": fit})
    resp = get_pdp_data(job_id="j", model_id=model_id, variable="x1")
    assert resp.method == "linear_from_coefficients" and resp.approximation is True
    lo, hi = float(df["x1"].quantile(0.02)), float(df["x1"].quantile(0.98))
    assert min(resp.x_values) == pytest.approx(lo)
    assert max(resp.x_values) == pytest.approx(hi)
    assert min(resp.x_values) > 90  # a fabricated 0..100 grid would start at 0


def test_pdp_fallback_without_any_real_data_is_404_not_a_made_up_grid(monkeypatch):
    class _NoData:
        class spec:
            model_type = "linear_reg"

    model_id = "wf1 | linear_reg"
    _patch(
        monkeypatch, {"outputs": [], "coefficients": _coefs(model_id)}, fitted={"wf1": _NoData()}
    )
    with pytest.raises(HTTPException) as exc:
        get_pdp_data(job_id="j", model_id=model_id, variable="x1")
    assert exc.value.status_code == 404
    assert "not persisted" in exc.value.detail


def _nested_results():
    stats, outputs, coefs = [], [], []
    rmse = {"A": 1.0, "B": 2.0, "C": 3.0}
    for g, r in rmse.items():
        base = {
            "model": "linear_reg",
            "wflow_id": "wf1",
            "group": g,
            "model_id": "wf1 | linear_reg",
        }
        stats.append({**base, "metric": "rmse", "split": "test", "value": r})
        stats.append({**base, "metric": "rmse", "split": "train", "value": r / 2})
        coefs.append({**base, "variable": "x1", "coefficient": 1.0})
        for sp, n in (("train", 8), ("test", 2)):
            outputs += [{**base, "split": sp} for _ in range(n)]
    return {"stats": stats, "outputs": outputs, "coefficients": coefs}


def test_summary_lists_every_group_of_a_nested_job(monkeypatch):
    _patch(monkeypatch, _nested_results())
    rows = asyncio.run(get_summary_stats(job_id="j", models=None, include_counts=True))
    assert sorted(r["group"] for r in rows) == ["A", "B", "C"]
    by_group = {r["group"]: r for r in rows}
    # Same numbers /stats reports per group.
    for g, r in {"A": 1.0, "B": 2.0, "C": 3.0}.items():
        assert by_group[g]["test_rmse"] == r
        assert by_group[g]["train_rmse"] == r / 2
        assert (by_group[g]["n_obs"], by_group[g]["n_train"], by_group[g]["n_test"]) == (10, 8, 2)


def test_summary_ungrouped_job_is_unchanged(monkeypatch):
    res = {
        "stats": [
            {
                "model": "m",
                "wflow_id": "w",
                "group": None,
                "model_id": "w | m",
                "metric": "rmse",
                "split": "test",
                "value": 1.5,
            }
        ],
        "outputs": [{"model_id": "w | m", "group": None, "split": "test"}] * 3,
        "coefficients": [],
    }
    _patch(monkeypatch, res)
    rows = asyncio.run(get_summary_stats(job_id="j", models=None, include_counts=True))
    assert len(rows) == 1 and rows[0]["test_rmse"] == 1.5 and rows[0]["n_obs"] == 3
