"""Out-of-sample reconciliation route: ``new_data_file_id`` + stored nested fit.

Calls ``NestedWorkflowFit.reconcile(..., new_data=...)`` through
POST /api/reconcile/reconcile and checks the response against the library.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

pytest.importorskip("py_reconcile")

from py_parsnip import linear_reg  # noqa: E402
from py_reconcile import BottomUp, HierarchySpec  # noqa: E402
from py_workflows import Workflow  # noqa: E402

PAYLOAD = {
    "hierarchy_spec": {"group_columns": ["region", "store"], "total_name": "Total"},
    "method": "bottom_up",
}


def _frame(n=40, seed=0, start=0):
    rng = np.random.default_rng(seed)
    rows = []
    for region, store in [("East", "S1"), ("East", "S2"), ("West", "S3")]:
        for t in range(start, start + n):
            x = rng.normal()
            rows.append(
                {
                    "region": region,
                    "store": store,
                    "x": x,
                    "y": 10 + 2 * x + 0.1 * t + rng.normal(scale=0.1),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from config import settings

    results, uploads = tmp_path / "results", tmp_path / "uploads"
    results.mkdir()
    uploads.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)

    train = _frame(40, 0)
    wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
    nested = wf.fit_nested(train, group_col="store")
    joblib.dump({"lm": nested}, results / "job1_nested.pkl")
    new = _frame(5, 1, start=40)
    new.to_csv(uploads / "newdata.csv", index=False)
    from main import app

    return TestClient(app), nested, new


def _expected(nested, new):
    spec = HierarchySpec.from_groups(new, levels=["region", "store"], total_name="Total")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nested.reconcile(spec, BottomUp(), new_data=new)


def test_oos_matches_library(env):
    client, nested, new = env
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "newdata"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    exp = _expected(nested, new)
    assert body["is_coherent"] is True
    assert set(body["reconciled_forecasts"]) == set(exp.forecasts.columns)
    for name in exp.forecasts.columns:
        assert body["reconciled_forecasts"][name] == pytest.approx(exp.forecasts[name].tolist())
        assert body["base_forecasts"][name] == pytest.approx(exp.base_forecasts[name].tolist())
    assert len(body["reconciled_forecasts"]["Total"]) == 5
    assert body["n_bottom"] == 3


def test_oos_mint_wls_uses_residuals(env):
    client, _, _ = env
    r = client.post(
        "/api/reconcile/reconcile",
        json={
            **PAYLOAD,
            "method": "mint_wls",
            "workflow_id": "job1",
            "new_data_file_id": "newdata",
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["is_coherent"] is True


def test_oos_explicit_model_id(env):
    client, _, _ = env
    ok = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "newdata", "model_id": "lm"},
    )
    assert ok.status_code == 200, ok.text
    bad = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "newdata", "model_id": "nope"},
    )
    assert bad.status_code == 404


def test_oos_unknown_file_id_404(env):
    client, _, _ = env
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "missing"},
    )
    assert r.status_code == 404
    assert "missing" in r.json()["detail"]


def test_oos_unsafe_file_id_400(env):
    client, _, _ = env
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "../etc"},
    )
    assert r.status_code == 400


def test_oos_no_nested_fit_404(env):
    client, _, _ = env
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "nojob", "new_data_file_id": "newdata"},
    )
    assert r.status_code == 404
    assert "nested" in r.json()["detail"].lower()


def test_oos_missing_group_column_400(env, tmp_path):
    client, _, new = env
    from config import settings

    new.drop(columns=["region"]).to_csv(settings.UPLOAD_DIR / "nogroup.csv", index=False)
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "nogroup"},
    )
    assert r.status_code == 400
    assert "region" in r.json()["detail"]


def test_oos_unfitted_group_in_new_data_400(env):
    client, _, new = env
    from config import settings

    extra = pd.concat([new, new[new.store == "S1"].assign(store="S9")])
    extra.to_csv(settings.UPLOAD_DIR / "extra.csv", index=False)
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "extra"},
    )
    assert r.status_code == 400


def test_in_sample_path_unchanged_without_new_data(env):
    """No new_data_file_id -> old path (404 because no results JSON)."""
    client, _, _ = env
    r = client.post("/api/reconcile/reconcile", json={**PAYLOAD, "workflow_id": "job1"})
    assert r.status_code == 404
    assert "Results not found" in r.json()["detail"]


def test_oos_group_under_many_parents_rejected_before_hierarchy(env, monkeypatch):
    """One fitted group spread over many parent labels must be refused before
    HierarchySpec.from_groups builds a dense summing matrix (n_parents x n_parents)."""
    client, _, new = env
    from config import settings

    def _no_build(*a, **k):
        raise AssertionError("hierarchy must not be built for an ambiguous mapping")

    monkeypatch.setattr(HierarchySpec, "from_groups", staticmethod(_no_build))
    s1 = new[new.store == "S1"].iloc[[0]]
    spread = pd.concat([s1.assign(region=f"R{i}") for i in range(2000)], ignore_index=True)
    spread.to_csv(settings.UPLOAD_DIR / "spread.csv", index=False)
    r = client.post(
        "/api/reconcile/reconcile",
        json={**PAYLOAD, "workflow_id": "job1", "new_data_file_id": "spread"},
    )
    assert r.status_code == 400
    assert "S1" in r.json()["detail"]


@pytest.mark.parametrize("method", ["mint_wls", "mint_shrink"])
def test_oos_residual_methods_on_holdout_subset(env, method):
    """A holdout that omits a trained group still reconciles with residual methods."""
    client, _, new = env
    from config import settings

    new[new.store != "S3"].to_csv(settings.UPLOAD_DIR / "subset.csv", index=False)
    r = client.post(
        "/api/reconcile/reconcile",
        json={
            "hierarchy_spec": {"group_columns": ["region", "store"], "total_name": "Total"},
            "method": method,
            "workflow_id": "job1",
            "new_data_file_id": "subset",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_coherent"] is True
    assert body["n_bottom"] == 2


def test_oos_loader_parses_date_columns(env):
    """OOS uploads get the same date parsing as the training loader."""
    _, _, new = env
    from config import settings
    from api.routes.reconcile import _load_new_data

    dated = new.assign(date=pd.date_range("2024-01-01", periods=len(new), freq="D"))
    dated.to_csv(settings.UPLOAD_DIR / "dated.csv", index=False)
    loaded = _load_new_data("dated")
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])
