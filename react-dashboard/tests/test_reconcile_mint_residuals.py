"""A2: MinT wls / shrink need residuals for EVERY hierarchy series.

``_aligned_residuals`` used to pivot the bottom series only and keep the first
``len(forecast)`` rows, so ``py_reconcile`` raised
``residuals is missing columns for series: ['Total', 'East', 'West']`` (HTTP 400)
for ``mint_wls`` and ``mint_shrink``. These tests drive a 2 region x 2 store
hierarchy through the real route and require every MinT variant to return
coherent reconciled forecasts.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

pytest.importorskip("py_reconcile")

BOTTOM = ["East/S1", "East/S2", "West/S3", "West/S4"]
N_TRAIN = 60
N_TEST = 6
HIERARCHY = {"group_columns": ["region", "store"], "total_name": "Total"}


def _results(stagger=False):
    rng = np.random.default_rng(7)
    dates = [f"d{t:03d}" for t in range(N_TRAIN + N_TEST)]
    rows = []
    for gi, grp in enumerate(BOTTOM):
        base = 100.0 * (gi + 1)
        # With stagger, West/S4 lacks its first 3 dates: alignment must be by date.
        start = 3 if (stagger and grp == "West/S4") else 0
        for t in range(start, N_TRAIN + N_TEST):
            is_train = t < N_TRAIN
            fitted = base + t
            resid = float(rng.normal(0, 1.0 + gi))
            rows.append({
                "date": dates[t],
                "actuals": fitted + resid,
                "fitted": fitted,
                "forecast": None if is_train else base + t + 0.3 * gi,
                "residuals": resid,
                "split": "train" if is_train else "test",
                "group": grp,
            })
    return {"metadata": {}, "outputs": rows, "coefficients": [], "stats": []}


@pytest.fixture
def client():
    from main import app
    return TestClient(app)


def _post(client, method):
    with patch("api.routes.reconcile._load_results", return_value=_results()):
        return client.post(
            "/api/reconcile/reconcile",
            json={"workflow_id": "wf", "hierarchy_spec": HIERARCHY, "method": method},
        )


@pytest.mark.parametrize("method", ["mint_ols", "mint_wls", "mint_shrink"])
def test_mint_methods_return_coherent_forecasts(client, method):
    resp = _post(client, method)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["is_coherent"] is True
    f = body["reconciled_forecasts"]
    assert set(f) == {"Total", "East", "West", *BOTTOM}
    for t in range(N_TEST):
        assert f["East"][t] == pytest.approx(f["East/S1"][t] + f["East/S2"][t], abs=1e-6)
        assert f["West"][t] == pytest.approx(f["West/S3"][t] + f["West/S4"][t], abs=1e-6)
        assert f["Total"][t] == pytest.approx(f["East"][t] + f["West"][t], abs=1e-6)


def test_compare_methods_reports_no_mint_failures(client):
    with patch("api.routes.reconcile._load_results", return_value=_results()):
        resp = client.post(
            "/api/reconcile/compare",
            json={
                "workflow_id": "wf",
                "hierarchy_spec": HIERARCHY,
                "methods": ["mint_ols", "mint_wls", "mint_shrink"],
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["failed"] == {}
    assert set(body["results"]) == {"mint_ols", "mint_wls", "mint_shrink"}


def test_residuals_use_all_aligned_training_rows():
    from api.routes import reconcile as rc

    results = _results(stagger=True)
    forecasts = rc._extract_forecasts_df(results)
    res = rc._aligned_residuals(results, forecasts)
    assert res is not None
    # 60 train dates minus the 3 West/S4 lacks, all present for every bottom series.
    assert len(res) == N_TRAIN - 3


def test_mint_wls_with_staggered_series_start(client):
    with patch("api.routes.reconcile._load_results", return_value=_results(stagger=True)):
        resp = client.post(
            "/api/reconcile/reconcile",
            json={"workflow_id": "wf", "hierarchy_spec": HIERARCHY, "method": "mint_wls"},
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["is_coherent"] is True
