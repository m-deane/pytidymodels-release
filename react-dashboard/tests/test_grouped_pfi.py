"""Grouped permutation importance on the What-If API (R12)."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip import linear_reg
from py_workflows import workflow as make_workflow


def _price_family(n=240, seed=0):
    rng = np.random.default_rng(seed)
    price = rng.normal(size=n)
    price_lag1 = np.concatenate([[price[0]], price[:-1]])
    other = rng.normal(size=n)
    y = 4.0 * price + 4.0 * price_lag1 + 0.05 * other
    return pd.DataFrame({"price": price, "price_lag1": price_lag1, "other": other, "y": y})


@pytest.fixture
def client():
    with patch("config.settings") as mock_cfg:
        mock_cfg.RESULTS_DIR = Path(tempfile.gettempdir()) / "test_results_groups"
        mock_cfg.UPLOAD_DIR = Path(tempfile.gettempdir()) / "test_uploads_groups"
        mock_cfg.WORKFLOWS_DIR = Path(tempfile.gettempdir()) / "test_workflows_groups"
        mock_cfg.API_PREFIX = "/api"
        mock_cfg.API_TITLE = "test"
        mock_cfg.API_VERSION = "0.0.1"
        mock_cfg.DEBUG = False
        mock_cfg.CORS_ORIGINS = ["http://localhost:5173"]
        mock_cfg.REQUEST_TIMEOUT = 60
        mock_cfg.RATE_LIMIT_GENERAL = "1000/minute"
        mock_cfg.RATE_LIMIT_EXECUTE = "100/minute"
        mock_cfg.API_KEY = None
        mock_cfg.API_HOST = "127.0.0.1"
        with patch("api.routes.whatif.settings", mock_cfg):
            from main import app
            from fastapi.testclient import TestClient

            yield TestClient(app)


@pytest.fixture
def price_fit():
    data = _price_family()
    fit = (
        make_workflow()
        .add_formula("y ~ price + price_lag1 + other")
        .add_model(linear_reg())
        .fit(data)
    )
    return {"linear_reg_sklearn": fit}


def _scores(body):
    return {row["feature"]: row for row in body["scores"]}


def test_grouped_pfi_importance_covers_members(client, price_fit):
    with patch("api.routes.whatif._load_fitted_workflows", return_value=price_fit):
        grouped = client.post(
            "/api/whatif/sensitivity",
            json={
                "workflow_id": "job-1",
                "method": "pfi",
                "groups": {"price": ["price", "price_lag1"]},
            },
        )
        alone = client.post(
            "/api/whatif/sensitivity",
            json={"workflow_id": "job-1", "method": "pfi"},
        )

    assert grouped.status_code == 200, grouped.text
    assert alone.status_code == 200, alone.text
    grouped_rows = _scores(grouped.json())
    alone_rows = _scores(alone.json())
    assert "price" in grouped_rows
    assert grouped_rows["price"]["is_group"] is True
    assert "price" not in alone_rows or alone_rows["price"].get("is_group") is not True
    group_importance = grouped_rows["price"]["importance"]
    assert group_importance >= alone_rows["price"]["importance"] - 1e-9
    assert group_importance >= alone_rows["price_lag1"]["importance"] - 1e-9


def test_grouped_pfi_rejects_unknown_member(client, price_fit):
    with patch("api.routes.whatif._load_fitted_workflows", return_value=price_fit):
        response = client.post(
            "/api/whatif/sensitivity",
            json={
                "workflow_id": "job-1",
                "method": "pfi",
                "groups": {"price": ["price", "not_a_predictor"]},
            },
        )
    assert response.status_code == 400
    assert "not_a_predictor" in response.text


def test_groups_rejected_for_non_pfi(client, price_fit):
    with patch("api.routes.whatif._load_fitted_workflows", return_value=price_fit):
        response = client.post(
            "/api/whatif/sensitivity",
            json={
                "workflow_id": "job-1",
                "method": "tornado",
                "groups": {"price": ["price", "price_lag1"]},
            },
        )
    assert response.status_code == 400


def test_importance_stability_accepts_groups(client, price_fit):
    with patch("api.routes.whatif._load_fitted_workflows", return_value=price_fit):
        response = client.post(
            "/api/whatif/importance-stability",
            json={
                "workflow_id": "job-1",
                "method": "pfi",
                "n_repeats": 2,
                "max_splits": 2,
                "groups": {"price": ["price", "price_lag1"]},
            },
        )
    assert response.status_code == 200, response.text
    summary = {row["variable"]: row for row in response.json()["summary"]}
    assert "price" in summary
    assert summary["price"]["is_group"] is True
