"""
Tests for ``POST /api/recipes/recommend``.

This endpoint exposes the ``recommend_recipe_steps`` rule engine (in
``py_mcp/recommend_engine.py``) as a dashboard API. The route calls the
dep-light helpers ``analyze_columns`` + ``build_recommendations`` (no
``fastmcp`` required) as the single source of truth and buckets the resulting
``(priority, step_dict, reason)`` tuples into the ``essential`` /
``recommended`` / ``optional`` response tiers.

Covered:
- Valid dataset + outcome returns the 3-tier shape populated from the engine.
- A known rule fires with its human reason: NaN numeric column -> impute step,
  categorical column -> dummy step (non-tree model).
- Invalid dataset id -> 404; unknown outcome -> 400; bad intent -> 400.
"""

import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add backend to path so `from main import app` and `api.*` imports resolve.
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

pytest.importorskip("py_mcp")


@pytest.fixture
def client():
    from main import app

    return TestClient(app)


def _register_dataset(df: pd.DataFrame) -> str:
    """Insert a DataFrame into the data cache and return its dataset id.

    Uses the same in-memory cache the upload endpoint writes to, so the
    recommend route's loader (disk + cache) finds it without touching disk.
    """
    from api.routes.data import _cache_set

    dataset_id = str(uuid.uuid4())
    _cache_set(dataset_id, df)
    return dataset_id


@pytest.fixture
def messy_dataset_id():
    """Cross-sectional dataset with NaNs, a categorical, and a skewed numeric.

    No date column, so the categorical stays a *predictor* (the engine only
    reclassifies low-cardinality categoricals as group columns when a date
    column is present), which lets us assert the categorical -> dummy rule.
    """
    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame(
        {
            # categorical predictor -> should trigger step_dummy (non-tree model)
            "category": (["a", "b", "c"] * n)[:n],
            # skewed non-negative numeric with trailing NaNs -> impute + log
            "spend": np.r_[rng.exponential(3.0, n - 5), [np.nan] * 5],
            # clean numeric predictor
            "temperature": rng.standard_normal(n),
            # outcome
            "y": rng.random(n) * 100.0,
        }
    )
    return _register_dataset(df)


class TestRecommendShape:
    """The response must always carry the three tiers as lists."""

    def test_returns_three_tiers(self, client, messy_dataset_id):
        resp = client.post(
            "/api/recipes/recommend",
            json={
                "dataset_id": messy_dataset_id,
                "outcome": "y",
                "model_type": "linear_reg",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Exact response contract the frontend depends on.
        assert set(body.keys()) == {"essential", "recommended", "optional"}
        for tier in ("essential", "recommended", "optional"):
            assert isinstance(body[tier], list)
        # Each step carries the required fields.
        for tier in ("essential", "recommended", "optional"):
            for step in body[tier]:
                assert set(step.keys()) == {"step", "reason", "params", "columns"}
                assert isinstance(step["step"], str) and step["step"]
                assert isinstance(step["reason"], str) and step["reason"]


class TestKnownRulesFire:
    """A NaN column and a categorical column trigger known engine rules."""

    def test_nan_numeric_triggers_impute(self, client, messy_dataset_id):
        resp = client.post(
            "/api/recipes/recommend",
            json={
                "dataset_id": messy_dataset_id,
                "outcome": "y",
                "model_type": "linear_reg",
            },
        )
        assert resp.status_code == 200, resp.text
        essential = resp.json()["essential"]
        impute_steps = [s for s in essential if s["step"] == "step_impute_median"]
        assert impute_steps, f"expected an impute step, got {[s['step'] for s in essential]}"
        impute = impute_steps[0]
        # The reason names the NaN column, and the column is targeted.
        assert "spend" in impute["reason"]
        assert impute["columns"] is not None and "spend" in impute["columns"]

    def test_categorical_triggers_dummy(self, client, messy_dataset_id):
        resp = client.post(
            "/api/recipes/recommend",
            json={
                "dataset_id": messy_dataset_id,
                "outcome": "y",
                "model_type": "linear_reg",
            },
        )
        assert resp.status_code == 200, resp.text
        essential = resp.json()["essential"]
        dummy_steps = [s for s in essential if s["step"] == "step_dummy"]
        assert dummy_steps, f"expected a dummy step, got {[s['step'] for s in essential]}"
        dummy = dummy_steps[0]
        assert "one-hot" in dummy["reason"].lower() or "dummy" in dummy["reason"].lower()
        assert dummy["columns"] is not None and "category" in dummy["columns"]

    def test_tree_model_uses_integer_not_dummy(self, client, messy_dataset_id):
        """Model-awareness round-trips: trees get step_integer for categoricals."""
        resp = client.post(
            "/api/recipes/recommend",
            json={
                "dataset_id": messy_dataset_id,
                "outcome": "y",
                "model_type": "rand_forest",
            },
        )
        assert resp.status_code == 200, resp.text
        essential = resp.json()["essential"]
        step_names = [s["step"] for s in essential]
        assert "step_integer" in step_names
        assert "step_dummy" not in step_names


class TestInputValidation:
    """Invalid inputs return clear 4xx errors."""

    def test_unknown_dataset_returns_404(self, client):
        resp = client.post(
            "/api/recipes/recommend",
            json={"dataset_id": "does-not-exist", "outcome": "y"},
        )
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_unknown_outcome_returns_400(self, client, messy_dataset_id):
        resp = client.post(
            "/api/recipes/recommend",
            json={"dataset_id": messy_dataset_id, "outcome": "not_a_column"},
        )
        assert resp.status_code == 400
        assert "not_a_column" in resp.json()["detail"]

    def test_invalid_intent_returns_400(self, client, messy_dataset_id):
        resp = client.post(
            "/api/recipes/recommend",
            json={
                "dataset_id": messy_dataset_id,
                "outcome": "y",
                "intent": "telepathy",
            },
        )
        assert resp.status_code == 400
        assert "intent" in resp.json()["detail"].lower()

    def test_missing_required_field_returns_422(self, client):
        # Pydantic rejects a body missing the required `outcome` field.
        resp = client.post(
            "/api/recipes/recommend",
            json={"dataset_id": "whatever"},
        )
        assert resp.status_code == 422
