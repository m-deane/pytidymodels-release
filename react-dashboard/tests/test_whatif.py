"""
Tests for the What-If prediction API endpoints.

Tests use patched helper functions to mock fitted workflow behavior
without requiring joblib serialization of complex mock objects.
"""

import tempfile
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow as make_workflow

# Add backend to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_training_data():
    """Create sample training data with numeric and categorical columns."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "x1": np.random.randn(n),
        "x2": np.random.rand(n) * 10,
        "category": np.random.choice(["A", "B", "C"], n),
        "y": np.random.randn(n),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    })


def _make_mock_wf_fit(
    training_data,
    feature_cols,
    predict_fn=None,
    outcome="y",
    has_conformal=False,
):
    """Create a mock WorkflowFit object."""
    wf_fit = MagicMock()
    wf_fit._raw_training_data = training_data

    blueprint = MagicMock()
    blueprint.roles = {
        "predictor": tuple(feature_cols),
        "outcome": (outcome,),
    }
    blueprint.column_order = tuple(feature_cols)
    wf_fit.fit.model_fit.blueprint = blueprint
    wf_fit.fit.blueprint = blueprint
    # Prevent _is_time_series_model from treating this mock as a TS model:
    # bare MagicMock responds True to hasattr for any attribute including fit_raw.
    wf_fit.fit.model_fit.engine = None

    if predict_fn is None:
        def predict_fn(df):
            x1 = pd.to_numeric(df.get("x1", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            x2 = pd.to_numeric(df.get("x2", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            return pd.DataFrame({".pred": x1 * 2.0 + x2 * 0.5})

    wf_fit.predict = MagicMock(side_effect=predict_fn)
    wf_fit.formula = f"{outcome} ~ " + " + ".join(feature_cols)

    if has_conformal:
        def conformal_fn(df, alpha=0.05, method="auto"):
            x1 = pd.to_numeric(df.get("x1", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            x2 = pd.to_numeric(df.get("x2", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            pred = x1 * 2.0 + x2 * 0.5
            return pd.DataFrame({
                ".pred": pred,
                ".pred_lower": pred - 1.96,
                ".pred_upper": pred + 1.96,
            })

        wf_fit.conformal_predict = MagicMock(side_effect=conformal_fn)
    else:
        # Remove conformal_predict so hasattr returns False
        del wf_fit.conformal_predict

    return wf_fit


@pytest.fixture
def mock_workflow_fit(sample_training_data):
    """Create a mock WorkflowFit with training data."""
    return _make_mock_wf_fit(sample_training_data, ["x1", "x2", "category"])


@pytest.fixture
def mock_workflow_fit_conformal(sample_training_data):
    """Create a mock WorkflowFit with conformal prediction support."""
    return _make_mock_wf_fit(
        sample_training_data, ["x1", "x2", "category"], has_conformal=True
    )


@pytest.fixture
def mock_workflow_fit_no_data():
    """Create a mock WorkflowFit with no training data."""
    def const_predict(df):
        return pd.DataFrame({".pred": [1.0] * len(df)})

    return _make_mock_wf_fit(None, ["x1", "x2"], predict_fn=const_predict)


@pytest.fixture
def fitted_wfs_single(mock_workflow_fit):
    """Dict with a single fitted workflow."""
    return {"linear_reg_sklearn": mock_workflow_fit}


@pytest.fixture
def fitted_wfs_conformal(mock_workflow_fit_conformal):
    """Dict with a conformal-capable fitted workflow."""
    return {"linear_reg_sklearn": mock_workflow_fit_conformal}


@pytest.fixture
def fitted_wfs_multi(mock_workflow_fit, mock_workflow_fit_no_data):
    """Dict with multiple fitted workflows."""
    return {
        "linear_reg_sklearn": mock_workflow_fit,
        "rand_forest_sklearn": mock_workflow_fit_no_data,
    }


@pytest.fixture
def client():
    """Create a test client with patched settings."""
    with patch("config.settings") as mock_cfg:
        mock_cfg.RESULTS_DIR = Path(tempfile.gettempdir()) / "test_results"
        mock_cfg.UPLOAD_DIR = Path(tempfile.gettempdir()) / "test_uploads"
        mock_cfg.WORKFLOWS_DIR = Path(tempfile.gettempdir()) / "test_workflows"
        mock_cfg.API_PREFIX = "/api"
        mock_cfg.API_TITLE = "test"
        mock_cfg.API_VERSION = "0.0.1"
        mock_cfg.DEBUG = False
        mock_cfg.CORS_ORIGINS = ["http://localhost:5173"]
        mock_cfg.REQUEST_TIMEOUT = 60
        mock_cfg.RATE_LIMIT_GENERAL = "1000/minute"
        mock_cfg.RATE_LIMIT_EXECUTE = "100/minute"
        # Keep the optional API-key auth middleware inactive under test.
        # main.py imports it inside this patch context, so it binds to this
        # mock; leaving API_KEY/API_HOST as auto-MagicMocks would make
        # _auth_required() truthy and 401 every POST. Loopback host + no key
        # => middleware passes through (matches local-dev defaults).
        mock_cfg.API_KEY = None
        mock_cfg.API_HOST = "127.0.0.1"

        with patch("api.routes.whatif.settings", mock_cfg):
            from main import app
            from fastapi.testclient import TestClient
            yield TestClient(app)


# ---------------------------------------------------------------------------
# Tests: POST /api/whatif/predict
# ---------------------------------------------------------------------------


class TestWhatIfPredict:
    """Tests for the predict endpoint."""

    def test_predict_basic(self, client, fitted_wfs_single):
        """Basic prediction with all features provided."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0, "x2": 5.0, "category": "A"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert isinstance(data["prediction"], float)
        assert data["model_id"] == "linear_reg_sklearn"
        assert data["features_used"]["x1"] == 1.0
        assert data["features_used"]["x2"] == 5.0
        # 2*1.0 + 0.5*5.0 = 4.5
        assert data["prediction"] == pytest.approx(4.5, abs=0.01)
        assert data["prediction_lower"] is None
        assert data["prediction_upper"] is None
        assert data["baseline_prediction"] is None
        assert data["delta"] is None
        # No baseline_features were requested at all — this is NOT a failure,
        # so baseline_error must stay null (distinct from the failure case).
        assert data["baseline_error"] is None

    def test_predict_with_model_id(self, client, fitted_wfs_multi):
        """Prediction with a specific model_id."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_multi
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 2.0, "x2": 3.0},
                "model_id": "rand_forest_sklearn",
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["model_id"] == "rand_forest_sklearn"
        assert data["prediction"] == pytest.approx(1.0)

    def test_predict_with_conformal_intervals(self, client, fitted_wfs_conformal):
        """Prediction with conformal prediction intervals."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_conformal
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0, "x2": 5.0, "category": "A"},
                "include_intervals": True,
                "alpha": 0.05,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["prediction"] == pytest.approx(4.5, abs=0.01)
        assert data["prediction_lower"] is not None
        assert data["prediction_upper"] is not None
        assert data["prediction_lower"] < data["prediction"]
        assert data["prediction_upper"] > data["prediction"]

    def test_predict_with_baseline(self, client, fitted_wfs_single):
        """Prediction with baseline comparison and delta."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 2.0, "x2": 5.0, "category": "A"},
                "baseline_features": {"x1": 1.0, "x2": 5.0, "category": "A"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        # prediction: 2*2.0 + 0.5*5.0 = 6.5
        # baseline: 2*1.0 + 0.5*5.0 = 4.5
        # delta: 6.5 - 4.5 = 2.0
        assert data["prediction"] == pytest.approx(6.5, abs=0.01)
        assert data["baseline_prediction"] == pytest.approx(4.5, abs=0.01)
        assert data["delta"] == pytest.approx(2.0, abs=0.01)
        assert data["baseline_error"] is None

    def test_predict_missing_features_filled_with_defaults(
        self, client, fitted_wfs_single
    ):
        """Missing features should be filled with training data defaults."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert "x2" in data["features_used"]
        assert "category" in data["features_used"]

    def test_predict_invalid_workflow_id(self, client):
        """Should return 404 for non-existent workflow."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            side_effect=__import__("fastapi").HTTPException(
                status_code=404, detail="Not found"
            ),
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "nonexistent-job",
                "features": {"x1": 1.0},
            })

        assert response.status_code == 404

    def test_predict_invalid_model_id(self, client, fitted_wfs_single):
        """Should return 404 for non-existent model_id."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0},
                "model_id": "nonexistent_model",
            })

        assert response.status_code == 404

    def test_predict_empty_features(self, client, fitted_wfs_single):
        """Prediction with empty features dict should use all defaults."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["prediction"], float)

    def test_predict_response_shape(self, client, fitted_wfs_single):
        """Verify response contains all required fields."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 0.5, "x2": 2.5, "category": "B"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        expected_keys = {
            "prediction", "prediction_lower", "prediction_upper",
            "baseline_prediction", "delta", "baseline_error",
            "features_used", "model_id", "group_val",
        }
        assert set(data.keys()) == expected_keys

    def test_predict_conformal_fallback(self, client, fitted_wfs_single):
        """When conformal not available, should fall back to standard predict."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0, "x2": 5.0, "category": "A"},
                "include_intervals": True,
            })

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["prediction"], float)
        # No conformal_predict on this mock, so intervals should be None
        assert data["prediction_lower"] is None
        assert data["prediction_upper"] is None


# ---------------------------------------------------------------------------
# Tests: GET /api/whatif/features/{workflow_id}
# ---------------------------------------------------------------------------


class TestWhatIfFeatures:
    """Tests for the features metadata endpoint."""

    def test_features_basic(self, client, fitted_wfs_single):
        """Get feature metadata for a fitted workflow."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.get("/api/whatif/features/job-1")

        assert response.status_code == 200
        data = response.json()
        assert "features" in data
        assert "outcome" in data
        assert data["outcome"] == "y"
        assert len(data["features"]) == 3  # x1, x2, category

        # Check numeric features have full stats
        x1_feat = next(f for f in data["features"] if f["name"] == "x1")
        assert x1_feat["type"] == "numeric"
        assert x1_feat["min"] is not None
        assert x1_feat["max"] is not None
        assert x1_feat["mean"] is not None
        assert x1_feat["std"] is not None
        assert x1_feat["percentiles"] is not None
        assert "p25" in x1_feat["percentiles"]
        assert "p50" in x1_feat["percentiles"]
        assert "p75" in x1_feat["percentiles"]

        # Check categorical feature
        cat_feat = next(f for f in data["features"] if f["name"] == "category")
        assert cat_feat["type"] == "categorical"
        assert cat_feat["categories"] is not None
        assert set(cat_feat["categories"]) == {"A", "B", "C"}
        assert cat_feat["distribution"] is not None
        total = sum(cat_feat["distribution"].values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_features_with_model_id(self, client, fitted_wfs_multi):
        """Get features for a specific model."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_multi
        ):
            response = client.get(
                "/api/whatif/features/job-1",
                params={"model_id": "rand_forest_sklearn"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["model_id"] == "rand_forest_sklearn"
        assert len(data["features"]) == 2  # x1, x2 (no training data)

    def test_features_invalid_workflow(self, client):
        """Should return 404 for non-existent workflow."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            side_effect=__import__("fastapi").HTTPException(
                status_code=404, detail="Not found"
            ),
        ):
            response = client.get("/api/whatif/features/nonexistent-job")

        assert response.status_code == 404

    def test_features_numeric_ranges_valid(self, client, fitted_wfs_single):
        """Numeric features should have min <= p50 <= max."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.get("/api/whatif/features/job-1")

        data = response.json()
        for feat in data["features"]:
            if feat["type"] == "numeric":
                assert feat["min"] <= feat["percentiles"]["p50"] <= feat["max"]

    def test_features_date_column_detected(self, client, fitted_wfs_single):
        """Date column should be detected from training data."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.get("/api/whatif/features/job-1")

        data = response.json()
        assert data["date_column"] == "date"

    def test_features_no_training_data(self, client, fitted_wfs_multi):
        """F3: with no training data, stats are NOT fabricated.

        The endpoint must report available=False with null stats rather than
        the old fabricated min=0/max=1/mean=0.5 placeholders.
        """
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_multi
        ):
            response = client.get(
                "/api/whatif/features/job-1",
                params={"model_id": "rand_forest_sklearn"},
            )

        assert response.status_code == 200
        data = response.json()
        for feat in data["features"]:
            assert feat["type"] == "numeric"
            # No fabrication: real stats are unavailable, so flag + nulls.
            assert feat["available"] is False
            assert feat["min"] is None
            assert feat["max"] is None
            assert feat["mean"] is None
            assert feat["std"] is None
            assert feat["percentiles"] is None

    def test_features_with_data_marked_available(self, client, fitted_wfs_single):
        """F3: real-data features carry available=True alongside real stats."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.get("/api/whatif/features/job-1")

        assert response.status_code == 200
        data = response.json()
        for feat in data["features"]:
            assert feat["available"] is True
            if feat["type"] == "numeric":
                assert feat["min"] is not None
                # Real bounds must not be the fabricated [0, 1] placeholder
                assert not (feat["min"] == 0.0 and feat["max"] == 1.0
                            and feat["mean"] == 0.5)


# ---------------------------------------------------------------------------
# Tests: POST /api/whatif/sensitivity
# ---------------------------------------------------------------------------


class TestWhatIfSensitivity:
    """Tests for the sensitivity analysis endpoint."""

    def test_sensitivity_basic(self, client, fitted_wfs_single):
        """Basic sensitivity analysis varying one feature."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 10,
                "baseline_features": {"x2": 5.0, "category": "A"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["feature"] == "x1"
        assert len(data["values"]) == 10
        assert len(data["predictions"]) == 10
        assert data["pred_lower"] is None
        assert data["pred_upper"] is None

    def test_sensitivity_auto_range_from_training_data(self, client, fitted_wfs_single):
        """Range should be determined from training data min/max."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x2",
                "n_points": 5,
                "baseline_features": {"x1": 0.0, "category": "A"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        # x2 is uniform [0, 10], so range should be approx [0, ~10]
        assert data["values"][0] >= 0.0
        assert data["values"][-1] <= 10.0

    def test_sensitivity_predictions_vary(self, client, fitted_wfs_single):
        """Predictions should change as the feature varies."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 5.0, "category": "A"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        predictions = data["predictions"]
        # With mock model y = 2*x1 + 0.5*x2, predictions should increase
        assert predictions[-1] > predictions[0]

    def test_sensitivity_with_intervals(self, client, fitted_wfs_conformal):
        """Sensitivity with conformal prediction intervals."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_conformal
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 5.0, "category": "A"},
                "include_intervals": True,
                "alpha": 0.05,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["pred_lower"] is not None
        assert data["pred_upper"] is not None
        assert len(data["pred_lower"]) == 5
        assert len(data["pred_upper"]) == 5
        # Lower < prediction < upper for each point
        for p, lo, hi in zip(data["predictions"], data["pred_lower"], data["pred_upper"]):
            assert lo < p < hi

    def test_sensitivity_invalid_feature(self, client, fitted_wfs_single):
        """Should return 400 for a feature not in the model."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "nonexistent_feature",
                "n_points": 5,
                "baseline_features": {},
            })

        assert response.status_code == 400

    def test_sensitivity_missing_workflow(self, client):
        """Should return 404 for non-existent workflow."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            side_effect=__import__("fastapi").HTTPException(
                status_code=404, detail="Not found"
            ),
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "nonexistent",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {},
            })

        assert response.status_code == 404

    def test_sensitivity_with_model_id(self, client, fitted_wfs_multi):
        """Sensitivity analysis with a specific model."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_multi
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 3.0},
                "model_id": "rand_forest_sklearn",
                # rand_forest_sklearn fixture has no training data, so an
                # explicit range is required (F3: no fabricated [0, 1] sweep).
                "vary_min": 0.0,
                "vary_max": 1.0,
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["model_id"] == "rand_forest_sklearn"

    def test_sensitivity_default_n_points(self, client, fitted_wfs_single):
        """Default n_points should be 50."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "baseline_features": {"x2": 5.0},
            })

        assert response.status_code == 200
        data = response.json()
        assert len(data["values"]) == 50

    def test_sensitivity_response_shape(self, client, fitted_wfs_single):
        """Verify response contains all required fields."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x2",
                "n_points": 5,
                "baseline_features": {"x1": 0.0, "category": "B"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert set(data.keys()) == {
            "feature", "values", "predictions", "pred_lower", "pred_upper",
            "model_id", "group_val", "method", "kind", "scores", "feature_level",
        }


# ---------------------------------------------------------------------------
# Tests: Edge Cases
# ---------------------------------------------------------------------------


class TestWhatIfEdgeCases:
    """Edge case tests."""

    def test_predict_with_extra_features_ignored(self, client, fitted_wfs_single):
        """Extra features not in the model should be silently ignored."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0, "x2": 2.0, "extra_col": 99.0},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert "extra_col" not in data["features_used"]

    def test_sensitivity_large_n_points(self, client, fitted_wfs_single):
        """Sensitivity with many points should work."""
        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 100,
                "baseline_features": {"x2": 5.0, "category": "C"},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert len(data["values"]) == 100
        assert len(data["predictions"]) == 100

    def test_predict_model_failure(self, client):
        """Prediction failure should return 500."""
        wf_fit = MagicMock()
        wf_fit._raw_training_data = None
        wf_fit.formula = "y ~ x1"
        blueprint = MagicMock()
        blueprint.roles = {"predictor": ("x1",), "outcome": ("y",)}
        blueprint.column_order = ("x1",)
        wf_fit.fit.model_fit.blueprint = blueprint
        wf_fit.fit.blueprint = blueprint
        wf_fit.fit.model_fit.engine = None
        wf_fit.predict = MagicMock(side_effect=RuntimeError("Model error"))
        del wf_fit.conformal_predict

        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value={"broken_model": wf_fit},
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0},
                "include_intervals": False,
            })

        assert response.status_code == 500
        assert "Model error" in response.json()["detail"]

    def test_sensitivity_model_failure(self, client):
        """Sensitivity prediction failure should return 500."""
        wf_fit = MagicMock()
        wf_fit._raw_training_data = None
        wf_fit.formula = "y ~ x1 + x2"
        blueprint = MagicMock()
        blueprint.roles = {"predictor": ("x1", "x2"), "outcome": ("y",)}
        blueprint.column_order = ("x1", "x2")
        wf_fit.fit.model_fit.blueprint = blueprint
        wf_fit.fit.blueprint = blueprint
        wf_fit.fit.model_fit.engine = None
        wf_fit.predict = MagicMock(side_effect=ValueError("Predict failed"))
        del wf_fit.conformal_predict

        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value={"broken_model": wf_fit},
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 3,
                "baseline_features": {"x2": 0.0},
                # Supply a range so the request reaches the (failing) predict
                # call rather than the no-range guard (this fit has no data).
                "vary_min": 0.0,
                "vary_max": 1.0,
                "include_intervals": False,
            })

        assert response.status_code == 500
        assert "Predict failed" in response.json()["detail"]

    def test_predict_baseline_failure_graceful(self, client, fitted_wfs_single):
        """If baseline prediction fails, main prediction should still succeed.

        Regression test: baseline_prediction/delta being null must NOT be
        silently indistinguishable from a legitimate zero-impact result (e.g.
        the joint marginal-default combination tripping a domain-restricted
        transform even though the user's edited feature row predicts fine).
        The response must carry a non-null baseline_error explaining what
        happened so the frontend can render an honest state instead of
        'No change'.
        """
        call_count = [0]
        orig_wf = fitted_wfs_single["linear_reg_sklearn"]

        def predict_with_failure(df):
            call_count[0] += 1
            if call_count[0] > 1:
                raise RuntimeError("Baseline failed")
            x1 = pd.to_numeric(df.get("x1", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            x2 = pd.to_numeric(df.get("x2", pd.Series([0.0] * len(df))), errors="coerce").fillna(0)
            return pd.DataFrame({".pred": x1 * 2.0 + x2 * 0.5})

        orig_wf.predict = MagicMock(side_effect=predict_with_failure)

        with patch(
            "api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_single
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "features": {"x1": 1.0, "x2": 5.0},
                "baseline_features": {"x1": 0.0, "x2": 0.0},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["prediction"], float)
        # Baseline should be None due to failure
        assert data["baseline_prediction"] is None
        assert data["delta"] is None
        # The failure must be surfaced, not swallowed: baseline_error is
        # non-null and distinguishes this from the "no baseline requested"
        # case (also delta=None/baseline_prediction=None but baseline_error
        # stays null there — see test_predict_basic).
        assert data["baseline_error"] is not None
        assert "Baseline failed" in data["baseline_error"]


# ---------------------------------------------------------------------------
# Tests: GAP-04 — nested / grouped fits read from per-group composite keys
# ---------------------------------------------------------------------------


def _group_training_data(group, base=0.0):
    """Per-group training data with a distinct numeric range per group."""
    np.random.seed(hash(group) % (2**32))
    n = 60
    return pd.DataFrame({
        "x1": np.random.randn(n) + base,
        "x2": np.random.rand(n) * 10 + base,
        "y": np.random.randn(n) + base,
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    })


@pytest.fixture
def fitted_wfs_nested():
    """Mimic the executor's persisted nested layout.

    The executor persists each per-group WorkflowFit under a "{wf_id}__{group}"
    composite key (workflow_executor.py:2787) plus the first group under the
    plain wf_id. Each per-group fit carries its OWN _raw_training_data.
    """
    wf_id = "Recipe 1_Linear Regression"
    groups = {"Algeria": 100.0, "Brazil": 200.0}
    fitted = {}
    first_fit = None
    for group, base in groups.items():
        td = _group_training_data(group, base=base)

        def make_predict(offset):
            def predict_fn(df):
                x1 = pd.to_numeric(
                    df.get("x1", pd.Series([0.0] * len(df))), errors="coerce"
                ).fillna(0)
                return pd.DataFrame({".pred": x1 * 2.0 + offset})
            return predict_fn

        fit = _make_mock_wf_fit(
            td, ["x1", "x2"], predict_fn=make_predict(base)
        )
        composite = f"{wf_id}__{group}"
        fitted[composite] = fit
        if first_fit is None:
            first_fit = fit
    # Plain wf_id points at the first group's fit, as the executor does.
    fitted[wf_id] = first_fit
    return fitted


class TestWhatIfNestedGrouped:
    """GAP-04: what-if must work on persisted per-group nested fits."""

    def test_features_lists_available_groups(self, client, fitted_wfs_nested):
        """Features endpoint surfaces the groups discoverable on disk."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_nested,
        ):
            response = client.get(
                "/api/whatif/features/job-1",
                params={"model_id": "Recipe 1_Linear Regression"},
            )

        assert response.status_code == 200
        data = response.json()
        assert set(data["available_groups"]) == {"Algeria", "Brazil"}

    def test_features_group_specific_stats(self, client, fitted_wfs_nested):
        """Each group's stats come from that group's own training data."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_nested,
        ):
            alg = client.get(
                "/api/whatif/features/job-1",
                params={
                    "model_id": "Recipe 1_Linear Regression",
                    "group_val": "Algeria",
                },
            ).json()
            bra = client.get(
                "/api/whatif/features/job-1",
                params={
                    "model_id": "Recipe 1_Linear Regression",
                    "group_val": "Brazil",
                },
            ).json()

        alg_x1 = next(f for f in alg["features"] if f["name"] == "x1")
        bra_x1 = next(f for f in bra["features"] if f["name"] == "x1")
        # Algeria is centred near 100, Brazil near 200 -> distinct, real means.
        assert alg_x1["available"] is True
        assert bra_x1["available"] is True
        assert alg["group_val"] == "Algeria"
        assert bra["group_val"] == "Brazil"
        assert alg_x1["mean"] < bra_x1["mean"]

    def test_predict_targets_specific_group(self, client, fitted_wfs_nested):
        """Prediction uses the selected group's per-group fit."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_nested,
        ):
            alg = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "model_id": "Recipe 1_Linear Regression",
                "group_val": "Algeria",
                "features": {"x1": 1.0, "x2": 5.0},
                "include_intervals": False,
            }).json()
            bra = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "model_id": "Recipe 1_Linear Regression",
                "group_val": "Brazil",
                "features": {"x1": 1.0, "x2": 5.0},
                "include_intervals": False,
            }).json()

        # Mock predict adds the group's base offset (Algeria 100, Brazil 200).
        assert alg["group_val"] == "Algeria"
        assert bra["group_val"] == "Brazil"
        assert bra["prediction"] - alg["prediction"] == pytest.approx(100.0)
        assert alg["model_id"] == "Recipe 1_Linear Regression__Algeria"

    def test_predict_unknown_group_404(self, client, fitted_wfs_nested):
        """Unknown group returns 404 with the available groups listed."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_nested,
        ):
            response = client.post("/api/whatif/predict", json={
                "workflow_id": "job-1",
                "model_id": "Recipe 1_Linear Regression",
                "group_val": "Atlantis",
                "features": {"x1": 1.0},
                "include_intervals": False,
            })

        assert response.status_code == 404
        assert "Atlantis" in response.json()["detail"]

    def test_sensitivity_targets_specific_group(self, client, fitted_wfs_nested):
        """Sensitivity sweep runs against the selected group's fit."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_nested,
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "model_id": "Recipe 1_Linear Regression",
                "group_val": "Brazil",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 3.0},
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["group_val"] == "Brazil"
        assert data["model_id"] == "Recipe 1_Linear Regression__Brazil"
        assert len(data["predictions"]) == 5

    def test_standard_fit_has_no_groups(self, client, fitted_wfs_single):
        """Standard (non-grouped) fits report an empty available_groups list."""
        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value=fitted_wfs_single,
        ):
            response = client.get("/api/whatif/features/job-1")

        assert response.status_code == 200
        data = response.json()
        assert data["available_groups"] == []
        assert data["group_val"] is None


# ---------------------------------------------------------------------------
# Tests: F3 — sensitivity sweep range is not fabricated
# ---------------------------------------------------------------------------


class TestFeaturesStoredResultFallback:
    """R3: /whatif/features must fall back to the stored result JSON when there
    is no live fitted-workflow pkl (imported/hydrated results), instead of 404ing.
    """

    def _write_result_json(self, client, job_id: str):
        """Write a stored result JSON (no pkl) into the patched RESULTS_DIR."""
        import json as _json

        from config import settings as _settings  # patched by the client fixture

        _settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        # Ensure no fitted pkl exists so the live path genuinely 404s.
        pkl = _settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
        if pkl.exists():
            pkl.unlink()

        results = {
            "status": "completed",
            "coefficients": [
                {"variable": "Intercept", "coefficient": 1.0, "wflow_id": "lr", "model_id": "lr", "group": "Algeria", "country": "Algeria"},
                {"variable": "brent", "coefficient": 0.5, "wflow_id": "lr", "model_id": "lr", "group": "Algeria", "country": "Algeria"},
                {"variable": "dubai", "coefficient": 0.3, "wflow_id": "lr", "model_id": "lr", "group": "Algeria", "country": "Algeria"},
                {"variable": "wti", "coefficient": 0.2, "wflow_id": "lr", "model_id": "lr", "group": "Brazil", "country": "Brazil"},
            ],
            "outputs": [
                {"date": "2020-01-01", "country": "Algeria", "actuals": 10.0, "fitted": 9.5, "group": "Algeria", "wflow_id": "lr", "model_id": "lr"},
                {"date": "2020-01-02", "country": "Brazil", "actuals": 12.0, "fitted": 11.8, "group": "Brazil", "wflow_id": "lr", "model_id": "lr"},
            ],
            "stats": [{"metric": "rmse", "value": 0.5, "wflow_id": "lr", "model_id": "lr"}],
            "metadata": {"column_roles": {"target": "price"}},
        }
        path = _settings.RESULTS_DIR / f"{job_id}.json"
        with open(path, "w") as fh:
            _json.dump(results, fh)
        return path

    def test_features_fallback_to_stored_result(self, client):
        """No pkl + stored result → 200 with predictor names, available=False."""
        import api.routes.results as results_mod
        from config import settings as patched_settings

        job_id = "r3_imported_job"
        path = self._write_result_json(client, job_id)
        # The results module reads its own `settings` binding and caches loads.
        # Point it at the same patched RESULTS_DIR the test wrote to and clear
        # the cache so the fallback reads the freshly-written file. (At runtime
        # whatif.settings and results.settings are the same singleton, so this
        # only matters under test patching.)
        results_mod._results_cache.clear()
        try:
            with patch.object(results_mod, "settings", patched_settings):
                response = client.get(
                    f"/api/whatif/features/{job_id}", params={"model_id": "lr"}
                )

            assert response.status_code == 200, response.text
            data = response.json()
            names = {f["name"] for f in data["features"]}
            # Intercept dropped; group column "country" dropped; date dropped.
            assert "brent" in names
            assert "dubai" in names
            assert "wti" in names
            assert "Intercept" not in names
            assert "country" not in names
            assert "date" not in names
            # HONESTY HOLD: no fabricated stats for imported results.
            for f in data["features"]:
                assert f["available"] is False
                assert f["min"] is None and f["max"] is None and f["mean"] is None
            assert data["outcome"] == "price"
            assert set(data["available_groups"]) == {"Algeria", "Brazil"}
        finally:
            results_mod._results_cache.clear()
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    def test_features_still_404_when_no_result_either(self, client):
        """No pkl AND no stored result → the original 404 is preserved."""
        response = client.get("/api/whatif/features/r3_truly_missing_job")
        assert response.status_code == 404


class TestSensitivityRangeNoFabrication:
    """Sweep bounds must come from data or explicit request, never [0, 1]."""

    def test_sensitivity_no_data_requires_explicit_range(self, client):
        """Without training data and without vary_min/max, fail with 422."""
        wf_fit = MagicMock()
        wf_fit._raw_training_data = None
        wf_fit.formula = "y ~ x1 + x2"
        blueprint = MagicMock()
        blueprint.roles = {"predictor": ("x1", "x2"), "outcome": ("y",)}
        blueprint.column_order = ("x1", "x2")
        wf_fit.fit.model_fit.blueprint = blueprint
        wf_fit.fit.blueprint = blueprint
        wf_fit.fit.model_fit.engine = None
        wf_fit.predict = MagicMock(
            side_effect=lambda df: pd.DataFrame({".pred": [1.0] * len(df)})
        )
        del wf_fit.conformal_predict

        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value={"m": wf_fit},
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 0.0},
                "include_intervals": False,
            })

        assert response.status_code == 422
        assert "vary_min" in response.json()["detail"]

    def test_sensitivity_no_data_with_explicit_range(self, client):
        """Explicit vary_min/vary_max lets the sweep run without training data."""
        wf_fit = MagicMock()
        wf_fit._raw_training_data = None
        wf_fit.formula = "y ~ x1 + x2"
        blueprint = MagicMock()
        blueprint.roles = {"predictor": ("x1", "x2"), "outcome": ("y",)}
        blueprint.column_order = ("x1", "x2")
        wf_fit.fit.model_fit.blueprint = blueprint
        wf_fit.fit.blueprint = blueprint
        wf_fit.fit.model_fit.engine = None
        wf_fit.predict = MagicMock(
            side_effect=lambda df: pd.DataFrame(
                {".pred": pd.to_numeric(df["x1"]).tolist()}
            )
        )
        del wf_fit.conformal_predict

        with patch(
            "api.routes.whatif._load_fitted_workflows",
            return_value={"m": wf_fit},
        ):
            response = client.post("/api/whatif/sensitivity", json={
                "workflow_id": "job-1",
                "vary_feature": "x1",
                "n_points": 5,
                "baseline_features": {"x2": 0.0},
                "vary_min": -2.0,
                "vary_max": 2.0,
                "include_intervals": False,
            })

        assert response.status_code == 200
        data = response.json()
        assert data["values"][0] == pytest.approx(-2.0)
        assert data["values"][-1] == pytest.approx(2.0)
        assert len(data["predictions"]) == 5


def test_importance_stability_scores_held_out_windows(client):
    """Fold stability refits the stored workflow and returns a mean per variable."""
    rng = np.random.default_rng(0)
    n = 80
    strong = rng.normal(size=n)
    weak = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "strong": strong,
            "weak": weak,
            "y": 4.0 * strong + 0.3 * weak + rng.normal(scale=0.05, size=n),
        }
    )
    spec = make_workflow().add_formula("y ~ strong + weak").add_model(linear_reg())
    fitted = spec.fit(frame)

    with patch(
        "api.routes.whatif._load_fitted_workflows",
        return_value={"linear": fitted},
    ):
        response = client.post(
            "/api/whatif/importance-stability",
            json={
                "workflow_id": "job-1",
                "model_id": "linear",
                "n_repeats": 3,
                "max_splits": 3,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    means = {row["variable"]: row["mean"] for row in body["summary"]}
    assert set(means) == {"strong", "weak"}
    assert means["strong"] > means["weak"]
    assert body["method"] == "pfi"
    assert {row["variable"] for row in body["detail"]} == {"strong", "weak"}


def test_profiler_curves_match_sensitivity(client, fitted_wfs_multi):
    """Each profiler curve is the What-If sweep for that model and these inputs."""
    shared = {
        "workflow_id": "job-1",
        "vary_feature": "x1",
        "n_points": 5,
        "baseline_features": {"x2": 3.0},
        "vary_min": 0.0,
        "vary_max": 1.0,
    }
    model_ids = ["linear_reg_sklearn", "rand_forest_sklearn"]
    with patch("api.routes.whatif._load_fitted_workflows", return_value=fitted_wfs_multi):
        profiler = client.post(
            "/api/whatif/profiler",
            json={**shared, "model_ids": model_ids},
        )
        singles = [
            client.post(
                "/api/whatif/sensitivity",
                json={**shared, "model_id": model_id, "method": "sweep"},
            )
            for model_id in model_ids
        ]

    assert profiler.status_code == 200
    curves = profiler.json()["curves"]
    assert [curve["model_id"] for curve in curves] == model_ids
    assert curves[0]["predictions"] != curves[1]["predictions"]
    for curve, single in zip(curves, singles):
        assert single.status_code == 200
        data = single.json()
        assert curve["values"] == data["values"]
        assert curve["predictions"] == data["predictions"]
        assert curve["error"] is None

