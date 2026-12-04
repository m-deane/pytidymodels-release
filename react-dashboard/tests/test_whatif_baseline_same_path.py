"""What-If: the baseline row is scored the same way as the prediction.

With intervals on, the prediction came from ``conformal_predict`` and the
baseline from plain ``predict``. The conformal point is not always the plain
prediction, so an untouched What-If page (features equal to the baseline)
showed a small non-zero change. A real fitted workflow is used; only the
loader that reads it from disk is replaced.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow as make_workflow

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from test_whatif import client  # noqa: E402,F401  (the shared app client fixture)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(7)
    n = 120
    x1 = rng.normal(50.0, 10.0, size=n)
    x2 = rng.normal(5.0, 2.0, size=n)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="MS"),
            "x1": x1,
            "x2": x2,
            "y": 3.0 * x1 - 4.0 * x2 + rng.normal(scale=6.0, size=n),
        }
    )
    return make_workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(frame)


def _predict(client, fitted, features, baseline, include_intervals=True):
    with patch("api.routes.whatif._load_fitted_workflows", return_value={"linear": fitted}):
        response = client.post(
            "/api/whatif/predict",
            json={
                "workflow_id": "job-1",
                "model_id": "linear",
                "features": features,
                "baseline_features": baseline,
                "include_intervals": include_intervals,
                "alpha": 0.05,
            },
        )
    assert response.status_code == 200, response.text
    return response.json()


def test_conformal_point_differs_from_plain_predict(fitted):
    """The premise: on this fit the two paths do not give the same point."""
    row = pd.DataFrame({"x1": [50.0], "x2": [5.0], "date": [pd.Timestamp("2025-01-01")]})
    plain = float(fitted.predict(row)[".pred"].iloc[0])
    conformal = float(fitted.conformal_predict(row, alpha=0.05, method="auto")[".pred"].iloc[0])
    assert plain != conformal


def test_identical_inputs_give_zero_delta_with_intervals(client, fitted):
    values = {"x1": 50.0, "x2": 5.0}
    body = _predict(client, fitted, values, values)
    assert body["baseline_error"] is None
    assert body["prediction_lower"] is not None and body["prediction_upper"] is not None
    assert body["baseline_prediction"] == body["prediction"]
    assert body["delta"] == 0.0


def test_delta_is_the_difference_of_two_points_scored_the_same_way(client, fitted):
    baseline = {"x1": 50.0, "x2": 5.0}
    moved = {"x1": 60.0, "x2": 5.0}
    body = _predict(client, fitted, moved, baseline)
    alone = _predict(client, fitted, baseline, baseline)
    # The baseline of a moved row is the same number an untouched page shows.
    assert body["baseline_prediction"] == pytest.approx(alone["prediction"], rel=1e-12)
    assert body["delta"] == pytest.approx(body["prediction"] - alone["prediction"], rel=1e-9)
    # The interval of the moved row is that row's own, not the baseline's.
    assert body["prediction_lower"] < body["prediction"] < body["prediction_upper"]
    assert body["prediction"] != alone["prediction"]


def test_without_intervals_both_points_are_the_plain_prediction(client, fitted):
    values = {"x1": 50.0, "x2": 5.0}
    body = _predict(client, fitted, values, values, include_intervals=False)
    assert body["prediction_lower"] is None
    assert body["delta"] == 0.0
