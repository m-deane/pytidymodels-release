"""Dashboard clip, round, and threshold reach the fitted workflow (R16)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402
from services.postprocessor_payload import postprocessor_kwargs  # noqa: E402


def _workflow_body(**post):
    return {
        "data_file_id": "missing-file",
        "column_roles": {"target": "y", "predictors": ["x"]},
        "split_config": {"type": "initial_split", "prop": 0.75},
        "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        "postprocessor": post,
    }


def test_inverted_clip_is_rejected_before_the_job_starts():
    client = TestClient(app)
    response = client.post(
        "/api/workflow/run",
        json=_workflow_body(clip_lower=2, clip_upper=1),
    )
    assert response.status_code == 400
    assert "lower bound" in response.json()["detail"]


def test_empty_postprocessor_is_accepted_as_unset():
    assert postprocessor_kwargs(None) is None
    assert postprocessor_kwargs(
        {
            "clip_lower": None,
            "clip_upper": None,
            "round": None,
            "threshold": None,
        }
    ) is None


def test_calibration_and_buffer_reach_add_postprocessor():
    kwargs = postprocessor_kwargs(
        {
            "calibrate": "isotonic",
            "calibration_prop": 0.2,
            "threshold": 0.5,
            "buffer": 0.1,
        }
    )
    assert kwargs["calibrate"] == "isotonic"
    assert kwargs["calibration_prop"] == 0.2
    assert kwargs["buffer"] == 0.1


def test_buffer_without_threshold_is_rejected():
    with pytest.raises(ValueError, match="buffer"):
        postprocessor_kwargs({"buffer": 0.1})


def test_integer_looking_class_labels_stay_ints():
    kwargs = postprocessor_kwargs(
        {"threshold": 0.5, "positive_class": "1", "negative_class": "0"}
    )
    assert kwargs["positive_class"] == 1
    assert kwargs["negative_class"] == 0


def test_executor_clips_and_rounds_predictions(tmp_path):
    from services.workflow_executor import WorkflowExecutor

    x = np.linspace(-2.0, 2.0, 40)
    frame = pd.DataFrame({"x": x, "y": 1.5 * x})
    path = tmp_path / "line.csv"
    frame.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "y", "predictors": ["x"]},
        "split_config": {"type": "initial_split", "prop": 0.75},
        "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        "postprocessor": {"clip_lower": 0, "round": 0},
    }
    result = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path).execute()
    outputs = pd.DataFrame(result["outputs"])
    preds = outputs["fitted"]
    assert (preds >= 0).all()
    assert (preds == preds.round(0)).all()
    assert (preds == 0).any()
