"""Regression tests for FB-5: the stacks /predict endpoint must HONOUR the
requested ``data_file_id`` and never silently return predictions on the stored
training meta-features.

Fail-before: ``predict_stack`` had a fallback branch that, when the fitted
``BlendedStack`` had no ``member_models``, ignored ``request.data_file_id`` and
returned ``meta_learner.predict(_prepare_meta_features())`` — i.e. predictions on
the TRAINING meta-features mislabelled as predictions on the requested file. The
py_stacks library guard (`BlendedStack.predict`) explicitly raises a ValueError
in exactly this situation.

Pass-after:
  * No member_models -> HTTP 422 (matches the library refusal), never
    training-data predictions.
  * With member_models -> the requested ``data_file_id`` is loaded and passed to
    ``BlendedStack.predict(data)`` (the genuine blended path).
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi import HTTPException

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from api.routes import stacks as stacks_route  # noqa: E402
from api.routes.stacks import (  # noqa: E402
    StackPredictRequest,
    StackPredictionsResponse,
    predict_stack,
)


class _FakeBlendedStack:
    """Minimal stand-in for py_stacks.BlendedStack used by the predict route.

    ``member_models`` controls which branch the route takes. ``predict`` records
    the DataFrame it was called with so the test can assert the requested data
    was actually used.
    """

    def __init__(self, member_models):
        self.member_models = member_models
        self.predicted_with = None

    def predict(self, new_data):
        self.predicted_with = new_data
        return pd.DataFrame({".pred": [float(len(new_data))] * len(new_data)})


def _register_fitted_stack(stack_id, member_models):
    stacks_route._stacks[stack_id] = {
        "stack_id": stack_id,
        "status": "fitted",
        "candidates": [{"results_id": "job-1"}],
        "config": {"penalty": 0.01},
        "fitted": True,
        "weights": [],
        "blended_stack": _FakeBlendedStack(member_models),
    }


@pytest.fixture(autouse=True)
def _clean_registry():
    """Isolate each test from the module-level in-memory stack registry."""
    saved = dict(stacks_route._stacks)
    stacks_route._stacks.clear()
    yield
    stacks_route._stacks.clear()
    stacks_route._stacks.update(saved)


def test_no_member_models_raises_422_not_training_predictions():
    """Empty member_models must refuse (422), never return training-data preds."""
    _register_fitted_stack("stack-empty", member_models={})
    req = StackPredictRequest(stack_id="stack-empty", data_file_id="test-data-1")

    with pytest.raises(HTTPException) as exc:
        predict_stack(req)

    assert exc.value.status_code == 422
    assert "data_file_id" in exc.value.detail
    # And it must NOT have reached into the private training meta-features path.


def test_with_member_models_honours_requested_data_file_id():
    """When base models exist, the requested data_file_id is loaded and used."""
    _register_fitted_stack(
        "stack-real", member_models={"linear_models_config_1": object()}
    )
    requested = pd.DataFrame({"x": [1.0, 2.0, 3.0]})

    with patch("api.routes.data._get_data", return_value=requested) as mock_get:
        req = StackPredictRequest(stack_id="stack-real", data_file_id="test-data-99")
        resp = predict_stack(req)

    # The endpoint must have loaded the REQUESTED file id.
    mock_get.assert_called_once_with("test-data-99")
    # And passed that exact data to the blended stack's predict().
    fake = stacks_route._stacks["stack-real"]["blended_stack"]
    pd.testing.assert_frame_equal(fake.predicted_with, requested)

    assert isinstance(resp, StackPredictionsResponse)
    assert len(resp.predictions) == 3
    # Our fake returns len(new_data) for every row -> 3.0
    assert all(row[".pred"] == 3.0 for row in resp.predictions)


def test_unfitted_stack_still_rejected():
    """Sanity: an unfitted stack is rejected before the member_models branch."""
    stacks_route._stacks["stack-unfit"] = {
        "stack_id": "stack-unfit",
        "status": "created",
        "candidates": [],
        "config": {},
        "fitted": False,
        "weights": None,
        "blended_stack": None,
    }
    req = StackPredictRequest(stack_id="stack-unfit", data_file_id="test-data-1")

    with pytest.raises(HTTPException) as exc:
        predict_stack(req)

    assert exc.value.status_code == 400
    assert "fitted" in exc.value.detail
