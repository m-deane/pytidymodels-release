"""Dashboard model config applies quantile regression mode via set_mode."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor():
    executor = WorkflowExecutor.__new__(WorkflowExecutor)
    executor.config = {}
    return executor


def test_create_model_sets_quantile_mode_from_params():
    model = _executor()._create_model(
        {
            "model_type": "boost_tree",
            "engine": "lightgbm",
            "params": {
                "trees": {"type": "fixed", "value": 10},
                "mode": {"type": "fixed", "value": "quantile regression"},
                "quantile_levels": {"type": "fixed", "value": "0.1,0.5,0.9"},
            },
        }
    )
    assert model.mode == "quantile regression"
    assert model.engine == "lightgbm"
    assert model.args["trees"] == 10
    assert model.args["quantile_levels"] == (0.1, 0.5, 0.9)


def test_create_model_without_mode_stays_regression():
    model = _executor()._create_model(
        {
            "model_type": "quantile_reg",
            "engine": "sklearn",
            "params": {"quantile": {"type": "fixed", "value": 0.5}},
        }
    )
    assert model.mode == "regression"
    assert "quantile_levels" not in model.args
