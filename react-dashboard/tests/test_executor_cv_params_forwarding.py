"""DASH-CV-PARAMS: repeats / strata / lag must reach py_rsample splitters."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor(tmp_path, df, cv):
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "y", "predictors": ["x1"]},
        "cv": cv,
        "execution": {"random_seed": 1},
    }
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path / "out")
    ex.data = df.copy()
    return ex


def test_vfold_forwards_repeats_and_strata(tmp_path):
    df = pd.DataFrame(
        {
            "x1": np.arange(40.0),
            "y": [0] * 20 + [1] * 20,
        }
    )
    ex = _executor(
        tmp_path,
        df,
        {"type": "vfold_cv", "v": 4, "repeats": 2, "strata": True},
    )
    with patch("services.workflow_executor.vfold_cv") as mocked:
        mocked.return_value = MagicMock()
        ex._create_cv_splits()
        kwargs = mocked.call_args.kwargs
        assert kwargs["v"] == 4
        assert kwargs["repeats"] == 2
        assert kwargs["strata"] == "y"


def test_initial_time_split_forwards_lag(tmp_path):
    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    df = pd.DataFrame({"date": dates, "x1": np.arange(40.0), "y": np.arange(40.0)})
    ex = _executor(
        tmp_path,
        df,
        {"type": "initial_time_split", "prop": 0.75, "lag": 3},
    )
    ex.config["column_roles"]["date"] = "date"
    with patch("services.workflow_executor.initial_time_split") as mocked:
        mocked.return_value = MagicMock()
        ex._create_cv_splits()
        kwargs = mocked.call_args.kwargs
        assert kwargs["prop"] == 0.75
        assert kwargs["lag"] == 3
        assert kwargs["date_column"] == "date"
