"""CANCEL-SOFT: cooperative cancellation aborts at executor progress checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowCancelled, WorkflowExecutor  # noqa: E402


def test_cancel_check_raises_at_first_progress(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"y": [1, 2, 3, 4, 5, 6], "x": [1, 2, 3, 4, 5, 6]}).to_csv(
        path, index=False
    )
    ex = WorkflowExecutor(
        data_path=str(path),
        config={
            "recipes": [{"name": "r1", "formula": "y ~ x", "steps": []}],
            "models": [{"model_type": "linear_reg", "engine": "sklearn", "params": {}}],
            "column_roles": {"target": "y"},
            "split": {"method": "initial_split", "prop": 0.7},
        },
        results_dir=tmp_path / "out",
        cancel_check=lambda: True,
    )
    with pytest.raises(WorkflowCancelled, match="cancelled"):
        ex.execute()
