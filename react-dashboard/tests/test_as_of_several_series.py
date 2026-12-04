"""An as-of snapshot of a panel with no group column is refused, not collapsed.

Before the fix ``apply_as_of`` kept one row per observation date, so a file
holding several series lost all but one of them and the run fitted the
survivor with no warning. Real frames and the real executor, no mocks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from services.as_of import apply_as_of  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

AS_OF = {"vintage_column": "vintage", "as_of_date": "2024-06-30", "selection": "latest"}


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    frames = []
    for region, level in (("north", 100.0), ("south", 1000.0)):
        for vintage in ("2024-01-31", "2024-06-30"):
            x1 = rng.normal(size=len(dates))
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "vintage": pd.Timestamp(vintage),
                        "region": region,
                        "x1": x1,
                        "y": level + 2 * x1 + rng.normal(scale=0.5, size=len(dates)),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_latest_snapshot_without_group_refuses_several_series():
    with pytest.raises(ValueError, match="holds several series") as excinfo:
        apply_as_of(_panel(), AS_OF, date_column="date")
    assert "Set the group column" in str(excinfo.value)


def test_latest_snapshot_with_group_keeps_every_series():
    filtered, meta = apply_as_of(_panel(), AS_OF, date_column="date", group_column="region")
    assert len(filtered) == 240
    assert sorted(filtered["region"].unique()) == ["north", "south"]
    assert set(filtered["vintage"].dt.strftime("%Y-%m-%d")) == {"2024-06-30"}
    assert meta["rows_after"] == 240


def test_single_series_snapshot_is_unchanged():
    one = _panel().query("region == 'north'").reset_index(drop=True)
    filtered, _meta = apply_as_of(one, AS_OF, date_column="date")
    assert len(filtered) == 120
    assert set(filtered["vintage"].dt.strftime("%Y-%m-%d")) == {"2024-06-30"}


def test_series_published_only_after_the_as_of_date_do_not_trigger_the_refusal():
    frame = _panel()
    # Two series share dates only in the later vintage; at the earlier as-of one remains.
    frame = frame[(frame["region"] == "north") | (frame["vintage"] == pd.Timestamp("2024-06-30"))]
    early = {**AS_OF, "as_of_date": "2024-03-01"}
    filtered, _meta = apply_as_of(frame, early, date_column="date")
    assert len(filtered) == 120
    assert set(filtered["region"]) == {"north"}


def test_exact_selection_is_not_refused():
    exact = {**AS_OF, "selection": "exact"}
    filtered, _meta = apply_as_of(_panel(), exact, date_column="date")
    assert len(filtered) == 240


def test_workflow_run_on_a_panel_with_no_group_role_fails_with_the_reason(tmp_path):
    path = tmp_path / "panel.csv"
    _panel().to_csv(path, index=False)
    config = {
        "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "region"]},
        "as_of": AS_OF,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "y ~ x1 + region", "steps": []}],
        "models": [{"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
    }
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(ValueError, match="holds several series"):
        executor.execute()
