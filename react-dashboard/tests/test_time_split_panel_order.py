"""A time split on a panel stored series by series runs and cuts at one date.

Before the fix the executor passed the file in its own order to
``initial_time_split``, which refuses a date column that is not ascending, so
every time-split run on a panel stored country by country (the bundled
european_gas_demand, commodity_futures and gdist_fvm_vintage examples, and any
as-of snapshot of a panel) failed with "Date column 'date' is not sorted". On a
date-sorted panel the 80/20 cut fell at row n*prop, so one date had some
series in training and the rest in testing. Real frames, the real executor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

GROUPS = ("algeria", "denmark", "germany")


def _panel(n_dates: int = 50, by_series: bool = True) -> pd.DataFrame:
    """Three series on monthly dates, stored series by series (dates unsorted)."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2015-01-01", periods=n_dates, freq="MS")
    frames = []
    for level, group in enumerate(GROUPS):
        x1 = rng.normal(size=n_dates)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "country": group,
                    "x1": x1,
                    "y": 10.0 * level + 2.0 * x1 + rng.normal(scale=0.3, size=n_dates),
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    if not by_series:
        panel = panel.sort_values(["date", "country"], kind="mergesort").reset_index(drop=True)
    return panel


def _config(fit_mode: str, **extra) -> dict:
    config = {
        "column_roles": {
            "target": "y",
            "date": "date",
            "group": "country",
            "predictors": ["x1"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "y ~ x1", "steps": []}],
        "models": [{"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode, "min_group_size": 10},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
    }
    config.update(extra)
    return config


def _run(tmp_path: Path, frame: pd.DataFrame, config: dict) -> dict:
    path = tmp_path / "panel.csv"
    frame.to_csv(path, index=False)
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    return executor.execute()


def _split_dates(result: dict) -> pd.DataFrame:
    outputs = pd.DataFrame(result["outputs"])
    outputs = outputs[outputs["split"].isin(["train", "test"])]
    outputs["date"] = pd.to_datetime(outputs["date"])
    return outputs


@pytest.mark.parametrize("fit_mode", ["nested", "global"])
def test_panel_stored_series_by_series_splits_in_time(tmp_path, fit_mode):
    result = _run(tmp_path, _panel(), _config(fit_mode))
    assert result["status"] == "completed", result.get("workflow_errors")

    outputs = _split_dates(result)
    last_train = outputs[outputs["split"] == "train"].groupby("group")["date"].max()
    first_test = outputs[outputs["split"] == "test"].groupby("group")["date"].min()
    assert set(last_train.index) == set(GROUPS)
    # Every series is cut at the same date and no date is on both sides.
    assert last_train.nunique() == 1
    assert first_test.nunique() == 1
    assert last_train.iloc[0] < first_test.iloc[0]


def test_date_sorted_panel_cut_does_not_straddle_a_date(tmp_path):
    # 50 dates x 3 series = 150 rows, three rows per date. prop 0.81 gives
    # int(121.5) = 121, the second row of the 41st date (rows 120-122).
    config = _config("nested", split_config={"type": "initial_time_split", "prop": 0.81})
    result = _run(tmp_path, _panel(by_series=False), config)
    assert result["status"] == "completed", result.get("workflow_errors")

    outputs = _split_dates(result)
    train_dates = set(outputs.loc[outputs["split"] == "train", "date"])
    test_dates = set(outputs.loc[outputs["split"] == "test", "date"])
    assert not train_dates & test_dates
    per_group = outputs[outputs["split"] == "train"].groupby("group")["date"].max()
    assert per_group.nunique() == 1


def test_as_of_snapshot_of_a_panel_ordered_by_vintage_runs(tmp_path):
    base = _panel()
    vintages = []
    for vintage, shift in (("2019-01-31", 0.0), ("2019-06-30", 0.5)):
        copy = base.copy()
        copy["vintage"] = pd.Timestamp(vintage)
        copy["y"] = copy["y"] + shift
        vintages.append(copy)
    # Stored the way the bundled vintage example is: ordered by vintage.
    frame = pd.concat(vintages, ignore_index=True)
    as_of = {"vintage_column": "vintage", "as_of_date": "2019-12-31", "selection": "latest"}
    result = _run(tmp_path, frame, _config("nested", as_of=as_of))
    assert result["status"] == "completed", result.get("workflow_errors")

    outputs = _split_dates(result)
    last_train = outputs[outputs["split"] == "train"].groupby("group")["date"].max()
    assert last_train.nunique() == 1


def test_walk_forward_cv_on_a_panel_stored_series_by_series(tmp_path):
    path = tmp_path / "panel.csv"
    _panel().to_csv(path, index=False)
    for cv_type in ("time_series_cv", "sliding_window", "initial_time_split"):
        config = _config(
            "standard",
            cv={"enabled": True, "type": cv_type, "initial": 60, "assess": 15, "prop": 0.8},
        )
        executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
        executor.data = pd.read_csv(path, parse_dates=["date"])
        splits = executor._create_cv_splits()
        assert splits is not None, cv_type
