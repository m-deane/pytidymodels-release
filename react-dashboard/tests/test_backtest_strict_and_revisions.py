"""Backtest run on an as-of vintage table: strict future predictors and revisions.

Data: ``_md/__data/generate_gdist_fvm_synthetic.py`` (GOE_NW, monthly means)
turned into a two-revision vintage table with an ``as_of_date`` column, then a
linear_reg job fitted on the Data tab's as-of snapshot, as the Compare >
Backtest sub-tab runs it.

- ``future_predictors="unavailable"`` blanks every test predictor that has no
  revision by the forecast date. The run then reports a failure that says why,
  instead of completing with NaN metrics.
- Revision Impact measures the revisions published by the as-of date. The
  snapshot keeps one vintage per date, so it alone shows no revisions.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import execute_workflow_sync  # noqa: E402

GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
TARGET = "target_gasoil_spread_m2m3"
FEATURES = ["brent", "diesel_crack", "crude_inventory_days", "refinery_utilization", "demand_index"]
AS_OF = {"vintage_column": "as_of_date", "as_of_date": "2023-12-31", "selection": "latest"}
FILE_ID = "5b2d7c41-9e3a-4f6b-8c1d-0a7e3f9b2c58"
JOB_ID = "d7e1a3b9-2c4f-4a6e-9b8d-3f5c1e7a9d20"


def _generator_groups() -> list:
    spec = importlib.util.spec_from_file_location("gdist_gen", GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    daily = gen.generate_synthetic_data(
        n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01"
    )
    return sorted(daily["group"].unique())


def _vintage_table(group: str = "GOE_NW") -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("gdist_gen", GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    from py_backtest.vintage_utils import create_vintage_data

    daily = gen.generate_synthetic_data(
        n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01"
    )
    d = daily[daily["group"] == group].copy()
    d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby("date")[FEATURES + [TARGET]].mean().reset_index()
    table = create_vintage_data(
        monthly,
        date_column="date",
        n_revisions=2,
        revision_std=0.02,
        revision_lag="1 month",
        seed=42,
    )
    table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted_job(tmp_path_factory):
    upload_dir = tmp_path_factory.mktemp("uploads")
    results_dir = tmp_path_factory.mktemp("results")
    table = _vintage_table()
    data_path = upload_dir / f"{FILE_ID}.csv"
    table.to_csv(data_path, index=False)
    config = {
        "column_roles": {"target": TARGET, "date": "date", "predictors": FEATURES},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": f"{TARGET} ~ {' + '.join(FEATURES)}", "steps": []}],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        "as_of": AS_OF,
    }
    execute_workflow_sync(str(data_path), config, results_dir, JOB_ID)
    return upload_dir, results_dir, table


@pytest.fixture
def routes(fitted_job, monkeypatch):
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings

    upload_dir, results_dir, _ = fitted_job
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    data_routes._data_cache.pop(FILE_ID, None)
    return backtest_routes


def _request(future_predictors: str):
    from api.routes.backtest import BacktestRunRequest

    return BacktestRunRequest(
        data_file_id=FILE_ID,
        workflow_id=JOB_ID,
        vintage_cv={
            "vintage_col": "as_of_date",
            "date_col": "date",
            "initial": "12 months",
            "assess": "12 months",
            "skip": "0 months",
            "vintage_selection": "latest",
            "slice_limit": 5,
            "future_predictors": future_predictors,
        },
        as_of=AS_OF,
    )


def test_strict_future_predictors_fail_with_the_reason(routes):
    from fastapi import HTTPException

    run = asyncio.run(routes.run_backtest(_request("unavailable")))
    assert run.status == "failed"
    assert "Every backtest fold failed" in run.error
    assert "left blank (strict)" in run.error
    assert "Last known value" in run.error
    assert "First error:" in run.error

    with pytest.raises(HTTPException) as info:
        asyncio.run(routes.get_backtest_results(run.backtest_id))
    assert info.value.status_code == 400
    assert "left blank (strict)" in info.value.detail


def test_revision_impact_measures_revisions_published_by_the_as_of_date(routes):
    run = asyncio.run(routes.run_backtest(_request("persistence")))
    assert run.status == "completed", run.error

    metrics = asyncio.run(routes.get_backtest_results(run.backtest_id))
    assert math.isfinite(metrics.average_metrics["rmse"])

    viz = asyncio.run(routes.get_backtest_visualization(run.backtest_id, "revision_impact"))
    by_feature = {row["feature"]: row for row in viz.data}
    assert set(FEATURES) <= set(by_feature), sorted(by_feature)
    assert all(by_feature[f]["n_observations"] > 0 for f in FEATURES)
    assert any(by_feature[f]["revision_magnitude"] > 0 for f in FEATURES), by_feature


def test_folds_train_on_every_vintage_published_by_their_forecast_date(
    routes, fitted_job, monkeypatch
):
    """Each fold trains on what was published by its own vintage date.

    The uploaded table gives every month two releases: the first one month
    after the month, the revision two months after. The Data tab's snapshot
    (as of 2023-12-31) keeps the revision only, which for the latest month of
    a fold is published after the fold's forecast date. The fold whose vintage
    date is 2020-12-01 must therefore still see November 2020 (first release,
    published 2020-12-01) and nothing published later.
    """
    # py_backtest also exports a function named vintage_cv, so import the module by path.
    vintage_cv_mod = importlib.import_module("py_backtest.vintage_cv")

    _, _, table = fitted_job
    seen = {}

    class RecordingVintageCV(vintage_cv_mod.VintageCV):
        def __init__(self, data, *args, **kwargs):
            super().__init__(data, *args, **kwargs)
            seen["data"] = data
            seen["splits"] = self.splits

    monkeypatch.setattr(vintage_cv_mod, "VintageCV", RecordingVintageCV)
    run = asyncio.run(routes.run_backtest(_request("persistence")))
    assert run.status == "completed", run.error

    cutoff = pd.Timestamp(AS_OF["as_of_date"])
    uploaded = table.copy()
    uploaded["as_of_date"] = pd.to_datetime(uploaded["as_of_date"])
    uploaded["date"] = pd.to_datetime(uploaded["date"])

    # The folds are built from every vintage published by the as-of date, not
    # from the one-vintage-per-date snapshot, and from nothing published later.
    passed = seen["data"]
    assert pd.to_datetime(passed["as_of_date"]).max() <= cutoff
    assert len(passed) == int((uploaded["as_of_date"] <= cutoff).sum())
    assert passed.groupby("date")["as_of_date"].nunique().max() == 2

    by_vintage = {split.split.vintage_date: split for split in seen["splits"]}
    fold = by_vintage[pd.Timestamp("2020-12-01")]
    train = fold.training()
    train_dates = pd.to_datetime(train["date"])
    assert train_dates.max() == pd.Timestamp("2020-11-01")
    assert train_dates.nunique() == 11

    # Every fold's training rows are exactly the latest release of each date
    # published on or before the fold's vintage date.
    for vintage_date, split in by_vintage.items():
        window = uploaded[
            (uploaded["date"] >= split.split.training_start)
            & (uploaded["date"] <= split.split.training_end)
            & (uploaded["as_of_date"] <= vintage_date)
        ]
        expected = (
            window.sort_values(["date", "as_of_date"])
            .groupby("date", as_index=False)
            .last()
            .drop(columns=["as_of_date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        got = split.training().sort_values("date").reset_index(drop=True)
        got["date"] = pd.to_datetime(got["date"])
        pd.testing.assert_frame_equal(
            got[expected.columns], expected, check_dtype=False, check_exact=False
        )
        assert (pd.to_datetime(got["date"]) <= vintage_date).all()


def test_published_by_as_of_keeps_every_vintage_up_to_the_cutoff(fitted_job):
    from api.routes.backtest import _published_by_as_of

    _, _, table = fitted_job
    published = _published_by_as_of(table, AS_OF)
    cutoff = pd.Timestamp(AS_OF["as_of_date"])
    vintages = pd.to_datetime(published["as_of_date"])
    assert (vintages <= cutoff).all()
    assert len(published) == int((pd.to_datetime(table["as_of_date"]) <= cutoff).sum())
    # More than one vintage of a date survives, unlike the as-of snapshot.
    assert published.groupby("date")["as_of_date"].nunique().max() > 1
    assert _published_by_as_of(table, None) is table


def test_a_table_with_several_series_is_refused_with_the_remedy(routes, fitted_job):
    """Two series in one vintage table: a 422 that says what to upload.

    The backtest request has no series column, so two rows with the same
    observation date and vintage cannot be kept apart. With an as-of date the
    route used to keep one row per date from whichever series sorted last and
    report a completed backtest for it.
    """
    from api.routes.backtest import BacktestRunRequest
    from fastapi import HTTPException

    upload_dir, _, _ = fitted_job
    second = sorted(set(_generator_groups()) - {"GOE_NW"})[0]
    both = pd.concat([_vintage_table("GOE_NW"), _vintage_table(second)], ignore_index=True)
    assert both.groupby(["date", "as_of_date"]).size().max() == 2
    file_id = "8c1f4e2a-6b7d-4f3a-9e5c-2d0b7a4c6e19"
    both.to_csv(upload_dir / f"{file_id}.csv", index=False)

    for as_of in (AS_OF, None):
        request = BacktestRunRequest(
            **{**_request("persistence").model_dump(), "data_file_id": file_id, "as_of": as_of}
        )
        with pytest.raises(HTTPException) as refused:
            asyncio.run(routes.run_backtest(request))
        assert refused.value.status_code == 422, refused.value.detail
        assert "several series" in refused.value.detail
        assert "'date'" in refused.value.detail and "'as_of_date'" in refused.value.detail

    # The single-series table of the same data still runs.
    run = asyncio.run(routes.run_backtest(_request("persistence")))
    assert run.status == "completed", run.error


def test_series_check_costs_the_rows_not_the_category_levels(monkeypatch):
    """Categorical key columns (a Parquet upload) with many unused levels.

    Grouping two categorical columns with ``observed=False``, the pandas 2
    default, builds one group for every pair of levels whether or not a row
    has it: 4,000 levels each is 16 million groups here, and a larger file
    exhausts memory. The check must cost the rows it is given.
    """
    import tracemalloc

    from api.routes.backtest import _refuse_several_series
    from fastapi import HTTPException

    grouped = pd.DataFrame.groupby

    def pandas_2_groupby(self, *args, **kwargs):
        kwargs.setdefault("observed", False)
        return grouped(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "groupby", pandas_2_groupby)

    levels = [f"2020-{i:07d}" for i in range(4_000)]
    one_series = pd.DataFrame(
        {
            "date": pd.Categorical(levels[:4], categories=levels),
            "as_of_date": pd.Categorical(levels[:4], categories=levels),
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    tracemalloc.start()
    try:
        _refuse_several_series(one_series, "date", "as_of_date")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20_000_000, f"the check allocated {peak / 1e6:.0f} MB for 4 rows"

    two_series = pd.concat([one_series, one_series], ignore_index=True)
    with pytest.raises(HTTPException) as refused:
        _refuse_several_series(two_series, "date", "as_of_date")
    assert refused.value.status_code == 422
    assert "(4 such pairs)" in refused.value.detail

    # Rows with a missing date or vintage are not a second series.
    gaps = pd.DataFrame({"date": [None, None], "as_of_date": [None, None], "y": [1.0, 2.0]})
    _refuse_several_series(gaps, "date", "as_of_date")
