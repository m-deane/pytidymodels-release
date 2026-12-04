"""fit_global_resamples must thread each group's training series to
train-requiring metrics (mase, rmsse) instead of skipping them."""

import warnings

import pytest
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, mase, metric_set, rmse, rmsse

from .test_fit_nested_resamples import create_panel_data


@pytest.mark.parametrize("scaled", [mase, rmsse], ids=["mase", "rmsse"])
def test_global_resamples_compute_scaled_metrics(scaled):
    data = create_panel_data()
    wf_set = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()])
    cv_by_group = {
        c: time_series_cv(
            data[data["country"] == c], date_column="date", initial="60 days", assess="20 days"
        )
        for c in ["USA", "Germany", "Japan"]
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = wf_set.fit_global_resamples(
            data=data,
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse, mae, scaled),
        )
    name = scaled.__name__
    metrics = results.collect_metrics(by_group=True)
    rows = metrics[metrics["metric"] == name]
    assert set(rows["group"].unique()) == {"USA", "Germany", "Japan"}, metrics["metric"].unique()
    assert rows["mean"].notna().all()
    assert not any("require a training series" in str(w.message) for w in caught)
