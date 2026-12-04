"""rmsse (and mase) as the primary tuning metric.

``WorkflowExecutor._create_metrics`` used to drop every train-requiring metric
(rmsse, mase) because it never declared a training series, although py_tune
threads the fold's training outcome into the metric set. A real tune_grid run
using the executor's metric set must now compute them, and ``select_best``
must work on them.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip.models.linear_reg import linear_reg  # noqa: E402
from py_rsample import vfold_cv  # noqa: E402
from py_tune import tune, tune_grid  # noqa: E402
from py_workflows import Workflow  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _frame(n=60):
    rng = np.random.RandomState(0)
    return pd.DataFrame({"x1": rng.randn(n), "y": rng.randn(n) + 3})


def _executor(tmp_path, primary, all_metrics):
    df = _frame()
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "y", "predictors": ["x1"]},
        "metrics": {"primary": primary, "all": all_metrics},
    }
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


def _tune(metrics):
    df = _frame()
    wf = (
        Workflow()
        .add_formula("y ~ x1")
        .add_model(linear_reg(penalty=tune(), mixture=0.5).set_engine("sklearn"))
    )
    cv = vfold_cv(df, v=3, seed=1)
    grid = pd.DataFrame({"penalty": [0.01, 0.1]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tune_grid(workflow=wf, resamples=cv, grid=grid, metrics=metrics)


def test_rsq_primary_is_canonical_and_select_best_uses_r_squared(tmp_path):
    """The dashboard posts primary='rsq'. Finalization must select on r_squared."""
    ex = _executor(tmp_path, "rsq", ["rmse", "mae", "rsq", "smape"])
    assert ex._resolve_primary_metric(ex.config["metrics"]) == "r_squared"
    res = _tune(ex._create_metrics())
    names = set(res.metrics["metric"])
    assert "r_squared" in names
    assert res.select_best("r_squared")
    with pytest.raises(ValueError, match="rsq"):
        res.select_best("rsq")


def test_omitted_scaled_primary_is_still_computed(tmp_path):
    ex = _executor(tmp_path, "mase", ["rmse", "mae", "rsq", "smape"])
    assert ex._resolve_primary_metric(ex.config["metrics"]) == "mase"
    res = _tune(ex._create_metrics())
    assert "mase" in set(res.metrics["metric"])
    assert res.select_best("mase")


@pytest.mark.parametrize("metric", ["rmsse", "mase"])
def test_scaled_primary_metric_is_computed_in_tuning(tmp_path, metric):
    ex = _executor(tmp_path, metric, [metric])
    res = _tune(ex._create_metrics())
    assert metric in set(res.metrics["metric"])
    assert res.select_best(metric) is not None
    vals = res.metrics.loc[res.metrics["metric"] == metric, "value"]
    assert len(vals) > 0 and np.isfinite(vals).all()
