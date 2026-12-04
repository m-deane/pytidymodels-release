"""WorkflowSet racing methods forward ``seed`` so the racing order is reproducible."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import decision_tree
from py_rsample import vfold_cv
from py_tune import RaceControl
from py_workflowsets import WorkflowSet

GRID = pd.DataFrame(
    {"tree_depth": [2, 3, 4, 6, 8], ".config": [f"config_{i:03d}" for i in range(1, 6)]}
)
PARAM_INFO = {"tree_depth": {"range": (2, 8), "type": "int"}}


def _data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    return df


def _wf_set():
    from py_tune import tune

    model = decision_tree(tree_depth=tune()).set_engine("sklearn").set_mode("regression")
    return WorkflowSet.from_cross(["y ~ x1 + x2", "y ~ x1"], [model])


def _run(method, seed):
    folds = vfold_cv(_data(), v=6, seed=11)
    results = getattr(_wf_set(), method)(
        resamples=folds,
        grid=GRID,
        param_info=PARAM_INFO,
        control=RaceControl(burn_in=2),
        n_jobs=1,
        seed=seed,
    )
    metrics = results.collect_metrics()
    return metrics.sort_values(list(metrics.columns[:3])).reset_index(drop=True)


@pytest.mark.parametrize("method", ["tune_race_anova", "tune_race_win_loss"])
def test_same_seed_gives_identical_results(method):
    first = _run(method, seed=5)
    second = _run(method, seed=5)
    assert first["wflow_id"].nunique() == 2
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("method", ["tune_race_anova", "tune_race_win_loss"])
def test_invalid_seed_is_reported_per_workflow(method, capsys):
    results = getattr(_wf_set(), method)(
        resamples=vfold_cv(_data(), v=6, seed=11),
        grid=GRID,
        param_info=PARAM_INFO,
        control=RaceControl(burn_in=2),
        n_jobs=1,
        seed=-1,
    )
    assert "seed must be a non-negative int or None, got -1" in capsys.readouterr().out
    assert len(results.errors) == 2
    assert all("seed must be a non-negative int" in str(msg) for msg in results.errors.values())
