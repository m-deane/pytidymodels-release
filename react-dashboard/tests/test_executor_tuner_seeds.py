"""The executor hands the run's random_seed to every randomised tuner.

``dispatch_fit_and_tune`` resolves ``execution.random_seed`` (default 42).
Racing got it as ``seed=`` first; random search, Bayesian, simulated
annealing and genetic tuning now get it too, so a run with the same config
draws the same candidates each time. Each tuner is replaced by a recorder
here, so the test checks the call, not the search.
"""

import contextlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_workflowsets import WorkflowSet  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

TUNERS = [
    "tune_random",
    "tune_bayes",
    "tune_sim_anneal",
    "tune_genetic",
    "tune_race_anova",
    "tune_race_win_loss",
]


def _config(method: str, seed=None) -> dict:
    execution = {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False}
    if seed is not None:
        execution["random_seed"] = seed
    return {
        "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "x2"]},
        "split_config": {"prop": 0.8},
        "recipes": [{"name": "formula", "formula": "y ~ x1 + x2", "steps": []}],
        "models": [
            {
                "name": "rf",
                "model_type": "rand_forest",
                "engine": "sklearn",
                "params": {"min_n": {"type": "tune", "range": [2, 10]}, "trees": 10},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": method, "size": 3, "race_burn_in": 2},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": execution,
    }


@pytest.fixture
def data_path(tmp_path):
    rng = np.random.default_rng(1)
    n = 60
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    frame["y"] = 2 * frame["x1"] - frame["x2"] + rng.normal(scale=0.1, size=n)
    path = tmp_path / "d.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("method", TUNERS)
@pytest.mark.parametrize("seed", [None, 7])
def test_tuner_gets_the_run_seed(method, seed, data_path, tmp_path, monkeypatch):
    calls = []

    def recorder(self, *args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(results=[])

    monkeypatch.setattr(WorkflowSet, method, recorder)
    executor = WorkflowExecutor(
        data_path=str(data_path), config=_config(method, seed), results_dir=tmp_path
    )
    with contextlib.redirect_stdout(io.StringIO()):
        executor.execute()

    assert calls, f"{method} was not called"
    assert calls[0].get("seed") == (42 if seed is None else seed)
