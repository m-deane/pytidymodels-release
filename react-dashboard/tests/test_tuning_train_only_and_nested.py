"""Tuned runs: folds hold training rows only, and nested runs fit the tuned values.

Two defects found by the 2026-12 dashboard review, both through the real
``WorkflowExecutor.execute()`` with real data and no mocks:

* The tuning folds were cut from the whole file, so the held-out test rows took
  part in choosing the hyperparameters whose test score the run then reports.
* A per-group (nested) run tuned its parameters, showed the selected values, and
  fitted every group's model with library defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from py_workflowsets import WorkflowSet  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _config(fit_mode: str, cv: dict, model: dict, group: bool) -> dict:
    roles = {"target": "y", "date": "date", "predictors": ["x1", "x2"]}
    if group:
        roles["group"] = "grp"
    return {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "y ~ x1 + x2", "steps": []}],
        "models": [model],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode},
        "tuning": {"method": "tune_grid", "grid_levels": 2},
        "cv": cv,
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
    }


def _series(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    frame["y"] = np.sin(2 * frame.x1) + frame.x2**2 + rng.normal(scale=0.3, size=n)
    return frame


FOREST = {
    "name": "rf",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 20, "min_n": {"type": "tune", "range": [2, 40]}},
}
TREE = {
    "name": "tree",
    "model_type": "decision_tree",
    "engine": "sklearn",
    "params": {"tree_depth": {"type": "tune", "range": [1, 2]}},
}


@pytest.mark.parametrize(
    "cv",
    [
        {"type": "vfold_cv", "v": 3},
        {"type": "time_series_cv", "initial": 80, "assess": 20, "skip": 20},
    ],
    ids=["vfold", "time_series"],
)
def test_tuning_folds_hold_no_test_rows(tmp_path, monkeypatch, cv):
    data = _series(200, seed=1)
    path = tmp_path / "d.csv"
    data.to_csv(path, index=False)
    test_start = data["date"].iloc[160]

    seen = []
    real = WorkflowSet.tune_grid

    def recording(self, resamples, *args, **kwargs):
        seen.append(resamples)
        return real(self, resamples, *args, **kwargs)

    # Pass-through: records the folds the executor hands the real tuner.
    monkeypatch.setattr(WorkflowSet, "tune_grid", recording)

    executor = WorkflowExecutor(
        data_path=str(path),
        config=_config("standard", cv, FOREST, group=False),
        results_dir=tmp_path,
    )
    result = executor.execute()

    assert len(seen) == 1
    folds = list(seen[0])
    assert folds
    for fold in folds:
        for part in (fold.training(), fold.testing()):
            assert len(part) > 0
            assert pd.to_datetime(part["date"]).max() < test_start

    # The run still reports a held-out score on the 40 test rows.
    test_rows = [r for r in result["outputs"] if r.get("split") == "test"]
    assert len(test_rows) == 40


def test_test_rows_cannot_change_the_selected_hyperparameter(tmp_path):
    base = _series(200, seed=2)
    other = base.copy()
    rng = np.random.default_rng(99)
    other.loc[160:, "y"] = rng.normal(scale=25.0, size=40)
    pd.testing.assert_frame_equal(base.iloc[:160], other.iloc[:160])

    chosen = []
    for name, frame in (("a", base), ("b", other)):
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        executor = WorkflowExecutor(
            data_path=str(path),
            config=_config("standard", {"type": "vfold_cv", "v": 3}, FOREST, group=False),
            results_dir=tmp_path,
        )
        result = executor.execute()
        chosen.append(result["tune_landscape"]["best_params"])

    assert chosen[0] == chosen[1]


def test_folds_that_cannot_be_built_from_training_rows_are_reported(tmp_path):
    data = _series(200, seed=3)
    path = tmp_path / "d.csv"
    data.to_csv(path, index=False)
    # 170 initial rows fit the 200-row file but not the 160 training rows.
    cv = {"type": "time_series_cv", "initial": 170, "assess": 20}
    executor = WorkflowExecutor(
        data_path=str(path),
        config=_config("standard", cv, FOREST, group=False),
        results_dir=tmp_path,
    )
    result = executor.execute()

    errors = [e["error"] for e in result.get("workflow_errors") or []]
    assert any("Tuning was skipped" in e and "160 training rows" in e for e in errors), errors
    assert not result.get("tune_landscape")
    assert [r for r in result["outputs"] if r.get("split") == "test"]


def _panel(n: int) -> pd.DataFrame:
    frames = []
    for i, name in enumerate(("A", "B")):
        frame = _series(n, seed=10 + i)
        frame["grp"] = name
        frames.append(frame)
    return pd.concat(frames).sort_values(["date", "grp"], kind="mergesort").reset_index(drop=True)


def test_nested_run_fits_every_group_with_the_tuned_value(tmp_path):
    path = tmp_path / "panel.csv"
    _panel(200).to_csv(path, index=False)
    executor = WorkflowExecutor(
        data_path=str(path),
        config=_config("nested", {"type": "vfold_cv", "v": 3}, TREE, group=True),
        results_dir=tmp_path,
    )
    result = executor.execute()

    best = result["tune_landscape"]["best_params"]
    assert best == {"tree_depth": 2}

    group_keys = [k for k in executor._fitted_workflows if "__" in k]
    assert sorted(k.rsplit("__", 1)[1] for k in group_keys) == ["A", "B"]
    for key, fitted in executor._fitted_workflows.items():
        model_fit = fitted.fit
        assert model_fit.spec.args.get("tree_depth") == 2, key
        assert model_fit.fit_data["model"].get_depth() <= 2, key

    # The stored NestedWorkflowFit (residuals, reconcile, nested forecast) is the tuned one.
    for nested in executor._nested_fits.values():
        for fitted in nested.group_fits.values():
            assert fitted.fit.fit_data["model"].get_depth() <= 2

    # A depth-2 tree cannot reach a training RMSE of 0, which the default tree did.
    train_rmse = [
        r["value"]
        for r in result["stats"]
        if r.get("metric") == "rmse" and r.get("split") == "train" and r.get("group")
    ]
    assert len(train_rmse) == 2
    assert all(v > 0.05 for v in train_rmse)

    warnings_text = " ".join(result["metadata"].get("warnings") or [])
    assert "pooled across all groups" in warnings_text
