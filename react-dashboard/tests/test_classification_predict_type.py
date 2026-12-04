"""Classification-only models must complete through the executor's standard fit path.

The standard branch used to call ``wf_fit.predict(test_data)`` (default
``type="numeric"``), which class/prob-only engines reject, so the run ended
``completed_with_errors``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _frame(n: int = 200, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cls = np.where(x1 + 0.5 * x2 + rng.normal(0, 0.4, n) > 0, "hi", "lo")
    return pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "cls": cls}
    )


def _run(tmp_path, model):
    path = tmp_path / "d.csv"
    _frame().to_csv(path, index=False)
    config = {
        "column_roles": {"target": "cls", "date": "date", "predictors": ["x1", "x2"]},
        "split_config": {"prop": 0.8},
        "recipes": [{"name": "formula", "formula": "cls ~ x1 + x2", "steps": []}],
        "models": [{"name": "m", "mode": "classification", **model}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "accuracy", "all": ["accuracy"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
        "mode": "classification",
    }
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path).execute()


MODELS = [
    pytest.param(
        {"model_type": "logistic_reg", "engine": "sklearn", "params": {}}, id="logistic_reg"
    ),
    pytest.param(
        {"model_type": "naive_bayes", "engine": "sklearn", "params": {}}, id="naive_bayes"
    ),
    pytest.param(
        {"model_type": "discrim_linear", "engine": "sklearn", "params": {}}, id="discrim_linear"
    ),
    pytest.param(
        {"model_type": "discrim_quad", "engine": "sklearn", "params": {}}, id="discrim_quad"
    ),
    pytest.param(
        {"model_type": "C5_rules", "engine": "c5", "params": {"trees": 3, "min_n": 2}},
        id="C5_rules",
    ),
]


@pytest.mark.parametrize("model", MODELS)
def test_classification_model_completes_with_real_test_predictions(tmp_path, model):
    results = _run(tmp_path, model)
    assert results.get("status") == "completed", results.get("workflow_errors")
    assert not results.get("workflow_errors"), results.get("workflow_errors")
    outputs = pd.DataFrame(results["outputs"])
    test = outputs[outputs["split"] == "test"]
    assert len(test) > 0
    assert set(test["fitted"].astype(str)) <= {"hi", "lo"}
    assert test["fitted"].astype(str).nunique() == 2
    acc = (test["fitted"].astype(str).values == test["actuals"].astype(str).values).mean()
    assert acc > 0.7
    stats = pd.DataFrame(results["stats"])
    rows = stats[(stats.get("metric") == "accuracy") & (stats.get("split") == "test")]
    assert len(rows) == 1 and 0.7 < float(rows["value"].iloc[0]) <= 1.0


def test_regression_still_numeric(tmp_path):
    path = tmp_path / "d.csv"
    df = _frame()
    df["y"] = 2 * df["x1"] + df["x2"]
    df.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "y", "date": "date", "predictors": ["x1", "x2"]},
        "split_config": {"prop": 0.8},
        "recipes": [{"name": "formula", "formula": "y ~ x1 + x2", "steps": []}],
        "models": [{"name": "m", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
        "mode": "regression",
    }
    results = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path).execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    test = pd.DataFrame(results["outputs"]).query("split == 'test'")
    assert np.isfinite(pd.to_numeric(test["fitted"])).all()


def test_probability_columns_need_row_aligned_predictions():
    # The lag-alignment fallback scores evaluate()'s rows; probabilities from a
    # predict frame of another length must not be sliced onto them.
    from services.executor.classification import add_classification_test_columns

    test_out = pd.DataFrame({"actuals": ["a", "b", "a"], "fitted": ["a", "a", "a"]})
    shorter = pd.DataFrame({".pred": ["a", "a"], ".pred_a": [0.9, 0.8], ".pred_b": [0.1, 0.2]})
    add_classification_test_columns(test_out, shorter)
    assert "prob_a" not in test_out.columns
    assert test_out["residuals"].tolist() == [0.0, 1.0, 0.0]

    aligned = pd.DataFrame(
        {".pred": ["a", "a", "a"], ".pred_a": [0.9, 0.6, 0.7], ".pred_b": [0.1, 0.4, 0.3]}
    )
    add_classification_test_columns(test_out, aligned)
    assert test_out["prob_a"].tolist() == [0.9, 0.6, 0.7]

    no_preds = pd.DataFrame({"actuals": ["a"], "fitted": ["b"]})
    add_classification_test_columns(no_preds, None)
    assert no_preds["residuals"].tolist() == [1.0]
