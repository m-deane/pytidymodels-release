"""Classification through tuning, resampling, auto_ml and the MCP tuning tool.

Library review item 1: ``_predict_fold`` called ``predict()`` with the numeric
default, so every classifier except ``logistic_reg`` failed on every fold
("supports type='class' or 'prob', got 'numeric'"), ``logistic_reg`` scored
accuracy 0.0 (a probability compared with a label), the default metrics were
always rmse/mae/r_squared, and ``auto_ml(mode="classification")`` produced no
results. All fits here are real; nothing is mocked.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import logistic_reg, rand_forest
from py_rsample import vfold_cv
from py_tune import fit_resamples, tune, tune_grid
from py_workflows import workflow
from py_yardstick import accuracy, metric_set, precision, roc_auc


def _two_class_df(n=150, seed=0, labels=("no", "yes")):
    """Two well-separated string classes on x1 + x2."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = np.where(x1 + x2 > 0, labels[1], labels[0])
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _means(results):
    """{metric: mean} from a TuneResults' per-fold metric rows."""
    m = results.metrics
    return m.groupby("metric")["value"].mean().to_dict()


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_tune_grid_rand_forest_classification_scores_every_fold():
    df = _two_class_df()
    folds = vfold_cv(df, v=3, seed=1)
    wf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(rand_forest(trees=tune()).set_mode("classification"))
    )
    res = tune_grid(wf, folds, grid=pd.DataFrame({"trees": [10, 30]}))

    # Default metric set follows the mode: accuracy first, then roc_auc, log_loss.
    assert list(dict.fromkeys(res.metrics["metric"])) == ["accuracy", "roc_auc", "log_loss"]
    assert len(res.metrics) == 2 * 3 * 3  # configs x folds x metrics
    means = _means(res)
    assert means["accuracy"] > 0.8
    assert means["roc_auc"] > 0.85
    assert np.isfinite(means["log_loss"])

    best = res.select_best("accuracy")
    assert best["trees"] in (10, 30)


def test_fit_resamples_logistic_reg_accuracy_is_real():
    df = _two_class_df()
    folds = vfold_cv(df, v=3, seed=2)
    wf = workflow().add_formula("y ~ x1 + x2").add_model(logistic_reg())

    res = fit_resamples(wf, folds, metrics=metric_set(accuracy))
    fold_acc = res.metrics.loc[res.metrics["metric"] == "accuracy", "value"]
    assert len(fold_acc) == 3
    # Separable data: was 0.0 on every fold (probability compared with a label).
    assert (fold_acc > 0.5).all()
    assert fold_acc.mean() > 0.9


def test_fit_resamples_default_metrics_and_saved_predictions_for_classifier():
    df = _two_class_df(seed=3)
    folds = vfold_cv(df, v=3, seed=3)
    wf = workflow().add_formula("y ~ x1 + x2").add_model(logistic_reg())

    res = fit_resamples(wf, folds, control={"save_pred": True})
    means = _means(res)
    assert set(means) == {"accuracy", "roc_auc", "log_loss"}
    assert means["accuracy"] > 0.9
    assert means["roc_auc"] > 0.95

    preds = res.predictions
    assert {".pred", ".pred_class", ".pred_no", ".pred_yes"} <= set(preds.columns)
    assert set(preds[".pred_class"].unique()) <= {"no", "yes"}
    assert np.allclose(preds[".pred_no"] + preds[".pred_yes"], 1.0)


def test_binary_event_level_is_consistent_across_class_and_prob_metrics():
    """Precision (class metric) and roc_auc (prob metric) score the same event."""
    df = _two_class_df(seed=4)
    folds = vfold_cv(df, v=3, seed=4)
    wf = workflow().add_formula("y ~ x1 + x2").add_model(logistic_reg())
    res = fit_resamples(wf, folds, metrics=metric_set(precision, roc_auc))
    means = _means(res)
    # String labels used to give precision NaN (positive_class=1 absent).
    assert means["precision"] > 0.8
    assert means["roc_auc"] > 0.95


def test_regression_default_metrics_unchanged():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"x1": rng.normal(size=90), "x2": rng.normal(size=90)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.1, size=90)
    folds = vfold_cv(df, v=3, seed=5)
    from py_parsnip import linear_reg

    res = fit_resamples(workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()), folds)
    assert list(dict.fromkeys(res.metrics["metric"])) == ["rmse", "mae", "r_squared"]
    assert _means(res)["r_squared"] > 0.95


def test_auto_ml_classification_produces_results():
    from py_workflowsets import auto_ml

    df = _two_class_df(n=120, seed=6)
    res = auto_ml(
        df,
        "y",
        mode="classification",
        preset="interpretable",
        cv=vfold_cv(df, v=3, seed=6),
        n_jobs=1,
        verbose=False,
    )
    # linear_reg/ridge/lasso become logistic_reg, gen_additive_mod (no
    # classification mode) is left out; nothing stays in regression mode.
    specs = {wf.spec.model_type for wf in res.workflow_set.workflows.values()}
    assert "linear_reg" not in specs and "logistic_reg" in specs
    assert "gen_additive_mod" not in specs
    assert all(wf.spec.mode == "classification" for wf in res.workflow_set.workflows.values())

    board = res.leaderboard()
    assert len(board) > 0
    acc_cols = [c for c in board.columns if "accuracy" in c and "std" not in c]
    assert acc_cols, board.columns.tolist()
    assert board[acc_cols[0]].max() > 0.8

    preds = res.predict(df.head(5))
    assert len(preds) == 5


def test_auto_ml_classification_rejects_time_series_preset():
    from py_workflowsets import auto_ml

    df = _two_class_df(n=60, seed=7)
    with pytest.raises(ValueError, match="time_series"):
        auto_ml(df, "y", mode="classification", preset="time_series", verbose=False)


def test_mcp_held_out_accuracy_is_real():
    pytest.importorskip("fastmcp")
    from py_mcp.tools.tuning import _held_out_test_section

    df = _two_class_df(n=160, seed=8)
    train_df, test_df = df.iloc[:120], df.iloc[120:]
    wf = workflow().add_formula("y ~ x1 + x2").add_model(logistic_reg(penalty=tune()))
    lines = _held_out_test_section(
        wf,
        {"penalty": 0.1},
        None,
        train_df,
        test_df,
        "y ~ x1 + x2",
        "accuracy",
        metric_set(accuracy),
    )
    line = next(l for l in lines if "Held-out test accuracy" in l)
    assert "unavailable" not in line, line
    value = float(line.rsplit(":", 1)[1].strip().strip("*"))
    # Was "Held-out test accuracy: 0".
    assert value > 0.8
