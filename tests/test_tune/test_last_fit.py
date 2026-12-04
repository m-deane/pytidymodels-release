"""R-aligned last_fit() on the named golden splits."""

import warnings

import numpy as np
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import vfold_cv
from py_tune import control_last_fit, finalize_workflow, last_fit, tune
from py_workflows import Workflow, workflow

from .golden_last_fit import (
    GOLDEN_HOLDOUT_LINE,
    GOLDEN_LAG_HISTORY,
    HISTORY_ASSESS_PRED,
    HISTORY_SOURCE_ROWS,
    HOLDOUT_ASSESS_MAE,
    HOLDOUT_ASSESS_PRED,
    HOLDOUT_ASSESS_R2,
    HOLDOUT_ASSESS_RMSE,
    HOLDOUT_ASSESS_TRUTH,
    HOLDOUT_INTERCEPT,
    HOLDOUT_SLOPE,
    HOLDOUT_SOURCE_ROWS,
    golden_holdout_line,
    golden_lag_history,
)


def _line_workflow():
    return workflow().add_formula("y ~ x").add_model(linear_reg())


def _metric(results, name):
    frame = results.collect_metrics()
    return float(frame.loc[frame["metric"] == name, "value"].iloc[0])


def test_golden_holdout_line_assessment_metrics_and_predictions():
    """Assessment predictions follow the analysis-only line, not the training fit."""
    split = golden_holdout_line()
    results = last_fit(_line_workflow(), split)

    assert results.id == "train/test split"
    assert results.analysis_n == 4
    assert results.assessment_n == 2
    assert results.split.split.id == GOLDEN_HOLDOUT_LINE

    preds = results.collect_predictions()
    assert len(preds) == results.assessment_n
    assert preds[".pred"].to_numpy() == pytest.approx(HOLDOUT_ASSESS_PRED)
    assert preds["y"].to_numpy() == pytest.approx(HOLDOUT_ASSESS_TRUTH)
    assert preds[".row"].tolist() == HOLDOUT_SOURCE_ROWS.tolist()
    assert preds["id"].eq("train/test split").all()
    assert preds[".resample"].eq("train/test split").all()
    assert preds[".config"].eq("pre0_mod0_post0").all()

    assert _metric(results, "rmse") == pytest.approx(HOLDOUT_ASSESS_RMSE)
    assert _metric(results, "mae") == pytest.approx(HOLDOUT_ASSESS_MAE)
    assert _metric(results, "r_squared") == pytest.approx(HOLDOUT_ASSESS_R2)
    # Training RMSE on this line is 0. That value would mean the assessment
    # rows were not the ones scored.
    assert _metric(results, "rmse") != pytest.approx(0.0)

    metrics = results.collect_metrics()
    assert metrics[".resample"].eq("train/test split").all()
    assert metrics[".config"].eq("pre0_mod0_post0").all()

    fitted = results.extract_workflow()
    model = fitted.fit.fit_data["model"]
    assert model.coef_[0] == pytest.approx(HOLDOUT_SLOPE)
    assert model.intercept_ == pytest.approx(HOLDOUT_INTERCEPT)
    assert len(fitted._raw_training_data) == results.analysis_n


def test_golden_lag_history_uses_analysis_tail():
    """First assessment lag comes from the last analysis row."""
    split = golden_lag_history()
    data = split.split.data
    rec = recipe("y ~ .", data).step_lag(lags=[1]).step_naomit()
    wf = workflow().add_recipe(rec).add_model(linear_reg())

    results = last_fit(wf, split)
    preds = results.collect_predictions()

    assert results.assessment_n == 2
    assert len(preds) == 2
    assert preds[".pred"].to_numpy() == pytest.approx(HISTORY_ASSESS_PRED)
    assert preds[".row"].tolist() == HISTORY_SOURCE_ROWS.tolist()
    assert preds["y"].to_numpy() == pytest.approx([7.0, 8.0])

    model = results.extract_workflow().fit.fit_data["model"]
    assert model.coef_[0] == pytest.approx(1.0)
    assert model.intercept_ == pytest.approx(1.0)
    assert results.split.split.id == GOLDEN_LAG_HISTORY


def test_last_fit_notes_record_event_and_warnings(monkeypatch):
    split = golden_holdout_line()
    original = Workflow.fit

    def _warn_then_fit(self, data, **kwargs):
        warnings.warn("golden last_fit warning", UserWarning)
        return original(self, data, **kwargs)

    monkeypatch.setattr(Workflow, "fit", _warn_then_fit)
    with pytest.warns(UserWarning, match="golden last_fit warning"):
        results = last_fit(_line_workflow(), split)

    notes = results.collect_notes()
    assert list(notes.columns) == ["location", "type", "note"]
    event = notes.loc[notes["type"] == "event", "note"].iloc[0]
    assert "analysis_n=4" in event
    assert "assessment_n=2" in event
    assert f"split_id={GOLDEN_HOLDOUT_LINE}" in event
    warnings_logged = notes.loc[notes["type"] == "warning", "note"]
    assert warnings_logged.str.contains("golden last_fit warning").any()


def test_last_fit_fold_context_carries_split_indices(monkeypatch):
    split = golden_holdout_line()
    captured = {}
    original = Workflow.fit

    def _spy(self, data, **kwargs):
        captured["ctx"] = kwargs.get("_fold_context")
        return original(self, data, **kwargs)

    monkeypatch.setattr(Workflow, "fit", _spy)
    last_fit(_line_workflow(), split)

    ctx = captured["ctx"]
    assert ctx is not None
    assert ctx.fold_index == 0
    assert ctx.n_folds == 1
    assert list(np.asarray(ctx.train_indices)) == [0, 1, 2, 3]
    assert list(np.asarray(ctx.test_indices)) == [4, 5]


def test_unresolved_tune_waits_for_finalize_workflow():
    split = golden_holdout_line()
    wf = workflow().add_formula("y ~ x").add_model(linear_reg(penalty=tune("penalty")))
    with pytest.raises(ValueError, match="finalize_workflow"):
        last_fit(wf, split)

    finalized = finalize_workflow(wf, {"penalty": 0.0})
    results = last_fit(finalized, split)
    assert _metric(results, "rmse") == pytest.approx(HOLDOUT_ASSESS_RMSE)

    rec = recipe("y ~ x", split.split.data).step_pca(num_comp=tune("num_comp"))
    tuned_recipe = workflow().add_recipe(rec).add_model(linear_reg())
    with pytest.raises(ValueError, match="num_comp"):
        last_fit(tuned_recipe, split)


def test_model_spec_form_matches_workflow_form():
    split = golden_holdout_line()
    from_workflow = last_fit(_line_workflow(), split)
    from_spec = last_fit(linear_reg(), "y ~ x", split)
    assert from_spec.collect_predictions()[".pred"].to_numpy() == pytest.approx(
        from_workflow.collect_predictions()[".pred"].to_numpy()
    )


def test_last_fit_rejects_multi_split_and_fitted_workflow():
    split = golden_holdout_line()
    wf = _line_workflow()
    folds = vfold_cv(split.split.data, v=2)
    with pytest.raises(ValueError, match="fit_resamples"):
        last_fit(wf, folds)

    fitted = wf.fit(split.analysis())
    with pytest.raises(ValueError, match="already fitted"):
        last_fit(fitted, split)

    plain = last_fit(wf, split)
    flagged = last_fit(wf, split, add_validation_set=True)
    assert flagged.analysis_n == plain.analysis_n == 4
    assert flagged.collect_predictions()[".pred"].to_numpy() == pytest.approx(
        plain.collect_predictions()[".pred"].to_numpy()
    )


def test_control_last_fit_event_level_and_single_split_list():
    with pytest.raises(ValueError, match="event_level"):
        control_last_fit(event_level="third")

    split = golden_holdout_line()
    with pytest.warns(UserWarning, match="allow_par"):
        control = control_last_fit(verbose=False, allow_par=True)
    results = last_fit(_line_workflow(), [split], control=control)
    assert results.collect_predictions()[".pred"].to_numpy() == pytest.approx(HOLDOUT_ASSESS_PRED)
