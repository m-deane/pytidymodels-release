"""Golden fixtures for finalize_model/fit_best, tunable(), and resample weights.

R semantics checked against tidymodels/tune (utils.R, collect.R, select_best.R,
fit_best.R, finalize.R) and parsnip tunable.model_spec:

* Weights change the summarized mean (``stats::weighted.mean``) and the
  one-SE standard error (``cov.wt`` unbiased sd / sqrt(effective n)).
  Per-fold rows stay unweighted. Equal weights are stored as no weights.
* ``calculate_resample_weights`` follows analysis-set size (the function
  body), not the NEWS sentence that says assessment size.
* ``fit_best`` fits the original training frame. ``last_fit`` is unchanged
  and is called on the finalized workflow.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.steps.feature_selection import StepPCA
from py_rsample import initial_time_split, vfold_cv
from py_rsample.split import RSplit, Split
from py_tune import (
    TuneResults,
    add_resample_weights,
    calculate_resample_weights,
    extract_resample_weights,
    finalize_model,
    finalize_recipe,
    finalize_workflow,
    fit_best,
    fit_resamples,
    last_fit,
    tunable,
    tune,
    tune_grid,
)
from py_tune.resample_weights import summarize_config_metrics
from py_workflows import workflow


class _Rset:
    """Minimal rset: a splits list that fit_resamples can iterate."""

    def __init__(self, splits):
        self.splits = list(splits)

    def __iter__(self):
        return iter(self.splits)

    def __len__(self):
        return len(self.splits)


def _manual_rset(data, blocks):
    n = len(data)
    splits = []
    for start, stop in blocks:
        out_id = np.arange(start, stop)
        in_id = np.array([j for j in range(n) if j < start or j >= stop])
        splits.append(RSplit(Split(data=data, in_id=in_id, out_id=out_id, id="manual")))
    return _Rset(splits)


def test_grid_tune_finalize_model_and_fit_best_recover_known_penalty():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 1.0, 60)
    y = 3.0 * x + rng.normal(0.0, 0.05, size=60)
    data = pd.DataFrame({"x": x, "y": y})
    folds = vfold_cv(data, v=3, seed=0)
    spec = linear_reg(penalty=tune())
    wf = workflow().add_formula("y ~ x").add_model(spec)
    grid = pd.DataFrame({"penalty": [1e-6, 1.0, 100.0]})

    tuned = tune_grid(wf, folds, grid=grid)
    best = tuned.select_best("rmse")
    assert best["penalty"] == pytest.approx(1e-6)

    finalized = finalize_model(spec, {"penalty": best["penalty"]})
    assert finalized.args["penalty"] == pytest.approx(1e-6)
    assert isinstance(spec.args["penalty"], type(tune()))

    fitted = fit_best(tuned)
    preds = fitted.predict(data)
    assert len(preds) == 60
    assert preds[".pred"].notna().all()

    with pytest.warns(UserWarning, match="metric is being ignored"):
        forced = fit_best(tuned, parameters={"penalty": 100.0}, metric="rmse")
    assert forced.workflow.spec.args["penalty"] == pytest.approx(100.0)

    with pytest.raises(ValueError, match="still marked for tuning"):
        fit_best(tuned, parameters={})


def test_finalize_accepts_tune_id_and_one_row_frame():
    spec = linear_reg(penalty=tune("lambda"))
    finalized = finalize_model(spec, {"lambda": 0.25})
    assert finalized.args["penalty"] == pytest.approx(0.25)

    frame = pd.DataFrame({"penalty": [0.5], ".config": ["config_001"], "mean": [0.2]})
    from_frame = finalize_model(linear_reg(penalty=tune()), frame)
    assert from_frame.args["penalty"] == pytest.approx(0.5)
    assert ".config" not in from_frame.args

    with pytest.raises(ValueError, match="single row"):
        finalize_model(spec, pd.DataFrame({"penalty": [0.1, 0.2]}))
    with pytest.raises(TypeError, match="model specification"):
        finalize_model(workflow(), {"penalty": 0.1})
    with pytest.raises(TypeError, match="No fit_best exists"):
        fit_best(workflow())


def test_finalize_recipe_and_last_fit_use_the_chosen_parameters():
    rec = recipe().step_pca(columns=["x1", "x2"], num_comp=tune("k"))
    finalized = finalize_recipe(rec, {"k": 1})
    assert finalized.steps[0].num_comp == 1
    assert isinstance(rec.steps[0].num_comp, type(tune()))

    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 1.0, 40)
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=40, freq="D"),
            "x": x,
            "y": 2.0 * x + rng.normal(0.0, 0.01, size=40),
        }
    )
    split = initial_time_split(data, prop=0.75, date_column="date")
    train = split.analysis()
    wf = workflow().add_formula("y ~ x").add_model(linear_reg(penalty=tune()))
    tuned = tune_grid(
        wf,
        vfold_cv(train, v=3, seed=0),
        grid=pd.DataFrame({"penalty": [1e-6, 1.0]}),
    )
    final_wf = finalize_workflow(tuned.workflow, tuned.select_best("rmse"))
    held = last_fit(final_wf, split)
    assert len(held.collect_metrics()) > 0
    assert held.extract_workflow() is not None


def test_tunable_lists_linear_reg_and_step_pca():
    model = tunable(linear_reg())
    assert model["name"].tolist() == ["penalty", "mixture"]
    assert set(model["source"]) == {"model_spec"}
    assert set(model["component"]) == {"linear_reg"}
    assert set(model["component_id"]) == {"main"}
    penalty = model.loc[model["name"] == "penalty", "call_info"].iloc[0]
    assert penalty["pkg"] == "py_tune"
    assert penalty["fun"] == "penalty"
    assert penalty["trans"] == "log"

    step_table = tunable(StepPCA())
    assert "num_comp" in set(step_table["name"])
    assert "columns" not in set(step_table["name"])
    assert set(step_table["component"]) == {"StepPCA"}
    assert set(step_table["component_id"]) == {"step"}

    wf = (
        workflow()
        .add_recipe(recipe().step_pca(columns=["x1", "x2"], num_comp=tune()))
        .add_model(linear_reg(penalty=tune()))
    )
    declared = set(tunable(wf)["name"])
    assert {"penalty", "mixture", "num_comp"} <= declared


def test_weighted_mean_and_std_err_follow_cov_wt():
    """Hand values: weighted.mean and unbiased cov.wt sd / sqrt(ESS)."""
    frame = pd.DataFrame(
        {
            ".config": ["A"] * 5,
            ".resample": [f"Fold{i:02d}" for i in range(1, 6)],
            "value": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    weights = [0.1, 0.2, 0.3, 0.2, 0.2]
    summary = summarize_config_metrics(frame, "value", weights, with_spread=True)
    assert summary["mean"].iloc[0] == pytest.approx(3.2)
    assert summary["std"].iloc[0] == pytest.approx(np.sqrt(2.0))
    assert summary["n"].iloc[0] == 5
    assert summary["sem"].iloc[0] == pytest.approx(np.sqrt(0.44))

    with_na = frame.copy()
    with_na.loc[0, "value"] = np.nan
    na_summary = summarize_config_metrics(with_na, "value", weights, with_spread=True)
    assert np.isnan(na_summary["mean"].iloc[0])


def test_resample_weights_change_aggregation_on_an_asymmetric_rset():
    x = np.arange(30, dtype=float)
    y = 2.0 * x
    y[:10] += 40.0
    data = pd.DataFrame({"x": x, "y": y})
    splits = _manual_rset(data, [(0, 10), (10, 20), (20, 30)])
    plain = _Rset(splits.splits)
    weighted_rset = add_resample_weights(_Rset(list(splits.splits)), [0.05, 0.475, 0.475])
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())

    unweighted = fit_resamples(wf, plain)
    weighted = fit_resamples(wf, weighted_rset)
    stored = extract_resample_weights(weighted)
    assert stored == pytest.approx([0.05, 0.475, 0.475])

    def _rmse(results):
        frame = results.metrics
        return frame.loc[frame["metric"] == "rmse", ["value", ".resample"]].reset_index(drop=True)

    raw = _rmse(unweighted)
    by_fold = raw.set_index(".resample")["value"]
    arithmetic = float(by_fold.mean())
    weighted_mean = float(np.average(by_fold.to_numpy(), weights=stored))
    assert float(unweighted.show_best("rmse", n=1)["mean"].iloc[0]) == pytest.approx(arithmetic)
    assert float(weighted.show_best("rmse", n=1)["mean"].iloc[0]) == pytest.approx(weighted_mean)
    assert abs(weighted_mean - arithmetic) > 1.0
    assert by_fold["Fold01"] > by_fold["Fold02"]
    # Per-fold rows are not rewritten.
    assert _rmse(weighted)["value"].tolist() == pytest.approx(raw["value"].tolist())


def test_resample_weights_can_change_select_best():
    def _frame(penalty, values):
        return pd.DataFrame(
            {
                ".config": ["A"] * 3,
                ".resample": ["Fold01", "Fold02", "Fold03"],
                "metric": ["rmse"] * 3,
                "value": values,
                "penalty": [penalty] * 3,
            }
        )

    metrics = pd.concat(
        [
            _frame(0.1, [3.0, 0.2, 0.2]).assign(**{".config": "A"}),
            _frame(1.0, [1.2, 1.2, 1.2]).assign(**{".config": "B"}),
        ],
        ignore_index=True,
    )
    grid = pd.DataFrame({".config": ["A", "B"], "penalty": [0.1, 1.0]})
    bare = vfold_cv(pd.DataFrame({"x": range(9), "y": range(9)}), v=3, seed=0)
    weighted_folds = add_resample_weights(
        vfold_cv(pd.DataFrame({"x": range(9), "y": range(9)}), v=3, seed=0),
        [0.8, 0.1, 0.1],
    )
    unweighted = TuneResults(metrics=metrics, grid=grid, resamples=bare, workflow=workflow())
    weighted = TuneResults(
        metrics=metrics, grid=grid, resamples=weighted_folds, workflow=workflow()
    )
    assert unweighted.select_best("rmse")["penalty"] == pytest.approx(0.1)
    assert weighted.select_best("rmse")["penalty"] == pytest.approx(1.0)


def test_calculate_resample_weights_follow_analysis_size_and_validate():
    sized = _Rset([_SizedSplit(5), _SizedSplit(10), _SizedSplit(15)])
    assert calculate_resample_weights(sized) == pytest.approx([5 / 30, 10 / 30, 15 / 30])

    equal = vfold_cv(pd.DataFrame({"x": range(9), "y": range(9)}), v=3, seed=0)
    add_resample_weights(equal, [1, 1, 1])
    assert extract_resample_weights(equal) is None

    with pytest.raises(ValueError, match="non-negative"):
        add_resample_weights(equal, [-0.2, 0.5, 0.7])
    with pytest.raises(ValueError, match="number of resamples"):
        add_resample_weights(equal, [0.5, 0.5])
    with pytest.raises(ValueError, match="positive"):
        add_resample_weights(equal, [0, 0, 0])
    with pytest.raises(TypeError, match="numeric"):
        add_resample_weights(equal, ["a", "b", "c"])
    with pytest.raises(TypeError, match="rset"):
        add_resample_weights(pd.DataFrame({"x": [1]}), [1.0])

    short = pd.DataFrame(
        {
            ".config": ["A", "A"],
            ".resample": ["Fold01", "Fold02"],
            "value": [1.0, 3.0],
        }
    )
    with pytest.warns(UserWarning, match="Weights will be ignored"):
        summary = summarize_config_metrics(short, "value", [0.9, 0.05, 0.05])
    assert summary["mean"].iloc[0] == pytest.approx(2.0)


class _SizedSplit:
    def __init__(self, n):
        self._n = n

    def analysis(self):
        return pd.DataFrame({"x": range(self._n)})
