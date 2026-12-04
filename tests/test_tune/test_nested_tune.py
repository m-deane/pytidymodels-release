"""Tests for the nested tuner driver (gap 2 of _md/nestedtune_nested_cv_spec.md).

Real fits on a small synthetic frame, no mocks. Every nested result is compared
with a hand-written outer loop (tune -> select -> finalize_workflow -> last_fit)
that uses the same per-fold seeds.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, nearest_neighbor
from py_parsnip.engine_registry import ENGINE_REGISTRY
from py_parsnip.engines.sklearn_linear_reg import SklearnLinearEngine
from py_rsample import nested_resamples, time_series_cv, vfold_cv
from py_rsample.split import RSplit, Split
from py_rsample.vfold_cv import VFoldCV
from py_tune import (
    NestedFoldRecord,
    NestedTuneResults,
    SelectionRule,
    TUNERS,
    control_bayes,
    control_genetic,
    control_race,
    control_sim_anneal,
    finalize_workflow,
    fit_resamples,
    last_fit,
    nested_fit_resamples,
    nested_tune,
    nested_tune_bayes,
    nested_tune_genetic,
    nested_tune_grid,
    nested_tune_race_anova,
    nested_tune_race_win_loss,
    nested_tune_random,
    nested_tune_sim_anneal,
    tune,
    tune_bayes,
    tune_genetic,
    tune_grid,
    tune_race_anova,
    tune_race_win_loss,
    tune_random,
    tune_sim_anneal,
)
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PARAM_INFO = {
    "penalty": {"range": (0.001, 1.0), "trans": "log"},
    "mixture": {"range": (0.0, 1.0)},
}
GRID = pd.DataFrame(
    {
        "penalty": [0.001, 0.001, 0.1, 0.1, 1.0, 1.0],
        "mixture": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    }
)
METRICS = metric_set(rmse, mae)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 160
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)
    df["date"] = pd.date_range("2021-01-01", periods=n, freq="D")
    return df


@pytest.fixture(scope="module")
def xy(data):
    return data.drop(columns="date")


@pytest.fixture(scope="module")
def design(xy):
    """3 outer x 6 inner vfold design (6 inner folds so the racers run)."""
    return nested_resamples(
        xy,
        vfold_cv,
        inside=vfold_cv,
        outside_args=dict(v=3, seed=11),
        inside_args=dict(v=6, seed=12),
    )


def _wf(engine="sklearn"):
    return (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine(engine))
    )


def _fold_seeds(seed, n):
    """Independent re-derivation of the documented per-fold seed scheme."""
    if seed is None:
        return [(None, None)] * n
    out = []
    for child in np.random.SeedSequence(seed).spawn(n):
        t, o = child.spawn(2)
        out.append((int(t.generate_state(1)[0]), int(o.generate_state(1)[0])))
    return out


def _hand_loop(wf, nr, tuner_fn, tuner_kwargs, seed, takes_seed, metric="rmse"):
    """The dozen-line loop users write by hand, seeded the documented way."""
    rows = []
    state = np.random.get_state()
    try:
        for (outer_split, inner), (t_seed, o_seed) in zip(nr, _fold_seeds(seed, len(nr))):
            kwargs = dict(tuner_kwargs)
            if t_seed is not None:
                np.random.seed(t_seed)
                if takes_seed:
                    kwargs["seed"] = t_seed
            res = tuner_fn(wf, inner, metrics=METRICS, n_jobs=1, **kwargs)
            best = res.select_best(metric)
            final = finalize_workflow(wf, best)
            if o_seed is not None:
                np.random.seed(o_seed)
            lf = last_fit(final, outer_split, metrics=METRICS)
            m = lf.metrics
            rows.append(float(m.loc[m["metric"] == metric, "value"].iloc[0]))
    finally:
        np.random.set_state(state)
    return rows


def _outer_metric(res, metric="rmse"):
    vals = []
    for f in res.folds:
        m = f.outer_metrics
        vals.append(float(m.loc[m["metric"] == metric, "value"].iloc[0]))
    return vals


# A real sklearn engine that counts its fits, registered under a test name.
class _CountingLinearEngine(SklearnLinearEngine):
    n_fits = 0

    def fit(self, *args, **kwargs):
        type(self).n_fits += 1
        return super().fit(*args, **kwargs)


@pytest.fixture(scope="module", autouse=True)
def _register_test_engine():
    """Register the test-only ``sklearn_nested_counter`` engine for this module only.

    Registering at import time leaked the engine into the global
    ``ENGINE_REGISTRY`` for every later test in the process (it broke
    ``tests/test_architecture/test_engine_compliance.py``). ``MonkeyPatch``
    removes the entry on teardown, or restores any prior one.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ENGINE_REGISTRY, ("linear_reg", "sklearn_nested_counter"), _CountingLinearEngine)
        yield


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def test_tuners_constant_lists_all_seven():
    assert TUNERS == {
        "grid",
        "random",
        "bayes",
        "race_anova",
        "race_win_loss",
        "sim_anneal",
        "genetic",
    }


def test_result_types_are_frozen(design):
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS)
    assert isinstance(res, NestedTuneResults)
    assert all(isinstance(f, NestedFoldRecord) for f in res.folds)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.folds[0].completed = False
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.workflow = None


# ---------------------------------------------------------------------------
# 1. Equivalence with the hand loop
# ---------------------------------------------------------------------------


def test_grid_matches_hand_loop(design):
    wf = _wf()
    res = nested_tune_grid(wf, design, grid=GRID, metrics=METRICS, seed=7)
    expected = _hand_loop(wf, design, tune_grid, {"grid": GRID}, 7, takes_seed=False)
    np.testing.assert_allclose(_outer_metric(res), expected, atol=1e-10)
    assert [f.outer_id for f in res.folds] == design.outer_ids
    assert all(f.completed for f in res.folds)
    for f in res.folds:
        assert set(f.selected) == {"penalty", "mixture"}
        assert f.inner is not None and not f.inner.metrics.empty
        assert f.elapsed_s >= 0
        assert not f.outer_predictions.empty
    assert res.procedure["tuner"] == "grid"
    assert res.procedure["seed"] == 7
    assert res.procedure["metrics"] == ["rmse", "mae"]
    assert res.procedure["select"]["rule"] == "best"
    assert res.procedure["select"]["metric"] == "rmse"


def test_driver_and_wrapper_agree(design):
    wf = _wf()
    a = nested_tune(wf, design, tuner="grid", tuner_args={"grid": GRID}, metrics=METRICS)
    b = nested_tune_grid(wf, design, grid=GRID, metrics=METRICS)
    np.testing.assert_allclose(_outer_metric(a), _outer_metric(b), atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,wrapper,tuner_fn,kwargs,takes_seed",
    [
        ("random", nested_tune_random, tune_random, dict(param_info=PARAM_INFO, size=4), True),
        (
            "bayes",
            nested_tune_bayes,
            tune_bayes,
            dict(param_info=PARAM_INFO, control=control_bayes(n_initial=3, n_iter=2)),
            True,
        ),
        (
            "race_anova",
            nested_tune_race_anova,
            tune_race_anova,
            dict(grid=GRID, param_info=PARAM_INFO),
            False,
        ),
        (
            "race_win_loss",
            nested_tune_race_win_loss,
            tune_race_win_loss,
            dict(grid=GRID, param_info=PARAM_INFO),
            False,
        ),
        (
            "sim_anneal",
            nested_tune_sim_anneal,
            tune_sim_anneal,
            dict(param_info=PARAM_INFO, control=control_sim_anneal(max_iter=3)),
            True,
        ),
        (
            "genetic",
            nested_tune_genetic,
            tune_genetic,
            dict(
                param_info=PARAM_INFO,
                control=control_genetic(population_size=4, n_generations=2),
            ),
            True,
        ),
    ],
)
def test_other_tuners_match_hand_loop(design, name, wrapper, tuner_fn, kwargs, takes_seed):
    wf = _wf()
    res = wrapper(wf, design, metrics=METRICS, seed=7, **kwargs)
    assert res.procedure["tuner"] == name
    assert all(f.completed for f in res.folds)
    expected = _hand_loop(wf, design, tuner_fn, kwargs, 7, takes_seed=takes_seed)
    np.testing.assert_allclose(_outer_metric(res), expected, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. TS x TS
# ---------------------------------------------------------------------------


def test_ts_outer_ts_inner_runs(data):
    # The spec's initial=120 gives only 2 outer slices on 160 rows (120+20, 140+20);
    # initial=100 gives the 3 outer folds the test plan asks for.
    nr = nested_resamples(
        data,
        time_series_cv,
        inside=time_series_cv,
        outside_args=dict(date_column="date", initial=100, assess=20, slice_limit=3),
        inside_args=dict(date_column="date", initial=60, assess=10, slice_limit=4),
        date_column="date",
    )
    res = nested_tune_grid(_wf(), nr, grid=GRID, metrics=METRICS, seed=3)
    assert len(res.folds) == 3
    assert [f.completed for f in res.folds] == [True, True, True]
    for f in res.folds:
        assert np.isfinite(f.outer_metrics["value"]).all()


# ---------------------------------------------------------------------------
# 3. Seeds
# ---------------------------------------------------------------------------


def test_seeds_recorded_and_rng_restored(design):
    np.random.seed(123)
    before = np.random.get_state()
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, seed=7)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert [(f.tuning_seed, f.outer_fit_seed) for f in res.folds] == _fold_seeds(7, 3)


def test_seed_none_records_none(design):
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS)
    assert all(f.tuning_seed is None and f.outer_fit_seed is None for f in res.folds)


def test_random_tuner_seed_reproducible_and_sensitive(design):
    kw = dict(param_info=PARAM_INFO, size=3, metrics=METRICS)
    a = nested_tune_random(_wf(), design, seed=7, **kw)
    b = nested_tune_random(_wf(), design, seed=7, **kw)
    c = nested_tune_random(_wf(), design, seed=8, **kw)
    assert [f.selected for f in a.folds] == [f.selected for f in b.folds]
    np.testing.assert_allclose(_outer_metric(a), _outer_metric(b), atol=0)
    assert [f.selected for f in a.folds] != [f.selected for f in c.folds]


@pytest.mark.slow
@pytest.mark.parametrize(
    "wrapper,kwargs",
    [
        (
            nested_tune_bayes,
            dict(param_info=PARAM_INFO, control=control_bayes(n_initial=3, n_iter=2)),
        ),
        (
            nested_tune_sim_anneal,
            dict(param_info=PARAM_INFO, control=control_sim_anneal(max_iter=3)),
        ),
        (
            nested_tune_genetic,
            dict(
                param_info=PARAM_INFO, control=control_genetic(population_size=4, n_generations=2)
            ),
        ),
    ],
)
def test_seeded_tuners_reproducible_and_sensitive(design, wrapper, kwargs):
    a = wrapper(_wf(), design, metrics=METRICS, seed=7, **kwargs)
    b = wrapper(_wf(), design, metrics=METRICS, seed=7, **kwargs)
    c = wrapper(_wf(), design, metrics=METRICS, seed=8, **kwargs)
    assert [f.selected for f in a.folds] == [f.selected for f in b.folds]
    np.testing.assert_allclose(_outer_metric(a), _outer_metric(b), atol=0)
    assert [f.selected for f in a.folds] != [f.selected for f in c.folds]


# ---------------------------------------------------------------------------
# 4. Race burn-in pre-check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wrapper", [nested_tune_race_anova, nested_tune_race_win_loss])
def test_race_burn_in_precheck_runs_no_fit(xy, wrapper):
    nr = nested_resamples(
        xy,
        vfold_cv,
        inside=vfold_cv,
        outside_args=dict(v=3, seed=1),
        inside_args=dict(v=3, seed=2),
    )
    _CountingLinearEngine.n_fits = 0
    with pytest.raises(ValueError, match=r"burn_in.*3") as exc:
        wrapper(
            _wf("sklearn_nested_counter"),
            nr,
            grid=GRID,
            control=control_race(burn_in=3),
            metrics=METRICS,
        )
    msg = str(exc.value)
    for oid in nr.outer_ids:
        assert oid in msg
    assert "4" in msg  # the minimum number of inner splits
    assert _CountingLinearEngine.n_fits == 0


def test_counting_engine_counts_real_fits(design):
    """Guard for the burn-in test: the counter does move when fits run."""
    _CountingLinearEngine.n_fits = 0
    nested_tune_grid(_wf("sklearn_nested_counter"), design, grid=GRID.head(2), metrics=METRICS)
    assert _CountingLinearEngine.n_fits > 0


# ---------------------------------------------------------------------------
# 5. Failed fold capture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def short_second_design(xy):
    """Outer fold 2's analysis set has 10 rows; inner vfold(v=2) leaves 5-row fits."""
    outer = VFoldCV(
        splits=[
            RSplit(Split(xy, np.arange(0, 100), np.arange(100, 120), "Fold1")),
            RSplit(Split(xy, np.arange(0, 10), np.arange(120, 140), "Fold2")),
            RSplit(Split(xy, np.arange(20, 140), np.arange(140, 160), "Fold3")),
        ],
        v=3,
    )
    return nested_resamples(xy, outer, inside=vfold_cv, inside_args=dict(v=2, seed=5))


def _knn_wf():
    return (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(nearest_neighbor(neighbors=tune()).set_engine("sklearn"))
    )


KNN_GRID = pd.DataFrame({"neighbors": [8, 10]})


def test_failed_fold_recorded_and_warned_once(short_second_design):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = nested_tune_grid(_knn_wf(), short_second_design, grid=KNN_GRID, metrics=METRICS)
    assert [f.completed for f in res.folds] == [True, False, True]
    failed = res.folds[1]
    assert failed.selected == {}
    assert failed.outer_metrics.empty
    assert failed.outer_predictions.empty
    assert not failed.notes.empty
    assert set(failed.notes.columns) >= {"stage", "message"}
    assert failed.notes["stage"].iloc[-1] in {"inner_tune", "select", "outer_fit"}
    assert failed.notes["message"].str.len().gt(0).all()
    assert failed.notes["stage"].iloc[-1] == "inner_tune"
    assert "n_neighbors" in failed.notes["message"].iloc[-1]
    nested_warnings = [w for w in caught if "outer fold" in str(w.message)]
    assert len(nested_warnings) == 1
    assert "1 of 3" in str(nested_warnings[0].message)
    assert "Fold2" in str(nested_warnings[0].message)


def test_failed_fold_raise_propagates(short_second_design):
    with pytest.raises(RuntimeError, match="n_neighbors"):
        nested_tune_grid(
            _knn_wf(),
            short_second_design,
            grid=KNN_GRID,
            metrics=METRICS,
            on_fold_error="raise",
        )


# ---------------------------------------------------------------------------
# 6. SelectionRule
# ---------------------------------------------------------------------------


def test_selection_rule_one_std_err(design):
    rule = SelectionRule("one_std_err", metric="rmse", order_by=["penalty"], descending=[True])
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule)
    for f in res.folds:
        expected = f.inner.select_by_one_std_err("rmse", order_by=["penalty"], desc=[True])
        assert f.selected == expected
    assert res.procedure["select"] == dataclasses.asdict(rule)


def test_selection_rule_validation():
    with pytest.raises(ValueError, match="rule"):
        SelectionRule("pct_loss")
    with pytest.raises(ValueError, match="order_by"):
        SelectionRule("best", order_by=["penalty"])
    with pytest.raises(ValueError, match="descending"):
        SelectionRule("one_std_err", order_by=["penalty"], descending=[True, False])
    rule = SelectionRule("one_std_err", metric="rmse", order_by=("penalty",))
    assert dataclasses.asdict(rule)["order_by"] == ("penalty",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        rule.metric = "mae"


def test_selection_rule_maximize_override(design):
    """maximize=True on rmse selects the worst inner candidate, as select_best does."""
    rule = SelectionRule("best", metric="rmse", maximize=True)
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule)
    for f in res.folds:
        assert f.selected == f.inner.select_best("rmse", maximize=True)


# ---------------------------------------------------------------------------
# 7. nested_fit_resamples
# ---------------------------------------------------------------------------


def test_nested_fit_resamples_equals_fit_resamples_on_outer(design):
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
    res = nested_fit_resamples(wf, design, metrics=METRICS)
    ref = fit_resamples(wf, design.outer, metrics=METRICS)
    ref_rmse = ref.metrics[ref.metrics["metric"] == "rmse"]["value"].to_numpy()
    np.testing.assert_allclose(_outer_metric(res), ref_rmse, atol=1e-10)
    assert res.procedure["tuner"] == "fit_resamples"
    assert all(f.completed and f.selected == {} and f.inner is None for f in res.folds)


def test_nested_fit_resamples_rejects_tune_placeholders(design):
    with pytest.raises(ValueError, match="tune"):
        nested_fit_resamples(_wf(), design, metrics=METRICS)


# ---------------------------------------------------------------------------
# Entry checks
# ---------------------------------------------------------------------------


def test_requires_nested_resamples(xy):
    with pytest.raises(TypeError, match="NestedResamples"):
        nested_tune_grid(_wf(), vfold_cv(xy, v=3, seed=1), grid=GRID)


def test_requires_tune_placeholder(design):
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
    with pytest.raises(ValueError, match="tune\\(\\)"):
        nested_tune_grid(wf, design, grid=GRID)


def test_unknown_tuner_and_reserved_args(design):
    with pytest.raises(ValueError, match="tuner"):
        nested_tune(_wf(), design, tuner="hyperband")
    with pytest.raises(ValueError, match="seed"):
        nested_tune(_wf(), design, tuner="random", tuner_args={"seed": 1})
    with pytest.raises(ValueError, match="on_fold_error"):
        nested_tune(_wf(), design, tuner_args={"grid": GRID}, on_fold_error="ignore")


def test_entry_check_rejects_invalid_design(xy, design):
    # Move an inner assessment row into the outer assessment set after building.
    bad_inner = design.inner[0]
    sp = bad_inner.splits[0].split
    leaked = np.asarray(design.outer.splits[0].split.out_id)[:1]
    bad_split = RSplit(Split(xy, sp.in_id, np.concatenate([sp.out_id, leaked]), sp.id))
    tampered_inner = dataclasses.replace(bad_inner, splits=[bad_split] + bad_inner.splits[1:])
    tampered = dataclasses.replace(design, inner=[tampered_inner] + design.inner[1:])
    with pytest.raises(ValueError, match="outer"):
        nested_tune_grid(_wf(), tampered, grid=GRID, metrics=METRICS)


# ---------------------------------------------------------------------------
# 8. Parallel equals sequential
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_parallel_equals_sequential(design):
    kw = dict(param_info=PARAM_INFO, size=3, metrics=METRICS, seed=5)
    seq = nested_tune_random(_wf(), design, n_jobs=1, **kw)
    par = nested_tune_random(_wf(), design, n_jobs=2, **kw)
    assert [f.outer_id for f in par.folds] == [f.outer_id for f in seq.folds]
    assert [f.selected for f in par.folds] == [f.selected for f in seq.folds]
    np.testing.assert_allclose(_outer_metric(par), _outer_metric(seq), atol=1e-12)


# ---------------------------------------------------------------------------
# Gap 4. Readers on NestedTuneResults
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid_res(design):
    return nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, seed=3)


@pytest.fixture(scope="module")
def failed_res(short_second_design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nested_tune_grid(_knn_wf(), short_second_design, grid=KNN_GRID, metrics=METRICS)


def _hand_record(base, selections):
    """A NestedTuneResults whose folds carry the given selections (all completed)."""
    folds = tuple(
        dataclasses.replace(base.folds[0], outer_id=f"Fold{i + 1}", selected=sel)
        for i, sel in enumerate(selections)
    )
    return dataclasses.replace(base, folds=folds)


def _no_partial_warning(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    assert not [w for w in caught if "outer folds" in str(w.message)]
    return out


def test_collect_metrics_unsummarized_shape(grid_res):
    per_fold = _no_partial_warning(lambda: grid_res.collect_metrics(summarize=False))
    assert list(per_fold.columns) == ["outer_id", "metric", "value"]
    assert len(per_fold) == 3 * 2
    rmse_vals = per_fold.loc[per_fold["metric"] == "rmse", "value"].tolist()
    np.testing.assert_allclose(rmse_vals, _outer_metric(grid_res), atol=1e-12)


def test_collect_metrics_summary_matches_numpy(grid_res):
    per_fold = grid_res.collect_metrics(summarize=False)
    summ = grid_res.collect_metrics()
    assert list(summ.columns) == ["metric", "mean", "n", "std_err", "std"]
    assert summ["metric"].tolist() == ["rmse", "mae"]
    for _, row in summ.iterrows():
        vals = per_fold.loc[per_fold["metric"] == row["metric"], "value"].to_numpy()
        assert row["n"] == 3
        assert row["mean"] == pytest.approx(np.mean(vals), abs=1e-12)
        assert row["std"] == pytest.approx(np.std(vals, ddof=1), abs=1e-12)
        assert row["std_err"] == pytest.approx(np.std(vals, ddof=1) / np.sqrt(3), abs=1e-12)


def test_collect_metrics_n_counts_completed_only(failed_res):
    with pytest.warns(UserWarning, match="2 of 3 outer folds"):
        summ = failed_res.collect_metrics()
    assert (summ["n"] == 2).all()


def test_collect_metrics_weighted_matches_hand(grid_res):
    ids = grid_res.outer_ids
    w = {ids[0]: 1.0, ids[1]: 2.0, ids[2]: 5.0}
    summ = grid_res.collect_metrics(weights=w)
    per_fold = grid_res.collect_metrics(summarize=False, weights=w)
    assert "weight" in per_fold.columns
    x = np.array(_outer_metric(grid_res))
    wa = np.array([w[i] for i in ids])
    p = wa / wa.sum()
    mean = float(np.sum(p * x))
    var = float(np.sum(p * (x - mean) ** 2) / (1 - np.sum(p**2)))
    n_eff = wa.sum() ** 2 / np.sum(wa**2)
    row = summ.loc[summ["metric"] == "rmse"].iloc[0]
    assert row["mean"] == pytest.approx(mean, abs=1e-12)
    assert row["std"] == pytest.approx(np.sqrt(var), abs=1e-12)
    assert row["std_err"] == pytest.approx(np.sqrt(var) / np.sqrt(n_eff), abs=1e-12)
    assert row["n"] == 3
    # Equal weights reproduce the unweighted summary.
    eq = grid_res.collect_metrics(weights={i: 4.0 for i in ids})
    np.testing.assert_allclose(eq["mean"], grid_res.collect_metrics()["mean"], atol=1e-12)
    np.testing.assert_allclose(eq["std_err"], grid_res.collect_metrics()["std_err"], atol=1e-12)


def test_collect_metrics_weights_validation(grid_res):
    ids = grid_res.outer_ids
    with pytest.raises(ValueError, match="unknown outer fold"):
        grid_res.collect_metrics(weights={**{i: 1.0 for i in ids}, "Nope": 1.0})
    with pytest.raises(ValueError, match="no weight"):
        grid_res.collect_metrics(weights={ids[0]: 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        grid_res.collect_metrics(weights={ids[0]: -1.0, ids[1]: 1.0, ids[2]: 1.0})


def test_collect_selections_match_inner_select_best(grid_res):
    sel = _no_partial_warning(grid_res.collect_selections)
    assert list(sel.columns) == ["outer_id", "penalty", "mixture", "metric", "mean"]
    assert sel["outer_id"].tolist() == grid_res.outer_ids
    for (_, row), fold in zip(sel.iterrows(), grid_res.folds):
        best = fold.inner.select_best("rmse")
        assert row["penalty"] == pytest.approx(best["penalty"])
        assert row["mixture"] == pytest.approx(best["mixture"])
        assert row["metric"] == "rmse"
        best_mean = fold.inner.show_best("rmse", n=1)["mean"].iloc[0]
        assert row["mean"] == pytest.approx(best_mean, abs=1e-12)


def test_collect_selections_one_std_err_mean_is_selected_candidate(design):
    rule = SelectionRule("one_std_err", order_by=["penalty"], descending=[True])
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule)
    sel = res.collect_selections()
    for (_, row), fold in zip(sel.iterrows(), res.folds):
        g = fold.inner.grid
        cfg = g.loc[
            np.isclose(g["penalty"], row["penalty"]) & np.isclose(g["mixture"], row["mixture"]),
            ".config",
        ].iloc[0]
        m = fold.inner.metrics
        expected = m.loc[(m[".config"] == cfg) & (m["metric"] == "rmse"), "value"].mean()
        assert row["mean"] == pytest.approx(expected, abs=1e-12)


def test_collect_inner_metrics_labels_never_collide(grid_res):
    inner = _no_partial_warning(grid_res.collect_inner_metrics)
    assert inner.columns[0] == "outer_id"
    assert {"metric", "value", ".config", "penalty", "mixture"} <= set(inner.columns)
    expected_rows = sum(len(f.inner.metrics) for f in grid_res.folds)
    assert len(inner) == expected_rows
    by_fold = {oid: set(g[".config"]) for oid, g in inner.groupby("outer_id")}
    a, b, c = (by_fold[i] for i in grid_res.outer_ids)
    assert not (a & b) and not (a & c) and not (b & c)
    assert all(cfg.startswith(oid) for oid, cfg in zip(inner["outer_id"], inner[".config"]))


def test_collect_predictions_each_row_once(grid_res, design, xy):
    preds = _no_partial_warning(grid_res.collect_predictions)
    assert preds.columns[0] == "outer_id"
    assert len(preds) == len(xy)
    assert preds.groupby("outer_id").size().to_dict() == {
        oid: len(f.outer_predictions) for oid, f in zip(grid_res.outer_ids, grid_res.folds)
    }
    # vfold outer: every observed outcome appears exactly once across folds.
    np.testing.assert_allclose(np.sort(preds["y"].to_numpy()), np.sort(xy["y"].to_numpy()))


def test_agreement_counts_and_props(grid_res):
    rec = _hand_record(grid_res, [{"a": 1}, {"a": 1}, {"a": 2}])
    tab = rec.agreement()
    assert list(tab.columns) == ["a", "n", "prop"]
    assert tab["a"].tolist() == [1, 2]
    assert tab["n"].tolist() == [2, 1]
    np.testing.assert_allclose(tab["prop"], [2 / 3, 1 / 3])


def test_agreement_ties_keep_first_seen_order(grid_res):
    rec = _hand_record(grid_res, [{"a": 3}, {"a": 1}, {"a": 1}, {"a": 3}, {"a": 2}])
    tab = rec.agreement()
    assert tab["a"].tolist() == [3, 1, 2]
    assert tab["n"].tolist() == [2, 2, 1]


def test_agreement_missing_parameter_is_own_value(grid_res):
    rec = _hand_record(grid_res, [{"a": 1, "b": 5}, {"a": 1}, {"a": 1}, {"a": 1, "b": 5}])
    tab = rec.agreement()
    assert list(tab.columns) == ["a", "b", "n", "prop"]
    assert tab["n"].tolist() == [2, 2]
    assert tab["b"].iloc[0] == 5
    assert np.isnan(tab["b"].iloc[1])
    assert tab["n"].sum() == 4


def test_agreement_name_collision_raises(grid_res):
    rec = _hand_record(grid_res, [{"n": 1}, {"n": 2}])
    with pytest.raises(ValueError, match="'n'"):
        rec.agreement()
    rec = _hand_record(grid_res, [{"prop": 1}])
    with pytest.raises(ValueError, match="'prop'"):
        rec.agreement()


def test_agreement_on_real_run(grid_res):
    tab = grid_res.agreement()
    assert tab["n"].sum() == 3
    assert list(tab.columns) == ["penalty", "mixture", "n", "prop"]
    assert tab["n"].is_monotonic_decreasing


_READERS = [
    ("collect_metrics", lambda r: r.collect_metrics()),
    ("collect_metrics_unsummarized", lambda r: r.collect_metrics(summarize=False)),
    ("collect_selections", lambda r: r.collect_selections()),
    ("collect_inner_metrics", lambda r: r.collect_inner_metrics()),
    ("collect_predictions", lambda r: r.collect_predictions()),
    ("agreement", lambda r: r.agreement()),
]


@pytest.mark.parametrize("name,reader", _READERS, ids=[n for n, _ in _READERS])
def test_readers_warn_once_on_partial_run(failed_res, name, reader):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = reader(failed_res)
    partial = [w for w in caught if "outer folds" in str(w.message)]
    assert len(partial) == 1
    assert "Fold2" in str(partial[0].message)
    assert isinstance(out, pd.DataFrame)
    if "outer_id" in out.columns:
        assert "Fold2" not in set(out["outer_id"])


@pytest.mark.parametrize("name,reader", _READERS, ids=[n for n, _ in _READERS])
def test_readers_raise_when_no_fold_completed(failed_res, name, reader):
    all_failed = dataclasses.replace(
        failed_res,
        folds=tuple(dataclasses.replace(f, completed=False) for f in failed_res.folds),
    )
    with pytest.raises(ValueError, match="no outer fold completed"):
        reader(all_failed)


def test_collect_notes_includes_failed_fold(failed_res):
    notes = _no_partial_warning(failed_res.collect_notes)
    assert list(notes.columns) == ["outer_id", "stage", "type", "message"]
    err = notes[notes["outer_id"] == "Fold2"]
    assert len(err) >= 1
    assert err["stage"].iloc[-1] == "inner_tune"
    assert "n_neighbors" in err["message"].iloc[-1]
    # Notes stay readable even when every fold failed: they are how a failure is diagnosed.
    all_failed = dataclasses.replace(
        failed_res,
        folds=tuple(dataclasses.replace(f, completed=False) for f in failed_res.folds),
    )
    assert len(all_failed.collect_notes()) >= 1


def test_readers_on_fit_resamples_run(design):
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
    res = nested_fit_resamples(wf, design, metrics=METRICS)
    assert res.collect_metrics()["n"].tolist() == [3, 3]
    sel = res.collect_selections()
    assert sel["outer_id"].tolist() == design.outer_ids
    assert res.collect_inner_metrics().empty
    assert list(res.agreement().columns) == ["n", "prop"]
