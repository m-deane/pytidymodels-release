"""Tests for nested_workflow_map (gap 6 of _md/nestedtune_gap_review.md).

Mirrors R ``nestedtune::nested_workflow_map()`` (``R/nested-workflow-map.R``)
and the ``nested_results_set`` readers (``R/nested-results-set.R``): every
workflow of a set runs through ONE nested design with the same master seed,
untuned workflows are routed to ``nested_fit_resamples``, and the readers
stack each element's table under a leading ``wflow_id`` column.

Real fits on a small synthetic series; no mocks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_parsnip.engine_registry import ENGINE_REGISTRY
from py_parsnip.engines.sklearn_linear_reg import SklearnLinearEngine
from py_rsample import nested_resamples, time_series_cv
from py_tune import (
    NestedTuneResults,
    SelectionRule,
    control_race,
    nested_fit_resamples,
    nested_tune_grid,
    nested_tune_random,
    tune,
)
from py_workflows import workflow
from py_workflowsets import NestedResultsSet, WorkflowSet, nested_workflow_map
from py_yardstick import mae, metric_set, r_squared, rmse

METRICS = metric_set(rmse, mae)
GRID = pd.DataFrame({"penalty": [0.001, 0.1, 1.0], "mixture": [0.0, 0.0, 0.0]})
SEED = 11


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x1": x1,
            "x2": x2,
            "y": 2.0 * x1 - 1.0 * x2 + rng.normal(scale=0.4, size=n),
        }
    )


@pytest.fixture(scope="module")
def design(data):
    return nested_resamples(
        data,
        time_series_cv,
        time_series_cv,
        outside_args=dict(date_column="date", initial=140, assess=20, slice_limit=2),
        inside_args=dict(date_column="date", initial=80, assess=20, slice_limit=2),
    )


def _tuned(formula="y ~ x1 + x2", engine="sklearn"):
    return (
        workflow()
        .add_formula(formula)
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine(engine))
    )


def _plain(formula="y ~ x1"):
    return workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))


@pytest.fixture(scope="module")
def wfs():
    return WorkflowSet.from_workflows([_tuned(), _plain()], ids=["glm_tuned", "lm_plain"])


@pytest.fixture(scope="module")
def mapped(wfs, design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nested_workflow_map(
            wfs,
            design,
            fn="nested_tune_grid",
            tuner_args={"grid": GRID},
            metrics=METRICS,
            seed=SEED,
        )


# A real sklearn engine that counts its fits, to prove refusals happen first.
class _CountingEngine(SklearnLinearEngine):
    fits = 0

    def fit(self, spec, molded, original_training_data=None):
        type(self).fits += 1
        return super().fit(spec, molded, original_training_data)


@pytest.fixture(scope="module", autouse=True)
def _register_test_engine():
    """Register the test-only ``sklearn_map_counter`` engine for this module only.

    Registering at import time leaked the engine into the global
    ``ENGINE_REGISTRY`` for every later test in the process (it broke
    ``tests/test_architecture/test_engine_compliance.py``). ``MonkeyPatch``
    removes the entry on teardown, or restores any prior one.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ENGINE_REGISTRY, ("linear_reg", "sklearn_map_counter"), _CountingEngine)
        yield


# ---------------------------------------------------------------------------
# Shape and routing
# ---------------------------------------------------------------------------


def test_returns_set_in_workflow_order(mapped):
    assert isinstance(mapped, NestedResultsSet)
    assert mapped.wflow_ids == ["glm_tuned", "lm_plain"]
    assert len(mapped) == 2
    assert all(isinstance(mapped[w], NestedTuneResults) for w in mapped.wflow_ids)
    assert mapped.fn == "nested_tune_grid"


def test_untuned_workflow_routed_to_fit_resamples(mapped):
    assert mapped.routes == {"glm_tuned": "nested_tune_grid", "lm_plain": "nested_fit_resamples"}
    assert mapped["glm_tuned"].procedure["tuner"] == "grid"
    assert mapped["lm_plain"].procedure["tuner"] == "fit_resamples"
    # tuner_args are not handed to the untuned route
    assert mapped["lm_plain"].procedure["tuner_args"] == {}


def test_each_element_equals_the_hand_call(mapped, design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hand_t = nested_tune_grid(_tuned(), design, grid=GRID, metrics=METRICS, seed=SEED)
        hand_p = nested_fit_resamples(_plain(), design, metrics=METRICS, seed=SEED)
    pd.testing.assert_frame_equal(mapped["glm_tuned"].collect_metrics(), hand_t.collect_metrics())
    pd.testing.assert_frame_equal(mapped["lm_plain"].collect_metrics(), hand_p.collect_metrics())
    pd.testing.assert_frame_equal(
        mapped["glm_tuned"].collect_selections(), hand_t.collect_selections()
    )


def test_workflows_share_outer_folds_and_seeds(mapped):
    a, b = mapped["glm_tuned"], mapped["lm_plain"]
    assert a.outer_ids == b.outer_ids
    assert a.resamples is b.resamples
    assert [f.outer_fit_seed for f in a.folds] == [f.outer_fit_seed for f in b.folds]
    assert all(f.outer_fit_seed is not None for f in a.folds)
    assert a.procedure["seed"] == b.procedure["seed"] == SEED


def test_global_numpy_state_is_restored(wfs, design):
    np.random.seed(123)
    before = np.random.get_state()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested_workflow_map(wfs, design, tuner_args={"grid": GRID}, metrics=METRICS, seed=SEED)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_bare_tuner_name_accepted(wfs, design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(
            wfs, design, fn="grid", tuner_args={"grid": GRID}, metrics=METRICS, seed=SEED
        )
    assert res.fn == "nested_tune_grid"


def test_fn_fit_resamples_needs_untuned_workflows(design):
    plain = WorkflowSet.from_workflows([_plain(), _plain("y ~ x1 + x2")], ids=["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(plain, design, fn="nested_fit_resamples", metrics=METRICS)
    assert set(res.routes.values()) == {"nested_fit_resamples"}
    mixed = WorkflowSet.from_workflows([_plain(), _tuned()], ids=["a", "tuned"])
    with pytest.raises(ValueError, match="'tuned'.*tune\\(\\)"):
        nested_workflow_map(mixed, design, fn="nested_fit_resamples", metrics=METRICS)


def test_per_workflow_tuner_args(design):
    two = WorkflowSet.from_workflows([_tuned(), _tuned("y ~ x1")], ids=["p", "q"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(
            two,
            design,
            tuner_args={"p": {"grid": GRID}, "q": {"grid": GRID.iloc[:1]}},
            metrics=METRICS,
            seed=SEED,
        )
    assert set(res["q"].collect_selections()["penalty"]) == {0.001}
    assert len(res["p"].folds[0].inner.collect_metrics()[".config"].unique()) == 3


def test_accepts_plain_mapping(design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map({"only": _plain()}, design, metrics=METRICS, seed=SEED)
    assert res.wflow_ids == ["only"]


# ---------------------------------------------------------------------------
# Refusals happen before any model is fit, naming the workflow
# ---------------------------------------------------------------------------


def test_unknown_fn_raises(wfs, design):
    with pytest.raises(ValueError, match="fn must be one of"):
        nested_workflow_map(wfs, design, fn="nested_tune_magic")


def test_resamples_must_be_nested(wfs, data):
    with pytest.raises(TypeError, match="NestedResamples"):
        nested_workflow_map(wfs, time_series_cv(data, date_column="date", initial=140, assess=20))


def test_reserved_tuner_args_refused_naming_workflow(design):
    two = WorkflowSet.from_workflows([_tuned(), _tuned("y ~ x1")], ids=["p", "q"])
    with pytest.raises(ValueError, match="Workflow 'q'.*tuner_args may not contain"):
        nested_workflow_map(
            two, design, tuner_args={"p": {"grid": GRID}, "q": {"grid": GRID, "seed": 3}}
        )


def test_race_refusal_before_any_fit(design):
    _CountingEngine.fits = 0
    two = WorkflowSet.from_workflows(
        [_tuned(engine="sklearn_map_counter"), _tuned("y ~ x1", engine="sklearn_map_counter")],
        ids=["first", "second"],
    )
    with pytest.raises(ValueError, match="Workflow 'second'.*burn_in"):
        nested_workflow_map(
            two,
            design,
            fn="nested_tune_race_anova",
            tuner_args={
                "first": {"grid": GRID, "control": control_race(burn_in=1)},
                "second": {"grid": GRID, "control": control_race(burn_in=2)},
            },
        )
    assert _CountingEngine.fits == 0


def test_empty_set_refused(design):
    with pytest.raises(ValueError, match="at least one workflow"):
        nested_workflow_map({}, design)


def test_bad_select_refused(wfs, design):
    with pytest.raises(TypeError, match="SelectionRule"):
        nested_workflow_map(wfs, design, select="best")


# ---------------------------------------------------------------------------
# Set readers
# ---------------------------------------------------------------------------


def test_collect_metrics_stacks_under_wflow_id(mapped):
    cm = mapped.collect_metrics()
    assert list(cm.columns) == ["wflow_id", "metric", "mean", "n", "std_err", "std"]
    assert list(pd.unique(cm["wflow_id"])) == ["glm_tuned", "lm_plain"]
    for wid in mapped.wflow_ids:
        mine = cm[cm["wflow_id"] == wid].drop(columns="wflow_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, mapped[wid].collect_metrics())
    per_fold = mapped.collect_metrics(summarize=False)
    assert list(per_fold.columns[:2]) == ["wflow_id", "outer_id"]
    assert len(per_fold) == 2 * 2 * 2  # workflows x folds x metrics


def test_collect_metrics_wide(mapped):
    wide = mapped.collect_metrics(type="wide")
    assert list(wide.columns) == ["wflow_id", "rmse", "mae"]
    long = mapped.collect_metrics()
    v = long[(long.wflow_id == "lm_plain") & (long.metric == "mae")]["mean"].iloc[0]
    assert wide.set_index("wflow_id").loc["lm_plain", "mae"] == pytest.approx(v)
    wide_folds = mapped.collect_metrics(summarize=False, type="wide")
    assert list(wide_folds.columns) == ["wflow_id", "outer_id", "rmse", "mae"]
    assert len(wide_folds) == 4
    with pytest.raises(ValueError, match="type"):
        mapped.collect_metrics(type="tall")


def test_collect_metrics_weights_forwarded(mapped):
    ids = mapped["lm_plain"].outer_ids
    w = {ids[0]: 1.0, ids[1]: 3.0}
    cm = mapped.collect_metrics(weights=w)
    mine = cm[cm["wflow_id"] == "lm_plain"].drop(columns="wflow_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, mapped["lm_plain"].collect_metrics(weights=w))


def test_other_readers_lead_with_wflow_id(mapped):
    sel = mapped.collect_selections()
    assert list(sel.columns[:2]) == ["wflow_id", "outer_id"]
    assert sel.loc[sel.wflow_id == "lm_plain", "penalty"].isna().all()
    assert sel.loc[sel.wflow_id == "glm_tuned", "penalty"].notna().all()
    for reader in ("collect_inner_metrics", "collect_predictions"):
        out = getattr(mapped, reader)()
        assert list(out.columns[:2]) == ["wflow_id", "outer_id"], reader
    # the untuned workflow has no inner metrics
    assert set(mapped.collect_inner_metrics()["wflow_id"]) == {"glm_tuned"}
    notes = mapped.collect_notes()
    assert list(notes.columns[:2]) == ["wflow_id", "outer_id"]
    ag = mapped.agreement()
    assert ag.columns[0] == "wflow_id"
    tuned = ag[ag.wflow_id == "glm_tuned"]
    assert tuned["n"].sum() == 2


def test_extract_workflow_and_unknown_id(mapped, wfs):
    assert mapped.extract_workflow("lm_plain") is wfs["lm_plain"]
    with pytest.raises(KeyError, match="glm_tuned.*lm_plain"):
        mapped.extract_workflow("nope")
    with pytest.raises(KeyError):
        mapped["nope"]


# ---------------------------------------------------------------------------
# Ranking on outer metrics
# ---------------------------------------------------------------------------


def test_rank_results_minimize(mapped):
    ranked = mapped.rank_results("rmse")
    assert list(ranked.columns) == [
        "rank",
        "wflow_id",
        "route",
        "metric",
        "mean",
        "std_err",
        "n",
    ]
    assert list(ranked["rank"]) == [1, 2]
    assert ranked["mean"].is_monotonic_increasing
    cm = mapped.collect_metrics()
    for _, row in ranked.iterrows():
        ref = cm[(cm.wflow_id == row.wflow_id) & (cm.metric == "rmse")]["mean"].iloc[0]
        assert row["mean"] == pytest.approx(ref)
    assert ranked["route"].tolist() == [mapped.routes[w] for w in ranked["wflow_id"]]


def test_rank_results_maximize_and_default_metric(wfs, design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(
            wfs,
            design,
            tuner_args={"grid": GRID},
            metrics=metric_set(r_squared, rmse),
            seed=SEED,
        )
    ranked = res.rank_results()  # first metric of the run: r_squared, maximized
    assert set(ranked["metric"]) == {"r_squared"}
    assert ranked["mean"].is_monotonic_decreasing
    flipped = res.rank_results("r_squared", maximize=False)
    assert flipped["mean"].is_monotonic_increasing
    assert len(res.rank_results("rmse", n=1)) == 1
    with pytest.raises(ValueError, match="not in the outer metrics"):
        res.rank_results("mape")


# ---------------------------------------------------------------------------
# Failures: kept per workflow, named, and left out of stacked tables
# ---------------------------------------------------------------------------


def test_failed_workflow_named_and_left_out(design):
    two = WorkflowSet.from_workflows([_plain(), _plain("y ~ missing_col")], ids=["ok", "broken"])
    with pytest.warns(UserWarning, match="Workflow 'broken'.*outer folds failed"):
        res = nested_workflow_map(two, design, metrics=METRICS, seed=SEED)
    assert res["broken"].completed == [False, False]
    with pytest.warns(UserWarning, match="Workflow 'broken'.*no outer fold completed"):
        cm = res.collect_metrics()
    assert set(cm["wflow_id"]) == {"ok"}
    notes = res.collect_notes()
    assert "broken" in set(notes["wflow_id"])
    with pytest.warns(UserWarning, match="Workflow 'broken'"):
        ranked = res.rank_results("rmse")
    assert ranked["wflow_id"].tolist() == ["ok"]


def test_all_failed_raises(design):
    bad = WorkflowSet.from_workflows([_plain("y ~ missing_col")], ids=["broken"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(bad, design, metrics=METRICS)
    with pytest.raises(ValueError, match="No outer fold of any workflow completed"):
        res.collect_metrics()


def test_raise_mode_error_names_workflow(design):
    two = WorkflowSet.from_workflows([_plain(), _plain("y ~ missing_col")], ids=["ok", "broken"])
    with pytest.raises(Exception, match="Workflow 'broken'"):
        nested_workflow_map(two, design, metrics=METRICS, on_fold_error="raise")


# ---------------------------------------------------------------------------
# Selection rule shared, verbose, WorkflowSet method
# ---------------------------------------------------------------------------


def test_select_rule_applied_to_tuned_workflows(wfs, design):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(
            wfs,
            design,
            tuner_args={"grid": GRID},
            metrics=METRICS,
            select=SelectionRule("best", metric="mae"),
            seed=SEED,
        )
    assert res["glm_tuned"].procedure["select"]["metric"] == "mae"
    assert res["lm_plain"].procedure["select"] is None


def test_verbose_logs_each_workflow(wfs, design, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested_workflow_map(
            wfs, design, tuner_args={"grid": GRID}, metrics=METRICS, seed=SEED, verbose=True
        )
    out = capsys.readouterr().out
    assert "1 of 2 tuning: glm_tuned" in out
    assert "2 of 2 resampling: lm_plain" in out


def test_workflow_set_method_matches_function(wfs, design, mapped):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wfs.nested_workflow_map(
            design, fn="nested_tune_grid", tuner_args={"grid": GRID}, metrics=METRICS, seed=SEED
        )
    assert isinstance(res, NestedResultsSet)
    pd.testing.assert_frame_equal(res.collect_metrics(), mapped.collect_metrics())


def test_random_tuner_seed_pairing(design):
    pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 0.0)}}
    two = WorkflowSet.from_workflows([_tuned(), _tuned()], ids=["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = nested_workflow_map(
            two,
            design,
            fn="nested_tune_random",
            tuner_args={"param_info": pi, "size": 3},
            metrics=METRICS,
            seed=SEED,
        )
        hand = nested_tune_random(
            _tuned(), design, param_info=pi, size=3, metrics=METRICS, seed=SEED
        )
    # identical workflows under the shared seeds pick identical candidates
    pd.testing.assert_frame_equal(res["a"].collect_selections(), res["b"].collect_selections())
    pd.testing.assert_frame_equal(res["a"].collect_selections(), hand.collect_selections())
    assert [f.tuning_seed for f in res["a"].folds] == [f.tuning_seed for f in res["b"].folds]
