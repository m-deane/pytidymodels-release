"""Tests for per-group (panel) nested tuning (gap 5 of _md/nestedtune_nested_cv_spec.md).

Real fits on a small synthetic panel, no mocks: three daily series of 200 rows
with different slopes, plus one series of 25 rows that must be skipped.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_parsnip.engine_registry import ENGINE_REGISTRY
from py_parsnip.engines.sklearn_linear_reg import SklearnLinearEngine
from py_rsample import nested_resamples, time_series_cv
from py_tune import NestedTuneResults, SelectionRule, nested_tune, tune
from py_workflows import workflow
from py_workflowsets import (
    NestedTuneGroupResults,
    WorkflowSet,
    WorkflowSetNestedTuneResults,
    nested_tune_per_group,
)
from py_yardstick import mae, metric_set, rmse

METRICS = metric_set(rmse, mae)
GRID = pd.DataFrame({"penalty": [0.001, 0.1, 1.0], "mixture": [0.0, 0.0, 0.0]})
OUTSIDE_ARGS = dict(date_column="date", initial=140, assess=20, slice_limit=2)
INSIDE_ARGS = dict(date_column="date", initial=80, assess=20, slice_limit=2)
SLOPES = {"a": 1.0, "b": -2.0, "c": 3.5}


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    frames = []
    for gid, (name, slope) in enumerate(SLOPES.items()):
        n = 200
        x = rng.normal(size=n)
        frames.append(
            pd.DataFrame(
                {
                    "series": name,
                    "gnum": float(gid),
                    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
                    "x": x,
                    "y": slope * x + rng.normal(scale=0.3, size=n),
                }
            )
        )
    short = 25
    xs = rng.normal(size=short)
    frames.append(
        pd.DataFrame(
            {
                "series": "short",
                "gnum": 9.0,
                "date": pd.date_range("2022-01-01", periods=short, freq="D"),
                "x": xs,
                "y": xs + rng.normal(scale=0.3, size=short),
            }
        )
    )
    return pd.concat(frames, ignore_index=True)


def _wf(engine="sklearn", formula="y ~ x"):
    return (
        workflow()
        .add_formula(formula)
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine(engine))
    )


def _run(panel, wf=None, **kw):
    args = dict(
        outside=time_series_cv,
        outside_args=OUTSIDE_ARGS,
        inside=time_series_cv,
        inside_args=INSIDE_ARGS,
        tuner="grid",
        tuner_args={"grid": GRID},
        metrics=METRICS,
        seed=17,
    )
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nested_tune_per_group(wf if wf is not None else _wf(), panel, "series", **args)


def _group_seeds(seed, groups):
    """Independent re-derivation of the documented per-group seed scheme."""
    children = np.random.SeedSequence(seed).spawn(len(groups))
    return {g: int(c.generate_state(1)[0]) for g, c in zip(sorted(groups), children)}


def _outer_values(res: NestedTuneResults, metric="rmse"):
    out = []
    for f in res.folds:
        m = f.outer_metrics
        out.append(float(m.loc[m["metric"] == metric, "value"].iloc[0]))
    return out


# A real sklearn engine that records which series each fit trained on.
class _SeriesRecordingEngine(SklearnLinearEngine):
    seen: list = []

    def fit(self, spec, molded, original_training_data=None):
        type(self).seen.append(tuple(sorted(original_training_data["series"].unique())))
        return super().fit(spec, molded, original_training_data)


@pytest.fixture(scope="module", autouse=True)
def _register_test_engine():
    """Register the test-only ``sklearn_series_recorder`` engine for this module only.

    Registering at import time leaked the engine into the global
    ``ENGINE_REGISTRY`` for every later test in the process (it broke
    ``tests/test_architecture/test_engine_compliance.py``). ``MonkeyPatch``
    removes the entry on teardown, or restores any prior one.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(
            ENGINE_REGISTRY, ("linear_reg", "sklearn_series_recorder"), _SeriesRecordingEngine
        )
        yield


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def test_result_type_is_frozen(panel):
    res = _run(panel)
    assert isinstance(res, NestedTuneGroupResults)
    assert set(res.by_group) == set(SLOPES)
    assert all(isinstance(r, NestedTuneResults) for r in res.by_group.values())
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.skipped = {}


def test_missing_group_col_raises(panel):
    with pytest.raises(ValueError, match="group_col"):
        _run(panel.drop(columns="series"))


def test_bad_on_group_error_raises(panel):
    with pytest.raises(ValueError, match="on_group_error"):
        _run(panel, on_group_error="ignore")


def test_per_group_prep_false_is_refused(panel):
    with pytest.raises(ValueError, match="pooled"):
        _run(panel, per_group_prep=False)


# ---------------------------------------------------------------------------
# 1. Each group's record equals nested_tune on that group's rows alone
# ---------------------------------------------------------------------------


def test_group_record_matches_single_nested_tune(panel):
    res = _run(panel)
    seeds = _group_seeds(17, panel["series"].unique())
    for name in SLOPES:
        rows = panel[panel["series"] == name]
        nr = nested_resamples(
            rows,
            time_series_cv,
            inside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside_args=INSIDE_ARGS,
        )
        expected = nested_tune(
            _wf(), nr, tuner="grid", tuner_args={"grid": GRID}, metrics=METRICS, seed=seeds[name]
        )
        got = res.by_group[name]
        assert got.procedure["seed"] == seeds[name]
        assert got.outer_ids == expected.outer_ids
        np.testing.assert_allclose(_outer_values(got), _outer_values(expected), atol=1e-12)
        assert [f.selected for f in got.folds] == [f.selected for f in expected.folds]


def test_seed_none_records_none(panel):
    res = _run(panel, seed=None)
    assert all(r.procedure["seed"] is None for r in res.by_group.values())


# ---------------------------------------------------------------------------
# 2. The short group is skipped with a reason and no fit runs on it
# ---------------------------------------------------------------------------


def test_short_group_is_skipped_with_warning_and_not_fitted(panel):
    _SeriesRecordingEngine.seen = []
    with pytest.warns(UserWarning, match="short"):
        res = nested_tune_per_group(
            _wf("sklearn_series_recorder"),
            panel,
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={"grid": GRID},
            metrics=METRICS,
        )
    assert "short" in res.skipped
    assert "25 rows" in res.skipped["short"] and "min_group_size=30" in res.skipped["short"]
    assert "short" not in res.by_group
    assert ("short",) not in _SeriesRecordingEngine.seen


def test_group_whose_design_is_too_small_is_skipped(panel):
    # min_group_size lets "short" through, but 25 rows cannot hold the design.
    res = _run(panel, min_group_size=10)
    assert "short" in res.skipped
    assert "design" in res.skipped["short"]


def test_single_outer_split_is_skipped(panel):
    one = dict(OUTSIDE_ARGS, slice_limit=1)
    res = _run(panel, outside_args=one)
    assert set(res.skipped) == set(SLOPES) | {"short"}
    assert all("outer" in reason for g, reason in res.skipped.items() if g != "short")
    with pytest.raises(ValueError, match="no group"):
        res.collect_metrics()


# ---------------------------------------------------------------------------
# 3. No leakage: every fit sees exactly one series
# ---------------------------------------------------------------------------


def test_every_fit_sees_exactly_one_group(panel):
    _SeriesRecordingEngine.seen = []
    _run(panel, wf=_wf("sklearn_series_recorder"))
    seen = _SeriesRecordingEngine.seen
    # 3 groups x 2 outer x (2 inner x 3 candidates + 1 outer fit) = 42 fits.
    assert len(seen) == 3 * 2 * (2 * 3 + 1)
    assert all(len(s) == 1 for s in seen)
    assert {s[0] for s in seen} == set(SLOPES)


# ---------------------------------------------------------------------------
# 4. n_jobs does not change results
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_n_jobs_does_not_change_results(panel):
    seq = _run(panel, n_jobs=1)
    par = _run(panel, n_jobs=2)
    pd.testing.assert_frame_equal(seq.collect_metrics(), par.collect_metrics())
    pd.testing.assert_frame_equal(seq.collect_selections(), par.collect_selections())


# ---------------------------------------------------------------------------
# 5. collect_metrics / collect_selections shape
# ---------------------------------------------------------------------------


def test_collect_metrics_has_leading_group_column(panel):
    res = _run(panel)
    cm = res.collect_metrics()
    assert cm.columns[0] == "group"
    assert len(cm) == 3 * 2
    assert set(zip(cm["group"], cm["metric"])) == {(g, m) for g in SLOPES for m in ("rmse", "mae")}
    for g in SLOPES:
        own = res.by_group[g].collect_metrics()
        mine = cm[cm["group"] == g].drop(columns="group").reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, own)


def test_collect_metrics_unsummarized_and_selections(panel):
    res = _run(panel)
    raw = res.collect_metrics(summarize=False)
    assert list(raw.columns[:2]) == ["group", "outer_id"]
    assert len(raw) == 3 * 2 * 2
    sel = res.collect_selections()
    assert sel.columns[0] == "group"
    assert len(sel) == 3 * 2
    assert {"penalty", "mixture"} <= set(sel.columns)


def test_collect_notes_has_group_column(panel):
    res = _run(panel)
    notes = res.collect_notes()
    assert list(notes.columns[:2]) == ["group", "outer_id"]


# ---------------------------------------------------------------------------
# 6. agreement
# ---------------------------------------------------------------------------


def test_agreement_by_group_and_pooled(panel):
    res = _run(panel)
    per = res.agreement()
    assert per.columns[0] == "group"
    for g in SLOPES:
        assert per.loc[per["group"] == g, "n"].sum() == 2
    pooled = res.agreement(by_group=False)
    assert "group" not in pooled.columns
    total = sum(sum(r.completed) for r in res.by_group.values())
    assert pooled["n"].sum() == total == 6
    np.testing.assert_allclose(pooled["prop"].sum(), 1.0)
    # Pooled counts equal the per-group counts summed over groups.
    keys = ["penalty", "mixture"]
    summed = per.groupby(keys)["n"].sum().sort_index()
    np.testing.assert_array_equal(pooled.set_index(keys)["n"].sort_index().values, summed.values)


# ---------------------------------------------------------------------------
# 7. Compute warning
# ---------------------------------------------------------------------------


def test_compute_warning_above_threshold(panel):
    # 3 groups x 2 outer x 2 inner x 3 candidates = 36 inner fits.
    with pytest.warns(UserWarning, match="36 inner fits"):
        nested_tune_per_group(
            _wf(),
            panel[panel["series"] != "short"],
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={"grid": GRID},
            metrics=METRICS,
            compute_warn_threshold=35,
        )


def test_no_compute_warning_below_threshold(panel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested_tune_per_group(
            _wf(),
            panel[panel["series"] != "short"],
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={"grid": GRID},
            metrics=METRICS,
            compute_warn_threshold=36,
        )


def test_candidate_count_for_integer_grid(panel):
    # grid=2 levels over 2 params = 4 candidates: 3 x 2 x 2 x 4 = 48 inner fits.
    with pytest.warns(UserWarning, match="48 inner fits"):
        nested_tune_per_group(
            _wf(),
            panel[panel["series"] != "short"],
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={
                "grid": 2,
                "param_info": {
                    "penalty": {"range": (0.001, 1.0), "trans": "log"},
                    "mixture": {"range": (0.0, 1.0)},
                },
            },
            metrics=METRICS,
            compute_warn_threshold=10,
        )


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_group_error_recorded_or_raised(panel):
    # A workflow without tune() makes nested_tune refuse every group.
    plain = workflow().add_formula("y ~ x").add_model(linear_reg().set_engine("sklearn"))
    res = _run(panel, wf=plain)
    assert not res.by_group
    assert all("tune()" in res.skipped[g] for g in SLOPES)
    with pytest.raises(ValueError, match="tune\\(\\)"):
        _run(panel, wf=plain, on_group_error="raise")


def test_group_with_every_outer_fold_failed_does_not_break_the_panel_tables(panel):
    # Regression: a group whose nested_tune ran but whose every outer fold failed
    # stayed in by_group, so every panel reader raised "no outer fold completed"
    # even though the other groups tuned fine. It must be listed in skipped instead.
    broken = panel.copy()
    broken.loc[broken["series"] == "b", "x"] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = nested_tune_per_group(
            _wf(),
            broken,
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner="grid",
            tuner_args={"grid": GRID},
            metrics=METRICS,
            seed=17,
        )
    assert "b" not in res.by_group
    assert "every outer fold failed" in res.skipped["b"]
    assert sorted(res.by_group) == ["a", "c"]
    assert any("'b'" in str(w.message) and "failed" in str(w.message) for w in caught)
    metrics = res.collect_metrics()
    assert set(metrics["group"]) == {"a", "c"}
    assert set(res.collect_selections()["group"]) == {"a", "c"}
    assert set(res.agreement()["group"]) == {"a", "c"}


def test_select_rule_is_forwarded(panel):
    res = _run(panel, select=SelectionRule("best", metric="mae"))
    assert all(r.procedure["select"]["metric"] == "mae" for r in res.by_group.values())


# ---------------------------------------------------------------------------
# 8. WorkflowSet method
# ---------------------------------------------------------------------------


def test_workflow_set_matches_single_calls(panel):
    wf_a = _wf(formula="y ~ x")
    wf_b = _wf(formula="y ~ x + gnum")
    wfs = WorkflowSet.from_workflows([wf_a, wf_b], ids=["lin_x", "lin_xg"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wfs.nested_tune_per_group(
            panel,
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={"grid": GRID},
            metrics=METRICS,
            seed=17,
        )
    assert isinstance(res, WorkflowSetNestedTuneResults)
    assert list(res.by_workflow) == ["lin_x", "lin_xg"]
    cm = res.collect_metrics()
    assert list(cm.columns[:2]) == ["wflow_id", "group"]
    for wid, wf in [("lin_x", wf_a), ("lin_xg", wf_b)]:
        single = _run(panel, wf=wf)
        mine = cm[cm["wflow_id"] == wid].drop(columns="wflow_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, single.collect_metrics())
    assert list(res.collect_selections().columns[:2]) == ["wflow_id", "group"]
    assert list(res.agreement().columns[:2]) == ["wflow_id", "group"]
    assert "group" not in res.agreement(by_group=False).columns
    sk = res.skipped
    assert list(sk.columns) == ["wflow_id", "group", "reason"]
    assert set(sk["group"]) == {"short"} and len(sk) == 2


def test_workflow_set_per_workflow_tuner_args(panel):
    wfs = WorkflowSet.from_workflows([_wf(), _wf(formula="y ~ x + gnum")], ids=["p", "q"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wfs.nested_tune_per_group(
            panel,
            "series",
            outside=time_series_cv,
            outside_args=OUTSIDE_ARGS,
            inside=time_series_cv,
            inside_args=INSIDE_ARGS,
            tuner_args={"p": {"grid": GRID}, "q": {"grid": GRID.iloc[:1]}},
            metrics=METRICS,
        )
    q_sel = res.by_workflow["q"].collect_selections()
    assert set(q_sel["penalty"]) == {0.001}
