"""Tests for nested_final_fit / extract_procedure (gap 7 of _md/nestedtune_gap_review.md).

Mirrors R nestedtune ``nested_final_fit()`` (R/nested-final-fit.R),
``extract_procedure()`` (R/extract-procedure.R) and the workflow-identity check
(R/workflow-identity.R). Real fits on a small synthetic frame, no mocks: every
final fit is compared with the procedure replayed by hand on all the rows.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_rsample import nested_resamples, time_series_cv, vfold_cv
from py_tune import (
    NestedFinalFit,
    NestedTuneResults,
    NestedWorkflowMismatchError,
    SelectionRule,
    extract_procedure,
    finalize_workflow,
    nested_final_fit,
    nested_fit_resamples,
    nested_tune_grid,
    nested_tune_random,
    tune,
    tune_grid,
    tune_random,
)
from py_tune.tune import TuneResults
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse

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
    rng = np.random.default_rng(7)
    n = 150
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)
    df["date"] = pd.date_range("2022-01-01", periods=n, freq="D")
    return df


@pytest.fixture(scope="module")
def xy(data):
    return data.drop(columns="date")


@pytest.fixture(scope="module")
def design(xy):
    return nested_resamples(
        xy,
        vfold_cv,
        inside=vfold_cv,
        outside_args=dict(v=3, seed=11),
        inside_args=dict(v=4, seed=12),
    )


def _wf(engine="sklearn", formula="y ~ x1 + x2"):
    return (
        workflow()
        .add_formula(formula)
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine(engine))
    )


@pytest.fixture(scope="module")
def grid_results(design):
    return nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, seed=3)


@pytest.fixture(scope="module")
def grid_final(grid_results, xy):
    return nested_final_fit(grid_results, _wf(), xy)


def _final_seeds(seed):
    """Independent re-derivation of the documented final-fit seed scheme."""
    ss = np.random.SeedSequence(seed, spawn_key=(2**32 - 1,))
    t, f = ss.spawn(2)
    return int(t.generate_state(1)[0]), int(f.generate_state(1)[0])


def _hand_final(wf, data, inner, tuner_fn, kwargs, seed, takes_seed, rule):
    """The procedure replayed by hand on all the rows."""
    state = np.random.get_state()
    try:
        t_seed, f_seed = _final_seeds(seed)
        np.random.seed(t_seed)
        kw = dict(kwargs)
        if takes_seed:
            kw["seed"] = t_seed
        res = tuner_fn(wf, inner, metrics=METRICS, n_jobs=1, **kw)
        selected = rule.select(res)
        np.random.seed(f_seed)
        fitted = finalize_workflow(wf, selected).fit(data)
    finally:
        np.random.set_state(state)
    return selected, fitted, res


# ---------------------------------------------------------------------------
# The recorded procedure
# ---------------------------------------------------------------------------


class TestProcedureRecord:
    def test_procedure_records_everything_needed_to_replay(self, grid_results):
        proc = grid_results.procedure
        assert proc["tuner"] == "grid"
        assert set(proc["tuner_args"]) == {"grid"}
        assert proc["metrics"] == ["rmse", "mae"]
        assert proc["metric_set"] is METRICS
        assert proc["select"]["rule"] == "best" and proc["select"]["metric"] == "rmse"
        assert proc["seed"] == 3
        assert proc["inside"] == {"constructor": "vfold_cv", "kwargs": {"v": 4, "seed": 12}}
        ident = proc["workflow_identity"]
        assert ident["preprocessor"] == {
            "kind": "formula",
            "formula": "y~x1+x2",
        }  # whitespace-normalised
        assert ident["model"]["model_type"] == "linear_reg"
        assert ident["model"]["engine"] == "sklearn"
        assert ident["model"]["args"]["penalty"].startswith("tune(")

    def test_extract_procedure_on_results_is_a_copy(self, grid_results):
        proc = extract_procedure(grid_results)
        assert proc == grid_results.extract_procedure()
        proc["tuner"] = "random"
        proc["inside"]["kwargs"]["v"] = 99
        assert grid_results.procedure["tuner"] == "grid"
        assert grid_results.procedure["inside"]["kwargs"]["v"] == 4

    def test_extract_procedure_refuses_other_objects(self):
        with pytest.raises(TypeError, match="extract_procedure"):
            extract_procedure(1)

    def test_fit_resamples_procedure_names_no_rule(self, design):
        wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
        res = nested_fit_resamples(wf, design, metrics=METRICS)
        proc = extract_procedure(res)
        assert proc["tuner"] == "fit_resamples" and proc["select"] is None
        assert proc["inside"]["constructor"] == "vfold_cv"


# ---------------------------------------------------------------------------
# The final fit
# ---------------------------------------------------------------------------


class TestFinalFitGrid:
    def test_returns_final_fit_object(self, grid_final):
        assert isinstance(grid_final, NestedFinalFit)
        assert set(grid_final.selected) == {"penalty", "mixture"}
        assert isinstance(grid_final.extract_tune_results(), TuneResults)

    def test_matches_hand_replay_on_all_rows(self, grid_final, xy):
        inner = vfold_cv(xy, v=4, seed=12)
        selected, fitted, res = _hand_final(
            _wf(), xy, inner, tune_grid, {"grid": GRID}, 3, False, SelectionRule("best", "rmse")
        )
        assert grid_final.selected == selected
        pd.testing.assert_frame_equal(
            grid_final.extract_tune_results().collect_metrics(), res.collect_metrics()
        )
        new = xy.iloc[:10]
        pd.testing.assert_frame_equal(grid_final.predict(new), fitted.predict(new))

    def test_inner_resamples_were_built_on_all_rows(self, grid_final, xy):
        tuned = grid_final.extract_tune_results()
        n_rows = {len(s.training()) + len(s.testing()) for s in tuned.resamples}
        assert n_rows == {len(xy)}

    def test_seeds_follow_documented_scheme(self, grid_final):
        assert (grid_final.tuning_seed, grid_final.fit_seed) == _final_seeds(3)

    def test_extract_procedure_on_final_fit(self, grid_final, grid_results):
        proc = extract_procedure(grid_final)
        assert proc == grid_final.extract_procedure()
        for key in ("tuner", "tuner_args", "metrics", "select", "seed", "inside"):
            assert proc[key] == grid_results.procedure[key]

    def test_extract_workflow_returns_fitted_workflow(self, grid_final, xy):
        wf_fit = grid_final.extract_workflow()
        pd.testing.assert_frame_equal(wf_fit.predict(xy.iloc[:5]), grid_final.predict(xy.iloc[:5]))
        assert grid_final.workflow_fit is wf_fit

    def test_data_defaults_to_design_data(self, grid_results, grid_final, xy):
        again = nested_final_fit(grid_results, _wf())
        assert again.selected == grid_final.selected
        pd.testing.assert_frame_equal(again.predict(xy.iloc[:5]), grid_final.predict(xy.iloc[:5]))

    def test_replay_from_procedure_dict(self, grid_results, grid_final, xy):
        again = nested_final_fit(extract_procedure(grid_results), _wf(), xy)
        assert again.selected == grid_final.selected
        pd.testing.assert_frame_equal(again.predict(xy.iloc[:5]), grid_final.predict(xy.iloc[:5]))

    def test_procedure_dict_needs_data(self, grid_results):
        with pytest.raises(ValueError, match="data"):
            nested_final_fit(extract_procedure(grid_results), _wf())

    def test_bad_results_type(self, xy):
        with pytest.raises(TypeError, match="NestedTuneResults"):
            nested_final_fit("nope", _wf(), xy)

    def test_original_workflow_unchanged(self, grid_results, xy):
        wf = _wf()
        nested_final_fit(grid_results, wf, xy)
        assert wf.spec.args["penalty"].__class__.__name__ == "TuneParameter"


class TestSelectionAndSeededTuners:
    def test_one_std_err_rule_is_replayed(self, design, xy):
        rule = SelectionRule("one_std_err", "rmse", order_by=["penalty"], descending=[True])
        res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule, seed=5)
        final = nested_final_fit(res, _wf(), xy)
        inner = vfold_cv(xy, v=4, seed=12)
        selected, _, _ = _hand_final(_wf(), xy, inner, tune_grid, {"grid": GRID}, 5, False, rule)
        assert final.selected == selected
        assert final.extract_procedure()["select"]["rule"] == "one_std_err"

    def test_random_tuner_is_seeded_and_reproducible(self, design, xy):
        res = nested_tune_random(
            _wf(), design, param_info=PARAM_INFO, size=4, metrics=METRICS, seed=21
        )
        before = np.random.get_state()[1].copy()
        a = nested_final_fit(res, _wf(), xy)
        assert np.array_equal(np.random.get_state()[1], before)
        b = nested_final_fit(res, _wf(), xy)
        assert a.selected == b.selected
        inner = vfold_cv(xy, v=4, seed=12)
        selected, fitted, _ = _hand_final(
            _wf(),
            xy,
            inner,
            tune_random,
            {"param_info": PARAM_INFO, "size": 4},
            21,
            True,
            SelectionRule("best", "rmse"),
        )
        assert a.selected == selected
        pd.testing.assert_frame_equal(a.predict(xy.iloc[:5]), fitted.predict(xy.iloc[:5]))

    def test_unseeded_run_records_no_seeds(self, design, xy):
        res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS)
        final = nested_final_fit(res, _wf(), xy)
        assert final.tuning_seed is None and final.fit_seed is None


class TestTimeSeriesInner:
    def test_time_series_inner_rebuilt_on_full_data(self, data):
        nr = nested_resamples(
            data,
            time_series_cv,
            inside=time_series_cv,
            outside_args=dict(date_column="date", initial=90, assess=20, slice_limit=2),
            inside_args=dict(date_column="date", initial=50, assess=10, slice_limit=3),
            date_column="date",
        )
        res = nested_tune_grid(_wf(), nr, grid=GRID, metrics=METRICS, seed=1)
        final = nested_final_fit(res, _wf(), data)
        tuned = final.extract_tune_results()
        # The inner design is the recorded spec applied to every row.
        expected = time_series_cv(data, date_column="date", initial=50, assess=10, slice_limit=3)
        got = list(tuned.resamples)
        assert len(got) == len(list(expected)) == 3
        for g, e in zip(got, expected):
            assert np.array_equal(np.asarray(g.split.in_id), np.asarray(e.split.in_id))
            assert np.array_equal(np.asarray(g.split.out_id), np.asarray(e.split.out_id))
        assert got[0].split.data is data


class TestUntuned:
    def test_fit_resamples_results_fit_workflow_as_given(self, design, xy):
        wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
        res = nested_fit_resamples(wf, design, metrics=METRICS, seed=2)
        final = nested_final_fit(res, wf, xy)
        assert final.selected == {}
        assert final.tuning is None
        direct = wf.fit(xy)
        pd.testing.assert_frame_equal(final.predict(xy.iloc[:5]), direct.predict(xy.iloc[:5]))
        with pytest.raises(ValueError, match="no tuning run"):
            final.extract_tune_results()


class TestInsideConstructor:
    def test_unknown_constructor_needs_inside(self, xy):
        def my_inner(df, **kw):
            return vfold_cv(df, **kw)

        nr = nested_resamples(
            xy,
            vfold_cv,
            inside=my_inner,
            outside_args=dict(v=3, seed=11),
            inside_args=dict(v=4, seed=12),
        )
        res = nested_tune_grid(_wf(), nr, grid=GRID, metrics=METRICS, seed=3)
        with pytest.raises(ValueError, match="my_inner"):
            nested_final_fit(res, _wf(), xy)
        with pytest.raises(ValueError, match="my_inner"):
            nested_final_fit(res, _wf(), xy, inside=vfold_cv)
        final = nested_final_fit(res, _wf(), xy, inside=my_inner)
        ref = nested_final_fit(
            nested_tune_grid(
                _wf(),
                nested_resamples(
                    xy,
                    vfold_cv,
                    inside=vfold_cv,
                    outside_args=dict(v=3, seed=11),
                    inside_args=dict(v=4, seed=12),
                ),
                grid=GRID,
                metrics=METRICS,
                seed=3,
            ),
            _wf(),
            xy,
        )
        assert final.selected == ref.selected


class TestRefusals:
    def test_no_completed_fold_refused(self, grid_results, xy):
        failed = dataclasses.replace(
            grid_results,
            folds=tuple(dataclasses.replace(f, completed=False) for f in grid_results.folds),
        )
        with pytest.raises(ValueError, match="no outer fold completed"):
            nested_final_fit(failed, _wf(), xy)

    def test_rebuilt_identical_workflow_accepted(self, grid_results, xy):
        rebuilt = (
            workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
        )
        assert nested_final_fit(grid_results, rebuilt, xy).selected

    @pytest.mark.parametrize(
        "other, what",
        [
            (lambda: _wf(formula="y ~ x1"), "preprocessor"),
            (lambda: _wf(engine="statsmodels"), "model"),
            (
                lambda: workflow()
                .add_formula("y ~ x1 + x2")
                .add_model(linear_reg(penalty=tune(), mixture=0.5).set_engine("sklearn")),
                "model",
            ),
            (
                lambda: workflow()
                .add_recipe(recipe().step_normalize())
                .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")),
                "preprocessor",
            ),
        ],
    )
    def test_different_workflow_refused(self, grid_results, xy, other, what):
        with pytest.raises(NestedWorkflowMismatchError, match=what):
            nested_final_fit(grid_results, other(), xy)

    def test_mismatch_is_a_value_error(self):
        assert issubclass(NestedWorkflowMismatchError, ValueError)

    def test_recipe_identity_ignores_object_identity(self, xy):
        def rec_wf():
            return (
                workflow()
                .add_recipe(recipe(xy, "y ~ x1 + x2").step_normalize())
                .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
            )

        nr = nested_resamples(
            xy,
            vfold_cv,
            inside=vfold_cv,
            outside_args=dict(v=3, seed=11),
            inside_args=dict(v=4, seed=12),
        )
        res = nested_tune_grid(rec_wf(), nr, grid=GRID, metrics=METRICS, seed=4)
        final = nested_final_fit(res, rec_wf(), xy)
        assert set(final.selected) == {"penalty", "mixture"}
        assert final.predict(xy.iloc[:3]).shape[0] == 3
        assert isinstance(res, NestedTuneResults)
