"""Adversarial-review regressions for nested_final_fit / workflow identity.

Each test pins a defect found while reviewing the gap-7 implementation:

* workflow identity missed differences hidden inside selector objects
  (``one_of("x1")`` vs ``one_of("x2")``), inside callables (two different
  lambdas) and inside non-dataclass recipe steps, so a different workflow
  passed the check (false negatives);
* identity refused a formula that differed only in whitespace around
  operators (false positive);
* the final fit built the inner resamples *before* setting the tuning seed,
  so a constructor drawing from the global NumPy RNG made the final model
  depend on ambient RNG state (R D-016: the tuning seed's scope is "construct
  the resamples and tune").

Real fits on a small synthetic frame, no mocks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import make_selector, recipe
from py_recipes.selectors import one_of, starts_with
from py_rsample import nested_resamples, vfold_cv
from py_tune import (
    NestedWorkflowMismatchError,
    nested_final_fit,
    nested_tune_grid,
    tune,
)
from py_tune.nested import _check_workflow_identity, _workflow_identity
from py_workflows import workflow
from py_yardstick import metric_set, rmse


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(3)
    n = 90
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 1.5 * df["x1"] - df["x2"] + rng.normal(scale=0.4, size=n)
    return df


def _rec_wf(rec):
    return workflow().add_recipe(rec).add_model(linear_reg())


def _differs(a, b) -> bool:
    return _workflow_identity(a) != _workflow_identity(b)


class TestIdentityFalseNegatives:
    @pytest.mark.parametrize("factory", [one_of, starts_with])
    def test_selector_arguments_are_part_of_identity(self, xy, factory):
        a = _rec_wf(recipe(xy, "y ~ .").step_normalize(factory("x1")))
        b = _rec_wf(recipe(xy, "y ~ .").step_normalize(factory("x2")))
        assert _differs(a, b)
        with pytest.raises(NestedWorkflowMismatchError):
            _check_workflow_identity(b, _workflow_identity(a))

    def test_make_selector_columns_are_part_of_identity(self, xy):
        a = _rec_wf(recipe(xy, "y ~ .").step_normalize(make_selector("include", ["x1"])))
        b = _rec_wf(recipe(xy, "y ~ .").step_normalize(make_selector("include", ["x2"])))
        assert _differs(a, b)

    def test_equal_selectors_built_twice_are_the_same(self, xy):
        a = _rec_wf(recipe(xy, "y ~ .").step_normalize(one_of("x1", "x2")))
        b = _rec_wf(recipe(xy, "y ~ .").step_normalize(one_of("x1", "x2")))
        assert not _differs(a, b)

    def test_different_lambdas_differ(self, xy):
        a = _rec_wf(recipe(xy, "y ~ .").step_impute_roll(["x1"], statistic=lambda v: np.nanmean(v)))
        b = _rec_wf(recipe(xy, "y ~ .").step_impute_roll(["x1"], statistic=lambda v: np.nanmax(v)))
        assert _differs(a, b)

    def test_closure_values_are_part_of_identity(self, xy):
        def make(q):
            return lambda v: np.nanquantile(v, q)

        a = _rec_wf(recipe(xy, "y ~ .").step_impute_roll(["x1"], statistic=make(0.25)))
        b = _rec_wf(recipe(xy, "y ~ .").step_impute_roll(["x1"], statistic=make(0.75)))
        c = _rec_wf(recipe(xy, "y ~ .").step_impute_roll(["x1"], statistic=make(0.25)))
        assert _differs(a, b)
        assert not _differs(a, c)

    def test_non_dataclass_step_settings_are_part_of_identity(self, xy):
        a = _rec_wf(recipe(xy, "y ~ .").step_select_block_permutation(outcome="y", n_repeats=30))
        b = _rec_wf(recipe(xy, "y ~ .").step_select_block_permutation(outcome="y", n_repeats=5))
        c = _rec_wf(recipe(xy, "y ~ .").step_select_block_permutation(outcome="y", n_repeats=30))
        assert _differs(a, b)
        assert not _differs(a, c)


class TestIdentityFalsePositives:
    def test_formula_whitespace_is_not_a_difference(self):
        a = workflow().add_formula("y~x1+x2").add_model(linear_reg(penalty=tune()))
        b = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=tune()))
        _check_workflow_identity(b, _workflow_identity(a))

    def test_formula_terms_still_differ(self):
        a = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=tune()))
        b = workflow().add_formula("y ~ x1").add_model(linear_reg(penalty=tune()))
        with pytest.raises(NestedWorkflowMismatchError):
            _check_workflow_identity(b, _workflow_identity(a))


def global_rng_vfold(data, v=3):
    """An inner constructor that draws its fold assignment from np.random."""
    return vfold_cv(data, v=v, seed=int(np.random.randint(0, 2**31 - 1)))


class TestTuningSeedCoversInnerConstruction:
    def test_final_fit_does_not_depend_on_ambient_rng(self, xy):
        wf = (
            workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(linear_reg(penalty=tune(), mixture=1.0).set_engine("sklearn"))
        )
        design = nested_resamples(
            xy,
            vfold_cv,
            inside=global_rng_vfold,
            outside_args=dict(v=3, seed=5),
            inside_args=dict(v=3),
            validate="off",
        )
        res = nested_tune_grid(
            wf,
            design,
            grid=pd.DataFrame({"penalty": [0.001, 0.05, 0.2, 0.5]}),
            metrics=metric_set(rmse),
            seed=21,
        )
        np.random.seed(1)
        f1 = nested_final_fit(res, wf, inside=global_rng_vfold)
        np.random.seed(999)
        f2 = nested_final_fit(res, wf, inside=global_rng_vfold)
        m1 = f1.extract_tune_results().metrics.sort_values(
            [".config", "id"] if "id" in f1.tuning.metrics else [".config"]
        )
        m2 = f2.extract_tune_results().metrics.sort_values(
            [".config", "id"] if "id" in f2.tuning.metrics else [".config"]
        )
        np.testing.assert_allclose(
            m1["value"].to_numpy(dtype=float), m2["value"].to_numpy(dtype=float)
        )
        assert f1.selected == f2.selected


def test_new_selection_names_are_exported():
    import py_tune
    from py_tune.selection import DesirabilityGoal, select_by_desirability

    assert py_tune.DesirabilityGoal is DesirabilityGoal
    assert py_tune.select_by_desirability is select_by_desirability
    for name in (
        "DesirabilityGoal",
        "select_by_desirability",
        "nested_final_fit",
        "extract_procedure",
        "NestedFinalFit",
        "NestedWorkflowMismatchError",
    ):
        assert name in py_tune.__all__
