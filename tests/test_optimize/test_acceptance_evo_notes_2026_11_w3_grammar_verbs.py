"""Verbs that build an OptSpec one piece at a time.

``add_decision`` adds one decision variable per call, the way a recipe adds one
step per call. ``set_args`` carries the keyword arguments of the entry point that
``fit()`` calls (``group``, ``fixed``, ``reduce`` and the rest), the way
``ModelSpec.set_args`` carries engine arguments. The existing verbs and the
``opt_spec(decision_vars=...)`` argument keep working.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from py_optimize import OptSpec, opt_spec, optimize_inputs, optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

BASELINE = {"spend": 0.0, "p": 0.0}
ENGINE = {"seed": 1, "max_evals": 30}


def _panel():
    rng = np.random.default_rng(0)
    frames = []
    for store, slope in (("A", 2.0), ("B", 1.0)):
        spend = np.linspace(0.0, 5.0, 40)
        p = rng.normal(size=40)
        frames.append(
            pd.DataFrame({"store": store, "y": slope * spend + 0.5 * p, "spend": spend, "p": p})
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def nested_fit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            workflow()
            .add_formula("y ~ spend + p")
            .add_model(linear_reg())
            .fit_nested(_panel(), group_col="store", min_group_size=30)
        )


@pytest.fixture(scope="module")
def fit(nested_fit):
    return nested_fit.group_fits["A"]


def _quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def test_add_decision_builds_the_same_search_as_the_dict(fit):
    start = opt_spec(fit, baseline=BASELINE)
    one = start.add_decision("spend", (0.0, 5.0))
    two = one.add_decision("p", (-1.0, 1.0))

    assert isinstance(one, OptSpec) and one is not start and two is not one
    assert not start.decision_vars
    assert list(one.decision_vars) == ["spend"]
    assert list(two.decision_vars) == ["spend", "p"]

    wrapped = _quiet(lambda: two.set_engine("differential_evolution", **ENGINE).fit())
    direct = _quiet(
        lambda: optimize_inputs(
            fit,
            BASELINE,
            {"spend": (0.0, 5.0), "p": (-1.0, 1.0)},
            method="differential_evolution",
            **ENGINE,
        )
    )
    assert_frame_equal(wrapped.tidy(), direct.tidy())
    assert_frame_equal(wrapped.history, direct.history)


def test_add_decision_extends_a_dict_given_to_opt_spec_and_refuses_a_repeat(fit):
    spec = opt_spec(fit, baseline=BASELINE, decision_vars={"spend": (0.0, 5.0)})
    assert list(spec.add_decision("p", (-1.0, 1.0)).decision_vars) == ["spend", "p"]
    with pytest.raises(ValueError, match="spend"):
        spec.add_decision("spend", (0.0, 1.0))


def test_set_args_group_runs_a_path_search_on_a_nested_fit(nested_fit):
    horizon = pd.DataFrame({"spend": [0.0, 0.0, 0.0], "p": [0.0, 0.0, 0.0]})
    decision = {"spend": (0.0, 5.0)}
    spec = opt_spec(nested_fit, decision_vars=decision, new_data=horizon)
    chosen = spec.set_args(group="B", reduce="mean")

    assert isinstance(chosen, OptSpec) and chosen is not spec
    wrapped = _quiet(lambda: chosen.set_engine("differential_evolution", **ENGINE).fit())
    direct = _quiet(
        lambda: optimize_path(
            nested_fit,
            horizon,
            decision,
            group="B",
            reduce="mean",
            method="differential_evolution",
            **ENGINE,
        )
    )
    assert_frame_equal(wrapped.glance(), direct.glance())
    assert_frame_equal(wrapped.path_table(), direct.path_table())


def test_set_args_fixed_and_expected_signs_reach_optimize_inputs(fit):
    decision = {"spend": (0.0, 5.0)}
    spec = (
        opt_spec(fit, baseline=BASELINE, decision_vars=decision)
        .set_args(fixed={"p": 2.0})
        .set_args(expected_signs={"spend": 1})
    )
    wrapped = _quiet(spec.fit)
    direct = _quiet(
        lambda: optimize_inputs(
            fit, BASELINE, decision, fixed={"p": 2.0}, expected_signs={"spend": 1}
        )
    )
    plain = _quiet(lambda: optimize_inputs(fit, BASELINE, decision))
    assert wrapped.predicted == pytest.approx(direct.predicted)
    assert wrapped.predicted != pytest.approx(plain.predicted)
    assert_frame_equal(wrapped.sign_check, direct.sign_check)
    assert len(wrapped.sign_check) == 1


def test_set_args_refuses_a_name_no_entry_point_takes(fit):
    spec = opt_spec(fit, baseline=BASELINE, decision_vars={"spend": (0.0, 5.0)})
    with pytest.raises(ValueError, match="grop"):
        spec.set_args(grop="A")


def test_fit_names_an_argument_the_chosen_entry_point_does_not_take(fit):
    spec = opt_spec(fit, baseline=BASELINE, decision_vars={"spend": (0.0, 5.0)}).set_args(
        reduce="mean"
    )
    with pytest.raises(ValueError, match="reduce"):
        _quiet(spec.fit)
