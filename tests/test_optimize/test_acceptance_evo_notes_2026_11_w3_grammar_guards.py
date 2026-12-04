"""OptSpec holds its own inputs and refuses what it cannot run."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_optimize import opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow


@pytest.fixture(scope="module")
def fit():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 4.0, 40)
    z = rng.normal(size=40)
    data = pd.DataFrame({"x": x, "z": z, "y": 2.0 * x + z})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)


BASELINE = {"x": 0.0, "z": 0.0}


def test_spec_does_not_follow_later_changes_to_the_callers_dicts(fit):
    decision = {"x": (0.0, 4.0)}
    baseline = dict(BASELINE)
    cap = {"coef": {"x": 1.0}, "ub": 3.0}
    spec = opt_spec(fit, baseline=baseline, decision_vars=decision).add_constraint(cap)

    decision["z"] = (0.0, 9.0)
    decision["x"] = (0.0, 1.0)
    baseline["x"] = 99.0
    cap["ub"] = 0.5
    cap["coef"]["x"] = 100.0

    assert list(spec.decision_vars) == ["x"]
    assert tuple(spec.decision_vars["x"]) == (0.0, 4.0)
    assert spec.baseline["x"] == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spec.fit()
    assert result.best_inputs == pytest.approx({"x": 3.0})
    assert result.baseline_inputs["x"] == 0.0


def test_desirability_with_a_shared_constraint_is_refused(fit):
    spec = (
        opt_spec(fit, baseline=BASELINE, decision_vars={"x": (0.0, 4.0)})
        .set_objective(
            "desirability",
            desirabilities={"a": {"goal": "maximize", "low": 0.0, "high": 10.0}},
            fits={"a": fit},
        )
        .add_constraint({"coef": {"x": 1.0}, "ub": 1.0}, shared=True)
    )
    with pytest.raises(ValueError, match="shared"):
        spec.fit()


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"max_evals": 0}, "max_evals"),
        ({"n_starts": 0}, "n_starts"),
        ({"seed": "a"}, "seed"),
    ],
)
def test_set_engine_checks_its_numbers_when_called(fit, kwargs, name):
    spec = opt_spec(fit, baseline=BASELINE, decision_vars={"x": (0.0, 4.0)})
    with pytest.raises(ValueError, match=name):
        spec.set_engine("differential_evolution", **kwargs)


@pytest.mark.parametrize("shared", [False, True])
def test_add_constraint_checks_the_constraint_when_called(fit, shared):
    spec = opt_spec(fit, baseline=BASELINE, decision_vars={"x": (0.0, 4.0)})
    with pytest.raises(ValueError, match="constraint"):
        spec.add_constraint("nonsense", shared=shared)
    with pytest.raises(ValueError, match="constraint"):
        spec.add_constraint({"coefs": {"x": 1.0}}, shared=shared)
