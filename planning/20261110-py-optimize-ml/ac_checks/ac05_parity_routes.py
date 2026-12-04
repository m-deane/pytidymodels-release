"""AC-5. Fails on main: opt_spec is not exported.

Three routes must match the direct call's tidy() and glance():
new_data -> optimize_path; set_objective('desirability') -> optimize_desirability;
add_constraint(..., shared=True) -> optimize_shared.
"""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from py_optimize import optimize_desirability, optimize_path, optimize_shared, opt_spec
from py_parsnip import linear_reg
from py_workflows import workflow


def _line(slope, n=40):
    x = np.linspace(0.0, 4.0, n)
    return pd.DataFrame({"x": x, "y": slope * x})


def _fit(data, formula="y ~ x"):
    return workflow().add_formula(formula).add_model(linear_reg()).fit(data)


def main():
    fit = _fit(_line(2.0))
    new_data = pd.DataFrame({"x": [0.0, 0.0], "y": [0.0, 0.0]})
    decision = {"x": (0.0, 4.0)}
    direct_path = optimize_path(
        fit, new_data, decision, objective="maximize", method="differential_evolution", seed=1, max_evals=30
    )
    wrapped_path = (
        opt_spec(fit, decision_vars=decision, new_data=new_data)
        .set_objective("maximize")
        .set_engine("differential_evolution", seed=1, max_evals=30)
        .fit()
    )
    assert_frame_equal(wrapped_path.tidy(), direct_path.tidy())
    assert_frame_equal(wrapped_path.glance(), direct_path.glance())

    fits = {"a": _fit(_line(2.0)), "b": _fit(_line(-1.0))}
    desirabilities = {
        "a": {"goal": "maximize", "low": 0.0, "high": 8.0},
        "b": {"goal": "maximize", "low": -8.0, "high": 0.0},
    }
    direct_d = optimize_desirability(
        fits,
        desirabilities,
        baseline={"x": 0.0},
        decision_vars=decision,
        method="differential_evolution",
        seed=1,
        max_evals=30,
    )
    wrapped_d = (
        opt_spec(fits["a"], baseline={"x": 0.0}, decision_vars=decision)
        .set_objective("desirability", desirabilities=desirabilities, fits=fits)
        .set_engine("differential_evolution", seed=1, max_evals=30)
        .fit()
    )
    assert_frame_equal(wrapped_d.glance(), direct_d.glance())

    frames = []
    for store, slope in (("A", 2.0), ("B", 1.0)):
        spend = np.linspace(0.0, 5.0, 40)
        frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
    nested = (
        workflow()
        .add_formula("y ~ spend")
        .add_model(linear_reg())
        .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30)
    )
    shared = [{"coef": {"spend": 1.0}, "ub": 5.0}]
    direct_s = optimize_shared(
        nested,
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 5.0)},
        shared_constraints=shared,
        method="differential_evolution",
        seed=1,
        max_evals=30,
    )
    wrapped_s = (
        opt_spec(nested, baseline={"spend": 0.0}, decision_vars={"spend": (0.0, 5.0)})
        .set_objective("maximize")
        .add_constraint(shared[0], shared=True)
        .set_engine("differential_evolution", seed=1, max_evals=30)
        .fit()
    )
    assert_frame_equal(wrapped_s.tidy(), direct_s.tidy())
    print("AC-5 pass")


if __name__ == "__main__":
    main()
