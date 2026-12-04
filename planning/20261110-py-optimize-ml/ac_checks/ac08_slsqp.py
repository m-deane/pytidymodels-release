"""AC-8. Fails on main because method='slsqp' is not registered.

After the engine exists this script fits a smooth GAM and a tree and checks
the call-count and the piecewise-constant refusal. The method check in
optimize_inputs runs before any predict, so today's failure is the ValueError
from the method tuple.
"""
import numpy as np
import pandas as pd

from py_optimize import optimize_inputs
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.gen_additive_mod import gen_additive_mod
from py_workflows import Workflow


def _frame(n=80):
    rng = np.random.default_rng(0)
    x = np.linspace(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    y = 10.0 - (x - 0.4) ** 2 - (z + 0.3) ** 2
    return pd.DataFrame({"x": x, "z": z, "y": y})


def _fit(spec, data):
    return Workflow().add_formula("y ~ x + z").add_model(spec).fit(data)


def _call(fit, method, max_evals=80):
    return optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0, "y": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        objective="maximize",
        method=method,
        seed=1,
        max_evals=max_evals,
    )


def main():
    data = _frame()
    gam = _fit(gen_additive_mod(adjust_deg_free=10, engine="pygam"), data)
    try:
        slsqp = _call(gam, "slsqp", max_evals=80)
    except ValueError as exc:
        raise SystemExit(f"FAIL method rejected before a smooth solver exists: {exc}") from exc
    de = _call(gam, "differential_evolution", max_evals=80)
    if abs(float(slsqp.predicted) - float(de.predicted)) > 1e-3:
        raise SystemExit(f"SLSQP {slsqp.predicted} is not within 1e-3 of DE {de.predicted}")
    if int(slsqp.n_evals) > max(1, int(de.n_evals) // 4):
        raise SystemExit(f"SLSQP n_evals {slsqp.n_evals} is not <= DE {de.n_evals}/4")
    tree = _fit(boost_tree(trees=20, tree_depth=2, learn_rate=0.2, seed=1, engine="xgboost"), data)
    try:
        _call(tree, "slsqp")
    except ValueError as exc:
        if "piecewise" not in str(exc).lower():
            raise SystemExit(f"tree refusal missing 'piecewise': {exc}") from exc
    else:
        raise SystemExit("slsqp accepted a tree fit")
    print("AC-8 pass")


if __name__ == "__main__":
    main()
