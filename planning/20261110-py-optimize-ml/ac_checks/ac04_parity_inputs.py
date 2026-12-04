"""AC-4. Fails on main: opt_spec is not exported.

When the grammar exists, tidy/glance/history of the chained call must match
optimize_inputs on the same xgboost fit, seed and constraint.
"""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from py_optimize import optimize_inputs, opt_spec
from py_parsnip.models.boost_tree import boost_tree
from py_workflows import Workflow

rng = np.random.default_rng(0)
x = np.linspace(-2.0, 2.0, 60)
z = rng.uniform(-2.0, 2.0, 60)
data = pd.DataFrame({"x": x, "z": z, "y": 10 + 3 * x - x**2 + 0.5 * z})
fit = (
    Workflow()
    .add_formula("y ~ x + z")
    .add_model(boost_tree(trees=20, tree_depth=2, learn_rate=0.2, seed=1, engine="xgboost"))
    .fit(data)
)
baseline = {"x": 0.0, "z": 0.0, "y": 0.0}
decision = {"x": (-2.0, 2.0), "z": (-2.0, 2.0)}
constraint = [{"coef": {"x": 1.0, "z": 1.0}, "ub": 1.5}]
direct = optimize_inputs(
    fit,
    baseline,
    decision,
    objective="maximize",
    constraints=constraint,
    method="differential_evolution",
    seed=1,
    max_evals=40,
)
wrapped = (
    opt_spec(fit, baseline=baseline, decision_vars=decision)
    .set_objective("maximize")
    .add_constraint(constraint[0])
    .set_engine("differential_evolution", seed=1, max_evals=40)
    .fit()
)
assert_frame_equal(wrapped.tidy(), direct.tidy())
assert_frame_equal(wrapped.glance(), direct.glance())
assert_frame_equal(wrapped.history.reset_index(drop=True), direct.history.reset_index(drop=True))
print("AC-4 pass")
