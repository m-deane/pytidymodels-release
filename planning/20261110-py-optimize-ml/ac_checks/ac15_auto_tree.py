"""AC-15. Fails on main: method='auto' does not select tree_milp."""
import numpy as np
import pandas as pd

from py_optimize import optimize_inputs
from py_parsnip.models.decision_tree import decision_tree
from py_workflows import Workflow

rng = np.random.default_rng(1)
x = np.linspace(-2.0, 2.0, 80)
z = rng.uniform(-2.0, 2.0, 80)
data = pd.DataFrame({"x": x, "z": z, "y": 10.0 + 3.0 * x - x**2 + 0.5 * z})
fit = (
    Workflow()
    .add_formula("y ~ x + z")
    .add_model(decision_tree(tree_depth=3, min_n=8))
    .fit(data)
)
result = optimize_inputs(
    fit,
    {"x": 0.0, "z": 0.0, "y": 0.0},
    {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
    method="auto",
    seed=1,
    max_evals=30,
)
if not str(result.method).startswith("tree_milp"):
    raise SystemExit(f"auto method is {result.method}")
print("AC-15 pass")
