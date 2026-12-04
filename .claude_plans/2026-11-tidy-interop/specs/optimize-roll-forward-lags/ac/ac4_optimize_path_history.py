"""AC4: optimize_path(roll_forward=True, history=...) runs on the recipe fit, and its reported value for the
chosen path equals the oracle for that path."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import _fixture as F
from py_optimize import optimize_path

new_data = pd.DataFrame({"x": [0.0] * F.H, "y": [np.nan] * F.H})
res = optimize_path(F.RECIPE_FIT, new_data, decision_vars={"x": (-1.0, 1.0)}, objective="maximize",
                    reduce="sum", roll_forward=True, history=F.DATA.tail(5), seed=0, max_evals=60)
path = res.best_path
F.PATH_X = list(pd.DataFrame(path)["x"])
want = sum(F.oracle())
got = float(res.predicted)
assert abs(got - want) < 1e-6, (got, want)
print("AC4 PASS")
