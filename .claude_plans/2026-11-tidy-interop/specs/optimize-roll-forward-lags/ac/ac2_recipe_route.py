"""AC2: on a recipe workflow whose step_lag builds y_lag_1, roll_forward with history= scores the same
path as the formula oracle (OLS on the same rows)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from _fixture import RECIPE_FIT, DATA, PATH_X, H, oracle
from py_optimize.roll_forward import make_roll_forward_score_fn

new_data = pd.DataFrame({"x": [0.0] * H, "y": [np.nan] * H})
score_fn = make_roll_forward_score_fn(
    RECIPE_FIT, new_data, outcome_col="y", reduce="sum", decision_names=["x"], history=DATA.tail(5)
)
total, _ = score_fn(pd.DataFrame({"x": PATH_X}))
want = sum(oracle())
assert abs(total - want) < 1e-6, (total, want)
print("AC2 PASS")
