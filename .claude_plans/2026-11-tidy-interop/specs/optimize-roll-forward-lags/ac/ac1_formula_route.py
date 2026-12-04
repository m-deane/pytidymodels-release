"""AC1: on a formula workflow with an explicit y_lag_1 predictor, roll_forward feeds each prediction
into the next step's y_lag_1 (only row 0 carries history; later rows are decoys)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from _fixture import FORMULA_FIT, PATH_X, H, LAST_Y, oracle
from py_optimize.roll_forward import make_roll_forward_score_fn

new_data = pd.DataFrame({"x": [0.0] * H, "y_lag_1": [LAST_Y] + [-99.0] * (H - 1), "y": [np.nan] * H})
score_fn = make_roll_forward_score_fn(FORMULA_FIT, new_data, outcome_col="y", reduce="sum", decision_names=["x"])
total, _ = score_fn(pd.DataFrame({"x": PATH_X}))
want = sum(oracle())
assert abs(total - want) < 1e-8, (total, want)
print("AC1 PASS")
