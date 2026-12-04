"""AC3: a recipe-lag fit without history= raises a ValueError that names history=, not an opaque pandas error."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from _fixture import RECIPE_FIT, H, PATH_X
from py_optimize.roll_forward import make_roll_forward_score_fn

new_data = pd.DataFrame({"x": [0.0] * H, "y": [np.nan] * H})
try:
    score_fn = make_roll_forward_score_fn(RECIPE_FIT, new_data, outcome_col="y", decision_names=["x"])
    score_fn(pd.DataFrame({"x": PATH_X}))
except ValueError as e:
    assert "history" in str(e), str(e)
else:
    raise AssertionError("expected ValueError naming history=")
print("AC3 PASS")
