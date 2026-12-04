"""AR(1)-with-driver data, a formula fit with an explicit y_lag_1 column, and a recipe fit whose
step_lag builds y_lag_1 from y. Both are OLS on the same rows, so their coefficients match and
the formula fit's one-row predict is an independent oracle for the rolled path."""
import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

rng = np.random.default_rng(0)
N = 60
x = rng.normal(size=N)
y = np.zeros(N)
for t in range(1, N):
    y[t] = 1.0 + 2.0 * x[t] + 0.5 * y[t - 1] + rng.normal(scale=0.1)
DATA = pd.DataFrame({"x": x, "y": y})
LAGGED = DATA.assign(y_lag_1=DATA["y"].shift(1)).dropna().reset_index(drop=True)

FORMULA_FIT = workflow().add_formula("y ~ x + y_lag_1").add_model(linear_reg()).fit(LAGGED)
RECIPE_FIT = (
    workflow()
    .add_recipe(recipe(DATA, "y ~ x").step_lag(["y"], lags=[1]).step_naomit())
    .add_model(linear_reg())
    .fit(DATA)
)

PATH_X = [0.5, -1.0, 2.0, 0.0]
H = len(PATH_X)
LAST_Y = float(DATA["y"].iloc[-1])


def oracle():
    """Recursive one-step predictions from the formula fit, lag fed by the previous prediction."""
    preds, lag = [], LAST_Y
    for xv in PATH_X:
        p = float(FORMULA_FIT.predict(pd.DataFrame({"x": [xv], "y_lag_1": [lag]}))[".pred"].iloc[0])
        preds.append(p)
        lag = p
    return preds
