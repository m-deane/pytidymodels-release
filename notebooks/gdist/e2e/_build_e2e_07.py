"""Build notebooks/gdist/e2e/e2e-07-fit-forecast-evaluate-postprocess.ipynb.

The panel is the synthetic series from ``_md/__data/generate_gdist_fvm_synthetic.py``.
Regenerate:  python3 notebooks/gdist/e2e/_build_e2e_07.py
Execute:     GDIST_NB_ONLY=e2e-07 python3 notebooks/gdist/execute_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "e2e-07-fit-forecast-evaluate-postprocess.ipynb"

MARKDOWN = """
# Fit, forecast, evaluate, and post-process the synthetic gasoil panel

This notebook runs one plant of the bundled synthetic panel
(`gdist_fvm_synthetic.csv`, group `GOE_NW`) through a linear workflow:

1. Fit `linear_reg` on `target ~ diesel_crack + brent + refinery_utilization`
   with `step_normalize` on the numeric predictors.
2. Forecast the last 20 training-excluded days, using those days' predictors.
3. Score the holdout with RMSE, MAE, and R-squared.
4. Round predictions to 2 decimals (`add_postprocessor`) and score the same
   rows in sqlite via `to_sql`.

The series is synthetic. The generator in
`_md/__data/generate_gdist_fvm_synthetic.py` is the only row source.
`to_sql` writes the linear predictor and the recipe constants. It does not
apply `round`, so the check compares `predict` with sqlite values rounded to
2 decimals.

Set `GDIST_E2E_RECORD=1` to write a belief shard. The default leaves
`notebooks/gdist/_state/` unchanged.
""".strip()

CODE = r"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
for _ in range(8):
    if (ROOT / "notebooks" / "gdist" / "gdistlib.py").exists():
        break
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks" / "gdist"))

from gdistlib import one_series, record_belief
from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows import to_sql, workflow
from py_yardstick import mae, r_squared, rmse

GROUP = "GOE_NW"
ROWS = 240
HOLDOUT = 20
FORMULA = "target ~ diesel_crack + brent + refinery_utilization"
PREDICTORS = ["diesel_crack", "brent", "refinery_utilization"]
NOTEBOOK = "e2e-07-fit-forecast-evaluate-postprocess.ipynb"

frame = one_series(group=GROUP, rows=ROWS)
train = frame.iloc[:-HOLDOUT].reset_index(drop=True)
hold = frame.iloc[-HOLDOUT:].reset_index(drop=True)
fit = (
    workflow()
    .add_recipe(recipe(FORMULA, train).step_normalize(all_numeric_predictors()))
    .add_model(linear_reg())
    .add_postprocessor(round=2)
    .fit(train)
)
predicted = fit.predict(hold)
forecast = fit.forecast(h=HOLDOUT, new_data=hold[["date"] + PREDICTORS].copy())
evaluated = fit.evaluate(hold, inplace=False)
scores = pd.concat(
    [fn(hold["target"], predicted[".pred"]) for fn in (rmse, mae, r_squared)],
    ignore_index=True,
)
sql = to_sql(fit, table="scoring", dialect="sqlite")
connection = sqlite3.connect(":memory:")
try:
    hold.to_sql("scoring", connection, index=False)
    sqlite_pred = np.asarray(
        [row[0] for row in connection.execute(sql).fetchall()], dtype=float
    )
finally:
    connection.close()

post = fit.extract_postprocessor()
pred = predicted[".pred"].to_numpy(dtype=float)
forecast_pred = forecast[".pred"].to_numpy(dtype=float)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


check(post.get("round") == 2, "round postprocessor was not attached")
check(bool(np.allclose(pred, np.round(pred, 2))), "predict did not apply round=2")
check(len(forecast) == HOLDOUT, "forecast length does not match the holdout")
check(
    bool(np.allclose(forecast_pred, pred, rtol=0, atol=1e-8)),
    "forecast .pred does not match predict on the same rows",
)
check(
    bool(np.allclose(np.round(sqlite_pred, 2), pred, rtol=0, atol=1e-8)),
    "sqlite scores rounded to 2 decimals do not match predict",
)
check("target" not in sql.lower(), "to_sql included the outcome column")
check(bool(scores["value"].notna().all()), "a holdout metric is missing")
check(evaluated is not None, "evaluate returned nothing")

summary = {
    "dataset": "gdist_fvm_synthetic",
    "group": GROUP,
    "n_train": int(len(train)),
    "n_holdout": int(len(hold)),
    "formula": FORMULA,
    "postprocessor": post,
    "metrics": scores.to_dict(orient="records"),
    "forecast_rows": int(len(forecast)),
    "sqlite_matches_rounded_predict": True,
}
print(json.dumps(summary, indent=2, default=str))
if os.environ.get("GDIST_E2E_RECORD") == "1":
    record_belief(
        "e2e",
        NOTEBOOK,
        {
            "claims_supported": [
                "sklearn linear_reg fit, forecast, yardstick, round, and sqlite on GOE_NW"
            ],
            "metrics": summary["metrics"],
        },
    )
""".strip()

CLOSING = """
## What the run recorded

`summary` holds the holdout metrics, the postprocessor (`round: 2`), and
`forecast_rows`. A failed check raises `RuntimeError` before that print.
""".strip()


def _lines(text: str) -> list[str]:
    body = text.strip("\n") + "\n"
    rows = body.split("\n")
    return [row + "\n" for row in rows[:-1]] + ([rows[-1]] if rows[-1] else [])


def build() -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _lines(MARKDOWN),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _lines(CODE),
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _lines(CLOSING),
            },
        ],
    }


def main() -> None:
    OUT.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
