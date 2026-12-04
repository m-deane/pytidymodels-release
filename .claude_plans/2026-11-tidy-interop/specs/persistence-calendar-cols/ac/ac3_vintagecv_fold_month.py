"""AC3 (falsifying): the reported bug through VintageCV + vintage_cv(): in a fold whose
training ends in January and whose test is February, month is 2 with known_columns."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from _fixture import *
from py_backtest import VintageCV, vintage_cv

data = make_data()
for factory in (VintageCV, vintage_cv):
    kw = dict(data=data, as_of_col="as_of_date", initial=31, assess=5, skip=0, lag=0,
              outcome_col="y", future_predictors="persistence", known_columns="month")
    kw["date_column" if factory is VintageCV else "date_col"] = "date"
    cv = factory(**kw)
    check(cv.known_columns == ["month"], f"str must normalise to list, got {cv.known_columns!r}")
    folds = list(cv)
    check(len(folds) >= 3, "need >= 3 folds")
    n_checked = 0
    for f in folds:
        t = f.testing()
        check((t["month"].to_numpy() == t["date"].dt.month.to_numpy()).all(),
              f"{f.split.id}: month != calendar month")
        n_checked += len(t)
    # the fold that crosses into February must contain a month-2 row
    check(any((f.testing()["month"] == 2.0).any() and f.training()["month"].iloc[-1] == 1.0 for f in folds),
          "no fold with Jan-ending training and Feb test row")
print("AC3 OK")
