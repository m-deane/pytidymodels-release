"""AC2 (falsifying): strict 'unavailable' + known_columns=['month']: month true, x NaN."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from _fixture import *

test = make_split(make_data(), "unavailable", known_columns=["month"]).testing()
unpub = test[test["date"] >= "2023-01-31"]
check((unpub["month"].to_numpy() == unpub["date"].dt.month.to_numpy()).all(), "month not true")
check(unpub["x"].isna().all() and unpub["plan"].isna().all(), "other predictors must stay NaN")
print("AC2 OK")
