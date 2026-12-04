"""AC1 (falsifying): persistence + known_columns=['month'] -> month is the TRUE
calendar month of every test row (independent oracle: date.month); x is still persisted."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from _fixture import *

data = make_data()
test = make_split(data, "persistence", known_columns=["month"]).testing()
train = make_split(data, "persistence", known_columns=["month"]).training()
check(len(test) == 6, f"expected 6 test rows, got {len(test)}")
oracle = test["date"].dt.month.astype(float)
check((test["month"].to_numpy() == oracle.to_numpy()).all(), f"month wrong: {test[['date','month']].to_dict('list')}")
check((test["month"] == 2.0).sum() == 3, "Feb rows must carry month 2")
unpub = test[test["date"] >= "2023-01-31"]
check((unpub["x"] == train["x"].iloc[-1]).all(), "x must still be persisted from training")
print("AC1 OK")
