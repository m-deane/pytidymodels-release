"""AC8 (PRESERVATION): with no new argument, persistence still carries the last training
value for every blanked column (independent oracle from the raw frame) and strict mode
still blanks month. Passes on main and on the branch."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from _fixture import *

data = make_data()
sp = make_split(data, "persistence")
t, tr = sp.testing(), sp.training()
unpub = t[t["date"] >= "2023-01-31"]
last = tr.sort_values("date").iloc[-1]
for c in ("x", "month", "plan"):
    check((unpub[c] == last[c]).all(), f"default persistence changed for {c}")
check((unpub["month"] == 1.0).all(), "default must still persist month (documented caveat)")
s = make_split(data, "unavailable").testing()
s = s[s["date"] >= "2023-01-31"]
check(s[["x", "month", "plan"]].isna().all().all(), "strict default changed")
cv = __import__("py_backtest").VintageCV(data=data, as_of_col="as_of_date", date_column="date",
                                         initial=31, assess=5, outcome_col="y")
check(getattr(cv, "known_columns", None) in (None, []), "default known_columns must be empty")
print("AC8 OK")
