"""AC4 (falsifying): panel data with group_by: known column true per group row, group-wise
persistence of x unchanged, and each group's own values (not another group's)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from _fixture import *

data = make_data(groups=("a", "b"))
sp = make_split(data, "persistence", group_by="grp", known_columns=["month"])
t, tr = sp.testing(), sp.training()
check(len(t) == 12, f"expected 12 rows got {len(t)}")
check((t["month"].to_numpy() == t["date"].dt.month.to_numpy()).all(), "month wrong in panel")
for g in ("a", "b"):
    last_x = tr[tr["grp"] == g].sort_values("date")["x"].iloc[-1]
    rows = t[(t["grp"] == g) & (t["date"] >= "2023-01-31")]
    check((rows["x"] == last_x).all(), f"group {g} x not its own last training x")
print("AC4 OK")
