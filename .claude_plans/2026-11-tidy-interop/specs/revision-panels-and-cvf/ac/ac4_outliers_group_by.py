"""AC4: detect_revision_outliers(group_by=...) keeps both groups and scores per group.

Group A has one planted spike; group B has a uniformly 100x larger revision scale, so a
pooled z-score would flag nothing sensible. Oracle: planted index.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from _fixture import panel_vintage
from py_backtest import BacktestResults

df = panel_vintage()
# plant a spike in group A, date index 20 (final value only)
d20 = pd.Timestamp("2023-01-01") + pd.Timedelta(days=20)
m = (df["group"] == "A") & (df["date"] == d20)
last = df[m]["as_of_date"].max()
df.loc[m & (df["as_of_date"] == last), "y"] += 5000.0
# group B: scale up its revisions 100x so pooling would hide / distort A
mb = df["group"] == "B"
base = df[mb].groupby("date")["y"].transform("first")
df.loc[mb, "y"] = base + (df.loc[mb, "y"] - base) * 100.0

o = BacktestResults({}).detect_revision_outliers(
    vintage_data=df, value_cols=["y"], threshold=3.0, group_by="group"
)
assert len(o) == 96, len(o)
assert "group" in o.columns
flagged = o[o["is_outlier"]]
a = flagged[flagged["group"] == "A"]
assert list(pd.to_datetime(a["date"])) == [d20], a
iq = BacktestResults({}).detect_revision_outliers(
    vintage_data=df, value_cols=["y"], method="iqr", group_by="group"
)
assert len(iq) == 96 and "group" in iq.columns
print("AC4 OK")
