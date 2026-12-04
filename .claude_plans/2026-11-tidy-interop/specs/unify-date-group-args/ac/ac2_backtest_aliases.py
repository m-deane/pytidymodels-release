"""AC2: in py_backtest the canonical names give the same result as the old ones, the old names emit a
DeprecationWarning naming the new one, and passing both raises TypeError."""
import pandas as pd
from _fixture import frames, panel, quiet, warns_deprecated
from py_backtest import VintageCV, vintage_cv
from py_backtest.vintage_utils import get_latest_vintage_data, select_vintage

df = panel()
base = dict(as_of_col="as_of", date_column="date", initial=18, assess=3, outcome_col="y")

new = frames(quiet(VintageCV, df, group_col="g", **base))
old_cv, warned = warns_deprecated(VintageCV, df, group_by="g", **base)
assert warned, "VintageCV(group_by=) did not warn"
old = frames(old_cv)
assert len(new) == len(old) > 0
for (a, b), (c, d) in zip(new, old):
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)
try:
    quiet(VintageCV, df, group_col="g", group_by="g", **base)
except TypeError:
    pass
else:
    raise AssertionError("VintageCV accepted both group_col and group_by")

# vintage_cv() accepts date_column (it rejected it before) and group_col
f1 = frames(quiet(vintage_cv, df, as_of_col="as_of", date_column="date", initial=18, assess=3,
                  group_col="g", outcome_col="y"))
assert len(f1) == len(new)
for (a, b), (c, d) in zip(f1, new):
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)
_, warned = warns_deprecated(vintage_cv, df, as_of_col="as_of", date_col="date", initial=18,
                             assess=3, group_col="g", outcome_col="y")
assert warned, "vintage_cv(date_col=) did not warn"

v = pd.Timestamp("2020-06-15")
a = quiet(select_vintage, df, "as_of", date_column="date", vintage_date=v, group_col="g")
b, warned = warns_deprecated(select_vintage, df, "as_of", date_column="date", vintage_date=v,
                             group_by="g")
assert warned
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
a = quiet(get_latest_vintage_data, df, "as_of", date_column="date", group_col="g")
b = quiet(get_latest_vintage_data, df, "as_of", date_column="date", group_by="g")
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
print("AC2 pass")
