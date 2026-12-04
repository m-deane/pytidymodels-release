"""AC3: BacktestResults.analyze_revision_magnitude and detect_revision_outliers take date_column and
group_col, give the same frames as date_col/group_by, and warn on the old names."""
import pandas as pd
from _fixture import panel, quiet, warns_deprecated
from py_backtest import BacktestResults

df = panel()
res = BacktestResults({}, date_col="date")
kw = dict(as_of_col="as_of", value_cols=["x"])
a = quiet(res.analyze_revision_magnitude, df, date_column="date", group_col="g", **kw)
b, warned = warns_deprecated(res.analyze_revision_magnitude, df, date_col="date", group_by="g", **kw)
assert warned
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
a = quiet(res.detect_revision_outliers, df, date_column="date", group_col="g", **kw)
b, warned = warns_deprecated(res.detect_revision_outliers, df, date_col="date", group_by="g", **kw)
assert warned
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
print("AC3 pass")
