"""AC5: group_by=None keeps single-series behaviour exactly (columns, values)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from _fixture import expected_revision, panel_vintage
from py_backtest import BacktestResults

df = panel_vintage()
one = df[df["group"] == "A"].drop(columns="group")
r = BacktestResults({}).analyze_revision_magnitude(vintage_data=one, value_cols=["y"])
assert list(r.columns) == ["date", "column", "first_value", "final_value", "revision",
                           "revision_pct", "n_revisions", "revision_std"], list(r.columns)
assert len(r) == 48
assert np.allclose(r["revision"].values, [expected_revision(0, k) for k in range(48)])
o = BacktestResults({}).detect_revision_outliers(vintage_data=one, value_cols=["y"])
assert list(o.columns) == ["date", "column", "revision", "revision_pct", "zscore", "is_outlier"]
assert len(o) == 48
# missing group_by column is a clear error
try:
    BacktestResults({}).analyze_revision_magnitude(vintage_data=one, value_cols=["y"], group_by="nope")
except ValueError as e:
    assert "nope" in str(e)
else:
    raise AssertionError("no ValueError for missing group column")
print("AC5 OK")
