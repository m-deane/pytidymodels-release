"""AC3: analyze_revision_magnitude(group_by=...) keeps one row per (group, date).

Oracle: closed-form revision from the fixture construction.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from _fixture import expected_revision, panel_vintage
from py_backtest import BacktestResults

df = panel_vintage()
r = BacktestResults({}).analyze_revision_magnitude(vintage_data=df, value_cols=["y"], group_by="group")
assert len(r) == 96, len(r)
assert "group" in r.columns
for gi, g in enumerate(["A", "B"]):
    sub = r[r["group"] == g].sort_values("date").reset_index(drop=True)
    assert len(sub) == 48
    exp = np.array([expected_revision(gi, k) for k in range(48)], dtype=float)
    assert np.allclose(sub["revision"].values, exp), (g, sub["revision"].values[:5], exp[:5])
r2 = BacktestResults({}).analyze_revision_magnitude(vintage_data=df, value_cols=["y"], group_by=["group"])
assert len(r2) == 96
print("AC3 OK")
