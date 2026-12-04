"""AC1: signal_ic returns one row per group, each equal to the single-group result."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import STACKED, PANEL_A, PANEL_B
from py_signals.tidymodels import signal_ic

out = signal_ic(STACKED, horizon=1)
assert list(out.columns)[0] == "group", f"leading column must be 'group', got {list(out.columns)}"
assert sorted(out["group"]) == ["A", "B"], out
for g, panel in (("A", PANEL_A), ("B", PANEL_B)):
    row = out[out["group"] == g].iloc[0]
    solo = signal_ic(panel, horizon=1).iloc[0]
    assert row["n"] == 12 and row["value"] == solo["value"], (g, row.to_dict(), solo.to_dict())
print("AC1 PASS")
