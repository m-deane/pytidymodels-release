"""AC2: convergence_hit_rate returns one row per group, each equal to the single-group result."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import STACKED, PANEL_A, PANEL_B
from py_signals.tidymodels import convergence_hit_rate

out = convergence_hit_rate(STACKED, horizon=1)
assert list(out.columns)[0] == "group", f"leading column must be 'group', got {list(out.columns)}"
assert sorted(out["group"]) == ["A", "B"], out
for g, panel in (("A", PANEL_A), ("B", PANEL_B)):
    row = out[out["group"] == g].iloc[0]
    solo = convergence_hit_rate(panel, horizon=1).iloc[0]
    assert row["n"] == solo["n"] and row["value"] == solo["value"], (g, row.to_dict(), solo.to_dict())
print("AC2 PASS")
