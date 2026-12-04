"""AC3: pooled=True appends one '(pooled)' row whose n counts every group's cohorts."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import STACKED
from py_signals.tidymodels import signal_ic, convergence_hit_rate

for fn in (signal_ic, convergence_hit_rate):
    out = fn(STACKED, horizon=1, pooled=True)
    assert list(out["group"]) == ["A", "B", "(pooled)"], (fn.__name__, out)
    pooled = out[out["group"] == "(pooled)"].iloc[0]
    per_group = out[out["group"] != "(pooled)"]["n"].sum()
    assert pooled["n"] == per_group == 24, (fn.__name__, pooled.to_dict(), per_group)
    assert fn(STACKED, horizon=1)["group"].tolist() == ["A", "B"], "pooled row must be opt-in"
print("AC3 PASS")
