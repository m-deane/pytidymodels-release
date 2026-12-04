"""AC4: a panel without a 'group' column is one group named 'all'; value and n are unchanged."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import PANEL_A_NOGROUP
from py_signals.tidymodels import signal_ic, convergence_hit_rate

# Values recorded at HEAD e817f75a for this fixture (signal_ic 1.0, n 12; hit rate 1.0, n 12).
for fn, value in ((signal_ic, 1.0), (convergence_hit_rate, 1.0)):
    out = fn(PANEL_A_NOGROUP, horizon=1)
    assert list(out.columns) == ["group", "metric", "value", "n", "horizon"], (fn.__name__, list(out.columns))
    row = out.iloc[0]
    assert len(out) == 1 and row["group"] == "all" and row["value"] == value and row["n"] == 12, (fn.__name__, out)
print("AC4 PASS")
