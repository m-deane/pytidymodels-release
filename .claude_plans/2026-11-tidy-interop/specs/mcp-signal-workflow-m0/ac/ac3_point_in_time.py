"""AC3: per vintage, the fit frame holds only months before the vintage month, every row is published by
the vintage, and the predict frame starts at the vintage month (M+0)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
import pandas as pd
from _fixture import env
import py_mcp.tools.signals as tool
import py_signals.tidymodels as tm

seen = []
real = tm.signals_from_workflow  # the tool imports it lazily from here


def spy(wf, vintages, frames_for, *a, **k):
    for v in vintages:
        fit, pred = frames_for(v)
        seen.append((pd.Timestamp(v), fit, pred))
    return real(wf, vintages, frames_for, *a, **k)


tm.signals_from_workflow = spy
ctx, ids, vintages = env()
tool.run_signal_workflow(ctx, vintages=vintages, predictors='["x"]', outcome="y", **ids)
assert len(seen) == 12, len(seen)
for v, fit, pred in seen:
    month = v.to_period("M")
    assert (pd.to_datetime(fit["date"]).dt.to_period("M") < month).all(), (v, fit["date"].max())
    assert (pd.to_datetime(fit["publication_date"]) <= v).all() and (pd.to_datetime(pred["publication_date"]) <= v).all()
    assert pd.to_datetime(pred["date"]).iloc[0].to_period("M") == month, (v, pred["date"].iloc[0])
print("AC3 PASS")
