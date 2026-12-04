"""AC2: renamed date_col / pub_col are honoured and give the same metrics as the default names (A6-01)."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import env, payload
from py_mcp.tools.signals import run_signal_workflow

ctx, ids, vintages = env()
default = payload(run_signal_workflow(ctx, vintages=vintages, predictors='["x"]', outcome="y", **ids))
ctx2, ids2, _ = env(date_col="obs_month", pub_col="released_on")
custom = payload(run_signal_workflow(ctx2, vintages=vintages, predictors='["x"]', outcome="y",
                                     date_col="obs_month", pub_col="released_on", **ids2))
assert custom["metrics"] == default["metrics"], (custom["metrics"], default["metrics"])
assert custom["n_panel_rows"] == default["n_panel_rows"]
print("AC2 PASS")
