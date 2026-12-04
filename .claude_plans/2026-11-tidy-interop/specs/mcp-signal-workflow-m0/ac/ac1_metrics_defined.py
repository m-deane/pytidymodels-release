"""AC1: run_signal_workflow returns defined signal_ic and convergence_hit_rate (n > 0) on the tool's own fixture."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import env, payload
from py_mcp.tools.signals import run_signal_workflow

ctx, ids, vintages = env()
body = payload(run_signal_workflow(ctx, vintages=vintages, predictors='["x"]', outcome="y", **ids))
metrics = body["metrics"]
assert {m["metric"] for m in metrics} >= {"signal_ic", "convergence_hit_rate"}, metrics
for m in metrics:
    assert m["value"] is not None and m["n"] > 0, m
print("AC1 PASS")
