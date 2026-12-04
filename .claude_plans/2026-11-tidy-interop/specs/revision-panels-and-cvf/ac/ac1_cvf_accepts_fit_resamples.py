"""AC1: compare_vintage_vs_final accepts a WorkflowSet.fit_resamples result.

Oracle: final_<metric> per wflow must equal the mean over resamples of the RAW
per-resample metric rows of the fit_resamples result (read from its own
collect_metrics(summarize=False) / pandas groupby, not from the code under test).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from _fixture import make_results

bt, fr = make_results()
out = bt.compare_vintage_vs_final("rmse", final_results=fr)
raw = fr.collect_metrics(summarize=False)
exp = raw[raw["metric"] == "rmse"].groupby("wflow_id")["value"].mean()
got = out.set_index("wflow_id")["final_rmse"]
assert set(got.index) == set(exp.index) == {"simple", "full"}, (got.index, exp.index)
for w in exp.index:
    assert np.isclose(got[w], exp[w]), (w, got[w], exp[w])
assert (out["revision_impact"] == out["final_rmse"] - out["vintage_rmse"]).all()
print("AC1 OK")
