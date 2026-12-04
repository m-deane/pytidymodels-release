"""AC2: a formula datetime column is never a sensitivity variable, on a TS fit or a standard formula fit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _fixture import TS_FIT, LM_FIT, TEST

for name, fit, method, kw in (("ts-pfi", TS_FIT, "pfi", {"n_repeats": 3, "perturb": "raw"}),
                              ("lm-pdp", LM_FIT, "pdp", {"grid_resolution": 4})):
    feats = set(fit.sensitivity(TEST, method=method, **kw).scores["feature"])
    assert "date" not in feats and {"x", "z"} <= feats, (name, feats)
print("AC2 PASS")
