"""AC3: oat runs on both fits (it raised TypeError on the DatetimeArray) and scores only x and z."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _fixture import TS_FIT, LM_FIT, TEST

for name, fit in (("ts", TS_FIT), ("lm", LM_FIT)):
    feats = set(fit.sensitivity(TEST, method="oat").scores["feature"])
    assert feats == {"x", "z"}, (name, feats)
print("AC3 PASS")
