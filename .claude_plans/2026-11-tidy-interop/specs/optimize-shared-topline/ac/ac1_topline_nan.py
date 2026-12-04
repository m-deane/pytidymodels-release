"""AC1: top-line predicted / baseline_predicted / improvement are NaN (result.py rule)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _fixture import run_shared, isnan

r = run_shared()
for name in ("predicted", "baseline_predicted", "improvement"):
    v = getattr(r, name)
    assert isnan(float(v)), f"{name} should be NaN, got {v!r}"
d = r.to_dict()
assert d["predicted"] is None and d["baseline_predicted"] is None and d["improvement"] is None, d
print("ok")
