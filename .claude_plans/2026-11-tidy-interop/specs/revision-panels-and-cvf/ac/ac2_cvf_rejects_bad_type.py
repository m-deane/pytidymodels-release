"""AC2: a final_results of an unusable type raises a clear TypeError (not AttributeError);
a BacktestResults still works (regression)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _fixture import make_results

bt, fr = make_results()
for bad in ([1, 2, 3], {"a": 1}, "nope", 5):
    try:
        bt.compare_vintage_vs_final("rmse", final_results=bad)
    except TypeError as e:
        assert "final_results" in str(e), str(e)
    else:
        raise AssertionError(f"no TypeError for {bad!r}")
out = bt.compare_vintage_vs_final("rmse", final_results=bt)
assert (out["revision_impact"].abs() < 1e-12).all(), out
print("AC2 OK")
