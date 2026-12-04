"""AC2: per-group values unchanged; checked against an independent slope*spend oracle."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _fixture import run_shared, SLOPES, CAP

r = run_shared()
bg = r.by_group
assert set(bg["group"]) == set(SLOPES)
assert abs(sum(r.best_inputs[g]["spend"] for g in SLOPES) - CAP) < 1e-6
for _, row in bg.iterrows():
    slope = SLOPES[row["group"]]
    assert abs(row["predicted"] - slope * row["value"]) < 1e-6, row
    assert abs(row["baseline_predicted"] - 0.0) < 1e-6, row
    assert abs(row["improvement"] - slope * row["value"]) < 1e-6, row
assert abs(r.best_inputs["A"]["spend"] - 10.0) < 1e-6
print("ok")
