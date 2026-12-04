"""AC3: the shared scalar objective stays readable from history['predicted'] (existing field)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _fixture import run_shared, SLOPES

r = run_shared()
best = max(r.history.loc[r.history["feasible"], "predicted"])
oracle = sum(SLOPES[g] * r.best_inputs[g]["spend"] for g in SLOPES) / len(SLOPES)
assert abs(best - oracle) < 1e-6, (best, oracle)
print("ok")
