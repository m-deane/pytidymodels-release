"""AC3: BacktestResults infers direction when maximize= is omitted; explicit maximize= still wins."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import ungrouped

r = ungrouped()
best_id, _ = r.extract_best_workflow("r_squared")
assert best_id == "good", best_id
assert r.rank_results("r_squared").iloc[0]["wflow_id"] == "good"
assert r.rank_results("r_squared", maximize=False).iloc[0]["wflow_id"] == "bad", "explicit maximize=False must override"

# r_squared falls from 0.9 to 0.3 over the last three vintages: that is degradation.
falling = ungrouped({"wf": [0.9, 0.9, 0.9, 0.3, 0.3, 0.3]})
mon = falling.detect_performance_degradation("r_squared", threshold_pct=10, window=3)
assert mon["has_degradation"] and mon["affected_workflows"] == ["wf"], mon
print("AC3 PASS")
