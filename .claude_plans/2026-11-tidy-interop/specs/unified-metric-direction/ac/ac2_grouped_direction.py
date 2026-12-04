"""AC2: BacktestResultsGrouped ranking, comparison, problem groups and stability honour metric direction."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); warnings.simplefilter("ignore")
from _fixture import grouped

r = grouped()
by_group = r.rank_results("r_squared", by_group=True)
assert (by_group[by_group["rank"] == 1]["wflow_id"] == "good").all(), by_group
overall = r.rank_results("r_squared", by_group=False)
assert overall.iloc[0]["wflow_id"] == "good", overall
cmp = r.compare_groups("r_squared")
assert (cmp["best_workflow"] == "good").all() and (cmp["worst_workflow"] == "bad").all(), cmp
assert cmp.iloc[0]["group"] == "B", "rank 1 must be the group with the highest mean r_squared (B: 0.15 vs A: -0.05)"
prob = r.identify_problem_groups("r_squared", threshold_percentile=75)
assert prob.set_index("group").loc["A", "is_problem"] and not prob.set_index("group").loc["B", "is_problem"], prob
stab = r.analyze_group_stability("r_squared").set_index("wflow_id")
assert stab.loc["good", "mean_rank"] == 1.0 and stab.loc["bad", "mean_rank"] == 2.0, stab
print("AC2 PASS")
