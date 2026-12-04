"""AC-12. Fails on main: the tree and GAM optimise tests do not exist."""
from pathlib import Path

tree = Path("tests/test_optimize/test_tree_models.py").read_text()
gam = Path("tests/test_optimize/test_gam_models.py").read_text()
for needle in ("xgboost", "lightgbm", "catboost", "rand_forest", "extra_trees", "decision_tree", "bag_tree"):
    if needle not in tree:
        raise SystemExit(f"test_tree_models.py missing {needle}")
if "adjust_deg_free" not in gam or "gen_additive_mod" not in gam:
    raise SystemExit("test_gam_models.py does not pin adjust_deg_free")
print("AC-12 pass")
