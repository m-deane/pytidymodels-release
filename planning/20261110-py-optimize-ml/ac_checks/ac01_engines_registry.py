"""AC-1. Fails on main: py_optimize.engines does not exist."""
import py_optimize.engines as engines

frame = engines.list_engines()
columns = ["engine", "kind", "applies_to", "extra", "available"]
if list(frame.columns) != columns:
    raise SystemExit(f"columns {list(frame.columns)} != {columns}")
have = set(frame["engine"].astype(str))
need = {"auto", "differential_evolution", "linprog", "milp"}
missing = need - have
if missing:
    raise SystemExit(f"registry missing {sorted(missing)}")
print("AC-1 pass")
