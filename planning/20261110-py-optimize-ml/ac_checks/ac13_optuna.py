"""AC-13. Fails on main: optuna is not a registered engine.

import py_optimize must not have loaded optuna.
"""
import sys

import py_optimize
import py_optimize.engines as engines

if "optuna" in sys.modules:
    raise SystemExit("import py_optimize loaded optuna")
frame = engines.list_engines()
rows = frame.loc[frame["engine"].astype(str) == "optuna"]
if rows.empty or not bool(rows["available"].iloc[0]):
    raise SystemExit("optuna engine is not available")
if str(rows["extra"].iloc[0]) != "optimize":
    raise SystemExit(f"optuna extra is {rows['extra'].iloc[0]!r}")
print("AC-13 pass")
