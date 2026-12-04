"""AC-16. Fails on main: cma is not a registered engine.

import py_optimize must not have loaded cma.
"""
import sys

import py_optimize
import py_optimize.engines as engines

if "cma" in sys.modules:
    raise SystemExit("import py_optimize loaded cma")
frame = engines.list_engines()
rows = frame.loc[frame["engine"].astype(str) == "cma"]
if rows.empty or not bool(rows["available"].iloc[0]):
    raise SystemExit("cma engine is not available")
if str(rows["extra"].iloc[0]) != "optimize":
    raise SystemExit(f"cma extra is {rows['extra'].iloc[0]!r}")
print("AC-16 pass")
