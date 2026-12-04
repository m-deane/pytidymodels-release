"""AC-7. Fails on main: py_optimize.engines does not exist."""
from py_optimize.engines import surface_kind

assert callable(surface_kind)
print("AC-7 pass")
