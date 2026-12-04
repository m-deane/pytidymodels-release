"""AC4: a warning points to by_group; module + function docstrings no longer claim the same finite top line."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _fixture import run_shared
import py_optimize.nested as nested

r = run_shared()
assert any("NaN" in w and "by_group" in w for w in r.warnings), r.warnings
doc = (nested.__doc__ or "") + (nested.optimize_shared.__doc__ or "")
assert "the same stacking" not in doc, "stale claim remains"
assert "NaN" in doc and "history" in doc, "docstring must state the NaN top line and where the scalar lives"
print("ok")
