"""AC-10. Fails on main: the MCP tool has no risk-objective parameters."""
from pathlib import Path

text = Path("py_mcp/tools/optimize.py").read_text()
needed = ("quantile", "roll_forward", "conf_level", "list_optimize_engines")
missing = [name for name in needed if name not in text]
if missing:
    raise SystemExit(f"MCP tool is missing {missing}")
print("AC-10 pass")
