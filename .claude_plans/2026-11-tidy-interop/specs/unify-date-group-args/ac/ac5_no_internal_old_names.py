"""AC5: no in-repo caller (library, MCP, dashboard backend, Gdist notebook sources) passes a deprecated
name to an affected function, so the new DeprecationWarnings never fire from our own code."""
import pathlib
import re
import os
ROOT = pathlib.Path(os.environ.get("REPO_ROOT", ".")).resolve()

FUNCS = ["VintageCV", "vintage_cv", "select_vintage", "get_latest_vintage_data",
         "final_revision_metrics", "analyze_revision_magnitude", "detect_revision_outliers",
         "hybrid_ts_workflowset", "workflowset_from_template", "plot_forecast_vs_actual"]
call = re.compile(r"\b(" + "|".join(FUNCS) + r")\s*\(((?:[^()]|\([^()]*\))*)\)", re.S)
old = re.compile(r"\b(group_by|date_col)\s*=(?!=)")
roots = ["py_backtest", "py_workflowsets", "py_optimize", "py_signals", "py_mcp",
         "react-dashboard/backend", "notebooks/gdist"]
bad = []
scanned = 0
for r in roots:
    for f in (ROOT / r).rglob("*.py"):
        if "test" in f.parts or f.name.startswith("test_"):
            continue
        scanned += 1
        text = f.read_text(errors="ignore")
        for m in call.finditer(text):
            if m.group(1) in ("VintageCV", "vintage_cv") and "def " in text[max(0, m.start() - 4):m.start()]:
                continue
            for o in old.finditer(m.group(2)):
                line = text.count("\n", 0, m.start()) + 1
                bad.append(f"{f}:{line} {m.group(1)}(... {o.group(1)}=...)")
assert scanned > 100, f"scanned only {scanned} files under {ROOT}; set REPO_ROOT"
assert not bad, "\n".join(bad)
print("AC5 pass")
