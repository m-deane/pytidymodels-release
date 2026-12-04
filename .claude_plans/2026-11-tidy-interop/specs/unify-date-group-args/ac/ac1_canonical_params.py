"""AC1: every public function or method in py_backtest, py_workflowsets and py_optimize that takes a
column-name parameter offers the canonical name: date_col -> date_column, group_by -> group_col.
(`group=` is a group label, not a column name, and is not covered.)"""
import ast
import pathlib
import os
ROOT = pathlib.Path(os.environ.get("REPO_ROOT", ".")).resolve()

PAIRS = {"date_col": "date_column", "group_by": "group_col"}
bad = []
scanned = 0
for pkg in ("py_backtest", "py_workflowsets", "py_optimize"):
    for f in sorted((ROOT / pkg).rglob("*.py")):
        scanned += 1
        for node in ast.walk(ast.parse(f.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_") and node.name != "__init__":
                continue
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            for old, new in PAIRS.items():
                if old in args and new not in args:
                    bad.append(f"{f}:{node.lineno} {node.name}({old}) lacks {new}")
assert scanned > 20, f"scanned only {scanned} files under {ROOT}; set REPO_ROOT"
assert not bad, "\n".join(bad)
print("AC1 pass")
