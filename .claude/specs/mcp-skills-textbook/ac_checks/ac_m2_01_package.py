"""AC-M2-1. Fails on this baseline: py_skills_ai does not exist.

Falsify: remove one of the four seeded items, or drop a name from the public API.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "py_skills_ai"
API = {"list_items", "load_skill", "run_workflow", "run_hook", "run_evals"}
REQUIRED = (
    "README.md",
    "skills/vintage_pit_safety/SKILL.md",
    "skills/mcp_host_usage/SKILL.md",
    "workflows/fit_forecast.py",
    "workflows/recipe_tune.py",
    "hooks/pit_leak.py",
    "hooks/host_guard.py",
    "evals/cases.py",
)
CASE_IDS = {
    "fit_forecast_keeps_the_test_period_out",
    "fit_forecast_refuses_a_random_fold_on_a_dated_series",
    "recipe_tune_excludes_the_outcome",
    "recipe_tune_refuses_prep_on_the_full_frame",
    "vintage_pit_blanks_a_later_revision",
    "vintage_pit_refuses_a_future_revision_as_a_predictor",
    "mcp_host_allows_a_bounded_catalog_call",
    "mcp_host_refuses_a_callable_and_a_secret",
}


def main() -> int:
    if not (PKG / "__init__.py").is_file():
        print("missing py_skills_ai/__init__.py")
        return 1
    tree = ast.parse((PKG / "__init__.py").read_text(encoding="utf-8"))
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not API <= defined:
        print(f"public API missing {sorted(API - defined)}")
        return 1
    for rel in REQUIRED:
        if not (PKG / rel).is_file():
            print(f"missing py_skills_ai/{rel}")
            return 1
    cases = (PKG / "evals" / "cases.py").read_text(encoding="utf-8")
    missing = {name for name in CASE_IDS if name not in cases}
    if missing:
        print(f"eval cases missing {sorted(missing)}")
        return 1
    print("AC-M2-1 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
