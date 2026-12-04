"""AC-M2-2. Fails on this baseline: the eval runner cannot be imported.

Falsify: make a negative case call fit, import requests/httpx/socket/urllib, or
read a credential from the environment.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "py_skills_ai"
sys.path.insert(0, str(ROOT))

DENY = {
    "fit_forecast_refuses_a_random_fold_on_a_dated_series",
    "recipe_tune_refuses_prep_on_the_full_frame",
    "vintage_pit_refuses_a_future_revision_as_a_predictor",
    "mcp_host_refuses_a_callable_and_a_secret",
}
FIT = {
    "fit_forecast_keeps_the_test_period_out",
    "recipe_tune_excludes_the_outcome",
}
NETWORK = {"requests", "httpx", "socket", "urllib"}
SECRETS = ("ANTHROPIC_API_KEY", "HF_TOKEN", "MCP_AUTH_TOKEN", "os.environ")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def main() -> int:
    if not PKG.is_dir():
        print("missing py_skills_ai/")
        return 1
    for path in PKG.rglob("*.py"):
        hit = _imports(path) & NETWORK
        if hit:
            print(f"{path.relative_to(ROOT)} imports {sorted(hit)}")
            return 1
        text = path.read_text(encoding="utf-8")
        for secret in SECRETS:
            if secret in text:
                print(f"{path.relative_to(ROOT)} mentions {secret}")
                return 1
    try:
        from py_skills_ai import run_evals
    except Exception as exc:
        print(f"cannot import run_evals: {exc}")
        return 1
    report = run_evals()
    if report.get("failed") != 0 or report.get("passed") != 8:
        print(f"eval report {report.get('passed')} passed, {report.get('failed')} failed")
        return 1
    by_id = {case["id"]: case for case in report["cases"]}
    if set(by_id) != DENY | FIT | {
        "vintage_pit_blanks_a_later_revision",
        "mcp_host_allows_a_bounded_catalog_call",
    }:
        print(f"unexpected case ids {sorted(by_id)}")
        return 1
    for name in DENY:
        if by_id[name].get("expect") != "deny" or by_id[name].get("fit_called") is not False:
            print(f"{name} did not deny before fit")
            return 1
    for name in FIT:
        if by_id[name].get("expect") != "allow" or by_id[name].get("fit_called") is not True:
            print(f"{name} did not fit the allowed case")
            return 1
    print("AC-M2-2 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
