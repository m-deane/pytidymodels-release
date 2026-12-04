"""AC-M1-1. The audit file matches the five-name shortlist and readers.py defines those tools.

Falsify: delete py_mcp/coverage_audit.json, or register a sixth *_model tool.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
AUDIT = ROOT / "py_mcp" / "coverage_audit.json"
METHOD = "sprint-m-shortlist-1"
PARAM_BAD = {"fn", "func", "callable", "code", "script", "command", "callback"}
READER = re.compile(r"^(tidy|glance|augment|multi_predict|forecast|forecast_table|collect_|audit_|plan_)")
BODY_BAD = (
    "os.environ",
    "requests.",
    "httpx.",
    "anthropic",
    "openai",
    "chromadb",
    "ask_omega",
    "ask omega",
    "mlflow",
)


def _repo_py(path: Path):
    files = []
    for found in path.rglob("*.py"):
        rel = found.relative_to(path)
        if "py-tidymodels2" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append(found)
    return files


def covered_names() -> set[str]:
    names: set[str] = set()
    for path in _repo_py(ROOT / "py_mcp"):
        # readers.py is the shortlist's own tool module. Its imports must not
        # push the five chosen functions off the next run of this method.
        if path.name == "readers.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    names.add(func.id)
                elif isinstance(func, ast.Attribute):
                    names.add(func.attr)
    constants = (ROOT / "py_mcp" / "tools" / "_model_constants.py").read_text(encoding="utf-8")
    names.update(re.findall(r'"(step_[a-z0-9_]+)"', constants))
    names.update(re.findall(r'"([a-z][a-z0-9_]*_reg)"', constants))
    names.update(re.findall(r'"(null_model|naive_reg|mars|pls|glm|logistic_reg)"', constants))
    return names


def all_names(text: str) -> list[str]:
    tree = ast.parse(text)
    found: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not (isinstance(target, ast.Name) and target.id == "__all__"):
                continue
            if not isinstance(node.value, (ast.List, ast.Tuple)):
                continue
            for elt in node.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    found.append(elt.value)
    return found


def find_def(package: Path, name: str):
    for path in _repo_py(package):
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return text, node
    return None


def rank(limit: int = 5) -> list[dict]:
    covered = covered_names()
    chapter_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in (ROOT / "textbook" / "textbook" / "chapters").glob("*.md")
    )
    test_text: dict[str, str] = {}
    rows = []
    for package in sorted(path for path in ROOT.glob("py_*") if (path / "__init__.py").is_file()):
        if package.name == "py_mcp":
            continue
        try:
            names = all_names((package / "__init__.py").read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        slug = package.name.removeprefix("py_")
        test_dir = ROOT / "tests" / f"test_{slug}"
        if slug not in test_text and test_dir.is_dir():
            test_text[slug] = "\n".join(
                path.read_text(encoding="utf-8", errors="replace") for path in test_dir.rglob("test_*.py")
            )
        for name in names:
            if (
                not name[:1].islower()
                or name.startswith(("plot_", "all_", "step_"))
                or name.endswith(("Error", "_reg"))
                or name.isupper()
                or name in covered
            ):
                continue
            found = find_def(package, name)
            if found is None:
                continue
            text, node = found
            params = {arg.arg for arg in node.args.args}
            if params & PARAM_BAD:
                continue
            segment = ast.get_source_segment(text, node) or ""
            lowered = segment.lower()
            if any(token in lowered for token in BODY_BAD):
                continue
            if any(token in segment for token in (".refit(", ".update(", "fit_nested(")):
                continue
            score = 0
            if re.search(rf"\b{re.escape(name)}\b", chapter_text):
                score += 100
            if name in test_text.get(slug, ""):
                score += 40
            if READER.match(name):
                score += 20
            rows.append((score, package.name, name))
    rows.sort(key=lambda row: (-row[0], row[1], row[2]))
    return [
        {"score": score, "package": package, "function": name, "tool": f"{name}_model"}
        for score, package, name in rows[:limit]
    ]


def main() -> int:
    ranked = rank()
    print("ranked", json.dumps(ranked))
    if not AUDIT.is_file():
        print(f"missing {AUDIT.relative_to(ROOT)}")
        return 1
    payload = json.loads(AUDIT.read_text(encoding="utf-8"))
    if payload.get("method") != METHOD or payload.get("shortlist") != ranked:
        print("coverage_audit.json does not match the locked method")
        return 1
    readers = ROOT / "py_mcp" / "tools" / "readers.py"
    tool_text = readers.read_text(encoding="utf-8") if readers.is_file() else ""
    defined = set(re.findall(r"^def (\w+_model)\(", tool_text, flags=re.M))
    expected = {item["tool"] for item in ranked}
    if defined != expected:
        print(f"reader tools {sorted(defined)} != shortlist {sorted(expected)}")
        return 1
    for item in ranked:
        if f"def {item['tool']}(" not in tool_text or item["function"] not in tool_text:
            print(f"tool {item['tool']} does not call {item['function']}")
            return 1
    print("AC-M1-1 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
