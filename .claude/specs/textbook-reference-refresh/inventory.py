"""Inventory every py_* public name and compare reference-section signatures.

Writes inventory.csv and gap_ledger.md next to this file.

Public names come from __all__ when that list is a static assignment in
__init__.py. Otherwise they are the names bound in __init__.py that do not
start with an underscore. Signatures are inspect.signature on the live object.
A name is recorded against a section when that section's markdown contains the
name as a whole word.
"""

from __future__ import annotations

import ast
import csv
import importlib
import inspect
import pkgutil
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

from spec_lib import (
    API_PAGE,
    PACKAGES,
    SECTION_ORDER,
    SECTION_OWNER,
    FENCE,
    PYTHON_LANGS,
    ROOT,
    TEXTBOOK,
    heading_slice,
    mcp_tool_count,
    name_pattern,
    read_text,
    rel_textbook,
    section_files,
    site_mismatches,
)

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "inventory.csv"
LEDGER_PATH = HERE / "gap_ledger.md"

# Imported names that are registry plumbing, not calls a reader looks up.
DEFER_REASONS = {
    ("py_core", "_deep_freeze_dict"): (
        "leading-underscore pickle helper re-exported so Blueprint stays immutable; "
        "not a user call"
    ),
    ("py_core", "_deep_freeze_value"): (
        "leading-underscore pickle helper re-exported so Blueprint stays immutable; "
        "not a user call"
    ),
    ("py_core", "_unfreeze"): (
        "leading-underscore pickle helper re-exported so Blueprint stays immutable; "
        "not a user call"
    ),
    ("py_skills_ai", "Path"): "pathlib.Path imported into the package namespace; not a skills call",
    ("py_skills_ai", "CASES"): "eval fixture list; run_evals is the public entry point",
    (
        "py_skills_ai",
        "host_guard",
    ): "hook module imported for the registry; run_hook is the entry point",
    (
        "py_skills_ai",
        "pit_leak",
    ): "hook module imported for the registry; run_hook is the entry point",
    ("py_skills_ai", "fit_forecast"): (
        "workflow module imported for the registry; run_workflow is the entry point"
    ),
    ("py_skills_ai", "recipe_tune"): (
        "workflow module imported for the registry; run_workflow is the entry point"
    ),
    ("py_parsnip", "sarimax_reg"): (
        "deprecated alias of arima_reg; the reference should name the successor once"
    ),
}

READER_TOOLS = (
    "tidy_model",
    "glance_model",
    "augment_model",
    "multi_predict_model",
    "forecast_table_model",
)

OPTIMIZE_ENGINES = ("tree_milp", "slsqp", "optuna", "cma")


def public_names(package: str) -> tuple[str, ...]:
    """Return __all__, or the non-underscore names bound in __init__.py."""
    init = ROOT / package / "__init__.py"
    tree = ast.parse(init.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            continue
        if isinstance(node.value, (ast.List, ast.Tuple)):
            names = []
            for elt in node.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    names.append(elt.value)
            if names:
                return tuple(dict.fromkeys(names))
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                found.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    found.append(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if not node.target.id.startswith("_"):
                found.append(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if not bound.startswith("_"):
                    found.append(bound)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if not bound.startswith("_"):
                    found.append(bound)
    return tuple(dict.fromkeys(found))


def classify(obj: object) -> str:
    if inspect.isclass(obj):
        try:
            if issubclass(obj, BaseException):
                return "exception"
        except TypeError:
            pass
        return "class"
    if inspect.ismodule(obj):
        return "module"
    if inspect.isroutine(obj):
        return "function"
    return "constant"


def signature_of(obj: object) -> str:
    if not callable(obj) or inspect.ismodule(obj):
        return ""
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""


def load_package(package: str) -> tuple[object | None, str]:
    """Import one package. Returns (module or None, error text)."""
    # Deferred so one optional extra cannot stop the inventory of the others.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return importlib.import_module(package), ""
    except Exception as exc:  # noqa: BLE001 - inventory must record the failure and continue
        return None, f"{type(exc).__name__}: {exc}"


class Registry:
    """Live public callables, keyed by package and by bare name."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []
        self.by_name: dict[str, list[tuple[str, object]]] = defaultdict(list)
        self.defined: dict[str, list[tuple[str, object]]] = defaultdict(list)
        self.import_errors: dict[str, str] = {}
        self.index_skips: list[str] = []

    def load(self) -> None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        for package in PACKAGES:
            names = public_names(package)
            module, error = load_package(package)
            if error:
                self.import_errors[package] = error
            for name in names:
                obj = None
                if module is not None:
                    try:
                        obj = getattr(module, name)
                    except Exception as exc:  # noqa: BLE001
                        self.import_errors[f"{package}.{name}"] = f"{type(exc).__name__}: {exc}"
                kind = classify(obj) if obj is not None else "unresolved"
                self.rows.append(
                    {
                        "package": package,
                        "name": name,
                        "kind": kind,
                        "signature": signature_of(obj) if obj is not None else "",
                        "obj": obj,
                    }
                )
                if obj is not None and (inspect.isroutine(obj) or inspect.isclass(obj)):
                    self.by_name[name].append((package, obj))
        self._index_defined()

    def _index_defined(self) -> None:
        """Index callables defined inside each package, including ones left out of __all__."""
        seen: dict[str, set[int]] = defaultdict(set)
        for package in PACKAGES:
            module, _error = load_package(package)
            if module is None:
                continue
            modules = [module]
            package_path = getattr(module, "__path__", None)
            if package_path is not None:
                for info in pkgutil.walk_packages(package_path, package + "."):
                    try:
                        modules.append(importlib.import_module(info.name))
                    except Exception:  # noqa: BLE001 - optional extras stay out of the index
                        self.index_skips.append(info.name)
            for sub in modules:
                for name, obj in vars(sub).items():
                    if name.startswith("_") or not (inspect.isroutine(obj) or inspect.isclass(obj)):
                        continue
                    home = getattr(obj, "__module__", "") or ""
                    if not home.startswith(package):
                        continue
                    ident = id(obj)
                    if ident in seen[name]:
                        continue
                    seen[name].add(ident)
                    self.defined[name].append((package, obj))

    def resolve(self, qual: str) -> list[tuple[str, str, object]]:
        """Return (package, leaf name, object) matches for a dotted call name."""
        parts = qual.split(".")
        found: list[tuple[str, str, object]] = []
        if parts[0] in PACKAGES:
            module, _error = load_package(parts[0])
            if module is None:
                return found
            cur: object = module
            ok = True
            for part in parts[1:]:
                cur = getattr(cur, part, None)
                if cur is None:
                    ok = False
                    break
            if ok and (inspect.isroutine(cur) or inspect.isclass(cur)):
                found.append((parts[0], parts[-1], cur))
            return found
        for package, obj in self.by_name.get(parts[0], []):
            cur = obj
            ok = True
            for part in parts[1:]:
                nxt = getattr(cur, part, None)
                if nxt is None:
                    ok = False
                    break
                cur = nxt
            if ok and (inspect.isroutine(cur) or inspect.isclass(cur)):
                found.append((package, parts[-1], cur))
        if not found and len(parts) == 1:
            options = self.defined.get(parts[0], [])
            if len({id(obj) for _package, obj in options}) == 1:
                package, obj = options[0]
                found.append((package, parts[0], obj))
        return found


def pages_for(name: str, files: dict[str, list[tuple[str, str]]]) -> dict[str, str]:
    pattern = name_pattern(name)
    out = {}
    for section, pairs in files.items():
        hits = [rel for rel, text in pairs if pattern.search(text)]
        out[section] = ";".join(hits)
    return out


def extract_top_calls(src: str) -> list[tuple[int, str, str]]:
    """Return (line, qualname, arg source) for calls that start a line."""
    calls: list[tuple[int, str, str]] = []
    position = 0
    while True:
        match = re.search(r"(?<![\w.])((?:[A-Za-z_][\w]*\.)*[A-Za-z_][\w]*)\(", src[position:])
        if not match:
            break
        name = match.group(1)
        open_at = position + match.end() - 1
        line_start = src.rfind("\n", 0, position + match.start()) + 1
        prefix = src[line_start : position + match.start()].strip()
        depth = 0
        quote: str | None = None
        escape = False
        close_at = None
        for index in range(open_at, len(src)):
            char = src[index]
            if quote:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == quote:
                    quote = None
                continue
            if char in {"'", '"'}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_at = index
                    break
        if close_at is None:
            break
        position = close_at + 1
        if prefix not in {"", "-", "*", ">"}:
            continue
        line = src[:open_at].count("\n") + 1
        calls.append((line, name, src[open_at + 1 : close_at]))
    return calls


def _doc_params(arg_src: str) -> tuple[list[tuple[str, ast.AST | None, str]], bool] | None:
    """Parse a documented parameter list. The bool is True when it uses an ellipsis."""
    abbreviated = "..." in arg_src
    cleaned = re.sub(r"\.\.\.", "", arg_src)
    try:
        tree = ast.parse("def _f(" + cleaned + "):\n    pass\n")
    except SyntaxError:
        return None
    args = tree.body[0].args  # type: ignore[attr-defined]
    items: list[tuple[str, ast.AST | None, str]] = []
    pos = list(args.posonlyargs) + list(args.args)
    defaults = list(args.defaults)
    pad = len(pos) - len(defaults)
    for index, arg in enumerate(pos):
        default = defaults[index - pad] if index >= pad else None
        items.append((arg.arg, default, "positional"))
    if args.vararg:
        items.append((args.vararg.arg, None, "var_positional"))
    kw_defaults = list(args.kw_defaults)
    for arg, default in zip(args.kwonlyargs, kw_defaults):
        items.append((arg.arg, default, "keyword"))
    if args.kwarg:
        items.append((args.kwarg.arg, None, "var_keyword"))
    return items, abbreviated


def _literal(node: ast.AST | None) -> tuple[bool, object]:
    if node is None:
        return False, None
    if isinstance(node, ast.Constant) and node.value is Ellipsis:
        return False, None
    try:
        return True, ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return False, None


def compare_signature(obj: object, arg_src: str) -> list[str]:
    """Return human-readable differences between a documented list and the live signature."""
    parsed = _doc_params(arg_src)
    if parsed is None:
        return []
    items, abbreviated = parsed
    try:
        live = inspect.signature(obj)
    except (TypeError, ValueError):
        return []
    doc_names = [name for name, _default, _kind in items]
    params = list(live.parameters.values())
    if params and params[0].name in {"self", "cls"} and params[0].name not in doc_names:
        params = params[1:]
    by_name = {param.name: param for param in params}
    has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    problems: list[str] = []
    for name, default, kind in items:
        if kind in {"var_positional", "var_keyword"}:
            continue
        param = by_name.get(name)
        if param is None and not has_var_kw:
            problems.append(f"parameter {name} is not in the live signature")
            continue
        if param is None:
            continue
        if param.kind == inspect.Parameter.KEYWORD_ONLY and kind == "positional":
            problems.append(f"{name} is keyword-only in the live signature")
        ok, value = _literal(default)
        if not ok:
            continue
        if param.default is inspect.Parameter.empty:
            problems.append(f"{name} is required, documented default is {value!r}")
        else:
            try:
                differs = bool(param.default != value)
            except Exception:  # noqa: BLE001 - some defaults refuse equality
                differs = False
            if differs:
                problems.append(f"{name} default is {param.default!r}, documented as {value!r}")
    if not abbreviated and not any(kind == "var_positional" for _n, _d, kind in items):
        for param in params:
            if param.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
                continue
            if param.default is inspect.Parameter.empty and param.name not in doc_names:
                problems.append(
                    f"required parameter {param.name} is missing from the documented signature"
                )
    return problems


def _recipe_method(name: str) -> object | None:
    module, _error = load_package("py_recipes")
    recipe = getattr(module, "Recipe", None) if module is not None else None
    if recipe is None:
        return None
    return getattr(recipe, name, None)


def _bind(fn: object, n_args: int, kws: list[str], skip_self: bool) -> str | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if skip_self and params and params[0].name in {"self", "cls"}:
        params = params[1:]
    names = {param.name for param in params}
    has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    if not has_var_kw:
        extra = [key for key in kws if key not in names]
        if extra:
            return f"got an unexpected keyword argument {extra[0]!r}"
    dummy = [object()] if skip_self else []
    try:
        sig.bind(*dummy, *[object()] * n_args, **{key: object() for key in kws})
    except TypeError as exc:
        return str(exc)
    return None


def scan_python(src: str, label: str, registry: Registry) -> list[dict[str, object]]:
    """Bind imported py_* calls and simple instance methods in one python fence."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    imported: dict[str, tuple[str, object]] = {}
    modules: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("py_"):
            try:
                module = importlib.import_module(node.module)
            except Exception:  # noqa: BLE001
                continue
            package = node.module.split(".")[0]
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                if not hasattr(module, alias.name):
                    yield_missing = {
                        "package": package,
                        "name": alias.name,
                        "section": "",
                        "path": label,
                        "line": node.lineno,
                        "gap_type": "broken-example",
                        "detail": f"{node.module} has no attribute {alias.name}",
                    }
                    imported[local] = ("", yield_missing)  # type: ignore[assignment]
                    continue
                obj = getattr(module, alias.name)
                if inspect.isroutine(obj) or inspect.isclass(obj):
                    imported[local] = (package, obj)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("py_"):
                    modules[alias.asname or alias.name.split(".")[0]] = alias.name
    local_defs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    findings: list[dict[str, object]] = []
    for local, payload in list(imported.items()):
        if isinstance(payload[1], dict):
            findings.append(payload[1])
            imported.pop(local, None)
    instances: dict[str, tuple[str, type]] = {}
    in_try = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        for child in ast.walk(node)
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if isinstance(func, ast.Name) and func.id in imported and func.id not in local_defs:
            package, obj = imported[func.id]
            if inspect.isclass(obj):
                instances[target.id] = (package, obj)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or id(node) in in_try:
            continue
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            continue
        if any(isinstance(arg, ast.Constant) and arg.value is Ellipsis for arg in node.args):
            continue
        if any(kw.arg is None for kw in node.keywords):
            continue
        kws = [kw.arg for kw in node.keywords if kw.arg]
        func = node.func
        line = node.lineno
        if isinstance(func, ast.Attribute) and func.attr.startswith("step_"):
            recipe_fn = _recipe_method(func.attr)
            if recipe_fn is None:
                findings.append(
                    {
                        "package": "py_recipes",
                        "name": func.attr,
                        "path": label,
                        "line": line,
                        "gap_type": "broken-example",
                        "detail": f"Recipe has no method {func.attr}",
                    }
                )
            else:
                message = _bind(recipe_fn, len(node.args), kws, True)
                if message:
                    findings.append(
                        {
                            "package": "py_recipes",
                            "name": func.attr,
                            "path": label,
                            "line": line,
                            "gap_type": "broken-example",
                            "detail": message,
                        }
                    )
        elif isinstance(func, ast.Name) and func.id in imported and func.id not in local_defs:
            package, obj = imported[func.id]
            message = _bind(obj, len(node.args), kws, False)
            if message:
                findings.append(
                    {
                        "package": package,
                        "name": func.id,
                        "path": label,
                        "line": line,
                        "gap_type": "broken-example",
                        "detail": message,
                    }
                )
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            receiver = func.value.id
            if receiver in instances:
                package, cls = instances[receiver]
                method = getattr(cls, func.attr, None)
                if method is None:
                    findings.append(
                        {
                            "package": package,
                            "name": f"{cls.__name__}.{func.attr}",
                            "path": label,
                            "line": line,
                            "gap_type": "broken-example",
                            "detail": f"{cls.__name__} has no attribute {func.attr}",
                        }
                    )
                elif inspect.isroutine(method):
                    message = _bind(method, len(node.args), kws, True)
                    if message:
                        findings.append(
                            {
                                "package": package,
                                "name": f"{cls.__name__}.{func.attr}",
                                "path": label,
                                "line": line,
                                "gap_type": "broken-example",
                                "detail": message,
                            }
                        )
    return findings


def scan_signature_fence(src: str, label: str, registry: Registry) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for line, qual, arg_src in extract_top_calls(src):
        matches = registry.resolve(qual)
        if len(matches) != 1:
            continue
        package, leaf, obj = matches[0]
        problems = compare_signature(obj, arg_src)
        if problems:
            findings.append(
                {
                    "package": package,
                    "name": qual if "." in qual else leaf,
                    "path": label,
                    "line": line,
                    "gap_type": "stale-signature",
                    "detail": "; ".join(problems),
                }
            )
    return findings


def scan_sections(
    registry: Registry, files: dict[str, list[tuple[str, str]]]
) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for section, pairs in files.items():
        for rel, text in pairs:
            for match in FENCE.finditer(text):
                lang = match.group(1)
                body = match.group(2)
                line0 = text[: match.start()].count("\n") + 2
                if lang in PYTHON_LANGS:
                    for item in scan_python(body, rel, registry):
                        item["section"] = section
                        item["line"] = int(item["line"]) + line0 - 1
                        findings.append(item)
                elif lang in {"", "text", "signature"}:
                    for item in scan_signature_fence(body, rel, registry):
                        item["section"] = section
                        item["line"] = int(item["line"]) + line0 - 1
                        findings.append(item)
    return findings


def _cell(value: object) -> str:
    return str(value).replace("|", "/").replace("\n", " ").strip()


def _defer_reason(package: str, name: str) -> str:
    if name.startswith("_") or name in {"__version__", "version"}:
        return DEFER_REASONS.get(
            (package, name),
            "leading-underscore or version constant; not a call the reference should teach",
        )
    return DEFER_REASONS.get((package, name), "")


def _home(row: dict[str, object]) -> tuple[str, str]:
    obj = row.get("obj")
    module = inspect.getmodule(obj) if obj is not None else None
    module_name = getattr(module, "__name__", "")
    if row["package"] == "py_parsnip" and ".models." in module_name and row["kind"] == "function":
        return "Model Reference", "B"
    return "API Reference", "B"


def _impact(gap_type: str, kind: str, grounding: bool) -> int:
    base = {
        "missing-page": 100,
        "broken-example": 90,
        "nav": 86,
        "stale-signature": 82,
        "missing": 58,
    }.get(gap_type, 40)
    if grounding:
        base += 8
    if gap_type == "missing" and kind in {"function", "class"}:
        base += 6
    if gap_type == "missing" and kind == "constant":
        base -= 20
    if gap_type == "missing" and kind == "exception":
        base -= 8
    return base


def build_gaps(
    inventory: list[dict[str, object]],
    findings: list[dict[str, object]],
    files: dict[str, list[tuple[str, str]]],
    tool_count: int,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    gaps: list[dict[str, object]] = []
    joined = {section: "\n".join(text for _rel, text in pairs) for section, pairs in files.items()}
    all_text = "\n".join(joined.values())

    for package, page in API_PAGE.items():
        if page is None:
            target = {
                "py_core": "sphinx/api/core.md",
                "py_optimize": "sphinx/api/optimize.md",
                "py_skills_ai": "sphinx/api/skills_ai.md",
            }[package]
            gaps.append(
                {
                    "package": package,
                    "name": package,
                    "section": "API Reference",
                    "gap_type": "missing-page",
                    "kind": "module",
                    "grounding": True,
                    "action": (
                        f"fix: add {target} to the API Reference nav with the live public signatures, "
                        "and link the teaching chapter instead of copying it"
                    ),
                    "owner": "B",
                }
            )

    nav = (ROOT / "textbook" / "mkdocs.yml").read_text(encoding="utf-8")
    if "MCP Server (90 Tools)" in nav:
        gaps.append(
            {
                "package": "py_mcp",
                "name": "create_server",
                "section": "Quickstart Guides",
                "gap_type": "nav",
                "kind": "function",
                "grounding": True,
                "action": (
                    f"fix: retitle the Quickstart nav entry that says 90 tools; "
                    f"py_mcp/tools currently decorates {tool_count} functions with @mcp.tool. "
                    "Update MCP_SERVER_GUIDE.md to the same count and link chapter 44"
                ),
                "owner": "A",
            }
        )
    chapter = joined["Submodule Deep Dives"]
    match = re.search(r"\*\*(\d+) `@mcp\.tool\(\)`-decorated functions\*\*", chapter)
    if match and int(match.group(1)) != tool_count:
        gaps.append(
            {
                "package": "py_mcp",
                "name": "create_server",
                "section": "Submodule Deep Dives",
                "gap_type": "nav",
                "kind": "function",
                "grounding": True,
                "action": (
                    f"fix: chapter 37 says {match.group(1)} @mcp.tool functions; "
                    f"the live count in py_mcp/tools is {tool_count}. Recount and correct the catalog"
                ),
                "owner": "C",
            }
        )

    signals_page = TEXTBOOK / "sphinx" / "api" / "tidysignals.md"
    signals_text = read_text(signals_page) if signals_page.is_file() else ""
    if "signals_from_workflow" not in signals_text:
        gaps.append(
            {
                "package": "py_signals",
                "name": "signals_from_workflow",
                "section": "API Reference",
                "gap_type": "missing",
                "kind": "function",
                "grounding": True,
                "action": (
                    "fix: tidysignals.md documents the core containers and never names "
                    "signals_from_workflow, signals_from_workflow_set, group_col, "
                    "target_period_format or inference=. Add that bridge and link chapters 76 and 100"
                ),
                "owner": "B",
            }
        )
    if "py_signals" not in signals_text:
        gaps.append(
            {
                "package": "py_signals",
                "name": "py_signals",
                "section": "API Reference",
                "gap_type": "nav",
                "kind": "module",
                "grounding": True,
                "action": (
                    "fix: the API nav label is py-tidysignals and the page never says py_signals. "
                    "Name the importable package on sphinx/api/tidysignals.md"
                ),
                "owner": "B",
            }
        )

    signals_section = heading_slice(chapter, "py_signals")
    if "target_period_format" not in signals_section or "inference=" not in signals_section:
        gaps.append(
            {
                "package": "py_signals",
                "name": "signals_from_workflow",
                "section": "Submodule Deep Dives",
                "gap_type": "stale-signature",
                "kind": "function",
                "grounding": True,
                "action": (
                    "fix: the py_signals section names signals_from_workflow and omits "
                    "group_col, target_period_format and inference=. Document those parameters "
                    "and link chapters 76 and 100"
                ),
                "owner": "C",
            }
        )
    optimize_section = heading_slice(chapter, "py_optimize")
    missing_engines = [name for name in OPTIMIZE_ENGINES if name not in optimize_section]
    if missing_engines:
        gaps.append(
            {
                "package": "py_optimize",
                "name": "set_engine",
                "section": "Submodule Deep Dives",
                "gap_type": "missing",
                "kind": "function",
                "grounding": True,
                "action": (
                    "fix: the py_optimize section shows method auto and omits "
                    + ", ".join(missing_engines)
                    + ". Name those engines and link chapter 99"
                ),
                "owner": "C",
            }
        )
    backtest_section = heading_slice(chapter, "py_backtest")
    if not re.search(r"VintageCV[\s\S]{0,400}step\s*=", backtest_section):
        gaps.append(
            {
                "package": "py_backtest",
                "name": "VintageCV",
                "section": "Submodule Deep Dives",
                "gap_type": "stale-signature",
                "kind": "class",
                "grounding": True,
                "action": (
                    "fix: the py_backtest section does not document VintageCV's keyword-only "
                    "step= (default None, stride in unique observation dates). Add it and link chapter 93"
                ),
                "owner": "C",
            }
        )

    for engine in OPTIMIZE_ENGINES:
        if engine not in all_text:
            gaps.append(
                {
                    "package": "py_optimize",
                    "name": engine,
                    "section": "API Reference",
                    "gap_type": "missing",
                    "kind": "constant",
                    "grounding": True,
                    "action": (
                        f"fix: add {engine} to sphinx/api/optimize.md as an opt_spec set_engine value, "
                        "with one runnable example, and link chapter 99"
                    ),
                    "owner": "B",
                }
            )

    guide = TEXTBOOK / "sphinx" / "user_guide" / "backtesting.md"
    guide_text = read_text(guide) if guide.is_file() else ""
    if "on_all_failed" not in guide_text or "step=" not in guide_text:
        gaps.append(
            {
                "package": "py_backtest",
                "name": "VintageCV",
                "section": "User Guide",
                "gap_type": "stale-signature",
                "kind": "class",
                "grounding": True,
                "action": (
                    "fix: rewrite the VintageCV and fit_backtests examples in "
                    "sphinx/user_guide/backtesting.md against the live signature "
                    "(data, as_of_col, date_column, initial, assess, step) and document "
                    "fit_backtests(on_all_failed=). The page still shows vintage_dates, "
                    "forecast_horizon and min_train_size. Link chapter 93"
                ),
                "owner": "C",
            }
        )
    sens = TEXTBOOK / "sphinx" / "user_guide" / "sensitivity.md"
    sens_text = read_text(sens) if sens.is_file() else ""
    if "future_predictors" not in sens_text:
        gaps.append(
            {
                "package": "py_sensitivity",
                "name": "importance_over_resamples",
                "section": "User Guide",
                "gap_type": "missing",
                "kind": "function",
                "grounding": True,
                "action": (
                    "fix: document the point-in-time guard on importance_over_resamples: "
                    "a split whose analysed predictors are all constant or NaN "
                    "(VintageCV future_predictors persistence or unavailable) raises SensitivityError. "
                    "Link chapter 69"
                ),
                "owner": "C",
            }
        )
    recipes = TEXTBOOK / "sphinx" / "user_guide" / "recipes.md"
    recipes_text = read_text(recipes) if recipes.is_file() else ""
    for helper in ("bind_scores", "fill_safe_values", "rank_best_score", "imp_rf_conditional"):
        if helper not in all_text:
            gaps.append(
                {
                    "package": "py_recipes",
                    "name": helper,
                    "section": "User Guide",
                    "kind": "function",
                    "gap_type": "missing",
                    "grounding": True,
                    "action": (
                        f"fix: document {helper} in sphinx/user_guide/recipes.md "
                        "(or the API recipes page) and link chapter 86"
                    ),
                    "owner": "C",
                }
            )
        elif helper not in recipes_text and helper not in joined["API Reference"]:
            gaps.append(
                {
                    "package": "py_recipes",
                    "name": helper,
                    "section": "User Guide",
                    "kind": "function",
                    "gap_type": "missing",
                    "grounding": True,
                    "action": (
                        f"fix: {helper} is absent from the user guide and the API recipes page. "
                        "Add the live signature and link chapter 86"
                    ),
                    "owner": "C",
                }
            )

    mcp_page = read_text(TEXTBOOK / "sphinx" / "api" / "mcp.md")
    quick_mcp = ""
    quick_path = TEXTBOOK / "quickstart" / "MCP_SERVER_GUIDE.md"
    if quick_path.is_file():
        quick_mcp = read_text(quick_path)
    for tool in READER_TOOLS:
        if tool not in mcp_page:
            gaps.append(
                {
                    "package": "py_mcp",
                    "name": tool,
                    "section": "API Reference",
                    "gap_type": "missing",
                    "kind": "function",
                    "grounding": True,
                    "action": (
                        f"fix: add {tool} to sphinx/api/mcp.md. "
                        "tidy_model also serves the static app ui://py-tidymodels/tidy-model. "
                        "Link chapter 44"
                    ),
                    "owner": "B",
                }
            )
        if tool not in quick_mcp:
            gaps.append(
                {
                    "package": "py_mcp",
                    "name": tool,
                    "section": "Quickstart Guides",
                    "gap_type": "missing",
                    "kind": "function",
                    "grounding": True,
                    "action": (
                        f"fix: add {tool} to quickstart/MCP_SERVER_GUIDE.md and link chapter 44"
                    ),
                    "owner": "A",
                }
            )

    models_text = joined["Model Reference"]
    for name, action in (
        (
            "heteroscedasticity_tests",
            "fix: document heteroscedasticity_tests (white and goldfeld_quandt) "
            "on the model reference or the parsnip API page and link chapter 85",
        ),
        (
            "influence_outliers",
            "fix: document influence_outliers (GLM leverage, Cook's distance, studentised residuals) "
            "on the model reference or the parsnip API page and link chapter 85",
        ),
    ):
        if name not in models_text and name not in joined["API Reference"]:
            gaps.append(
                {
                    "package": "py_parsnip",
                    "name": name,
                    "section": "Model Reference",
                    "gap_type": "missing",
                    "kind": "function",
                    "grounding": True,
                    "action": action,
                    "owner": "B",
                }
            )
    if "ma_order" not in models_text:
        gaps.append(
            {
                "package": "py_parsnip",
                "name": "garch_reg",
                "section": "Model Reference",
                "gap_type": "missing",
                "kind": "function",
                "grounding": True,
                "action": (
                    "fix: document garch_reg ma_order (ARMA-GARCH, psi-weighted forecast variance) "
                    "in sphinx/models/time_series.md"
                ),
                "owner": "B",
            }
        )

    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for item in findings:
        key = (str(item["package"]), str(item["name"]), str(item["section"]), str(item["gap_type"]))
        grouped[key].append(item)
    for (package, name, section, gap_type), items in grouped.items():
        shown = items[:3]
        detail = "; ".join(f"{row['path']}:{row['line']} {row['detail']}" for row in shown)
        extra = len(items) - len(shown)
        if extra > 0:
            detail += f"; and {extra} more"
        gaps.append(
            {
                "package": package,
                "name": name,
                "section": section,
                "gap_type": gap_type,
                "kind": "function",
                "grounding": False,
                "action": f"fix: {detail}",
                "owner": SECTION_OWNER[section],
            }
        )

    present = {
        (str(row["package"]), str(row["name"]))
        for row in inventory
        if any(row.get(section) for section in SECTION_ORDER)
    }
    already_missing = {
        (str(row["package"]), str(row["name"])) for row in gaps if row["gap_type"] == "missing"
    }
    for row in inventory:
        package = str(row["package"])
        name = str(row["name"])
        if (package, name) in present or (package, name) in already_missing:
            continue
        home, owner = _home(row)
        reason = _defer_reason(package, name)
        page = API_PAGE.get(package) or {
            "py_core": "sphinx/api/core.md",
            "py_optimize": "sphinx/api/optimize.md",
            "py_skills_ai": "sphinx/api/skills_ai.md",
        }.get(package, "the package API page")
        if home == "Model Reference":
            page = "sphinx/models (the family page) and sphinx/api/parsnip.md"
        signature = str(row.get("signature") or "")
        sig_bit = f" Live signature: `{signature}`." if signature else ""
        if reason:
            action = f"defer: {reason}"
        else:
            action = (
                f"fix: {name} is absent from all six reference sections. "
                f"Add it to {page}.{sig_bit}"
            )
        gaps.append(
            {
                "package": package,
                "name": name,
                "section": home,
                "gap_type": "missing",
                "kind": str(row["kind"]),
                "grounding": False,
                "action": action,
                "owner": owner,
            }
        )

    section_paths = section_files()
    for section, paths in section_paths.items():
        bad = site_mismatches(paths)
        if not bad:
            continue
        preview = ", ".join(bad[:5])
        if len(bad) > 5:
            preview += f", and {len(bad) - 5} more"
        gaps.append(
            {
                "package": "-",
                "name": "site-copy",
                "section": section,
                "gap_type": "nav",
                "kind": "module",
                "grounding": False,
                "action": (
                    f"fix: copy {len(bad)} page(s) byte-for-byte to textbook-site/docs/: {preview}"
                ),
                "owner": SECTION_OWNER[section],
            }
        )

    for row in gaps:
        row["impact"] = _impact(
            str(row["gap_type"]), str(row.get("kind", "")), bool(row.get("grounding"))
        )
    gaps.sort(
        key=lambda row: (
            SECTION_ORDER.index(str(row["section"])),
            -int(row["impact"]),
            str(row["package"]),
            str(row["name"]),
            str(row["gap_type"]),
        )
    )
    for index, row in enumerate(gaps, start=1):
        row["id"] = f"G-{index:03d}"
    return gaps, joined


def write_csv(inventory: list[dict[str, object]]) -> None:
    fieldnames = ["package", "name", "kind", "signature", *SECTION_ORDER]
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in inventory:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_ledger(
    inventory: list[dict[str, object]],
    gaps: list[dict[str, object]],
    tool_count: int,
    import_errors: dict[str, str],
    index_skips: list[str],
    signature_fence_mismatches: int,
) -> None:
    by_section: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_type: dict[str, int] = defaultdict(int)
    for row in gaps:
        by_section[str(row["section"])].append(row)
        by_type[str(row["gap_type"])] += 1
    signals = [row for row in inventory if row["package"] == "py_signals"]
    covered = sum(1 for row in signals if row.get("API Reference"))
    lines = [
        "# Textbook reference refresh — gap ledger",
        "",
        "Phase 1 only. This ledger is the approval gate. Phase 2 does not start until Helwyr55 approves it. No textbook page was edited to produce these rows.",
        "",
        "## How a row was decided",
        "",
        "Public names are `__all__` when `__init__.py` assigns that list, and otherwise the names bound in `__init__.py` that do not start with an underscore. `inventory.csv` records `inspect.signature` and the reference page that contains each name. A `missing` row for a public name means the name is absent from all six sections (Quickstart Guides, API Reference, User Guide, Model Reference, Examples, and chapter 37).",
        "",
        "Signature rows come from two checks. Python fences are parsed and bound with `inspect.signature` for names imported from a `py_*` module, for `Recipe.step_*` calls, and for methods on a name assigned from a public class in that fence. An unexpected keyword is reported before a missing required argument, because `Signature.bind` raises the missing-argument error first. Unlabelled, `text` and `signature` fences that show a call at the start of a line are compared parameter-by-parameter, including defaults. A documented default is flagged only when it literal-evaluates to a different value. Abbreviated lists that contain `...` are not flagged for missing optional parameters. Calls inside `try` and calls that use `*args`, `**kwargs` or `...` are skipped. A bare name that is not in `__all__` is compared when exactly one callable with that name is defined in the package.",
        "",
        f"Signature fences that resolved to one callable produced {signature_fence_mismatches} parameter or default mismatches.",
        "",
        "Rows are ranked by user impact inside each section: a missing package page, then a broken example, then a wrong nav count, then a stale signature, then a public name that appears nowhere. Owners follow the section split. A owns Quickstart and Examples. B owns API Reference and Model Reference. C owns the User Guide and chapter 37.",
        "",
        "## What the pages cover today",
        "",
        f"`sphinx/api/` has 20 pages. There is no page for `py_core`, `py_optimize` or `py_skills_ai`, and the API nav does not list them. `docs/api/optimisation.rst` exists; `textbook/scripts/sync_sphinx_to_mkdocs.py` does not, so the textbook mirror was never given an optimize page. The API markdown pages say they were generated by that missing script.",
        "",
        f"`sphinx/api/tidysignals.md` is the py_signals page in the nav, under the label py-tidysignals. It contains {covered} of {len(signals)} package-level public names. It does not mention `py_signals` or `signals_from_workflow`. Chapter 37 names the tidymodels bridge and does not document `group_col`, `target_period_format` or `inference=`.",
        "",
        f"`py_mcp/tools` decorates {tool_count} functions with `@mcp.tool`. The Quickstart nav says 90. Chapter 37 says 112 and does list the `readers` module and the tidy app.",
        "",
        "Chapter 37 is the only reference section that walks `opt_spec`, `signals_from_workflow`, `list_items` and `on_all_failed`. `tree_milp`, `slsqp`, `optuna` and `cma` are absent from all six sections. The user-guide backtest page still constructs `VintageCV` with `vintage_dates`, `forecast_horizon` and `min_train_size`.",
        "",
        "## Totals",
        "",
        f"Public names in `inventory.csv`: {len(inventory)}. Gap rows: {len(gaps)}.",
        "",
        "### Per section",
        "",
        "| section | rows | fix | defer |",
        "|---|---:|---:|---:|",
    ]
    for section in SECTION_ORDER:
        rows = by_section.get(section, [])
        fixes = sum(1 for row in rows if str(row["action"]).startswith("fix:"))
        defers = sum(1 for row in rows if str(row["action"]).startswith("defer:"))
        lines.append(f"| {section} | {len(rows)} | {fixes} | {defers} |")
    lines.extend(["", "### Per gap type", "", "| gap type | rows |", "|---|---:|"])
    for gap_type in ("missing", "stale-signature", "broken-example", "missing-page", "nav"):
        lines.append(f"| {gap_type} | {by_type.get(gap_type, 0)} |")
    if import_errors:
        lines.extend(
            [
                "",
                "## Import failures",
                "",
                "Names from a package that failed to import are still listed. Their signature cell is empty, and signature comparison skipped them.",
                "",
            ]
        )
        for key, message in sorted(import_errors.items()):
            lines.append(f"- `{key}`: {_cell(message)}")
    if index_skips:
        lines.extend(
            [
                "",
                f"Optional submodules skipped while indexing documented names: {len(index_skips)}. They need an extra that is not installed (torch for the py_recipes RL trainers). Public `__init__` imports still succeeded.",
                "",
            ]
        )
    lines.extend(
        [
            "",
            "## Ledger",
            "",
            "| id | package | name | section | gap type | action | owner |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in gaps:
        lines.append(
            "| {id} | {package} | {name} | {section} | {gap_type} | {action} | {owner} |".format(
                id=row["id"],
                package=_cell(row["package"]),
                name=_cell(row["name"]),
                section=_cell(row["section"]),
                gap_type=_cell(row["gap_type"]),
                action=_cell(row["action"]),
                owner=_cell(row["owner"]),
            )
        )
    lines.append("")
    LEDGER_PATH.write_text("\n".join(lines), encoding="utf-8")


def collect() -> tuple[list[dict[str, object]], list[dict[str, object]], Registry]:
    registry = Registry()
    registry.load()
    files = {
        section: [(rel_textbook(path), read_text(path)) for path in paths]
        for section, paths in section_files().items()
    }
    inventory: list[dict[str, object]] = []
    for row in registry.rows:
        recorded = dict(row)
        recorded.pop("obj", None)
        recorded.update(pages_for(str(row["name"]), files))
        recorded["obj"] = row["obj"]
        inventory.append(recorded)
    findings = scan_sections(registry, files)
    return inventory, findings, registry


def main() -> int:
    print("loading public APIs", flush=True)
    inventory, findings, registry = collect()
    write_csv(inventory)
    print(f"wrote {CSV_PATH} ({len(inventory)} names)", flush=True)
    files = {
        section: [(rel_textbook(path), read_text(path)) for path in paths]
        for section, paths in section_files().items()
    }
    tool_count = mcp_tool_count()
    gaps, _joined = build_gaps(inventory, findings, files, tool_count)
    fence_mismatches = sum(1 for item in findings if item.get("gap_type") == "stale-signature")
    write_ledger(
        inventory,
        gaps,
        tool_count,
        registry.import_errors,
        registry.index_skips,
        fence_mismatches,
    )
    print(f"wrote {LEDGER_PATH} ({len(gaps)} gaps, {len(findings)} signature findings)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
