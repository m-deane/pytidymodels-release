#!/usr/bin/env python3
"""Write the library catalog consumed by py_core.catalog.

Introspects model factories and Recipe.step_* methods, keeps category and
description text already stored in py_core/catalog.json (or, on the first
run, in the literal tables in py_mcp/tools/_model_constants.py), and writes:

- py_core/catalog.json
- react-dashboard/frontend/src/data/generatedCatalog.ts

``python scripts/generate_catalog.py --check`` exits non-zero when either
committed artifact drifts from the library. dashboard-codegen.yml runs that
check. Factories listed in ``UNPUBLISHED_OPTIONAL_MODELS`` are optional
extras omitted from both artifacts.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CATALOG_JSON = ROOT / "py_core" / "catalog.json"
CATALOG_TS = ROOT / "react-dashboard" / "frontend" / "src" / "data" / "generatedCatalog.ts"
CONSTANTS = ROOT / "py_mcp" / "tools" / "_model_constants.py"
FRONT_DOOR = ROOT / "py_recipes" / "front_door"
SUPERVISED = ROOT / "py_workflows" / "supervised_steps.py"
MODELS_DIR = ROOT / "py_parsnip" / "models"
PARSNIP_INIT = ROOT / "py_parsnip" / "__init__.py"

MODEL_KEYS = ("name", "engines", "category", "factory")
STEP_KEYS = ("name", "module", "supervised")

# Exported factories that stay out of the published catalog. They are optional
# extras and are not written into catalog.json or generatedCatalog.ts, so
# list_models() / MODEL_FACTORIES never see them. A name here still has to be
# a real exported factory with a registered engine, and it must not also have
# a catalog category. Publishing it means adding the category and deleting
# the entry. Each reason is at least 20 characters.
UNPUBLISHED_OPTIONAL_MODELS = {
    "chronos_reg": (
        "Chronos-2 (brulee_chronos) is the optional [chronos] extra. Its weights "
        "are not installed on the Space image, so chronos_reg stays out of the "
        "published catalog and MODEL_FACTORIES."
    ),
}

# Dashboard names that are not Recipe methods. The three-name mismatch is the
# auto-selection family: step_select_auto, step_predictors_best, and
# step_predictors_desirability must all be real catalog steps (the singular
# spellings delegate to them). step_corr and step_arrange are real Recipe
# methods (unsupervised recipes::step_corr, and recipes::step_arrange).
DASHBOARD_STEP_ALIASES = {
    "step_adx": "step_trend",
    "step_atr": "step_volatility",
    "step_bin": "step_discretize",
    "step_bollinger": "step_volatility",
    "step_ema": "step_ewm",
    "step_filter": None,
    "step_macd": "step_oscillators",
    "step_one_hot": "step_dummy",
    "step_ordinal": "step_integer",
    "step_rsi": "step_oscillators",
    "step_sample": None,
    "step_shuffle": None,
    "step_slice": None,
    "step_sma": "step_rolling",
    "step_spline": "step_ns",
    "step_spline_b": "step_bs",
    "step_target": "step_target_encode",
}


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Set)):
        return [_literal(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_literal(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _literal(key): _literal(value)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal(node.left) + _literal(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    raise TypeError("unsupported literal: {0}".format(type(node).__name__))


def _assigned_dict(path: Path, name: str) -> Optional[dict]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            continue
        if isinstance(node.value, ast.Dict):
            value = _literal(node.value)
            if isinstance(value, dict):
                return value
    return None


def _editorial_from_constants() -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Category and description tables, when _model_constants still stores them."""
    categories = _assigned_dict(CONSTANTS, "MODEL_CATEGORIES")
    descriptions = _assigned_dict(CONSTANTS, "MODEL_DESCRIPTIONS")
    steps = _assigned_dict(CONSTANTS, "STEP_CATEGORIES")
    if not categories or not descriptions or not steps:
        return {}, {}
    models: Dict[str, dict] = {}
    for category, names in categories.items():
        for model_name in names:
            models[model_name] = {
                "category": category,
                "description": descriptions.get(model_name, ""),
            }
    step_rows: Dict[str, dict] = {}
    for category, pairs in steps.items():
        for pair in pairs:
            step_name, description = pair[0], pair[1]
            step_rows[step_name] = {"category": category, "description": description}
    return models, step_rows


def _editorial_from_catalog(document: dict) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    models = {
        row["name"]: {"category": row["category"], "description": row.get("description", "")}
        for row in document.get("models", [])
    }
    steps = {
        row["name"]: {"category": row["category"], "description": row.get("description", "")}
        for row in document.get("steps", [])
    }
    return models, steps


def _load_editorial() -> Tuple[Dict[str, dict], Dict[str, dict]]:
    if CATALOG_JSON.is_file():
        document = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
        models, steps = _editorial_from_catalog(document)
        if models and steps:
            return models, steps
    return _editorial_from_constants()


def _exported_factories() -> set:
    tree = ast.parse(PARSNIP_INIT.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            values = _literal(node.value)
            return {item for item in values if isinstance(item, str)}
    return set()


def _default_engine(func: ast.FunctionDef) -> Optional[str]:
    args = func.args
    names = [arg.arg for arg in args.args]
    offset = len(names) - len(args.defaults)
    for index, default in enumerate(args.defaults):
        if names[offset + index] == "engine" and isinstance(default, ast.Constant):
            if isinstance(default.value, str):
                return default.value
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == "engine" and isinstance(default, ast.Constant):
            if isinstance(default.value, str):
                return default.value
    return None


def _model_type(func: ast.FunctionDef) -> Optional[str]:
    for node in ast.walk(func):
        if (
            isinstance(node, ast.keyword)
            and node.arg == "model_type"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    return None


def _registered_engines() -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {}
    roots = [ROOT / "py_parsnip" / "engines", ROOT / "py_bayes" / "engines"]
    files: List[Path] = []
    for base in roots:
        if base.is_dir():
            files.extend(path for path in base.rglob("*.py") if path.name != "__init__.py")
    for path in sorted(files):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            deco_list = getattr(node, "decorator_list", None)
            if not deco_list:
                continue
            for deco in deco_list:
                if not (
                    isinstance(deco, ast.Call)
                    and isinstance(deco.func, ast.Name)
                    and deco.func.id == "register_engine"
                    and len(deco.args) >= 2
                    and all(isinstance(arg, ast.Constant) for arg in deco.args[:2])
                ):
                    continue
                model_name = deco.args[0].value
                engine_name = deco.args[1].value
                bucket = found.setdefault(model_name, [])
                if engine_name not in bucket:
                    bucket.append(engine_name)
    return found


def _order_engines(default: Optional[str], engines: List[str]) -> List[str]:
    rest = sorted(engine for engine in engines if engine != default)
    if default and default in engines:
        return [default, *rest]
    return rest


def _resolve_model_category(name: str, meta: Optional[dict]) -> Optional[str]:
    """Category for a factory, or None when it is an unpublished optional extra.

    A factory with neither a catalog category nor an unpublished entry fails
    closed. An unpublished name that also has a category fails closed too:
    publishing it requires deleting the unpublished entry.
    """
    reason = UNPUBLISHED_OPTIONAL_MODELS.get(name)
    categorized = None
    if meta is not None and meta.get("category"):
        categorized = meta["category"]
    if reason is not None:
        if not isinstance(reason, str) or len(reason.strip()) < 20:
            raise SystemExit(
                "UNPUBLISHED_OPTIONAL_MODELS[{0!r}] needs a written reason "
                "of at least 20 characters.".format(name)
            )
        if categorized is not None:
            raise SystemExit(
                "{0} is an unpublished optional model but catalog.json already "
                "has a category. Remove it from UNPUBLISHED_OPTIONAL_MODELS "
                "before publishing.".format(name)
            )
        return None
    if categorized is None:
        raise SystemExit(
            "catalog has no category for {0}. Add category and description "
            "to py_core/catalog.json, then re-run. Optional extras that must "
            "stay out of MODEL_FACTORIES belong in UNPUBLISHED_OPTIONAL_MODELS "
            "with a written reason.".format(name)
        )
    return categorized


def collect_models(editorial: Dict[str, dict]) -> List[dict]:
    exported = _exported_factories()
    engines = _registered_engines()
    discovered: Dict[str, dict] = {}
    unpublished_seen = set()
    for path in sorted(MODELS_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            model_type = _model_type(node)
            if model_type is None or model_type != node.name:
                continue
            if node.name not in exported:
                raise SystemExit("factory {0} is not exported from py_parsnip".format(node.name))
            registered = engines.get(node.name)
            if not registered:
                raise SystemExit("no @register_engine entries for {0}".format(node.name))
            meta = editorial.get(node.name)
            category = _resolve_model_category(node.name, meta)
            if category is None:
                unpublished_seen.add(node.name)
                continue
            discovered[node.name] = {
                "name": node.name,
                "engines": _order_engines(_default_engine(node), registered),
                "category": category,
                "factory": "py_parsnip.{0}".format(node.name),
                "description": meta.get("description") or "",
            }
    missing_unpublished = sorted(set(UNPUBLISHED_OPTIONAL_MODELS) - unpublished_seen)
    if missing_unpublished:
        raise SystemExit(
            "UNPUBLISHED_OPTIONAL_MODELS names models that are not exported "
            "factories: {0}".format(missing_unpublished)
        )
    missing = sorted(set(editorial) - set(discovered))
    if missing:
        raise SystemExit("catalog.json names models that are not factories: {0}".format(missing))
    ordered_names: List[str] = []
    for name in editorial:
        if name in discovered:
            ordered_names.append(name)
    for name in sorted(discovered):
        if name not in ordered_names:
            ordered_names.append(name)
    return [discovered[name] for name in ordered_names]


def _class_index() -> Dict[str, Tuple[str, Optional[bool], List[str]]]:
    """class name -> (module, explicit is_supervised or None, base names)."""
    index: Dict[str, Tuple[str, Optional[bool], List[str]]] = {}
    for path in (ROOT / "py_recipes").rglob("*.py"):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            flag: Optional[bool] = None
            for stmt in node.body:
                target_names: List[str] = []
                value = None
                if isinstance(stmt, ast.Assign):
                    value = stmt.value
                    target_names = [
                        target.id for target in stmt.targets if isinstance(target, ast.Name)
                    ]
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    value = stmt.value
                    target_names = [stmt.target.id]
                if "is_supervised" in target_names and isinstance(value, ast.Constant):
                    if isinstance(value.value, bool):
                        flag = value.value
            bases = [base.id for base in node.bases if isinstance(base, ast.Name)]
            if node.name in index and index[node.name][0] != module:
                raise SystemExit("duplicate step class {0}".format(node.name))
            index[node.name] = (module, flag, bases)
    return index


def _allowlist() -> set:
    tree = ast.parse(SUPERVISED.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "_SUPERVISED_STEP_TYPE_NAMES"
            for target in node.targets
        ):
            continue
        value = node.value
        if isinstance(value, ast.Call) and value.args:
            value = value.args[0]
        names = _literal(value)
        return set(names)
    raise SystemExit("could not read _SUPERVISED_STEP_TYPE_NAMES")


def _effective_supervised(
    class_name: str,
    classes: Dict[str, Tuple[str, Optional[bool], List[str]]],
    allow: set,
    seen: Optional[set] = None,
) -> bool:
    seen = seen or set()
    if class_name in seen:
        return False
    if class_name == "Step":
        return False
    info = classes.get(class_name)
    if info is None:
        return class_name in allow
    _module, flag, bases = info
    if flag is not None:
        return flag
    # A supervised base makes the subclass supervised, but an unsupervised
    # base must not override the subclass's own allowlist entry (e.g. the
    # filter steps that inherit _SupervisedFilterMixin are listed in
    # _SUPERVISED_STEP_TYPE_NAMES themselves).
    for base in bases:
        if (base == "Step" or base in classes) and _effective_supervised(
            base, classes, allow, seen | {class_name}
        ):
            return True
    return class_name in allow


def _recipe_methods() -> Dict[str, ast.FunctionDef]:
    """``Recipe.step_*`` methods defined on the front-door mixins.

    ``Recipe`` inherits these methods. The class body in ``recipe.py`` no
    longer holds them, so the catalog walks ``py_recipes/front_door``.
    """
    found: Dict[str, ast.FunctionDef] = {}
    for path in sorted(FRONT_DOOR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("step_"):
                    if item.name in found:
                        raise SystemExit(
                            "duplicate step method {0} in {1}".format(item.name, path.name)
                        )
                    found[item.name] = item
    if not found:
        raise SystemExit("no Recipe.step_* methods under py_recipes/front_door")
    return found


def _method_binding(func: ast.FunctionDef) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (class name, import module or None, delegate method or None)."""
    imports: Dict[str, str] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports[alias.asname or alias.name] = node.module
    constructed: Optional[str] = None
    for node in ast.walk(func):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_step"
            and node.args
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
        ):
            continue
        constructed = node.args[0].func.id
        break
    if constructed is None:
        constructed_names = []
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in imports
                and node.func.id.startswith("Step")
            ):
                constructed_names.append(node.func.id)
        unique = list(dict.fromkeys(constructed_names))
        if len(unique) == 1:
            constructed = unique[0]
    delegate: Optional[str] = None
    for node in ast.walk(func):
        if not (isinstance(node, ast.Return) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        if (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "self"
            and call.func.attr.startswith("step_")
        ):
            delegate = call.func.attr
    module = imports.get(constructed) if constructed else None
    return constructed, module, delegate


def collect_steps(editorial: Dict[str, dict]) -> List[dict]:
    methods = _recipe_methods()
    classes = _class_index()
    allow = _allowlist()
    bindings = {name: _method_binding(func) for name, func in methods.items()}

    def resolve(name: str, seen: set) -> Tuple[str, str, bool]:
        if name in seen:
            raise SystemExit("step delegate cycle at {0}".format(name))
        class_name, module, delegate = bindings[name]
        if class_name:
            if module is None:
                located = classes.get(class_name)
                if located is None:
                    raise SystemExit("{0} constructs unknown class {1}".format(name, class_name))
                module = located[0]
            return class_name, module, _effective_supervised(class_name, classes, allow)
        if delegate:
            return resolve(delegate, seen | {name})
        raise SystemExit("could not resolve step class for {0}".format(name))

    discovered: Dict[str, dict] = {}
    for name in methods:
        _class_name, module, supervised = resolve(name, set())
        meta = editorial.get(name)
        if meta is None or not meta.get("category"):
            raise SystemExit(
                "catalog has no category for {0}. Add category and description "
                "to py_core/catalog.json, then re-run.".format(name)
            )
        discovered[name] = {
            "name": name,
            "module": module,
            "supervised": bool(supervised),
            "category": meta["category"],
            "description": meta.get("description") or "",
        }
    extra = sorted(set(editorial) - set(discovered))
    if extra:
        raise SystemExit("catalog.json names steps that are not Recipe methods: {0}".format(extra))
    ordered = [name for name in editorial if name in discovered]
    for name in sorted(discovered):
        if name not in ordered:
            ordered.append(name)
    return [discovered[name] for name in ordered]


def build_document() -> dict:
    model_editorial, step_editorial = _load_editorial()
    if not model_editorial or not step_editorial:
        raise SystemExit(
            "no catalog editorial data. Restore py_core/catalog.json or the "
            "literal MODEL_CATEGORIES / STEP_CATEGORIES tables."
        )
    return {
        "models": collect_models(model_editorial),
        "steps": collect_steps(step_editorial),
        "aliases": [
            {"name": name, "target": target}
            for name, target in sorted(DASHBOARD_STEP_ALIASES.items())
        ],
    }


def _projection(rows: List[dict], keys: Tuple[str, ...]) -> List[dict]:
    return [{key: row[key] for key in keys} for row in rows]


def render_ts(document: dict) -> str:
    models = json.dumps(_projection(document["models"], MODEL_KEYS), indent=2)
    steps = json.dumps(_projection(document["steps"], STEP_KEYS), indent=2)
    return (
        "/**\n"
        " * Generated by scripts/generate_catalog.py. Do not edit.\n"
        " * Identity for models and recipe steps. UI params stay in\n"
        " * modelDefinitions.ts and recipeSteps.ts and are joined by name.\n"
        " */\n"
        "export interface CatalogModel {\n"
        "  name: string;\n"
        "  engines: string[];\n"
        "  category: string;\n"
        "  factory: string;\n"
        "}\n"
        "\n"
        "export interface CatalogStep {\n"
        "  name: string;\n"
        "  module: string;\n"
        "  supervised: boolean;\n"
        "}\n"
        "\n"
        "export const CATALOG_MODELS: CatalogModel[] = " + models + ";\n"
        "\n"
        "export const CATALOG_STEPS: CatalogStep[] = " + steps + ";\n"
    )


def render_json(document: dict) -> str:
    return json.dumps(document, indent=2) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if catalog.json or generatedCatalog.ts drift",
    )
    args = parser.parse_args(argv)
    document = build_document()
    json_text = render_json(document)
    ts_text = render_ts(document)
    if args.check:
        drifted = []
        if not CATALOG_JSON.is_file() or CATALOG_JSON.read_text(encoding="utf-8") != json_text:
            drifted.append(str(CATALOG_JSON.relative_to(ROOT)))
        if not CATALOG_TS.is_file() or CATALOG_TS.read_text(encoding="utf-8") != ts_text:
            drifted.append(str(CATALOG_TS.relative_to(ROOT)))
        if drifted:
            print("catalog drift: {0}".format(", ".join(drifted)), file=sys.stderr)
            print("run: python scripts/generate_catalog.py", file=sys.stderr)
            return 1
        print(
            "catalog ok: {0} models, {1} steps".format(
                len(document["models"]), len(document["steps"])
            )
        )
        return 0
    CATALOG_JSON.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_TS.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_JSON.write_text(json_text, encoding="utf-8")
    CATALOG_TS.write_text(ts_text, encoding="utf-8")
    print(
        "wrote {0} ({1} models, {2} steps) and {3}".format(
            CATALOG_JSON.relative_to(ROOT),
            len(document["models"]),
            len(document["steps"]),
            CATALOG_TS.relative_to(ROOT),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
