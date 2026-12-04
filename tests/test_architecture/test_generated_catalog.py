"""The generated catalog is the only model and recipe-step identity list.

``list_models`` / ``list_steps`` project a fixed key set. Consumers
(MCP constants, dashboard routes, the frontend generated module) must
match that projection. ``scripts/generate_catalog.py --check`` fails
when the committed artifact drifts from the library.
"""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "react-dashboard" / "backend"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from py_core.catalog import list_models, list_steps, load  # noqa: E402
from py_mcp.tools._model_constants import (  # noqa: E402
    MODEL_CATEGORIES,
    MODEL_DESCRIPTIONS,
    STEP_CATEGORIES,
)
from py_recipes.recipe import Recipe  # noqa: E402
from api.routes.models import MODEL_DEFINITIONS  # noqa: E402
from api.routes.recipes import STEP_DEFINITIONS  # noqa: E402

MODEL_KEYS = ("name", "engines", "category", "factory")
STEP_KEYS = ("name", "module", "supervised")
AUTO_SELECTION = (
    "step_select_auto",
    "step_predictors_best",
    "step_predictors_desirability",
)


def _ts_array(const_name: str) -> list:
    text = (
        ROOT / "react-dashboard" / "frontend" / "src" / "data" / "generatedCatalog.ts"
    ).read_text(encoding="utf-8")
    marker = "export const {0}:".format(const_name)
    start = text.index(marker)
    equals = text.index("=", start)
    end = text.index(";\n", equals)
    return json.loads(text[equals + 1 : end])


def _recipe_step_names() -> set:
    return {
        name for name in dir(Recipe) if name.startswith("step_") and callable(getattr(Recipe, name))
    }


def _frontend_step_types() -> set:
    text = (ROOT / "react-dashboard" / "frontend" / "src" / "data" / "recipeSteps.ts").read_text(
        encoding="utf-8"
    )
    tree_types = set()
    # The file is TypeScript. Step entries use `type: 'step_...'`.
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("type: 'step_") and stripped.endswith("',"):
            tree_types.add(stripped[len("type: '") : -2])
    return tree_types


def test_list_models_projects_locked_keys():
    rows = list_models()
    assert rows
    for row in rows:
        assert tuple(row) == MODEL_KEYS
        assert isinstance(row["name"], str) and row["name"]
        assert row["engines"] and all(isinstance(engine, str) for engine in row["engines"])
        assert isinstance(row["category"], str) and row["category"]
        assert row["factory"] == "py_parsnip.{0}".format(row["name"])


def test_list_steps_projects_locked_keys():
    rows = list_steps()
    assert rows
    for row in rows:
        assert tuple(row) == STEP_KEYS
        assert isinstance(row["name"], str) and row["name"].startswith("step_")
        assert isinstance(row["module"], str) and row["module"].startswith("py_recipes.")
        assert isinstance(row["supervised"], bool)


def test_catalog_module_imports_no_other_py_package():
    tree = ast.parse((ROOT / "py_core" / "catalog.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert not (name.startswith("py_") and not name.startswith("py_core")), name


def _catalog_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_catalog", ROOT / "scripts" / "generate_catalog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unpublished_optional_models_stay_out_of_both_artifacts():
    """Optional extras can omit a catalog category without a dashboard edit.

    ``chronos_reg`` is a real exported factory. It is absent from
    ``list_models()`` and from ``generatedCatalog.ts``, so MODEL_FACTORIES
    does not gain it. A factory with neither a category nor an unpublished
    reason still fails closed.
    """
    gen = _catalog_generator()
    assert gen._resolve_model_category("chronos_reg", None) is None
    reason = gen.UNPUBLISHED_OPTIONAL_MODELS["chronos_reg"]
    assert isinstance(reason, str) and len(reason.strip()) >= 20
    assert "chronos_reg" not in {row["name"] for row in list_models()}
    assert all(row["name"] != "chronos_reg" for row in _ts_array("CATALOG_MODELS"))

    parity = importlib.util.spec_from_file_location(
        "model_registry_parity",
        ROOT / "tests" / "test_architecture" / "test_model_registry_parity.py",
    )
    parity_mod = importlib.util.module_from_spec(parity)
    parity.loader.exec_module(parity_mod)
    assert set(gen.UNPUBLISHED_OPTIONAL_MODELS) == set(parity_mod.DASHBOARD_EXCLUSIONS)

    with pytest.raises(SystemExit, match="catalog has no category for missing_reg"):
        gen._resolve_model_category("missing_reg", None)
    with pytest.raises(SystemExit, match="already has a category"):
        gen._resolve_model_category("chronos_reg", {"category": "timeseries"})


def test_generate_catalog_check_is_clean():
    completed = subprocess.run(
        [sys.executable, "scripts/generate_catalog.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_recipe_methods_match_list_steps():
    catalog_names = {row["name"] for row in list_steps()}
    assert _recipe_step_names() == catalog_names


def test_step_modules_import():
    modules = sorted({row["module"] for row in list_steps()})
    for module in modules:
        importlib.import_module(module)


def test_mcp_constants_follow_catalog_order():
    document = load()
    expected_models = {}
    for row in document["models"]:
        expected_models.setdefault(row["category"], []).append(row["name"])
    assert MODEL_CATEGORIES == expected_models
    assert MODEL_DESCRIPTIONS == {row["name"]: row["description"] for row in document["models"]}
    expected_steps = {}
    for row in document["steps"]:
        expected_steps.setdefault(row["category"], []).append((row["name"], row["description"]))
    assert STEP_CATEGORIES == expected_steps


def test_backend_models_match_catalog_engines():
    catalog = {row["name"]: row for row in list_models()}
    assert set(MODEL_DEFINITIONS) == set(catalog)
    for name, row in catalog.items():
        model = MODEL_DEFINITIONS[name]
        assert set(model.engines) == set(row["engines"])
        assert model.default_engine in model.engines


def test_backend_steps_cover_catalog_and_keep_aliases():
    catalog_names = {row["name"] for row in list_steps()}
    alias_names = {row["name"] for row in load()["aliases"]}
    assert catalog_names.isdisjoint(alias_names)
    assert catalog_names <= set(STEP_DEFINITIONS)
    assert set(STEP_DEFINITIONS) - catalog_names == alias_names


def test_generated_typescript_matches_projection():
    assert _ts_array("CATALOG_MODELS") == list_models()
    assert _ts_array("CATALOG_STEPS") == list_steps()


def test_frontend_palette_includes_catalog_steps():
    offered = _frontend_step_types()
    missing = sorted(row["name"] for row in list_steps() if row["name"] not in offered)
    assert missing == []


def test_auto_selection_names_are_on_every_catalog():
    catalog_names = {row["name"] for row in list_steps()}
    frontend = _frontend_step_types()
    mcp_names = {name for entries in STEP_CATEGORIES.values() for name, _desc in entries}
    for name in AUTO_SELECTION:
        assert name in catalog_names
        assert name in STEP_DEFINITIONS
        assert name in frontend
        assert name in mcp_names


def test_allowlisted_step_stays_supervised_under_unsupervised_base():
    """An unsupervised base must not override the subclass's allowlist entry.

    Filter steps such as StepFilterAnova inherit ``_SupervisedFilterMixin``,
    which resolves to unsupervised, while being listed in
    ``_SUPERVISED_STEP_TYPE_NAMES`` themselves. The generator returned the
    first base's verdict, so regenerating would have written
    ``supervised=false`` for them.
    """
    spec = importlib.util.spec_from_file_location(
        "generate_catalog", ROOT / "scripts" / "generate_catalog.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    classes = {
        "_Mixin": ("m", None, ["Step"]),
        "StepFilterX": ("m", None, ["_Mixin"]),
        "StepPlain": ("m", None, ["_Mixin"]),
        "_SupervisedBase": ("m", True, ["Step"]),
        "StepChild": ("m", None, ["_SupervisedBase"]),
    }
    allow = {"StepFilterX"}
    assert gen._effective_supervised("StepFilterX", classes, allow) is True
    assert gen._effective_supervised("StepPlain", classes, allow) is False
    assert gen._effective_supervised("StepChild", classes, allow) is True
    by_name = {s["name"]: s for s in list_steps()}
    assert by_name["step_filter_anova"]["supervised"] is True
