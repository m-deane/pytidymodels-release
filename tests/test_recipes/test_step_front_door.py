"""The Recipe.step_* front door is a closed set of 184 methods.

Names match ``py_core.catalog.list_steps()``. Argument lists and return
annotations match the signatures locked when the methods moved from the
``Recipe`` class body onto ``py_recipes.front_door`` mixins.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from py_core.catalog import list_steps
from py_recipes.front_door import front_door_step_names
from py_recipes.recipe import Recipe

ROOT = Path(__file__).resolve().parents[2]
FRONT_DOOR = ROOT / "py_recipes" / "front_door"
RECIPE_PY = ROOT / "py_recipes" / "recipe.py"
SIGNATURES = Path(__file__).with_name("step_front_door_signatures.json")


def _front_door_methods():
    found = {}
    for path in sorted(FRONT_DOOR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("step_"):
                    assert item.name not in found, item.name
                    found[item.name] = item
    return found


def _normalise_dump(dumped):
    """Re-dump a stored ``ast.dump`` string under the running Python.

    Python 3.13 changed ``ast.dump`` to omit empty lists and ``None`` fields
    (``posonlyargs=[]`` etc.), so the golden strings written on 3.10-3.12 no
    longer compare equal byte-for-byte on 3.13 although the signature is the
    same. Rebuilding the node from the stored text and dumping it again makes
    the comparison version-independent without loosening it.

    The reverse direction needs one more step: a string written on 3.13+
    omits those fields, and on 3.10-3.12 a node built without them simply
    lacks the attribute, so its dump still differs from the live one. Fill
    each omitted field with the value 3.13's constructor would give it
    (``[]`` for list fields, ``None`` otherwise) before re-dumping.
    """
    if dumped is None:
        return None
    node = eval(dumped, {"__builtins__": {}}, vars(ast))  # noqa: S307 - trusted golden file
    for sub in ast.walk(node):
        for field in sub._fields:
            if not hasattr(sub, field):
                setattr(sub, field, [] if field in _AST_LIST_FIELDS else None)
    return ast.dump(node)


# ast fields whose value is a list (``*`` / ``+`` in the ast grammar); 3.13+
# omits them from ``ast.dump`` when empty.
_AST_LIST_FIELDS = frozenset(
    {
        "args",
        "argtypes",
        "body",
        "cases",
        "comparators",
        "decorator_list",
        "defaults",
        "elts",
        "finalbody",
        "generators",
        "handlers",
        "ifs",
        "items",
        "keys",
        "keywords",
        "kw_defaults",
        "kwd_attrs",
        "kwd_patterns",
        "kwonlyargs",
        "names",
        "ops",
        "orelse",
        "patterns",
        "posonlyargs",
        "targets",
        "type_ignores",
        "type_params",
        "values",
    }
)


def test_front_door_signatures_match_the_locked_set():
    golden = json.loads(SIGNATURES.read_text(encoding="utf-8"))
    methods = _front_door_methods()
    assert set(methods) == set(golden)
    assert len(methods) == 184
    for name, func in methods.items():
        assert ast.dump(func.args) == _normalise_dump(golden[name]["args"]), name
        returns = ast.dump(func.returns) if func.returns is not None else None
        assert returns == _normalise_dump(golden[name]["returns"]), name


def test_recipe_step_names_match_list_steps():
    catalog = {row["name"] for row in list_steps()}
    live = {
        name for name in dir(Recipe) if name.startswith("step_") and callable(getattr(Recipe, name))
    }
    defined = set(front_door_step_names())
    assert live == catalog
    assert defined == catalog
    assert len(catalog) == 184


def test_recipe_class_body_does_not_redefine_step_methods():
    tree = ast.parse(RECIPE_PY.read_text(encoding="utf-8"))
    recipe = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Recipe"
    )
    redefined = [
        item.name
        for item in recipe.body
        if isinstance(item, ast.FunctionDef) and item.name.startswith("step_")
    ]
    assert redefined == []
    assert recipe.bases and isinstance(recipe.bases[0], ast.Name)
    assert recipe.bases[0].id == "RecipeStepFrontDoor"
