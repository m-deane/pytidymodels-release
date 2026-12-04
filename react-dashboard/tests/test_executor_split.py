"""W3-B: WorkflowExecutor.execute stays an orchestrator under 400 lines.

Recipe construction, fit/tune, and result assembly live in
``services/executor/{recipe_build,tune_dispatch,result_serialize}.py``.
``MODEL_FACTORIES`` is the callable projection of ``py_core.catalog.list_models``.
"""

import ast
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

EXECUTOR = BACKEND / "services" / "workflow_executor.py"
RECIPE = BACKEND / "services" / "executor" / "recipe_build.py"
TUNE = BACKEND / "services" / "executor" / "tune_dispatch.py"
SERIALIZE = BACKEND / "services" / "executor" / "result_serialize.py"


def _method_span(path: Path, class_name: str, method_name: str) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item.end_lineno - item.lineno + 1
    raise AssertionError(f"{class_name}.{method_name} not found in {path}")


def _function_span(path: Path, name: str) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node.end_lineno - node.lineno + 1
    raise AssertionError(f"{name} not found in {path}")


def test_execute_is_under_400_lines():
    span = _method_span(EXECUTOR, "WorkflowExecutor", "execute")
    assert span < 400, f"execute is {span} lines"


def test_recipe_and_dispatch_bodies_moved():
    assert _method_span(EXECUTOR, "WorkflowExecutor", "_create_recipe") < 20
    assert _function_span(RECIPE, "create_recipe") > 1000
    assert _function_span(TUNE, "dispatch_fit_and_tune") > 1000
    assert _function_span(SERIALIZE, "serialize_execution_results") > 400


def test_model_factories_follow_the_catalog():
    from py_core.catalog import list_models
    from py_parsnip import linear_reg, tbats_reg

    from services.workflow_executor import MODEL_FACTORIES, WorkflowExecutor

    catalog_names = {row["name"] for row in list_models()}
    assert isinstance(MODEL_FACTORIES, dict)
    assert set(MODEL_FACTORIES) <= catalog_names
    assert MODEL_FACTORIES["linear_reg"] is linear_reg
    assert MODEL_FACTORIES["tbats_reg"] is tbats_reg
    assert callable(WorkflowExecutor._create_recipe)
