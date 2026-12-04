"""Render an in-memory workflow as Python that builds the same object."""

from __future__ import annotations

import dataclasses
from typing import Any, List

_SELECTORS = {
    "all_numeric_predictors",
    "all_numeric",
    "all_predictors",
    "all_nominal",
    "all_outcomes",
}


def workflow_to_script(workflow_or_fit) -> str:
    """Return a script whose ``build_workflow()`` rebuilds the workflow.

    The script is generated from the in-memory spec, engine arguments, recipe
    steps, and formula. It does not embed the training rows. Calling
    ``build_workflow().fit(train)`` refits those steps on ``train``.
    """
    workflow = _workflow(workflow_or_fit)
    selectors: List[str] = []
    lines = [
        '"""Workflow rebuilt from an in-memory py-tidymodels object."""',
        "from py_parsnip.model_spec import ModelSpec",
        "from py_workflows import workflow",
    ]
    body: List[str] = []
    preprocessor = workflow.preprocessor
    if isinstance(preprocessor, str):
        body.append("    return (")
        body.append("        workflow()")
        body.append("        .add_formula({0})".format(_literal(preprocessor)))
        body.append("        .add_model({0})".format(_model_expr(workflow.spec)))
        body.append("    )")
    else:
        lines.append("from py_recipes import recipe")
        if preprocessor is None:
            body.append("    return workflow().add_model({0})".format(_model_expr(workflow.spec)))
        else:
            formula = getattr(preprocessor, "formula", None)
            if formula:
                recipe_expr = "recipe({0})".format(_literal(formula))
            else:
                recipe_expr = "recipe()"
            calls = []
            for step in getattr(preprocessor, "steps", []) or []:
                call, used = _step_call(step)
                calls.append(call)
                for name in used:
                    if name not in selectors:
                        selectors.append(name)
            if calls:
                chained = recipe_expr + "".join("\n        " + call for call in calls)
                body.append("    rec = (")
                body.append("        {0}".format(chained))
                body.append("    )")
            else:
                body.append("    rec = {0}".format(recipe_expr))
            body.append("    return (")
            body.append("        workflow()")
            body.append("        .add_recipe(rec)")
            body.append("        .add_model({0})".format(_model_expr(workflow.spec)))
            body.append("    )")
    if selectors:
        lines.append("from py_recipes.selectors import {0}".format(", ".join(selectors)))
    if any("tune()" in line for line in body):
        lines.append("from py_tune import tune")
    lines.append("")
    lines.append("def build_workflow():")
    lines.extend(body)
    lines.append("")
    return "\n".join(lines)


def _workflow(workflow_or_fit):
    from py_workflows.workflow import Workflow, WorkflowFit

    if isinstance(workflow_or_fit, WorkflowFit):
        return workflow_or_fit.workflow
    if isinstance(workflow_or_fit, Workflow):
        return workflow_or_fit
    raise TypeError("workflow_to_script expects a Workflow or a WorkflowFit")


def _model_expr(spec) -> str:
    if spec is None:
        raise ValueError("workflow_to_script requires a model spec")
    args = {str(key): _plain(value) for key, value in dict(spec.args).items()}
    return ("ModelSpec(model_type={model_type}, mode={mode}, engine={engine}, args={args})").format(
        model_type=_literal(spec.model_type),
        mode=_literal(spec.mode),
        engine=_literal(spec.engine),
        args=_literal(args),
    )


def _step_call(step) -> tuple:
    if not dataclasses.is_dataclass(step):
        raise ValueError(
            "workflow_to_script cannot render {0}; it is not a dataclass".format(
                type(step).__name__
            )
        )
    method = _step_method(step)
    pieces = []
    selectors = []
    for field in dataclasses.fields(step):
        if not field.init or field.name.startswith("_"):
            continue
        value = getattr(step, field.name)
        if _is_default(field, value):
            continue
        literal, used = _literal_with_selectors(value)
        pieces.append("{0}={1}".format(field.name, literal))
        selectors.extend(used)
    return ".{0}({1})".format(method, ", ".join(pieces)), selectors


_ROLE_FACTORIES = {
    "numeric_predictor": "all_numeric_predictors",
    "nominal_predictor": "all_nominal_predictors",
    "predictor": "all_predictors",
    "outcome": "all_outcomes",
}


def _step_method(step) -> str:
    from py_workflows.export.sql import _snake

    name = type(step).__name__
    if name.startswith("Step"):
        name = name[4:]
    return "step_{0}".format(_snake(name))


def _is_default(field, value) -> bool:
    if field.default is not dataclasses.MISSING:
        return value == field.default
    if field.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        try:
            return value == field.default_factory()  # type: ignore[misc]
        except Exception:
            return False
    return False


def _literal_with_selectors(value) -> tuple:
    if callable(value):
        role = getattr(value, "role", None)
        factory = _ROLE_FACTORIES.get(role) if getattr(value, "accepts_outcome", False) else None
        if factory:
            return "{0}()".format(factory), [factory]
        if role is not None and not getattr(value, "accepts_outcome", False):
            return "has_role({0})".format(repr(role)), ["has_role"]
        selector_name = getattr(value, "__name__", None)
        if selector_name in _SELECTORS:
            return "{0}()".format(selector_name), [selector_name]
        raise ValueError(
            "workflow_to_script cannot render selector {0!r}".format(selector_name or value)
        )
    if type(value).__name__ == "TuneParameter":
        return "tune()", []
    return _literal(_plain(value)), []


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item") and callable(value.item) and not isinstance(value, (bytes, str)):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _literal(value: Any) -> str:
    return repr(value)
