"""SQL fragments for the steps and models added after the linear subset.

Imported by ``sql.py`` after the quoters exist. This module imports those
quoters back, so it must not be imported while ``sql.py`` is still defining them.
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from typing import Dict, Optional

import pandas as pd

from py_workflows.export.sql import (
    _number,
    _quote,
    _sql_fn,
    _sql_literal,
)

_MUTATE_FUNCS = {"log": "ln", "exp": "exp", "sqrt": "sqrt", "abs": "abs"}
_BIN_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_MAX_TREE_NODES = 255
_MAX_TREE_DEPTH = 12


def apply_log(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    updated = dict(expressions)
    ln_name = _sql_fn(dialect, "ln")
    abs_name = _sql_fn(dialect, "abs")
    base = float(step.base)
    offset = float(step.offset)
    natural = math.isclose(base, math.e, rel_tol=0.0, abs_tol=1e-12)
    for column in list(step.columns or []):
        current = updated.get(column, _quote(column))
        if step.signed:
            sign = ("(CASE WHEN ({0}) < 0 THEN -1.0 WHEN ({0}) > 0 THEN 1.0 ELSE 0.0 END)").format(
                current
            )
            magnitude = "{ln}({abs}({cur}) + {off})".format(
                ln=ln_name,
                abs=abs_name,
                cur=current,
                off=_number(offset),
            )
            expr = "{sign} * ({mag})".format(sign=sign, mag=magnitude)
        else:
            inside = "(({0}) + {1})".format(current, _number(offset))
            expr = "{ln}({inside})".format(ln=ln_name, inside=inside)
        if not natural:
            expr = "({expr}) / {ln}({base})".format(expr=expr, ln=ln_name, base=_number(base))
        target = column if step.inplace else "{0}{1}".format(column, step.suffix)
        updated[target] = expr
    return updated


def apply_sqrt(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    updated = dict(expressions)
    sqrt_name = _sql_fn(dialect, "sqrt")
    for column in list(step.columns or []):
        current = updated.get(column, _quote(column))
        expr = "{0}({1})".format(sqrt_name, current)
        target = column if step.inplace else "{0}{1}".format(column, step.suffix)
        updated[target] = expr
    return updated


def apply_poly(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    updated = dict(expressions)
    columns = list(step.columns or [])
    poly = getattr(step, "poly_transformer", None)
    if poly is None or not columns:
        return updated
    powers = poly.powers_
    indices = getattr(poly, "_feature_indices", None)
    names = list(step.feature_names or [])
    if indices is None:
        pairs = list(zip(range(len(names)), names))
    else:
        pairs = list(zip(list(indices), names))
    sources = [updated.get(column, _quote(column)) for column in columns]
    built = {}
    power_name = _sql_fn(dialect, "power")
    abs_name = _sql_fn(dialect, "abs")
    for index, name in pairs:
        row = powers[int(index)]
        active = []
        for src_index, power in enumerate(row):
            degree = int(power)
            if degree != 0:
                active.append((src_index, degree))
        signed = (
            bool(getattr(step, "preserve_sign", False))
            and len(active) == 1
            and active[0][1] >= 2
            and active[0][1] % 2 == 0
        )
        factors = []
        for src_index, degree in active:
            src = sources[src_index]
            if degree == 1:
                factors.append("({0})".format(src))
            elif signed:
                sign = (
                    "(CASE WHEN ({0}) < 0 THEN -1.0 WHEN ({0}) > 0 THEN 1.0 ELSE 0.0 END)"
                ).format(src)
                factors.append(
                    "{sign} * {pow}({abs}({src}), {degree})".format(
                        sign=sign,
                        pow=power_name,
                        abs=abs_name,
                        src=src,
                        degree=degree,
                    )
                )
            else:
                factors.append(
                    "{pow}(({src}), {degree})".format(pow=power_name, src=src, degree=degree)
                )
        built[name] = " * ".join(factors) if factors else "1.0"
    if getattr(step, "inplace", True):
        for column in columns:
            updated.pop(column, None)
            built.pop(column, None)
    updated.update(built)
    return updated


def apply_interact(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    del dialect
    updated = dict(expressions)
    pairs = list(getattr(step, "interactions", []) or [])
    names = list(getattr(step, "feature_names", []) or [])
    for pair, name in zip(pairs, names):
        left, right = pair
        left_sql = updated.get(left, _quote(left))
        right_sql = updated.get(right, _quote(right))
        updated[name] = "({0}) * ({1})".format(left_sql, right_sql)
    return updated


def apply_impute_mode(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    del dialect
    updated = dict(expressions)
    for column, fill in (getattr(step, "modes", {}) or {}).items():
        if fill is None:
            continue
        try:
            if bool(pd.isna(fill)):
                continue
        except (TypeError, ValueError):
            pass
        current = updated.get(column, _quote(column))
        updated[column] = "COALESCE({0}, {1})".format(current, _sql_literal(fill))
    return updated


def apply_other(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    del dialect
    updated = dict(expressions)
    label = _sql_literal(step.other_label)
    for column in list(step.columns or []):
        current = updated.get(column, _quote(column))
        kept = list((step.levels_to_keep or {}).get(column, []))
        if not kept:
            updated[column] = "CASE WHEN ({0}) IS NULL THEN NULL ELSE {1} END".format(
                current, label
            )
            continue
        listed = ", ".join(_sql_literal(level) for level in kept)
        updated[column] = (
            "CASE WHEN ({c}) IS NULL THEN NULL "
            "WHEN ({c}) IN ({listed}) THEN ({c}) ELSE {label} END"
        ).format(c=current, listed=listed, label=label)
    return updated


def apply_mutate(step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    updated = dict(expressions)
    for name, fn in (getattr(step, "transformations", {}) or {}).items():
        updated[str(name)] = _mutate_sql(fn, updated, dialect)
    return updated


def _mutate_sql(fn, expressions: Dict[str, str], dialect: str) -> str:
    if isinstance(fn, str):
        try:
            parsed = ast.parse(fn, mode="eval")
        except SyntaxError as exc:
            raise NotImplementedError(_mutate_message("unreadable expression")) from exc
        return _emit(parsed.body, None, expressions, dialect)
    if not callable(fn):
        raise NotImplementedError(_mutate_message(type(fn).__name__))
    arg_name, body = _expression_body(fn)
    return _emit(body, arg_name, expressions, dialect)


def _mutate_message(got) -> str:
    return (
        "to_sql supports step_mutate only for arithmetic expressions "
        "of columns and numbers (got {0})".format(got)
    )


def _expression_body(fn):
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as exc:
        raise NotImplementedError(_mutate_message("unreadable function")) from exc
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise NotImplementedError(_mutate_message("unreadable function")) from exc
    lambdas = [node for node in ast.walk(tree) if isinstance(node, ast.Lambda)]
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(lambdas) == 1 and not functions:
        lam = lambdas[0]
        if not lam.args.args:
            raise NotImplementedError(_mutate_message("lambda without a data argument"))
        return lam.args.args[0].arg, lam.body
    if len(functions) == 1 and not lambdas:
        func = functions[0]
        if (
            len(func.body) == 1
            and isinstance(func.body[0], ast.Return)
            and func.body[0].value is not None
        ):
            if not func.args.args:
                raise NotImplementedError(_mutate_message("function without a data argument"))
            return func.args.args[0].arg, func.body[0].value
    raise NotImplementedError(_mutate_message("{0} lambdas".format(len(lambdas))))


def _emit(node, arg_name: Optional[str], expressions: Dict[str, str], dialect: str) -> str:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise NotImplementedError(_mutate_message(type(node.value).__name__))
        return _number(float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return "(-1.0 * ({0}))".format(_emit(node.operand, arg_name, expressions, dialect))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _emit(node.operand, arg_name, expressions, dialect)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            left = _emit(node.left, arg_name, expressions, dialect)
            right = _emit(node.right, arg_name, expressions, dialect)
            return "{0}({1}, {2})".format(_sql_fn(dialect, "power"), left, right)
        symbol = _BIN_SYMBOL.get(type(node.op))
        if symbol is None:
            raise NotImplementedError(_mutate_message(type(node.op).__name__))
        left = _emit(node.left, arg_name, expressions, dialect)
        right = _emit(node.right, arg_name, expressions, dialect)
        return "(({0}) {1} ({2}))".format(left, symbol, right)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == arg_name
    ):
        return expressions.get(node.attr, _quote(node.attr))
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == arg_name
    ):
        key = _slice_value(node.slice)
        if isinstance(key, str):
            return expressions.get(key, _quote(key))
        raise NotImplementedError(_mutate_message("subscript"))
    if isinstance(node, ast.Call):
        label = _call_label(node.func)
        short = label.split(".")[-1]
        if short not in _MUTATE_FUNCS or len(node.args) != 1 or node.keywords:
            raise NotImplementedError(_mutate_message(label))
        inner = _emit(node.args[0], arg_name, expressions, dialect)
        return "{0}({1})".format(_sql_fn(dialect, _MUTATE_FUNCS[short]), inner)
    if isinstance(node, ast.Name):
        raise NotImplementedError(_mutate_message(node.id))
    raise NotImplementedError(_mutate_message(type(node).__name__))


def _slice_value(node):
    if isinstance(node, ast.Constant):
        return node.value
    index = getattr(ast, "Index", None)
    if index is not None and isinstance(node, index):
        return _slice_value(node.value)
    return None


def _call_label(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    parts = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    parts.reverse()
    return ".".join(parts) if parts else "call"


def check_model(spec) -> None:
    if spec.model_type == "decision_tree":
        if spec.engine not in (None, "sklearn"):
            raise NotImplementedError(
                "to_sql does not support decision_tree engine {0!r} yet".format(spec.engine)
            )
        if spec.mode not in ("regression", "classification"):
            raise NotImplementedError(
                "to_sql decision_tree mode must be regression or classification, got {0!r}".format(
                    spec.mode
                )
            )
        return
    if spec.model_type != "glm":
        return
    family = spec.args.get("family", "gaussian")
    link = spec.args.get("link")
    if family == "gaussian" and link in (None, "identity"):
        return
    if family == "binomial" and link in (None, "logit"):
        return
    if family == "poisson" and link in (None, "log"):
        return
    raise NotImplementedError(
        "to_sql does not support glm family {0!r} link {1!r} yet "
        "(supported: gaussian identity, binomial logit, poisson log)".format(family, link)
    )


def uses_log_link(fit) -> bool:
    spec = fit.fit.spec
    if spec.model_type != "glm":
        return False
    family = spec.args.get("family", "gaussian")
    link = spec.args.get("link")
    return family == "poisson" and link in (None, "log")


def tree_predictor(fit, expressions: Dict[str, str]) -> str:
    model = fit.fit.fit_data["model"]
    tree = model.tree_
    nodes = int(tree.node_count)
    depth = int(tree.max_depth)
    if nodes > _MAX_TREE_NODES or depth > _MAX_TREE_DEPTH:
        raise NotImplementedError(
            "to_sql decision_tree exceeds the size guard "
            "(nodes={0}, depth={1}; limit {2} nodes and depth {3})".format(
                nodes, depth, _MAX_TREE_NODES, _MAX_TREE_DEPTH
            )
        )
    feature_names = list(fit.fit.fit_data["feature_names"])
    classes = list(getattr(model, "classes_", []))
    classification = fit.fit.spec.mode == "classification"
    return _walk(tree, 0, expressions, feature_names, classes, classification)


def _walk(tree, node, expressions, feature_names, classes, classification) -> str:
    left = int(tree.children_left[node])
    right = int(tree.children_right[node])
    feature = int(tree.feature[node])
    if left < 0 or right < 0 or feature < 0:
        return _leaf(tree, node, classes, classification)
    name = feature_names[feature]
    expr = expressions.get(name, _quote(name))
    threshold = _number(float(tree.threshold[node]))
    left_sql = _walk(tree, left, expressions, feature_names, classes, classification)
    right_sql = _walk(tree, right, expressions, feature_names, classes, classification)
    return "CASE WHEN ({0}) <= {1} THEN {2} ELSE {3} END".format(
        expr, threshold, left_sql, right_sql
    )


def _leaf(tree, node, classes, classification) -> str:
    values = tree.value[node][0]
    if not classification:
        return _number(float(values[0]))
    best = 0
    best_value = float(values[0])
    for index, value in enumerate(values):
        number = float(value)
        if number > best_value:
            best = index
            best_value = number
    return _sql_literal(classes[best])
