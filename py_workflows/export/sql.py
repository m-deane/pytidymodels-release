"""Turn a fitted linear workflow into a SQL scoring query.

The query applies the training constants from the fitted recipe and the
fitted coefficients. It does not refit anything, and it does not drop a
step it cannot represent.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

import pandas as pd

_SUPPORTED = (
    "step_normalize",
    "step_center",
    "step_scale",
    "step_impute_mean",
    "step_impute_median",
    "step_impute_mode",
    "step_dummy",
    "step_log",
    "step_sqrt",
    "step_poly",
    "step_interact",
    "step_other",
    "step_mutate",
)
_SUPPORTED_MODELS = ("linear_reg", "glm", "decision_tree")
# SQLite's LOG is base 10 in this build. LN is the natural log on
# ansi, postgres, duckdb, and sqlite. POWER is the shared power function.
_DIALECT_FN = {
    "ansi": {"ln": "LN", "exp": "EXP", "sqrt": "SQRT", "power": "POWER", "abs": "ABS"},
    "postgres": {"ln": "LN", "exp": "EXP", "sqrt": "SQRT", "power": "POWER", "abs": "ABS"},
    "duckdb": {"ln": "LN", "exp": "EXP", "sqrt": "SQRT", "power": "POWER", "abs": "ABS"},
    "sqlite": {"ln": "LN", "exp": "EXP", "sqrt": "SQRT", "power": "POWER", "abs": "ABS"},
}
_INTERCEPT_NAMES = {"intercept", "const", "(intercept)"}
_DIALECTS = ("ansi", "sqlite", "postgres", "duckdb")


def to_sql(workflow_fit, table: str = "input", dialect: str = "ansi") -> str:
    """Return one ``SELECT ... AS ".pred" FROM table`` statement.

    ``dialect`` is ``ansi``, ``sqlite``, ``postgres``, or ``duckdb``.
    ``linear_reg`` and gaussian-identity ``glm`` score the linear predictor.
    A binomial logit ``glm`` wraps that predictor in the logistic function.
    A poisson log ``glm`` wraps it in ``EXP``. ``decision_tree`` emits nested
    ``CASE WHEN`` splits. Natural logs use ``LN`` (SQLite ``LOG`` is base 10).
    """
    if dialect not in _DIALECTS:
        raise ValueError(
            "dialect must be one of {0}, got {1!r}".format(", ".join(_DIALECTS), dialect)
        )
    fit = _as_workflow_fit(workflow_fit)
    steps = _prepared_steps(fit)
    for step in steps:
        if getattr(step, "skip", False):
            continue
        name = _step_name(step)
        if name not in _SUPPORTED:
            raise NotImplementedError(
                "to_sql does not support {0} yet (supported: {1})".format(
                    name, ", ".join(_SUPPORTED)
                )
            )
    _check_model(fit)

    expressions: Dict[str, str] = {}
    for step in steps:
        if getattr(step, "skip", False):
            continue
        expressions = _apply_step(_step_name(step), step, expressions, dialect)

    if fit.fit.spec.model_type == "decision_tree":
        predictor = _tree_predictor(fit, expressions)
    else:
        predictor = _linear_predictor(fit, expressions)
        if _uses_logit(fit):
            predictor = "1.0 / (1.0 + {exp}(-1.0 * ({eta})))".format(
                exp=_sql_fn(dialect, "exp"), eta=predictor
            )
        elif _uses_log_link(fit):
            predictor = "{exp}({eta})".format(exp=_sql_fn(dialect, "exp"), eta=predictor)

    return 'SELECT ({0}) AS ".pred" FROM {1}'.format(predictor, _quote(table))


def _as_workflow_fit(workflow_fit):
    from py_workflows.workflow import WorkflowFit

    if not isinstance(workflow_fit, WorkflowFit):
        raise TypeError("to_sql expects a fitted WorkflowFit")
    return workflow_fit


def _prepared_steps(fit) -> list:
    pre = fit.pre
    if isinstance(pre, str) or pre is None:
        return []
    steps = getattr(pre, "prepared_steps", None)
    if steps is None:
        steps = getattr(pre, "steps", None)
    if steps is None:
        raise NotImplementedError(
            "to_sql does not support preprocessor {0}".format(type(pre).__name__)
        )
    return list(steps)


def _check_model(fit) -> None:
    spec = fit.fit.spec
    if spec.model_type not in _SUPPORTED_MODELS:
        raise NotImplementedError(
            "to_sql does not support {0} (engine {1}) yet (supported models: {2})".format(
                spec.model_type, spec.engine, ", ".join(_SUPPORTED_MODELS)
            )
        )
    _check_extra_model(spec)


def _sql_fn(dialect: str, name: str) -> str:
    return _DIALECT_FN[dialect][name]


def _linear_predictor(fit, expressions: Dict[str, str]) -> str:
    coefficients = _coefficients(fit)
    terms: List[str] = []
    intercept = 0.0
    for name, value in coefficients:
        if name.strip().lower() in _INTERCEPT_NAMES:
            intercept += value
            continue
        terms.append("{0} * ({1})".format(_number(value), _term_expression(name, expressions)))
    predictor = _number(intercept)
    if terms:
        predictor = predictor + " + " + " + ".join(terms)
    return predictor


def _uses_logit(fit) -> bool:
    spec = fit.fit.spec
    if spec.model_type != "glm":
        return False
    family = spec.args.get("family", "gaussian")
    link = spec.args.get("link")
    return family == "binomial" and link in (None, "logit")


def _coefficients(fit) -> List[tuple]:
    _outputs, coefficients, _stats = fit.extract_outputs()
    frame = coefficients
    if "variable" in frame.columns and "coefficient" in frame.columns:
        names = frame["variable"]
        values = frame["coefficient"]
    elif "term" in frame.columns and "estimate" in frame.columns:
        names = frame["term"]
        values = frame["estimate"]
    else:
        raise ValueError(
            "to_sql could not read coefficients. Expected variable/coefficient "
            "or term/estimate columns."
        )
    rows = []
    for name, value in zip(names, values):
        if pd.isna(value):
            raise ValueError("to_sql coefficient for {0!r} is missing".format(name))
        rows.append((str(name), float(value)))
    return rows


def _apply_step(name: str, step, expressions: Dict[str, str], dialect: str) -> Dict[str, str]:
    if name == "step_normalize":
        return _apply_normalize(step, expressions)
    if name == "step_center":
        return _apply_center(step, expressions)
    if name == "step_scale":
        return _apply_scale(step, expressions)
    if name == "step_impute_mean":
        return _apply_impute(step, expressions, "means")
    if name == "step_impute_median":
        return _apply_impute(step, expressions, "medians")
    if name == "step_impute_mode":
        return _apply_impute_mode(step, expressions, dialect)
    if name == "step_dummy":
        contrasts = getattr(step, "contrasts", "treatment")
        if contrasts not in (None, "treatment"):
            raise NotImplementedError(
                "to_sql does not support step_dummy contrasts {0!r} yet".format(contrasts)
            )
        return _apply_dummy(step, expressions)
    if name == "step_log":
        return _apply_log(step, expressions, dialect)
    if name == "step_sqrt":
        return _apply_sqrt(step, expressions, dialect)
    if name == "step_poly":
        return _apply_poly(step, expressions, dialect)
    if name == "step_interact":
        return _apply_interact(step, expressions, dialect)
    if name == "step_other":
        return _apply_other(step, expressions, dialect)
    if name == "step_mutate":
        return _apply_mutate(step, expressions, dialect)
    raise NotImplementedError(
        "to_sql does not support {0} yet (supported: {1})".format(name, ", ".join(_SUPPORTED))
    )


def _apply_normalize(step, expressions: Dict[str, str]) -> Dict[str, str]:
    updated = dict(expressions)
    columns = list(getattr(step, "columns", []) or [])
    scaler = getattr(step, "scaler", None)
    if scaler is None or not columns:
        return updated
    method = getattr(step, "method", "zscore")
    for index, column in enumerate(columns):
        current = updated.get(column, _quote(column))
        if method == "zscore":
            center = float(scaler.mean_[index])
            scale = float(scaler.scale_[index])
            if scale == 0:
                scale = 1.0
            updated[column] = "(({0}) - {1}) / {2}".format(current, _number(center), _number(scale))
        elif method == "minmax":
            low = float(scaler.data_min_[index])
            span = float(scaler.data_range_[index])
            if span == 0:
                span = 1.0
            updated[column] = "(({0}) - {1}) / {2}".format(current, _number(low), _number(span))
        else:
            raise NotImplementedError(
                "to_sql does not support step_normalize method {0!r} yet".format(method)
            )
    return updated


def _apply_center(step, expressions: Dict[str, str]) -> Dict[str, str]:
    updated = dict(expressions)
    for column, mean in (getattr(step, "means", {}) or {}).items():
        if not _finite(mean):
            continue
        current = updated.get(column, _quote(column))
        updated[column] = "({0}) - {1}".format(current, _number(float(mean)))
    return updated


def _apply_scale(step, expressions: Dict[str, str]) -> Dict[str, str]:
    updated = dict(expressions)
    for column, std in (getattr(step, "stds", {}) or {}).items():
        if not _finite(std) or float(std) <= 0:
            continue
        current = updated.get(column, _quote(column))
        updated[column] = "({0}) / {1}".format(current, _number(float(std)))
    return updated


def _apply_impute(step, expressions: Dict[str, str], attr: str) -> Dict[str, str]:
    updated = dict(expressions)
    fills = getattr(step, attr, {}) or {}
    for column, fill in fills.items():
        if not _finite(fill):
            continue
        current = updated.get(column, _quote(column))
        updated[column] = "COALESCE({0}, {1})".format(current, _number(float(fill)))
    return updated


def _apply_dummy(step, expressions: Dict[str, str]) -> Dict[str, str]:
    updated = dict(expressions)
    columns = list(getattr(step, "columns", []) or [])
    encoder = getattr(step, "encoder", None)
    if encoder is None or not columns:
        return updated
    if getattr(step, "one_hot", True):
        for index, column in enumerate(columns):
            base = updated.get(column, _quote(column))
            for category in encoder.categories_[index]:
                feature = "{0}_{1}".format(column, category).replace(" ", "_")
                updated[feature] = "CASE WHEN ({0}) = {1} THEN 1.0 ELSE 0.0 END".format(
                    base, _sql_literal(category)
                )
            updated.pop(column, None)
        return updated

    for column in columns:
        encoder_for_column = encoder[column]
        base = updated.get(column, _quote(column))
        branches = []
        for code, category in enumerate(encoder_for_column.classes_):
            branches.append("WHEN ({0}) = {1} THEN {2}".format(base, _sql_literal(category), code))
        updated[column] = "CASE {0} ELSE -1 END".format(" ".join(branches))
    return updated


def _step_name(step) -> str:
    name = type(step).__name__
    if name.startswith("Prepared"):
        name = name[len("Prepared") :]
    if name.startswith("Step"):
        name = name[len("Step") :]
    return "step_{0}".format(_snake(name))


def _snake(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return name.lower()


_TREATMENT = re.compile(r"^(?P<column>.+)\[T\.(?P<level>.+)\]$")


def _term_expression(name: str, expressions: Dict[str, str]) -> str:
    if name in expressions:
        return expressions[name]
    treatment = _TREATMENT.match(name)
    if treatment:
        column = treatment.group("column")
        base = expressions.get(column, _quote(column))
        return "CASE WHEN ({0}) = {1} THEN 1.0 ELSE 0.0 END".format(
            base, _sql_literal(treatment.group("level"))
        )
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return _quote(name)
    raise NotImplementedError("to_sql does not support model term {0!r} yet".format(name))


def _quote(identifier: str) -> str:
    return '"{0}"'.format(str(identifier).replace('"', '""'))


def _number(value: float) -> str:
    if not _finite(value):
        raise ValueError("to_sql cannot emit a non-finite number")
    return format(float(value), ".17g")


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _sql_literal(value) -> str:
    if value is None:
        return "NULL"
    try:
        if bool(pd.isna(value)):
            return "NULL"
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str):
        return "'{0}'".format(value.replace("'", "''"))
    if _finite(value):
        return _number(float(value))
    return "'{0}'".format(str(value).replace("'", "''"))


# sql_extra imports the quoters above, so this import stays at the bottom.
from py_workflows.export.sql_extra import (  # noqa: E402
    apply_impute_mode as _apply_impute_mode,
    apply_interact as _apply_interact,
    apply_log as _apply_log,
    apply_mutate as _apply_mutate,
    apply_other as _apply_other,
    apply_poly as _apply_poly,
    apply_sqrt as _apply_sqrt,
    check_model as _check_extra_model,
    tree_predictor as _tree_predictor,
    uses_log_link as _uses_log_link,
)
