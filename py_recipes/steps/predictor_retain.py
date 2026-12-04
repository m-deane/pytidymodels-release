"""Keep the predictors whose filter scores satisfy a boolean expression.

``step_predictor_retain(expression="cor_pearson > 0.3 | roc_auc > 0.6")``
scores every candidate predictor with the scores named in ``expression``
(``py_recipes.filter_scores`` registry names) on the rows passed to ``prep``
and keeps the predictors for which the expression is true. Scores are
recomputed at every ``prep`` call, so inside resampling each fold scores its
own analysis rows (fold-safe).

Expression grammar (R-style logical operators are accepted):

* comparisons ``<  <=  >  >=  ==  !=`` (chained comparisons allowed);
* logical ``|`` / ``or``, ``&`` / ``and``, ``!`` / ``not`` (``|`` and ``&``
  bind looser than comparisons, as in R and ``pandas.eval``);
* arithmetic ``+ - * /``, unary minus, parentheses, ``abs(...)``;
* numeric literals and registry score names.

A comparison involving a missing score is false.
"""

from __future__ import annotations

import ast
import io
import tokenize
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

_COMPARE = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}
_ARITH = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
}


def _to_python_logic(expression: str) -> str:
    """Rewrite ``| & !`` to ``or and not`` so comparisons bind tighter (R semantics)."""
    out = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
    except (tokenize.TokenError, IndentationError) as exc:
        raise ValueError(f"could not parse expression {expression!r}: {exc}") from None
    for tok in tokens:
        if tok.type == tokenize.OP and tok.string in ("|", "||"):
            out.append(" or ")
        elif tok.type == tokenize.OP and tok.string in ("&", "&&"):
            out.append(" and ")
        elif tok.string == "!":
            out.append(" not ")
        elif tok.type == tokenize.OP and tok.string == "~":
            out.append(" not ")
        elif tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER):
            continue
        else:
            out.append(tok.string)
            out.append(" ")
    return "".join(out).strip()


def parse_retain_expression(expression: str) -> ast.Expression:
    """Parse and validate a retain expression; returns the AST."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    text = _to_python_logic(expression)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"could not parse expression {expression!r}: {exc.msg}") from None
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BoolOp,
                ast.And,
                ast.Or,
                ast.UnaryOp,
                ast.Not,
                ast.USub,
                ast.UAdd,
                ast.Compare,
                ast.BinOp,
                ast.Name,
                ast.Load,
            ),
        ):
            continue
        if isinstance(node, tuple(_COMPARE)) or isinstance(node, tuple(_ARITH)):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("boolean literals are not allowed in a retain expression")
            continue
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "abs"
            and len(node.args) == 1
            and not node.keywords
        ):
            continue
        raise ValueError(
            f"unsupported syntax {type(node).__name__!r} in retain expression {expression!r}"
        )
    return tree


def expression_score_names(expression: str) -> List[str]:
    """Registry score names referenced by ``expression`` (first-use order)."""
    from py_recipes.filter_scores import FILTER_SCORES

    tree = parse_retain_expression(expression)
    names: List[str] = []
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in calls and node.id not in names:
            names.append(node.id)
    unknown = [n for n in names if n not in FILTER_SCORES]
    if unknown:
        raise ValueError(
            f"unknown score name(s) {unknown} in expression. "
            f"Choose from: {', '.join(FILTER_SCORES)}"
        )
    if not names:
        raise ValueError("expression must reference at least one score")
    # Keep a stable order: registry order of appearance in the text.
    return sorted(names, key=lambda n: expression.find(n))


def evaluate_retain_expression(expression: str, scores: pd.DataFrame) -> pd.Series:
    """Evaluate ``expression`` row-wise over a wide score table; returns a bool Series."""
    tree = parse_retain_expression(expression)
    n = len(scores)

    def as_bool(value) -> np.ndarray:
        arr = np.broadcast_to(np.asarray(value), (n,))
        if arr.dtype == bool:
            return arr
        arr = arr.astype(float)
        return np.where(np.isnan(arr), False, arr != 0)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BoolOp):
            parts = [as_bool(ev(v)) for v in node.values]
            func = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = parts[0]
            for part in parts[1:]:
                result = func(result, part)
            return result
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return np.logical_not(as_bool(ev(node.operand)))
            value = np.asarray(ev(node.operand), dtype=float)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Compare):
            left = np.asarray(ev(node.left), dtype=float)
            result = np.ones(n, dtype=bool)
            for op, comparator in zip(node.ops, node.comparators):
                right = np.asarray(ev(comparator), dtype=float)
                with np.errstate(invalid="ignore"):
                    ok = _COMPARE[type(op)](left, right)
                ok = np.logical_and(ok, ~(np.isnan(left) | np.isnan(right)))
                result = np.logical_and(result, ok)
                left = right
            return result
        if isinstance(node, ast.BinOp):
            with np.errstate(divide="ignore", invalid="ignore"):
                return _ARITH[type(node.op)](
                    np.asarray(ev(node.left), dtype=float), np.asarray(ev(node.right), dtype=float)
                )
        if isinstance(node, ast.Call):
            return np.abs(np.asarray(ev(node.args[0]), dtype=float))
        if isinstance(node, ast.Name):
            return scores[node.id].to_numpy(dtype=float)
        if isinstance(node, ast.Constant):
            return float(node.value)
        raise ValueError(f"unsupported node {type(node).__name__}")  # guarded by parse

    return pd.Series(as_bool(ev(tree)).copy(), index=scores.index)


@dataclass
class StepPredictorRetain:
    """Keep predictors for which a boolean expression over filter scores is true.

    Parameters
    ----------
    expression : str
        Boolean expression over ``py_recipes.filter_scores`` registry names,
        e.g. ``"cor_pearson > 0.3 | roc_auc > 0.6"``.
    outcome : str, optional
        Outcome column. Defaults to the recipe's outcome (stamped on the data
        by ``Recipe.prep``). Outside a recipe, a column named ``y`` /
        ``target`` / ``outcome`` is used only when exactly one exists and
        ``columns=`` does not name it as a predictor; otherwise ``prep``
        raises ``ValueError``. The outcome is never scored.
    columns : selector, optional
        Candidate predictors. Default ``all_numeric_predictors()`` semantics.
    score_options : dict, optional
        Per-score keyword options, e.g. ``{"imp_rf": {"trees": 200}}``.
    skip, id : standard step arguments.

    After ``prep``, ``scores_`` holds one row per candidate with each score
    and a ``retained`` flag; ``selected_features_`` lists the kept predictors.

    Notes
    -----
    Explicit-formula caveat: the set of kept predictors can change from one
    resample to the next, because scores are recomputed on each analysis set.
    A workflow whose formula names its predictors, such as ``y ~ x1 + x2 + x3``,
    then fails (or warns) in any fold that drops one of them, since the
    formula still refers to the removed column. Pair this step with the
    all-predictors formula ``y ~ .`` (or a recipe formula) so the model uses
    whichever predictors survive.
    """

    expression: str = ""
    outcome: Optional[str] = None
    columns: Union[None, str, List[str], Callable] = None
    score_options: Optional[Dict[str, Dict[str, Any]]] = None
    skip: bool = False
    id: Optional[str] = None
    is_supervised: bool = True

    _score_names: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _candidates: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        self._score_names = expression_score_names(self.expression)
        extra = [k for k in (self.score_options or {}) if k not in self._score_names]
        if extra:
            raise ValueError(f"score_options given for scores not in the expression: {extra}")

    @property
    def selected_features_(self) -> List[str]:
        if not self._is_prepared:
            raise ValueError("Step has not been prepared yet. Call prep() first.")
        return list(self._selected_features)

    @property
    def scores_(self) -> pd.DataFrame:
        """Tidy wide table: ``variable``, one column per score, ``retained``."""
        if not self._is_prepared:
            raise ValueError("scores_ is only available after prep()")
        if self._scores is None:
            return pd.DataFrame(columns=["variable"] + self._score_names + ["retained"])
        table = self._scores.copy()
        table["retained"] = table.index.isin(self._selected_features)
        return table.rename_axis("variable").reset_index()

    def prep(self, data: pd.DataFrame, training: bool = True):
        if self.skip or not training:
            return self
        from py_recipes.filter_scores import compute_filter_scores
        from py_recipes.selectors import resolve_step_columns
        from py_recipes.steps.select_auto import _outcome_name

        stamped = getattr(data, "_recipe_outcome", None)
        if not (isinstance(stamped, str) and stamped in data.columns):
            stamped = None
        outcome = (
            self.outcome or stamped or _outcome_name(data, self.columns, "step_predictor_retain")
        )
        if outcome is None or outcome not in data.columns:
            raise ValueError(
                "step_predictor_retain could not find the outcome column; pass outcome="
            )
        candidates = [c for c in resolve_step_columns(self.columns, data) if c != outcome]
        prepared = replace(self)
        prepared.outcome = outcome
        prepared._candidates = candidates
        if not candidates:
            warnings.warn("step_predictor_retain: no candidate predictors; step is a no-op")
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared
        table = compute_filter_scores(
            data, outcome, self._score_names, columns=candidates, options=self.score_options
        )
        keep = evaluate_retain_expression(self.expression, table)
        prepared._scores = table
        prepared._selected_features = [c for c in candidates if bool(keep.loc[c])]
        if not prepared._selected_features:
            warnings.warn(
                f"step_predictor_retain: no predictor satisfies {self.expression!r}; "
                "all candidate predictors are removed",
                UserWarning,
            )
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        if self.skip or not self._is_prepared:
            return data.copy()
        selected = set(self._selected_features)
        drop = [c for c in self._candidates if c in data.columns and c not in selected]
        return data.drop(columns=drop)
