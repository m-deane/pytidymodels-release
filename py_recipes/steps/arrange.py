"""Sort recipe rows the way dplyr::arrange does.

``step_arrange`` reorders rows. It does not drop them and it does not learn a
permutation from training: the same keys are applied to whatever frame is
baked, including new data. Ties keep the incoming row order (stable
mergesort, matching dplyr::arrange since dplyr 1.0). Missing keys sort last.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ArrangeKey = Union[str, "Desc", Callable[[pd.DataFrame], Any]]


@dataclass(frozen=True)
class Desc:
    """Descending sort key, matching ``dplyr::desc()``.

    Attributes:
        column: Column name to sort high-to-low.
    """

    column: str


def desc(column: str) -> Desc:
    """Return a descending sort key for ``column``.

    Args:
        column: Column name. Pass the result to ``step_arrange``, the same
            way recipes passes ``desc(Sepal.Length)`` to ``dplyr::arrange``.

    Returns:
        A frozen key that ``step_arrange`` sorts descending.

    Examples:
        >>> rec = recipe().step_arrange(desc("date"), "id")
    """
    if not isinstance(column, str) or column == "":
        raise TypeError("desc() expects a column name string, got {0!r}".format(column))
    return Desc(column)


def _flatten_arrange_keys(
    columns: Union[None, ArrangeKey, Sequence[ArrangeKey]],
    extra: Sequence[ArrangeKey],
) -> List[ArrangeKey]:
    """Turn the front-door arguments into one list of keys."""
    raw: List[ArrangeKey] = []
    if columns is not None:
        if isinstance(columns, (str, Desc)) or callable(columns):
            raw.append(columns)
        elif isinstance(columns, (list, tuple)):
            raw.extend(list(columns))
        else:
            raise TypeError(
                "step_arrange columns must be a name, desc(), expression, "
                "selector, or a list of those, got {0}".format(type(columns).__name__)
            )
    raw.extend(list(extra))
    if not raw:
        raise ValueError("step_arrange requires at least one column or expression")
    return raw


def _directions(n_keys: int, ascending: Union[bool, Sequence[bool]]) -> List[bool]:
    if isinstance(ascending, bool):
        return [ascending] * n_keys
    directions = list(ascending)
    if len(directions) != n_keys:
        raise ValueError(
            "ascending must be a bool or a sequence of length {0}, got {1}".format(
                n_keys, len(directions)
            )
        )
    resolved: List[bool] = []
    for direction in directions:
        if not isinstance(direction, bool):
            raise TypeError(
                "ascending entries must be bool, got {0}".format(type(direction).__name__)
            )
        resolved.append(direction)
    return resolved


def _resolve_arrange_keys(
    raw: Sequence[ArrangeKey],
    directions: Sequence[bool],
    data: pd.DataFrame,
) -> List[Tuple[str, Any, bool]]:
    """Resolve selectors to column names. Leave expressions as callables.

    A callable that returns a list of column names is a selector (``one_of``,
    ``all_numeric_predictors``, ...). A callable that returns one value per
    row is an expression, like recipes' ``1 / Petal.Length``.
    """
    resolved: List[Tuple[str, Any, bool]] = []
    for key, direction in zip(raw, directions):
        if isinstance(key, Desc):
            resolved.append(("column", key.column, False))
            continue
        if isinstance(key, str):
            resolved.append(("column", key, direction))
            continue
        if callable(key):
            produced = key(data)
            if isinstance(produced, list) and all(isinstance(name, str) for name in produced):
                for name in produced:
                    resolved.append(("column", name, direction))
                continue
            resolved.append(("expression", key, direction))
            continue
        raise TypeError(
            "step_arrange key must be a column name, desc(), selector, or "
            "expression, got {0}".format(type(key).__name__)
        )
    if not resolved:
        raise ValueError("step_arrange resolved to zero sort keys")
    return resolved


def _expression_values(expression: Callable[[pd.DataFrame], Any], data: pd.DataFrame) -> Any:
    produced = expression(data)
    if isinstance(produced, pd.Series):
        if produced.index.equals(data.index):
            return produced
        if len(produced) != len(data):
            raise ValueError(
                "step_arrange expression returned {0} values for {1} rows".format(
                    len(produced), len(data)
                )
            )
        return pd.Series(produced.to_numpy(), index=data.index)
    values = list(produced) if not hasattr(produced, "__len__") else produced
    if len(values) != len(data):
        raise ValueError(
            "step_arrange expression returned {0} values for {1} rows".format(
                len(values), len(data)
            )
        )
    return values


def arrange_frame(
    data: pd.DataFrame,
    keys: Sequence[Tuple[str, Any, bool]],
    na_position: str,
) -> pd.DataFrame:
    """Return ``data`` sorted by resolved keys. Row identity (the index) travels.

    Expressions are evaluated on the original columns, not on helper keys.
    A positional index is sorted so duplicate index labels are not expanded.
    """
    if na_position not in ("first", "last"):
        raise ValueError("na_position must be 'first' or 'last', got {0!r}".format(na_position))
    result = data.copy()
    sort_on = pd.DataFrame(index=result.index)
    temp_names: List[str] = []
    ascending: List[bool] = []
    for index, (kind, payload, direction) in enumerate(keys):
        name = "__arrange_{0}".format(index)
        if kind == "column":
            if payload not in result.columns:
                raise ValueError("step_arrange column '{0}' not in data".format(payload))
            sort_on[name] = result[payload]
        elif kind == "expression":
            sort_on[name] = _expression_values(payload, data)
        else:
            raise ValueError("unknown arrange key kind {0!r}".format(kind))
        temp_names.append(name)
        ascending.append(direction)
    sort_on["__pos"] = np.arange(len(sort_on))
    ordered = sort_on.sort_values(
        by=temp_names,
        ascending=ascending,
        kind="mergesort",
        na_position=na_position,
    )
    return result.iloc[ordered["__pos"].to_numpy()].copy()


@dataclass
class StepArrange:
    """
    Sort rows by columns or expressions.

    Matches ``recipes::step_arrange`` / ``dplyr::arrange``: the same keys run
    on the training frame during ``prep`` (so later steps see that order) and
    again when ``bake`` is called on new data. The sort is stable. When two
    rows tie on every key, they keep the order they arrived in. Missing keys
    sort last unless ``na_position="first"``.

    ``desc("column")`` sorts that column descending. A callable key is an
    expression of the whole frame and must return one value per row
    (``lambda df: 1 / df["Petal.Length"]``). A selector callable that returns
    column names sorts by those columns.

    Attributes:
        columns: One key, or a list of keys. Also accepts the extra positional
            keys collected by ``Recipe.step_arrange``.
        extra: Additional keys passed positionally after ``columns``.
        ascending: ``True`` (default), ``False``, or one bool per key.
            ``desc()`` always wins for its own key.
        na_position: ``"last"`` (dplyr default) or ``"first"``.
    """

    is_supervised = False

    columns: Union[None, ArrangeKey, Sequence[ArrangeKey]] = None
    extra: Tuple[ArrangeKey, ...] = ()
    ascending: Union[bool, Tuple[bool, ...]] = True
    na_position: str = "last"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepArrange":
        """Resolve selectors and check that named columns exist.

        Args:
            data: Training data.
            training: Ignored. Arrange does not estimate a permutation.

        Returns:
            Prepared step that sorts any later frame with the same keys.
        """
        del training
        if self.na_position not in ("first", "last"):
            raise ValueError(
                "na_position must be 'first' or 'last', got {0!r}".format(self.na_position)
            )
        raw = _flatten_arrange_keys(self.columns, self.extra)
        directions = _directions(len(raw), self.ascending)
        keys = _resolve_arrange_keys(raw, directions, data)
        for kind, payload, _direction in keys:
            if kind == "column" and payload not in data.columns:
                raise ValueError("step_arrange column '{0}' not in data".format(payload))
        return PreparedStepArrange(keys=tuple(keys), na_position=self.na_position)


@dataclass
class PreparedStepArrange:
    """Fitted arrange step. Keys are the user's, not a learned row order."""

    is_supervised = False

    keys: Tuple[Tuple[str, Any, bool], ...]
    na_position: str = "last"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Sort ``data`` by the keys stored at prep.

        Args:
            data: Frame to reorder. Row count is unchanged.

        Returns:
            Frame in the arranged order. The index labels move with their rows.
        """
        return arrange_frame(data, self.keys, self.na_position)
