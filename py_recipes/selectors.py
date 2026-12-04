"""
Column selector functions for recipes

Provides tidyselect-style functions for selecting columns by type, role, or pattern.
Inspired by tidymodels recipes::selections.
"""

from typing import List, Callable, Optional, Union
import pandas as pd
import numpy as np
import functools
import re
import warnings
import logging

logger = logging.getLogger(__name__)


def _outcome_name_set(outcome: str) -> set:
    """Split an outcome context into individual column names.

    A multi-outcome formula such as ``"y1 + y2 ~ x1"`` arrives as the single
    string ``"y1 + y2"``. Treating that as one name lets every outcome through
    the predictor selectors.
    """
    return {name.strip() for name in outcome.split("+") if name.strip()}


class _PicklableSelector:
    """Callable wrapper that makes a selector closure picklable.

    Selector factories return nested closures, which pickle/joblib cannot
    serialise, so any fitted workflow whose recipe used e.g.
    ``all_numeric_predictors()`` could not be saved. The wrapper keeps the
    closure for calling and pickles as "call the factory again with the same
    arguments", plus any attributes set on the selector.
    """

    def __init__(self, factory, args, kwargs, fn):
        self._factory = factory
        self._args = args
        self._kwargs = kwargs
        self._fn = fn
        self.__dict__.update(getattr(fn, "__dict__", {}))
        self.__name__ = getattr(fn, "__name__", "selector")
        self.__doc__ = getattr(fn, "__doc__", None)

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __repr__(self):
        return f"<selector {self._factory.__name__}>"

    def __reduce__(self):
        reducer = getattr(self._factory, "_pickle_reduce", None)
        if reducer is not None:
            reduced = reducer(self._args, self._kwargs)
            if reduced is not None:
                return reduced
        check = getattr(self._factory, "_pickle_check", None)
        if check is not None:
            check(self._args, self._kwargs)
        state = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("_factory", "_args", "_kwargs", "_fn")
        }
        return (_rebuild_selector, (self._factory, self._args, self._kwargs), state)

    def __setstate__(self, state):
        self.__dict__.update(state)


def _rebuild_selector(factory, args, kwargs):
    return factory(*args, **kwargs)


def _picklable_selector(factory):
    """Decorate a selector factory so the selectors it returns can be pickled."""

    @functools.wraps(factory)
    def wrapper(*args, **kwargs):
        return _PicklableSelector(wrapper, args, kwargs, factory(*args, **kwargs))

    return wrapper


# Type Selectors


@_picklable_selector
def all_numeric() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all numeric columns.

    Returns a selector function that identifies numeric columns.

    Returns:
        Function that takes a DataFrame and returns list of numeric column names

    Examples:
        >>> data = pd.DataFrame({'x': [1, 2, 3], 'y': ['a', 'b', 'c']})
        >>> selector = all_numeric()
        >>> selector(data)
        ['x']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(include=[np.number]).columns.tolist()

    return selector


@_picklable_selector
def all_nominal() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all categorical/nominal columns.

    Returns a selector function that identifies non-numeric columns.

    Returns:
        Function that takes a DataFrame and returns list of nominal column names

    Examples:
        >>> data = pd.DataFrame({'x': [1, 2, 3], 'y': ['a', 'b', 'c']})
        >>> selector = all_nominal()
        >>> selector(data)
        ['y']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(exclude=[np.number]).columns.tolist()

    return selector


@_picklable_selector
def all_integer() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all integer columns.

    Returns a selector function that identifies integer columns.

    Returns:
        Function that takes a DataFrame and returns list of integer column names
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(include=["int64", "int32", "int16", "int8"]).columns.tolist()

    return selector


@_picklable_selector
def all_float() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all float columns.

    Returns a selector function that identifies float columns.

    Returns:
        Function that takes a DataFrame and returns list of float column names
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(include=["float64", "float32"]).columns.tolist()

    return selector


@_picklable_selector
def all_string() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all string columns.

    Returns a selector function that identifies string/object columns.

    Returns:
        Function that takes a DataFrame and returns list of string column names
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(include=["object", "string"]).columns.tolist()

    return selector


@_picklable_selector
def all_datetime() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all datetime columns.

    Returns a selector function that identifies datetime columns.

    Returns:
        Function that takes a DataFrame and returns list of datetime column names
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.select_dtypes(include=["datetime64"]).columns.tolist()

    return selector


# Pattern Selectors


@_picklable_selector
def starts_with(prefix: str, ignore_case: bool = True) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns whose names start with a prefix.

    Args:
        prefix: String prefix to match
        ignore_case: Whether to ignore case (default: True)

    Returns:
        Function that takes a DataFrame and returns matching column names

    Examples:
        >>> data = pd.DataFrame({'temp_1': [1], 'temp_2': [2], 'other': [3]})
        >>> selector = starts_with('temp')
        >>> selector(data)
        ['temp_1', 'temp_2']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        if ignore_case:
            prefix_lower = prefix.lower()
            return [col for col in data.columns if col.lower().startswith(prefix_lower)]
        return [col for col in data.columns if col.startswith(prefix)]

    return selector


@_picklable_selector
def ends_with(suffix: str, ignore_case: bool = True) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns whose names end with a suffix.

    Args:
        suffix: String suffix to match
        ignore_case: Whether to ignore case (default: True)

    Returns:
        Function that takes a DataFrame and returns matching column names

    Examples:
        >>> data = pd.DataFrame({'x_1': [1], 'y_1': [2], 'z_2': [3]})
        >>> selector = ends_with('_1')
        >>> selector(data)
        ['x_1', 'y_1']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        if ignore_case:
            suffix_lower = suffix.lower()
            return [col for col in data.columns if col.lower().endswith(suffix_lower)]
        return [col for col in data.columns if col.endswith(suffix)]

    return selector


@_picklable_selector
def contains(substring: str, ignore_case: bool = True) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns whose names contain a substring.

    Args:
        substring: String to search for
        ignore_case: Whether to ignore case (default: True)

    Returns:
        Function that takes a DataFrame and returns matching column names

    Examples:
        >>> data = pd.DataFrame({'x_temp_1': [1], 'y_temp_2': [2], 'z_other': [3]})
        >>> selector = contains('temp')
        >>> selector(data)
        ['x_temp_1', 'y_temp_2']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        if ignore_case:
            substring_lower = substring.lower()
            return [col for col in data.columns if substring_lower in col.lower()]
        return [col for col in data.columns if substring in col]

    return selector


@_picklable_selector
def matches(pattern: str, ignore_case: bool = True) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns whose names match a regular expression.

    Args:
        pattern: Regular expression pattern
        ignore_case: Whether to ignore case (default: True)

    Returns:
        Function that takes a DataFrame and returns matching column names

    Examples:
        >>> data = pd.DataFrame({'x1': [1], 'x2': [2], 'y1': [3]})
        >>> selector = matches(r'^x\\d+$')
        >>> selector(data)
        ['x1', 'x2']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        flags = re.IGNORECASE if ignore_case else 0
        regex = re.compile(pattern, flags)
        return [col for col in data.columns if regex.search(col)]

    return selector


# Utility Selectors


@_picklable_selector
def everything() -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all columns.

    Returns:
        Function that takes a DataFrame and returns all column names

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})
        >>> selector = everything()
        >>> selector(data)
        ['x', 'y', 'z']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return data.columns.tolist()

    return selector


@_picklable_selector
def one_of(*columns: str) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns from a list of names.

    Args:
        *columns: Column names to select

    Returns:
        Function that takes a DataFrame and returns matching column names

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})
        >>> selector = one_of('x', 'z')
        >>> selector(data)
        ['x', 'z']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return [col for col in columns if col in data.columns]

    return selector


@_picklable_selector
def none_of(*columns: str) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select all columns except those specified.

    Args:
        *columns: Column names to exclude

    Returns:
        Function that takes a DataFrame and returns non-matching column names

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})
        >>> selector = none_of('y')
        >>> selector(data)
        ['x', 'z']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        excluded = set(columns)
        return [col for col in data.columns if col not in excluded]

    return selector


def _check_where_predicate_picklable(args, kwargs):
    """Raise a clear TypeError if a ``where()`` predicate cannot be pickled."""
    predicate = args[0] if args else kwargs.get("predicate")
    qualname = getattr(predicate, "__qualname__", "")
    if "<lambda>" in qualname or "<locals>" in qualname:
        raise TypeError(
            f"where() predicate {predicate!r} is a lambda or locally defined function and "
            "cannot be pickled, so a recipe/workflow using it cannot be saved. Define the "
            "predicate as a module-level function (def my_predicate(s): ...) and pass that "
            "to where()."
        )


def _is_unpicklable_by_name(predicate) -> bool:
    qualname = getattr(predicate, "__qualname__", "")
    return "<lambda>" in qualname or "<locals>" in qualname


def _rebuild_where_from_cloudpickle(payload: bytes):
    """Unpickle helper: restore a ``where()`` selector from cloudpickle bytes.

    The payload references cloudpickle's own reconstruction helpers, so loading
    it needs the optional ``cloudpickle`` package; fail with a clear message
    instead of an opaque ``ModuleNotFoundError`` from inside ``pickle``.
    """
    import pickle

    try:
        import cloudpickle  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "This saved recipe/workflow contains a where() selector with a lambda or local "
            "predicate that was serialised with cloudpickle; loading it requires the optional "
            "'cloudpickle' package. Install it with: pip install cloudpickle"
        ) from exc
    return where(pickle.loads(payload))


def _reduce_where_with_cloudpickle(args, kwargs):
    """Pickle a lambda/local ``where()`` predicate via cloudpickle when available.

    Returns ``None`` (fall through to the normal path / explicit TypeError) when
    the predicate is picklable by reference or ``cloudpickle`` is not importable.
    """
    predicate = args[0] if args else kwargs.get("predicate")
    if not _is_unpicklable_by_name(predicate):
        return None
    try:
        import cloudpickle
    except ImportError:
        return None
    return (_rebuild_where_from_cloudpickle, (cloudpickle.dumps(predicate),))


@_picklable_selector
def where(predicate: Callable[[pd.Series], bool]) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns where predicate is true.

    Args:
        predicate: Function that takes a Series and returns bool

    Returns:
        Function that takes a DataFrame and returns matching column names

    Note:
        Picklability: a module-level predicate round-trips through pickle, so a
        fitted recipe can be saved. A lambda or locally defined predicate is
        serialised with ``cloudpickle`` when that optional package is importable
        (the selector then round-trips with identical column selection; the
        process that LOADS the saved recipe also needs cloudpickle and gets a
        clear ``ImportError`` naming it if it is missing). Without
        ``cloudpickle``, pickling such a selector raises a ``TypeError`` naming
        the predicate and asking for a module-level function. cloudpickle is
        never a hard dependency.

    Examples:
        >>> data = pd.DataFrame({'x': [1, 2, 3], 'y': [10, 20, 30]})
        >>> selector = where(lambda s: s.max() > 20)
        >>> selector(data)
        ['y']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        return [col for col in data.columns if predicate(data[col])]

    return selector


where._pickle_check = _check_where_predicate_picklable
where._pickle_reduce = _reduce_where_with_cloudpickle


# Combination Selectors


@_picklable_selector
def union(*selectors: Callable[[pd.DataFrame], List[str]]) -> Callable[[pd.DataFrame], List[str]]:
    """
    Combine multiple selectors with union (OR).

    Args:
        *selectors: Selector functions to combine

    Returns:
        Function that returns union of all selector results

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': ['a']})
        >>> selector = union(starts_with('x'), all_nominal())
        >>> selector(data)
        ['x', 'y']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        result = set()
        for sel in selectors:
            result.update(sel(data))
        # Preserve original column order
        return [col for col in data.columns if col in result]

    return selector


@_picklable_selector
def intersection(
    *selectors: Callable[[pd.DataFrame], List[str]]
) -> Callable[[pd.DataFrame], List[str]]:
    """
    Combine multiple selectors with intersection (AND).

    Args:
        *selectors: Selector functions to combine

    Returns:
        Function that returns intersection of all selector results

    Examples:
        >>> data = pd.DataFrame({'x_num': [1], 'x_str': ['a'], 'y_num': [2]})
        >>> selector = intersection(starts_with('x'), all_numeric())
        >>> selector(data)
        ['x_num']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        if not selectors:
            return []

        result = set(selectors[0](data))
        for sel in selectors[1:]:
            result.intersection_update(sel(data))

        # Preserve original column order
        return [col for col in data.columns if col in result]

    return selector


@_picklable_selector
def difference(
    include: Callable[[pd.DataFrame], List[str]], exclude: Callable[[pd.DataFrame], List[str]]
) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns from include selector but not in exclude selector.

    Args:
        include: Selector for columns to include
        exclude: Selector for columns to exclude

    Returns:
        Function that returns difference of selectors

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})
        >>> selector = difference(all_numeric(), one_of('y'))
        >>> selector(data)
        ['x', 'z']
    """

    def selector(data: pd.DataFrame) -> List[str]:
        include_cols = set(include(data))
        exclude_cols = set(exclude(data))
        result = include_cols - exclude_cols

        # Preserve original column order
        return [col for col in data.columns if col in result]

    return selector


# Predictor/Outcome Selectors


@_picklable_selector
def all_predictors() -> Callable:
    """
    Select all predictor columns (excludes outcome columns).

    This selector is context-aware: when used within a Recipe, it will
    automatically exclude the actual outcome column from the formula.
    Outside recipe context, it excludes common outcome names.

    Returns:
        Function that takes a DataFrame and optional outcome, returns predictor column names

    Examples:
        >>> # Within a recipe context
        >>> rec = recipe(data, "y ~ x1 + x2 + x3")
        >>> rec = rec.step_normalize(all_predictors())
    """

    def selector(data: pd.DataFrame, outcome: Optional[str] = None) -> List[str]:
        # When the actual outcome is known, exclude ONLY it — a predictor that
        # happens to be named 'target'/'y'/'outcome' is still a predictor. The
        # hardcoded name set is a best-effort guess reserved for the
        # no-context path.
        if outcome:
            outcome_names = {outcome}
        else:
            outcome_names = {"y", "target", "outcome"}
            warnings.warn(
                "all_predictors() called without a known outcome column. "
                "Falling back to excluding only the hardcoded names "
                "{'y', 'target', 'outcome'}. If your outcome column has a "
                "different name it will be included as a predictor (data leak). "
                "Pass formula= to Recipe() so the correct outcome is excluded.",
                UserWarning,
                stacklevel=3,
            )
        return [col for col in data.columns if col not in outcome_names]

    # Attach role metadata for recipe to use
    selector.role = "predictor"  # type: ignore
    selector.accepts_outcome = True  # type: ignore
    return selector


@_picklable_selector
def all_outcomes() -> Callable:
    """
    Select all outcome columns (target variables).

    This selector is context-aware: when used within a Recipe, it will
    return the actual outcome column from the formula.
    Outside recipe context, it looks for common outcome names.

    Returns:
        Function that takes a DataFrame and optional outcome, returns outcome column names

    Examples:
        >>> # Within a recipe context
        >>> rec = recipe(data, "y ~ x1 + x2 + x3")
        >>> rec = rec.step_log(all_outcomes())
    """

    def selector(data: pd.DataFrame, outcome: Optional[str] = None) -> List[str]:
        # If actual outcome is provided, return it
        if outcome and outcome in data.columns:
            return [outcome]
        # Otherwise look for common outcome names
        outcome_names = {"y", "target", "outcome"}
        return [col for col in data.columns if col in outcome_names]

    # Attach role metadata for recipe to use
    selector.role = "outcome"  # type: ignore
    selector.accepts_outcome = True  # type: ignore
    return selector


@_picklable_selector
def all_numeric_predictors() -> Callable:
    """
    Select all numeric predictor columns (excludes outcome columns).

    This selector is context-aware: when used within a Recipe, it will
    automatically exclude the actual outcome column from the formula.
    Combines numeric type filtering with predictor role filtering.

    Returns:
        Function that takes a DataFrame and optional outcome, returns numeric predictor column names

    Examples:
        >>> # Within a recipe context
        >>> rec = recipe(data, "y ~ x1 + x2 + category")
        >>> rec = rec.step_normalize(all_numeric_predictors())
    """

    def selector(data: pd.DataFrame, outcome: Optional[str] = None) -> List[str]:
        # Get numeric columns
        numeric_cols = set(data.select_dtypes(include=[np.number]).columns)
        # When the actual outcome is known, exclude ONLY it (see all_predictors).
        if outcome:
            outcome_names = {outcome}
        else:
            outcome_names = {"y", "target", "outcome"}
            warnings.warn(
                "all_numeric_predictors() called without a known outcome column. "
                "Falling back to excluding only the hardcoded names "
                "{'y', 'target', 'outcome'}. If your outcome column has a "
                "different name it will be included as a predictor (data leak). "
                "Pass formula= to Recipe() so the correct outcome is excluded.",
                UserWarning,
                stacklevel=3,
            )
        return [col for col in data.columns if col in numeric_cols and col not in outcome_names]

    # Attach role metadata for recipe to use
    selector.role = "numeric_predictor"  # type: ignore
    selector.accepts_outcome = True  # type: ignore
    return selector


@_picklable_selector
def all_nominal_predictors() -> Callable:
    """
    Select all nominal (categorical) predictor columns (excludes outcome columns).

    This selector is context-aware: when used within a Recipe, it will
    automatically exclude the actual outcome column from the formula.
    Combines categorical type filtering with predictor role filtering.

    Returns:
        Function that takes a DataFrame and optional outcome, returns nominal predictor column names

    Examples:
        >>> # Within a recipe context
        >>> rec = recipe(data, "y ~ x1 + x2 + category")
        >>> rec = rec.step_dummy(all_nominal_predictors())
    """

    def selector(data: pd.DataFrame, outcome: Optional[str] = None) -> List[str]:
        # Get non-numeric columns
        nominal_cols = set(data.select_dtypes(exclude=[np.number]).columns)
        # When the actual outcome is known, exclude ONLY it (see all_predictors).
        if outcome:
            outcome_names = {outcome}
        else:
            outcome_names = {"y", "target", "outcome"}
            warnings.warn(
                "all_nominal_predictors() called without a known outcome column. "
                "Falling back to excluding only the hardcoded names "
                "{'y', 'target', 'outcome'}. If your outcome column has a "
                "different name it will be included as a predictor (data leak). "
                "Pass formula= to Recipe() so the correct outcome is excluded.",
                UserWarning,
                stacklevel=3,
            )
        return [col for col in data.columns if col in nominal_cols and col not in outcome_names]

    # Attach role metadata for recipe to use
    selector.role = "nominal_predictor"  # type: ignore
    selector.accepts_outcome = True  # type: ignore
    return selector


# Role Selector


@_picklable_selector
def has_role(role: str) -> Callable[[pd.DataFrame], List[str]]:
    """
    Select columns with a specific role.

    Note: This requires the selector to be used within a Recipe context
    where roles are defined.

    Args:
        role: Role name to filter by

    Returns:
        Function that takes a DataFrame and returns columns with role

    Examples:
        >>> # Within a recipe context
        >>> rec = recipe().update_role(['x1', 'x2'], 'predictor')
        >>> rec = rec.step_normalize(has_role('predictor'))
    """

    def selector(data: pd.DataFrame) -> List[str]:
        # Returns all columns as a dispatch target. Role resolution is handled by
        # the Recipe context during prep() which intercepts selector metadata and
        # filters appropriately.
        return data.columns.tolist()

    # Attach role metadata for recipe to use
    selector.role = role  # type: ignore
    return selector


def resolve_step_columns(
    user_columns,
    data: pd.DataFrame,
    *,
    allow_univariate_fallback: bool = True,
) -> List[str]:
    """Resolve a recipe step's target columns, with univariate auto-detection.

    Behaviour:
      * ``user_columns`` given (names / list / explicit selector) -> honored as-is.
      * ``user_columns is None`` -> default to numeric PREDICTORS (outcome
        excluded). This stops value transforms and derived features from leaking
        the target in the usual multivariate case.

    **Univariate auto-detection.** When a *predictors-style* request (the ``None``
    default, or an explicit ``all_numeric_predictors()`` such as the selector the
    React dashboard sends) resolves to ZERO columns, the problem has no numeric
    predictors — only the outcome is numeric, i.e. a univariate series. The outcome
    is then the only available signal, so the selection automatically falls back to
    ``all_numeric()`` (the outcome is included). This makes autoregressive features
    (lag/rolling/…) and univariate transforms work without the caller having to
    special-case the univariate setup — and the multivariate leak protection is
    untouched, because the fallback only fires when there are no predictors at all.

    Explicit non-predictor selections (named columns, ``all_numeric()``, …) are
    never overridden — an empty result there is the caller's choice or a typo, not
    a univariate signal.

    Args:
        allow_univariate_fallback: When ``False``, the fallback above is disabled
            and a zero-column predictors-style request simply resolves to ``[]``.
            Steps that rescale/standardize values IN PLACE (``step_normalize``,
            ``step_center``, ``step_scale``, ``step_range``, …) must never touch
            the outcome column even in the univariate case — unlike lag/rolling
            features, standardizing the outcome corrupts it rather than deriving
            a new predictor from it, so those steps pass ``False`` here.
    """
    selector = all_numeric_predictors() if user_columns is None else user_columns
    cols = resolve_selector(selector, data)
    predictors_style = (
        user_columns is None or getattr(selector, "role", None) == "numeric_predictor"
    )
    if not cols and predictors_style and allow_univariate_fallback:
        fallback = resolve_selector(all_numeric(), data)
        if fallback:
            logger.debug(
                "resolve_step_columns: univariate problem (no numeric predictors) "
                "— falling back to all_numeric() = %s",
                fallback,
            )
            return fallback
        # Neither predictors NOR the univariate fallback yielded any column:
        # the data has no numeric columns at all. Returning [] silently would
        # make a step (and any univariate nested fit relying on autoregressive
        # features) emit nothing without telling the caller why (R-2,
        # recipes-side). Warn loudly so the empty selection is visible.
        warnings.warn(
            "resolve_step_columns resolved to ZERO columns: the data has no "
            "numeric predictors and the univariate all_numeric() fallback is "
            "also empty (no numeric columns at all). The step will produce no "
            "features. Check that the recipe's data contains numeric columns "
            "and that the outcome/predictor roles are set correctly.",
            UserWarning,
            stacklevel=2,
        )
    return cols


# Helper function to resolve selectors


def resolve_selector(
    selector: Union[None, str, List[str], Callable],
    data: pd.DataFrame,
    outcome: Optional[str] = None,
) -> List[str]:
    """
    Resolve a selector specification to a list of column names.

    Args:
        selector: Column specification - can be:
            - None: select all columns
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function
        data: DataFrame to apply selector to
        outcome: Optional outcome column name to pass to context-aware selectors.
            When provided, predictor selectors will exclude this column.
            If not provided, will check for _recipe_outcome attribute on data.

    Returns:
        List of column names

    Examples:
        >>> data = pd.DataFrame({'x': [1], 'y': [2]})
        >>> resolve_selector(None, data)
        ['x', 'y']
        >>> resolve_selector('x', data)
        ['x']
        >>> resolve_selector(['x', 'y'], data)
        ['x', 'y']
        >>> resolve_selector(all_numeric(), data)
        ['x', 'y']
        >>> # With outcome context
        >>> resolve_selector(all_numeric_predictors(), data, outcome='y')
        ['x']  # 'y' is excluded as the outcome
    """
    # If outcome not explicitly provided, check for context attribute on DataFrame
    if outcome is None:
        outcome = getattr(data, "_recipe_outcome", None)

    if selector is None:
        return data.columns.tolist()
    elif isinstance(selector, str):
        return [selector] if selector in data.columns else []
    elif isinstance(selector, list):
        return [col for col in selector if col in data.columns]
    elif callable(selector):
        # Check if selector accepts outcome parameter (context-aware selectors)
        if hasattr(selector, "accepts_outcome") and selector.accepts_outcome:
            return selector(data, outcome=outcome)
        return selector(data)
    else:
        raise ValueError(f"Invalid selector type: {type(selector)}")
