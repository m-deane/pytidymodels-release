"""
Blueprint: Immutable preprocessing metadata for consistent data handling

The Blueprint captures all preprocessing decisions made during mold() so they
can be consistently applied to new data during forge().
"""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Any, Optional, Tuple, Mapping
import pandas as pd

# Canonical home for the frozen-mapping helpers is now py_core (Layer 0).
# Re-exported here for back-compat: existing call sites that do
# ``from py_hardhat.blueprint import _deep_freeze_dict, _unfreeze`` keep working.
from py_core.immutable import _deep_freeze_dict, _deep_freeze_value, _hashable, _unfreeze


@dataclass(frozen=True)
class Blueprint:
    """
    Immutable preprocessing blueprint created by mold().

    Stores all metadata needed to consistently transform new data:
    - Formula specification
    - Column roles (outcome, predictor, time_index, group)
    - Factor levels for categorical variables
    - Column order and types
    - Formulaic ModelSpec for consistent categorical encoding (picklable!)

    All nested collections are deeply frozen:
    - Dicts (or any Mapping) become MappingProxyType (immutable view)
    - Lists, tuples, and array-like sequences (np.ndarray, pd.Index,
      pd.Series, ...) become tuples

    Attributes:
        formula: Original formula string (e.g., "y ~ x1 + x2")
        roles: Immutable mapping of role names to column tuples
        factor_levels: Immutable mapping of categorical columns to their level tuples
        column_order: Tuple of predictor column names
        ptypes: Immutable mapping of column names to pandas dtypes
        intercept: Whether intercept was included in formula
        indicators: Categorical encoding strategy ("traditional" or "none")
        model_spec: Formulaic ModelSpec for predictors (picklable, for consistent encoding)
        outcome_spec: Formulaic ModelSpec for outcomes (optional)

    Example:
        >>> blueprint = Blueprint(
        ...     formula="sales ~ price + category",
        ...     roles={"outcome": ["sales"], "predictor": ["price", "category"]},
        ...     factor_levels={"category": ["A", "B", "C"]},
        ...     column_order=["price", "category"],
        ...     ptypes={"price": "float64", "category": "object"},
        ...     intercept=True,
        ...     indicators="traditional",
        ...     model_spec=None,  # Formulaic ModelSpec object (picklable!)
        ...     outcome_spec=None
        ... )
    """

    formula: str
    roles: Mapping[str, Tuple[str, ...]]
    factor_levels: Mapping[str, Tuple[Any, ...]]
    column_order: Tuple[str, ...]
    ptypes: Mapping[str, str]
    intercept: bool = True
    indicators: str = "traditional"
    model_spec: Optional[Any] = None  # formulaic.ModelSpec (picklable!)
    outcome_spec: Optional[Any] = None  # formulaic.ModelSpec (picklable!)

    def __post_init__(self):
        """Validate and deep-freeze mutable nested objects after creation."""
        # Deep-freeze mutable collections using object.__setattr__ (frozen dataclass).
        # Route every field through the single canonical `_deep_freeze_value`
        # instead of gating on narrow `isinstance(..., dict)` / `isinstance(...,
        # list)` checks: those only recognized a literal dict/list, so a caller
        # passing any other legitimate way of supplying these fields — a
        # pd.Index (what df.columns actually is), a np.ndarray (what
        # .values/.unique() return), a pd.Series, or any non-dict Mapping —
        # silently bypassed the freeze and kept a mutable object inside this
        # ostensibly-frozen dataclass. `_deep_freeze_value` recognizes all of
        # those shapes and is idempotent/None-safe, so calling it unconditionally
        # is correct for every input (already-frozen, dict, array-like, or None).
        object.__setattr__(self, "roles", _deep_freeze_value(self.roles))
        object.__setattr__(self, "factor_levels", _deep_freeze_value(self.factor_levels))
        object.__setattr__(self, "column_order", _deep_freeze_value(self.column_order))
        object.__setattr__(self, "ptypes", _deep_freeze_value(self.ptypes))

        valid_roles = {"outcome", "predictor", "time_index", "group"}
        invalid = set(self.roles.keys()) - valid_roles
        if invalid:
            raise ValueError(f"Invalid roles: {invalid}. Must be one of {valid_roles}")

        valid_indicators = {"traditional", "none"}
        if self.indicators not in valid_indicators:
            raise ValueError(f"indicators must be one of {valid_indicators}")

    def __hash__(self):
        """Real hash, replacing the auto-generated one from @dataclass(frozen=True).

        The default `frozen=True, eq=True` combination makes dataclasses
        auto-generate a `__hash__` that hashes the raw tuple of all field
        values — but roles/factor_levels/ptypes are MappingProxyType (unhashable,
        same as the dict it wraps), so that auto-generated hash exists yet
        unconditionally raises TypeError for every real instance. `_hashable()`
        converts the frozen mappings into hashable tuples first.

        model_spec/outcome_spec (formulaic.ModelSpec) are deliberately excluded:
        they are third-party objects we don't deep-freeze, formulaic's own
        dataclass-generated __hash__ has the identical bug (verified: raises
        TypeError itself), and they are encoding artifacts fully determined by
        formula/roles/factor_levels/ptypes — omitting them from the hash while
        keeping them in __eq__ is a coarser but still contract-correct hash
        (equal instances still hash equal).
        """
        return hash(
            (
                self.formula,
                _hashable(self.roles),
                _hashable(self.factor_levels),
                self.column_order,
                _hashable(self.ptypes),
                self.intercept,
                self.indicators,
            )
        )

    def __getstate__(self):
        """Support pickling by converting MappingProxyType back to plain dicts."""
        state = {}
        for f in self.__dataclass_fields__:
            val = getattr(self, f)
            state[f] = _unfreeze(val)
        return state

    def __setstate__(self, state):
        """Restore from pickle, re-freezing mutable fields via __init__."""
        import dataclasses as _dc

        # Reconstruct each field. F-058: when a pickle predates a field that was
        # added later (e.g. model_spec/outcome_spec), it is absent from `state`;
        # fall back to the field's dataclass default (or default_factory) instead
        # of silently injecting None, which would break __post_init__ validation
        # and the deep-freeze invariants for required mapping/tuple fields.
        for name, field in self.__dataclass_fields__.items():
            if name in state:
                value = state[name]
            elif field.default is not _dc.MISSING:
                value = field.default
            elif field.default_factory is not _dc.MISSING:
                value = field.default_factory()
            else:
                # Required field with no default genuinely missing from the pickle —
                # preserve the original behavior so the failure is explicit.
                value = state.get(name)
            object.__setattr__(self, name, value)
        # Re-run __post_init__ to re-freeze
        self.__post_init__()


@dataclass(frozen=True)
class TSBlueprint(Blueprint):
    """Blueprint extension for time series models.

    Adds time-series-specific metadata that raw-path engines need,
    such as date column, frequency, ARIMA orders, and training boundaries.

    All fields are immutable (frozen dataclass). Inherits deep-freeze
    behavior from Blueprint for dict/list fields.

    Attributes:
        date_col: Name of the datetime column (or '__index__' for DatetimeIndex)
        frequency: Inferred pandas frequency string ('D', 'W', 'M', 'Q', 'Y', 'B', etc.)
        order: ARIMA order tuple (p, d, q), None for non-ARIMA models
        seasonal_order: Seasonal order tuple (P, D, Q, s), None if no seasonality
        training_end_date: Last date in training data (for forecast horizon generation)
        training_length: Number of observations in training data

    Example:
        >>> ts_bp = TSBlueprint(
        ...     formula="sales ~ date",
        ...     roles={"outcome": ("sales",), "predictor": (), "time_index": ("date",)},
        ...     factor_levels={},
        ...     column_order=(),
        ...     ptypes={"sales": "float64", "date": "datetime64[ns]"},
        ...     date_col="date",
        ...     frequency="M",
        ...     order=(1, 1, 1),
        ...     seasonal_order=(1, 1, 1, 12),
        ...     training_end_date=pd.Timestamp("2024-12-31"),
        ...     training_length=120,
        ... )
    """

    date_col: Optional[str] = None
    frequency: Optional[str] = None
    order: Optional[Tuple[int, ...]] = None
    seasonal_order: Optional[Tuple[int, ...]] = None
    training_end_date: Optional[Any] = None  # pd.Timestamp or similar
    training_length: Optional[int] = None

    def __post_init__(self):
        # HH-6: Blueprint.__post_init__ freezes roles/factor_levels/column_order/
        # ptypes but not the TS-only order fields. Re-tuple them via the same
        # canonical `_deep_freeze_value` used everywhere else (not a narrow
        # `isinstance(..., list)` check) so a caller passing a list *or* any
        # other array-like (np.ndarray, pd.Index, ...) doesn't leave a mutable
        # field on a "frozen" blueprint — the original HH-6 fix only handled
        # literal lists, so it was itself vulnerable to the exact same bypass.
        super().__post_init__()
        object.__setattr__(self, "order", _deep_freeze_value(self.order))
        object.__setattr__(self, "seasonal_order", _deep_freeze_value(self.seasonal_order))

    def __hash__(self):
        """TSBlueprint adds its own dataclass fields, so @dataclass(frozen=True)
        on this subclass would otherwise regenerate its own auto-hash (spanning
        all inherited + own fields) and shadow Blueprint.__hash__ — reintroducing
        the same unhashable-MappingProxyType bug for every TS instance. Extend
        the parent's real hash with the TS-only fields instead (all already
        hashable: tuples, a scalar Timestamp, and an int)."""
        return hash(
            (
                super().__hash__(),
                self.date_col,
                self.frequency,
                self.order,
                self.seasonal_order,
                self.training_end_date,
                self.training_length,
            )
        )


@dataclass
class MoldedData:
    """
    Container for model-ready data produced by mold() or forge().

    Contains separate DataFrames for outcomes and predictors, plus metadata.

    Attributes:
        outcomes: DataFrame with outcome variable(s) - None for prediction data
        predictors: DataFrame with predictor variables (design matrix)
        blueprint: Blueprint containing preprocessing metadata
        extras: Dict containing additional data (time_index, groups, etc.)

    Example:
        >>> molded = MoldedData(
        ...     outcomes=pd.DataFrame({"sales": [100, 200, 300]}),
        ...     predictors=pd.DataFrame({
        ...         "Intercept": [1, 1, 1],
        ...         "price": [10, 20, 30],
        ...         "category[B]": [0, 1, 0]
        ...     }),
        ...     blueprint=blueprint,
        ...     extras={"time_index": pd.Series([0, 1, 2])}
        ... )
    """

    outcomes: Optional[pd.DataFrame]
    predictors: pd.DataFrame
    blueprint: Blueprint
    extras: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate molded data after creation"""
        if self.outcomes is not None and len(self.outcomes) != len(self.predictors):
            raise ValueError(
                f"outcomes and predictors must have same length. "
                f"Got {len(self.outcomes)} vs {len(self.predictors)}"
            )
