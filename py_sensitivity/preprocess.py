"""
PreprocessBridge: raw <-> baked translation for sensitivity methods.

This module owns three responsibilities:

1. **Recipe ancestry walking** -- mapping user-facing variable names like
   ``"sales"`` to the set of baked columns derived from them
   (``"sales_lag_7"``, ``"sales_rolling_28_mean"``, ...).

2. **Deterministic feature detection** -- recognizing baked columns that are
   pure functions of the calendar (Fourier / date / holiday features) so they
   can be excluded from sensitivity sweeps when ``exclude_deterministic=True``.

3. **Bake adapters** -- a single ``bake()`` entry point that handles both
   formula-based workflows (via ``mold``/``forge``) and recipe-based workflows
   (via ``PreparedRecipe.bake``), so sensitivity engines never branch on
   workflow type themselves.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.exceptions import (
    SensitivityError,
    UnresolvedVariableError,
    MissingHistoryBufferError,
)
from py_recipes.history_registry import HISTORY_STEP_NAMES, is_history_step
from py_sensitivity.ts_utils import (
    has_unbounded_history,
    is_raw_path_fit,
    is_time_series_fit,
    required_history_buffer,
)

# Step class names whose outputs are deterministic functions of the calendar
# (i.e. their baked values are entirely determined by the date column, not by
# the value of any user-controllable input). These are excluded by default
# from sensitivity sweeps because perturbing them has no business meaning.
DETERMINISTIC_STEP_CLASSES = frozenset(
    {
        "PreparedStepDate",
        "PreparedStepFourier",
        "PreparedStepHoliday",
        # The py_recipes class is PreparedStepTimeseriesSignature — the old
        # "PreparedStepTimeFeatures" spelling never matched, so its output
        # columns (year, month, is_weekend, ...) were never classified as
        # deterministic and survived exclude_deterministic=True sweeps.
        "PreparedStepTimeseriesSignature",
        "PreparedStepCyclicEncode",
    }
)

# Names of step classes that require historical rows to bake correctly. Derived
# from the shared registry (py_recipes.history_registry) so this module, the
# history buffer sizing in ts_utils and py_workflows.history_bake cannot drift.
# When ``perturb='raw'``, these force the caller to supply a ``history_buffer``.
HISTORY_DEPENDENT_STEP_CLASSES = HISTORY_STEP_NAMES


@dataclass(frozen=True)
class VariableBinding:
    """
    Resolution of a user-facing variable name to its baked descendants.

    Attributes
    ----------
    name:
        The user-facing name passed to ``sensitivity(variables=...)``.
    baked_columns:
        All baked column names that descend from ``name`` (including ``name``
        itself if it survives unchanged through the recipe).
    primary_column:
        The base column used for raw-input perturbation. For the simple case
        this is just ``name``.
    is_deterministic:
        True iff every descendant column is produced by a deterministic step
        (e.g. a date column whose only descendants are Fourier features).
    requires_history:
        True iff any descendant column is produced by a history-dependent
        step (lag, rolling, etc.).
    origin_steps:
        The set of recipe step classes that contributed to the baked
        descendants. Used for diagnostic warnings.
    """

    name: str
    baked_columns: Tuple[str, ...]
    primary_column: str
    is_deterministic: bool
    requires_history: bool
    origin_steps: Tuple[str, ...] = ()


class PreprocessBridge:
    """
    Owns raw <-> baked translation for sensitivity methods.

    Construct one bridge per ``WorkflowFit`` (or ``ModelFit``) at the start of
    a sensitivity call; the bridge caches the variable-resolution map and
    history requirements so subsequent perturbation calls are cheap.

    Parameters
    ----------
    fit:
        The fit being analyzed. Accepts ``ModelFit`` or ``WorkflowFit``. For
        ``ModelFit``, the bridge falls back to identity mapping (no recipe).
    history_buffer:
        Optional DataFrame of training rows used to satisfy history-dependent
        recipe steps when ``perturb='raw'``. If ``None`` and the fit exposes
        ``_raw_training_data``, that is used instead.
    """

    def __init__(
        self,
        fit: Any,
        history_buffer: Optional[pd.DataFrame] = None,
    ):
        self.fit = fit
        self._explicit_history_buffer = history_buffer
        self._bindings: Optional[Dict[str, VariableBinding]] = None
        self._all_baked_columns: Optional[List[str]] = None
        self._prepared_steps_cached: Optional[List[Any]] = None
        self._history_order_warned = False

    # ------------------------------------------------------------------ #
    # Workflow / recipe inspection                                       #
    # ------------------------------------------------------------------ #

    @property
    def has_recipe(self) -> bool:
        """True if the underlying fit uses a PreparedRecipe (not a formula)."""
        try:
            from py_recipes.recipe import PreparedRecipe
        except ImportError:
            return False

        pre = getattr(self.fit, "pre", None)
        return isinstance(pre, PreparedRecipe)

    @property
    def prepared_steps(self) -> List[Any]:
        """Return the list of prepared recipe steps, or ``[]`` for formulas."""
        if self._prepared_steps_cached is not None:
            return self._prepared_steps_cached

        if not self.has_recipe:
            self._prepared_steps_cached = []
            return self._prepared_steps_cached

        pre = getattr(self.fit, "pre")
        steps = getattr(pre, "prepared_steps", None) or []
        self._prepared_steps_cached = list(steps)
        return self._prepared_steps_cached

    def is_time_series(self) -> bool:
        """True if this fit is a time-series model (raw-path engine)."""
        return is_time_series_fit(self.fit)

    def is_raw_path(self) -> bool:
        """True if this fit predicts through ``predict_raw`` (time series or
        another raw-path engine such as ``survival_reg``)."""
        return is_raw_path_fit(self.fit)

    def required_history(self) -> int:
        """Minimum history rows needed to bake the recipe under raw perturbation."""
        return required_history_buffer(self.prepared_steps)

    @property
    def history_buffer(self) -> Optional[pd.DataFrame]:
        """
        Resolve the history buffer to use for raw-input perturbation.

        Precedence: explicit constructor argument > ``fit._raw_training_data``
        > ``fit.fit_data['training_data']`` (for plain ModelFit) > ``None``.
        """
        if self._explicit_history_buffer is not None:
            return self._explicit_history_buffer

        raw = getattr(self.fit, "_raw_training_data", None)
        if raw is not None:
            return raw

        # Fall back to ModelFit-stored training data. Pick the first frame
        # that is present; a DataFrame has no truth value.
        model_fit = getattr(self.fit, "fit", self.fit)
        fit_data = getattr(model_fit, "fit_data", None) or {}
        original = fit_data.get("original_training_data")
        if original is not None:
            return original
        return fit_data.get("training_data")

    # ------------------------------------------------------------------ #
    # Variable resolution                                                #
    # ------------------------------------------------------------------ #

    def resolve_variables(
        self,
        user_names: Optional[Sequence[str]] = None,
        exclude_deterministic: bool = True,
        exclude_features: Optional[Sequence[str]] = None,
        data: Optional[pd.DataFrame] = None,
    ) -> List[VariableBinding]:
        """
        Resolve user-facing variable names to baked-column bindings.

        Parameters
        ----------
        user_names:
            Variable names the user passed in. ``None`` means "all resolvable
            variables" (i.e. every raw column the recipe was prepped on, minus
            the outcome and excluded features).
        exclude_deterministic:
            If True, drop any binding whose every descendant is a deterministic
            (calendar-based) feature.
        exclude_features:
            Explicit blocklist of user-facing names to drop.
        data:
            Scoring data. For a fit with no recipe, its datetime-typed
            columns are never default variables, and naming one in
            ``user_names`` raises ``SensitivityError``.

        Returns
        -------
        list of VariableBinding
            One binding per resolved variable, in input order.

        Raises
        ------
        SensitivityError
            If a datetime column of ``data`` is named on a no-recipe fit.
        UnresolvedVariableError
            If a name cannot be matched against either the raw template or the
            baked column set.
        """
        bindings_map = self._compute_bindings()
        excluded = set(exclude_features or [])
        datetime_cols = self._datetime_columns(data)

        if user_names is None:
            not_inputs = self._default_non_inputs(bindings_map) | datetime_cols
            not_inputs |= set(self.constructed_columns())
            names: List[str] = [
                name
                for name in bindings_map.keys()
                if name not in excluded and name not in not_inputs
            ]
        else:
            names = list(user_names)
            bad = [n for n in names if n in datetime_cols and n not in excluded]
            if bad:
                raise SensitivityError(
                    f"Datetime columns are not perturbable and cannot be "
                    f"sensitivity variables: {bad}. Drop them from variables=."
                )

        out: List[VariableBinding] = []
        for name in names:
            if name in excluded:
                continue

            binding = bindings_map.get(name)
            if binding is None:
                # Try matching as a baked column directly
                binding = self._fallback_baked_lookup(name)
                if binding is None:
                    available = sorted(bindings_map.keys())
                    raise UnresolvedVariableError(
                        f"Cannot resolve variable '{name}' to any raw or baked "
                        f"column. Resolvable raw names: {available[:20]}"
                        + (" ..." if len(available) > 20 else "")
                    )

            if exclude_deterministic and binding.is_deterministic:
                continue

            out.append(binding)

        return out

    def outcome_derived_columns(self) -> List[str]:
        """
        Baked columns, other than the outcome itself, whose values depend on
        the raw outcome column (``sales_lag_1`` from ``step_lag(["sales"])``).

        Found by baking the head of the recipe template twice, once with the
        outcome column(s) reversed and shifted, and listing the baked columns
        that change. Empty for a fit with no recipe, or a recipe that builds
        nothing from the outcome. Cached.
        """
        cached = getattr(self, "_outcome_derived_cache", None)
        if cached is not None:
            return cached

        derived: List[str] = []
        outcomes = self.outcome_names()
        template = getattr(self.fit.pre, "template", None) if self.has_recipe else None
        present = [c for c in outcomes if template is not None and c in template.columns]
        if present and len(template) > 1:
            base = template.head(self._PROBE_MAX_ROWS).copy()
            moved = base.copy()
            for col in present:
                values = base[col].to_numpy()[::-1].copy()
                if pd.api.types.is_numeric_dtype(base[col]):
                    values = values.astype(float) + 1.0 + np.arange(len(values))
                moved[col] = values
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    before = self.fit.pre.bake(base)
                    after = self.fit.pre.bake(moved)
            except Exception:  # pragma: no cover - defensive
                before = after = None
            if before is not None and after is not None:
                derived = [
                    c
                    for c in before.columns
                    if c not in outcomes
                    and (c not in after.columns or _values_differ(before[c], after[c]))
                ]

        self._outcome_derived_cache = derived
        return derived

    def _datetime_columns(self, data: Optional[pd.DataFrame]) -> set:
        """Datetime-typed columns of ``data`` for a fit with no recipe.

        With a recipe, ``_default_non_inputs`` applies the juiced-descendant
        rule instead, so this returns an empty set.
        """
        if data is None or self.has_recipe:
            return set()
        return {c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])}

    def _default_non_inputs(self, bindings_map: Dict[str, VariableBinding]) -> set:
        """
        Recipe-path names that are not model inputs and so are left out of
        the default variable list: the recipe outcome(s) and any column
        whose every baked descendant is datetime-typed (a date the model
        never sees as a number). Explicit ``variables=[...]`` still resolve.
        """
        if not self.has_recipe:
            return set()
        out: set = set()
        recipe_obj = getattr(self.fit.pre, "recipe", None)
        formula = getattr(recipe_obj, "formula", None)
        if isinstance(formula, str) and "~" in formula:
            lhs = formula.split("~")[0]
            out.update(t.strip() for t in lhs.split("+") if t.strip())
        try:
            juiced = self.fit.pre.juice()
        except Exception:  # pragma: no cover - defensive
            return out
        for name, binding in bindings_map.items():
            cols = [c for c in binding.baked_columns if c in juiced.columns]
            if cols and all(pd.api.types.is_datetime64_any_dtype(juiced[c]) for c in cols):
                out.add(name)
        return out

    # ------------------------------------------------------------------ #
    # Bake helpers                                                       #
    # ------------------------------------------------------------------ #

    def bake(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the workflow's preprocessing pipeline to a raw DataFrame.

        For formula workflows, this calls ``mold(formula, df)`` and merges
        predictors with outcomes. For recipe workflows, this calls
        ``PreparedRecipe.bake``.

        For plain ``ModelFit`` (no workflow wrapper), returns the input
        unchanged because there is no preprocessor to apply.
        """
        # ModelFit path: nothing to bake
        if not hasattr(self.fit, "pre"):
            return raw_df

        pre = self.fit.pre

        if isinstance(pre, str):
            from py_hardhat import mold

            molded = mold(pre, raw_df)
            result = molded.predictors.copy()
            if molded.outcomes is not None and not molded.outcomes.empty:
                for col in molded.outcomes.columns:
                    result[col] = molded.outcomes[col]
            return result

        try:
            from py_recipes.recipe import PreparedRecipe
        except ImportError:  # pragma: no cover - py_recipes is a hard dep
            PreparedRecipe = ()  # type: ignore

        if isinstance(pre, PreparedRecipe):
            return pre.bake(raw_df)

        raise TypeError(f"Unknown preprocessor type: {type(pre)!r}")

    def bake_with_history(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Bake ``raw_df`` after prepending the history buffer required by any
        lag/rolling steps. Returns only the rows corresponding to ``raw_df``
        (i.e. the buffer rows are dropped after baking).

        Raises
        ------
        MissingHistoryBufferError
            If history is required but no buffer is available, or the
            buffer has fewer rows than :meth:`required_history`.
        """
        history_needed = self.required_history()

        if history_needed == 0:
            return self.bake(raw_df)

        buffer = self.history_buffer
        if buffer is None:
            raise MissingHistoryBufferError(
                f"perturb='raw' on this workflow requires a history_buffer of "
                f"at least {history_needed} rows (lag/rolling steps detected). "
                f"Pass history_buffer=... or set fit._raw_training_data."
            )

        if len(buffer) < history_needed:
            raise MissingHistoryBufferError(
                f"history_buffer has {len(buffer)} rows but this workflow's "
                f"lag/rolling steps need at least {history_needed}."
            )

        # Use only the most recent rows of the buffer unless history is unbounded
        if has_unbounded_history(self.prepared_steps):
            # Run lengths, expanding statistics and unlimited forward fills
            # depend on every earlier row; a tail slice would change them.
            buffer_tail = buffer
        else:
            buffer_tail = buffer.tail(history_needed)

        # Align columns: the buffer must contain every column raw_df does,
        # in the same dtypes. Missing columns get filled with NaN.
        for col in raw_df.columns:
            if col not in buffer_tail.columns:
                buffer_tail = buffer_tail.assign(**{col: float("nan")})

        self._check_history_precedes(buffer_tail, raw_df)

        combined = pd.concat(
            [buffer_tail[raw_df.columns], raw_df],
            ignore_index=True,
        )
        baked = self.bake(combined)
        # Drop the history rows by label: a row-dropping step such as
        # step_naomit may already have removed some or all of the prepended
        # buffer rows, so a positional slice would discard evaluation rows.
        n_buffer = len(buffer_tail)
        if pd.api.types.is_integer_dtype(baked.index) and baked.index.isin(combined.index).all():
            return baked.loc[baked.index >= n_buffer].reset_index(drop=True)
        return baked.iloc[n_buffer:].reset_index(drop=True)

    def _check_history_precedes(self, buffer_tail: pd.DataFrame, raw_df: pd.DataFrame) -> None:
        """
        Warn (once per bridge) when the prepended history rows do not all
        precede the evaluation rows on the first datetime column they share.

        The history rows are placed in front of ``raw_df`` positionally, so
        lag / rolling features of the first evaluation rows are built from
        them. If they overlap or follow the evaluation rows in time (scoring
        the training rows themselves, or any rows that are not later than
        the stored training data), those features are computed from the
        wrong period. Frames with no shared datetime column are not checked.
        """
        if self._history_order_warned or len(buffer_tail) == 0 or len(raw_df) == 0:
            return
        date_col = next(
            (
                c
                for c in raw_df.columns
                if pd.api.types.is_datetime64_any_dtype(raw_df[c])
                and c in buffer_tail.columns
                and pd.api.types.is_datetime64_any_dtype(buffer_tail[c])
            ),
            None,
        )
        if date_col is None:
            return
        history_end = buffer_tail[date_col].max()
        eval_start = raw_df[date_col].min()
        if pd.isna(history_end) or pd.isna(eval_start):
            return
        try:
            out_of_order = bool(history_end >= eval_start)
        except TypeError:  # tz-aware against tz-naive: not comparable
            return
        if not out_of_order:
            return
        self._history_order_warned = True
        source = (
            "the history_buffer= passed"
            if self._explicit_history_buffer is not None
            else "the tail of the stored training data"
        )
        warnings.warn(
            f"perturb='raw': the {len(buffer_tail)} history rows prepended for "
            f"the lag/rolling steps ({source}) do not precede the evaluation "
            f"rows: history ends {history_end} on {date_col!r}, evaluation "
            f"starts {eval_start}. Lag and rolling features of the first "
            f"evaluation rows are therefore built from rows of the wrong "
            f"period. Pass history_buffer= with the rows that come immediately "
            f"before the evaluation rows, or evaluate on rows later than the "
            f"training data.",
            UserWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------------ #
    # Internals                                                          #
    # ------------------------------------------------------------------ #

    def _compute_bindings(self) -> Dict[str, VariableBinding]:
        """
        Walk the prepared recipe steps and build the user-name -> binding map.

        Algorithm:
        1. Initialise ``ancestry[col] = {col}`` for every raw column visible
           on the recipe template (or formula predictors).
        2. For each prepared step, inspect the class and produced columns,
           then update ancestry for the new columns.
        3. Invert ancestry to produce one binding per raw column.
        """
        if self._bindings is not None:
            return self._bindings

        ancestry: Dict[str, set] = {}
        deterministic: set = set()
        history_dependent: set = set()
        origin_step_map: Dict[str, set] = {}

        # 1. Seed ancestry from the recipe template / formula predictors.
        # The outcome is never a feature, so it is not seeded.
        outcomes = self.outcome_names()
        seed_cols = [c for c in self._seed_columns() if c not in outcomes]
        factor_cols = {} if self.has_recipe else self._formula_factor_columns(seed_cols)
        if factor_cols:
            # Formula path: ``g[T.b]``, ``g[T.c]`` roll up to the factor ``g``.
            encoded = {c for cols in factor_cols.values() for c in cols}
            seed_cols = [c for c in seed_cols if c not in encoded]
            for factor in factor_cols:
                if factor not in seed_cols:
                    seed_cols.append(factor)
        for col in seed_cols:
            if col in factor_cols:
                for enc in factor_cols[col]:
                    ancestry[enc] = {col}
                origin_step_map[col] = set()
                continue
            ancestry[col] = {col}
            origin_step_map[col] = set()

        # 2. Walk the steps. Alongside the class-specific name rules, each
        # step is baked on a sample of the template so that one-to-many
        # steps the rules do not cover (step_dummy, step_interact, encoders,
        # ...) get their output columns mapped to the inputs they read.
        frame = self._probe_frame()
        for step in self.prepared_steps:
            cls_name = type(step).__name__
            before = frame
            after = self._bake_step(step, before) if before is not None else None
            handled = self._update_ancestry_for_step(
                step,
                cls_name,
                ancestry,
                deterministic,
                history_dependent,
                origin_step_map,
            )
            if not handled and before is not None and after is not None:
                self._probe_step_ancestry(
                    step, cls_name, before, after, ancestry, origin_step_map, outcomes
                )
                if is_history_step(cls_name):
                    self._mark_history_outputs(step, before, after, history_dependent)
            frame = after

        # 3. Build bindings keyed on raw column name
        bindings: Dict[str, VariableBinding] = {}
        for raw_col in seed_cols:
            descendants = sorted(col for col, ancestors in ancestry.items() if raw_col in ancestors)

            # Filter to columns that actually exist after baking
            if self.has_recipe:
                final_cols = self._all_baked_column_names()
                descendants = [c for c in descendants if c in final_cols]

            if not descendants:
                # Column was removed by the recipe entirely (e.g. step_rm)
                continue

            is_det = all(d in deterministic for d in descendants)
            req_hist = any(d in history_dependent for d in descendants)
            origin = sorted(origin_step_map.get(raw_col, set()))

            bindings[raw_col] = VariableBinding(
                name=raw_col,
                baked_columns=tuple(descendants),
                primary_column=raw_col,
                is_deterministic=is_det,
                requires_history=req_hist,
                origin_steps=tuple(origin),
            )

        self._bindings = bindings
        return bindings

    def _formula_factor_columns(self, predictors: Sequence[str]) -> Dict[str, List[str]]:
        """
        ``{factor: [encoded columns]}`` for a formula fit, read from the
        hardhat blueprint's ``factor_levels``. Encoded columns look like
        ``g[T.b]``; only those present among ``predictors`` are returned.
        """
        model_fit = getattr(self.fit, "fit", self.fit)
        blueprint = getattr(model_fit, "blueprint", None)
        levels = getattr(blueprint, "factor_levels", None)
        if not levels:
            return {}
        out: Dict[str, List[str]] = {}
        for factor in levels:
            cols = [c for c in predictors if c.startswith(f"{factor}[")]
            if cols:
                out[factor] = cols
        return out

    def _seed_columns(self) -> List[str]:
        """Return the list of raw columns the recipe / formula starts from."""
        if self.has_recipe:
            pre = self.fit.pre
            template = getattr(pre, "template", None)
            if template is not None:
                return [c for c in template.columns]
            recipe = getattr(pre, "recipe", None)
            if recipe is not None and getattr(recipe, "template", None) is not None:
                return [c for c in recipe.template.columns]
            return []

        # Formula path: read predictors from the blueprint
        model_fit = getattr(self.fit, "fit", self.fit)
        blueprint = getattr(model_fit, "blueprint", None)
        if blueprint is None:
            return []

        # Raw-path TS engines (arima_reg, prophet_reg, etc.) store their
        # blueprint as a plain dict with 'exog_vars' / 'date_col' /
        # 'outcome_name' keys rather than a Blueprint dataclass. Detect
        # that shape first so sensitivity resolves against the exogenous
        # regressors the engine was fit on.
        if isinstance(blueprint, dict):
            # Raw-path survival engine (lifelines): the covariates are the
            # model's predictors; there is no date column or exog_vars key.
            if blueprint.get("event_col"):
                return list(blueprint.get("predictors") or [])
            exog = blueprint.get("exog_vars") or []
            date_col = blueprint.get("date_col")
            cols: List[str] = []
            if date_col:
                cols.append(date_col)
            cols.extend(c for c in exog if c not in cols)
            return cols

        # Blueprint.roles is a mapping like {'outcome': ('y',),
        # 'predictor': ('Intercept', 'x1', 'x2', ...)}. We strip 'Intercept'
        # because it is not a user-controllable variable.
        roles = getattr(blueprint, "roles", None)
        if roles is not None:
            predictors = roles.get("predictor")
            if predictors is not None:
                return [c for c in predictors if c != "Intercept"]

        # Fall back to ptypes (which is a flat name->dtype mapping in
        # py_hardhat blueprints, not a nested {'predictors': ...} dict).
        ptypes = getattr(blueprint, "ptypes", None)
        if ptypes is not None:
            outcome_names: set = set()
            if roles is not None and roles.get("outcome") is not None:
                outcome_names = set(roles.get("outcome"))
            return [c for c in ptypes.keys() if c != "Intercept" and c not in outcome_names]

        return []

    def _all_baked_column_names(self) -> List[str]:
        """
        Return the set of column names produced after baking the prepared
        recipe on its own template. Cached.
        """
        if self._all_baked_columns is not None:
            return self._all_baked_columns

        if not self.has_recipe:
            self._all_baked_columns = self._seed_columns()
            return self._all_baked_columns

        try:
            baked = self.fit.pre.juice()
            self._all_baked_columns = list(baked.columns)
        except Exception as exc:  # pragma: no cover - defensive
            warnings.warn(
                f"Failed to compute baked column list from recipe template: {exc}. "
                "Variable resolution may be incomplete."
            )
            self._all_baked_columns = self._seed_columns()

        return self._all_baked_columns

    def _update_ancestry_for_step(
        self,
        step: Any,
        cls_name: str,
        ancestry: Dict[str, set],
        deterministic: set,
        history_dependent: set,
        origin_step_map: Dict[str, set],
    ) -> bool:
        """
        Mutate ``ancestry`` / ``deterministic`` / ``history_dependent`` /
        ``origin_step_map`` in place for the columns introduced by ``step``.

        This dispatches by class name so it works without importing every
        step class (some are gated by optional dependencies).
        """
        is_det = cls_name in DETERMINISTIC_STEP_CLASSES
        is_hist = is_history_step(cls_name)

        # ---- Lag step ------------------------------------------------- #
        if cls_name == "PreparedStepLag":
            cols = getattr(step, "columns", []) or []
            lags = getattr(step, "lags", []) or []
            for col in cols:
                parents = ancestry.get(col, {col})
                for lag in lags:
                    new_col = f"{col}_lag_{lag}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Rolling step --------------------------------------------- #
        if cls_name == "PreparedStepRolling":
            cols = getattr(step, "columns", []) or []
            windows = getattr(step, "windows", []) or []
            stats = getattr(step, "stats", []) or []
            for col in cols:
                parents = ancestry.get(col, {col})
                for window in windows:
                    for stat in stats:
                        new_col = f"{col}_rolling_{window}_{stat}"
                        ancestry[new_col] = set(parents)
                        history_dependent.add(new_col)
                        self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Diff step ------------------------------------------------ #
        if cls_name == "PreparedStepDiff":
            cols = getattr(step, "columns", []) or []
            lag = int(getattr(step, "lag", 1) or 1)
            differences = int(getattr(step, "differences", 1) or 1)
            for col in cols:
                parents = ancestry.get(col, {col})
                if differences == 1:
                    new_col = f"{col}_diff_lag_{lag}"
                else:
                    new_col = f"{col}_diff_lag_{lag}_order_{differences}"
                ancestry[new_col] = set(parents)
                history_dependent.add(new_col)
                self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- PctChange step ------------------------------------------- #
        if cls_name == "PreparedStepPctChange":
            cols = getattr(step, "columns", []) or []
            periods = getattr(step, "periods", None) or [1]
            if isinstance(periods, int):
                periods = [periods]
            for col in cols:
                parents = ancestry.get(col, {col})
                for p in periods:
                    new_col = f"{col}_pct_change_{p}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- LagAuto step --------------------------------------------- #
        if cls_name == "PreparedStepLagAuto":
            selected = getattr(step, "selected_lags", {}) or {}
            for col, lags in selected.items():
                parents = ancestry.get(col, {col})
                for lag in lags:
                    new_col = f"{col}_lag_{lag}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Lead step ------------------------------------------------ #
        if cls_name == "PreparedStepLead":
            cols = getattr(step, "columns", []) or []
            leads = getattr(step, "leads", []) or []
            prefix = getattr(step, "prefix", "") or ""
            for col in cols:
                parents = ancestry.get(col, {col})
                for lead in leads:
                    new_col = f"{prefix}{col}_lead_{lead}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Ewm step ------------------------------------------------- #
        if cls_name == "PreparedStepEwm":
            cols = getattr(step, "columns", []) or []
            stats = getattr(step, "statistics", []) or []
            span = getattr(step, "span", None)
            prefix = getattr(step, "prefix", "") or ""
            for col in cols:
                parents = ancestry.get(col, {col})
                for stat in stats:
                    new_col = f"{prefix}{col}_{stat}_{span}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Expanding step ------------------------------------------- #
        if cls_name == "PreparedStepExpanding":
            cols = getattr(step, "columns", []) or []
            stats = getattr(step, "statistics", []) or []
            prefix = getattr(step, "prefix", "") or ""
            for col in cols:
                parents = ancestry.get(col, {col})
                for stat in stats:
                    new_col = f"{prefix}{col}_{stat}"
                    ancestry[new_col] = set(parents)
                    history_dependent.add(new_col)
                    self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Date step (deterministic) -------------------------------- #
        if cls_name == "PreparedStepDate":
            source_col = getattr(step, "column", None)
            features = getattr(step, "features", []) or []
            if source_col is None:
                return True
            parents = ancestry.get(source_col, {source_col})
            for feature in features:
                new_col = f"{source_col}_{feature}"
                ancestry[new_col] = set(parents)
                deterministic.add(new_col)
                self._record_origin(origin_step_map, parents, cls_name)
            return True

        # ---- Generic deterministic fallthrough ------------------------ #
        if is_det:
            # Known-class fallthrough whose output column names we don't
            # try to enumerate exhaustively. The actual column-name
            # discovery happens later via _all_baked_column_names() diffing.
            return True

        # ---- Unknown step --------------------------------------------- #
        # We don't know what columns this step produced. Leave ancestry
        # alone here; ``_probe_step_ancestry`` maps its outputs from the
        # baked sample instead.
        return False

    # ------------------------------------------------------------------ #
    # Outcome / derived-column mapping                                   #
    # ------------------------------------------------------------------ #

    def outcome_names(self) -> set:
        """
        Names of the outcome column(s) of this fit.

        Read from, in order: the prepped recipe (formula, ``outcome`` role,
        pinned outcome), the workflow formula, a string preprocessor, and
        the hardhat blueprint roles. The outcome is never a feature.
        """
        cached = getattr(self, "_outcome_cache", None)
        if cached is not None:
            return cached

        names: set = set()

        def _lhs(formula: Any) -> None:
            if isinstance(formula, str) and "~" in formula:
                lhs = formula.split("~")[0].strip()
                for part in lhs.split("+"):
                    part = part.strip()
                    if part:
                        names.add(part)

        pre = getattr(self.fit, "pre", None)
        recipe = getattr(pre, "recipe", None)
        if recipe is not None:
            _lhs(getattr(recipe, "formula", None))
            roles = getattr(recipe, "roles", None)
            if isinstance(roles, dict):
                role_outcome = roles.get("outcome")
                if isinstance(role_outcome, str):
                    names.add(role_outcome)
                elif isinstance(role_outcome, (list, tuple)):
                    names.update(str(c) for c in role_outcome)
            pinned = getattr(recipe, "_pinned_outcome", None)
            if isinstance(pinned, str):
                names.add(pinned)
        _lhs(getattr(self.fit, "formula", None))
        _lhs(pre)

        model_fit = getattr(self.fit, "fit", self.fit)
        blueprint = getattr(model_fit, "blueprint", None)
        if isinstance(blueprint, dict):
            outcome = blueprint.get("outcome_name")
            if isinstance(outcome, str):
                names.add(outcome)
        elif blueprint is not None:
            roles = getattr(blueprint, "roles", None)
            if roles is not None and roles.get("outcome") is not None:
                names.update(roles.get("outcome"))

        self._outcome_cache = names
        return names

    def constructed_columns(self) -> List[str]:
        """Design columns that are rebuilt from other inputs.

        A formula interaction (``x1:x2``), an ``I()`` term, or a recipe
        column with more than one parent. Dummy columns of a single factor
        are not included. The raw frame does not contain these names, so a
        baked edit of one parent leaves them at the observed values.
        """
        cached = getattr(self, "_constructed_cache", None)
        if isinstance(cached, list):
            return [str(name) for name in cached]

        raw = self.history_buffer
        raw_names = (
            set(map(str, raw.columns)) if raw is not None and hasattr(raw, "columns") else set()
        )
        seeds = {str(column) for column in self._seed_columns()}
        intercepts = {"Intercept", "const", "intercept"}
        parents = self.derived_parent_map()

        model_fit = getattr(self.fit, "fit", self.fit)
        fit_data = getattr(model_fit, "fit_data", None) or {}
        trained = fit_data.get("X_train")
        if trained is not None and hasattr(trained, "columns"):
            names = [str(column) for column in trained.columns]
        else:
            names = list(parents.keys())

        found: List[str] = []
        for name in names:
            if name in intercepts or name in raw_names:
                continue
            owning = parents.get(name, ())
            if len(owning) > 1 or (name.startswith("I(") and name.endswith(")")):
                found.append(name)
                continue
            if ":" not in name:
                continue
            parts = [part.strip() for part in name.split(":") if part.strip()]
            if len(parts) >= 2 and all(part in seeds or part in raw_names for part in parts):
                found.append(name)

        seen: List[str] = []
        for name in found:
            if name not in seen:
                seen.append(name)
        self._constructed_cache = seen
        return seen

    def has_constructed_columns(self) -> bool:
        """True when :meth:`constructed_columns` is non-empty."""
        return bool(self.constructed_columns())

    def derived_parent_map(self) -> Dict[str, Tuple[str, ...]]:
        """
        Map each baked (derived) column to the original predictor(s) it
        descends from.

        Built from the prepped recipe's step-by-step ancestry walk, so a
        ``step_dummy`` column ``g_b`` maps to ``("g",)`` and an interaction
        column maps to both of its inputs. The outcome is never a key.
        """
        mapping: Dict[str, set] = {}
        for binding in self._compute_bindings().values():
            for col in binding.baked_columns:
                mapping.setdefault(col, set()).add(binding.name)
        return {col: tuple(sorted(parents)) for col, parents in mapping.items()}

    _PROBE_MAX_ROWS = 2000
    _PROBE_MAX_CANDIDATES = 200

    def _probe_frame(self) -> Optional[pd.DataFrame]:
        """Sample of the recipe template used to trace step outputs."""
        if not self.has_recipe:
            return None
        template = getattr(self.fit.pre, "template", None)
        if template is None or len(template) == 0:
            return None
        if len(template) > self._PROBE_MAX_ROWS:
            template = template.sample(n=self._PROBE_MAX_ROWS, random_state=0)
        return template.copy()

    def _bake_step(self, step: Any, frame: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Bake one prepared step the way ``PreparedRecipe.bake`` does."""
        try:
            data = frame.copy()
            recipe = getattr(self.fit.pre, "recipe", None)
            if recipe is not None and hasattr(recipe, "_attach_outcome_context"):
                recipe._attach_outcome_context(data)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return step.bake(data)
        except Exception:
            return None

    @staticmethod
    def _mark_history_outputs(
        step: Any,
        before: pd.DataFrame,
        after: pd.DataFrame,
        history_dependent: set,
    ) -> None:
        """
        Flag the columns a registry history step produced as history-dependent:
        the columns it added, or, for an in-place step that added none, the
        columns it declares (``step_impute_locf``, ``step_hampel`` with
        ``strategy='impute'``).
        """
        added = [c for c in after.columns if c not in set(before.columns)]
        if added:
            history_dependent.update(added)
            return
        declared = getattr(step, "columns", None)
        if isinstance(declared, (list, tuple)):
            history_dependent.update(
                c for c in declared if isinstance(c, str) and c in after.columns
            )

    def _probe_step_ancestry(
        self,
        step: Any,
        cls_name: str,
        before: pd.DataFrame,
        after: pd.DataFrame,
        ancestry: Dict[str, set],
        origin_step_map: Dict[str, set],
        outcomes: set,
    ) -> None:
        """
        Attribute the columns a step adds to the input columns it reads.

        Each candidate input is shifted by one row and the step is re-baked;
        an added column whose values change depends on that input. Name
        prefixes are used only when the shift test cannot decide (constant
        candidate, step that changes the row count).
        """
        before_cols = list(before.columns)
        added = [c for c in after.columns if c not in set(before_cols)]
        if not added:
            return
        removed = [c for c in before_cols if c not in set(after.columns)]

        declared = getattr(step, "columns", None)
        candidates: List[str] = []
        if isinstance(declared, (list, tuple)):
            candidates = [c for c in declared if isinstance(c, str) and c in before.columns]
        for col in removed:
            if col not in candidates:
                candidates.append(col)
        if not candidates:
            candidates = [c for c in before_cols if c not in outcomes]
        candidates = [c for c in candidates if c not in outcomes]
        if not candidates or len(candidates) > self._PROBE_MAX_CANDIDATES:
            return

        parents_of: Dict[str, set] = {col: set() for col in added}
        if len(candidates) == 1:
            for col in added:
                parents_of[col].add(candidates[0])
        else:
            same_rows = len(after) == len(before)
            for cand in candidates:
                detected = False
                values = before[cand].to_numpy()
                if same_rows and len(values) > 1:
                    shifted = before.copy()
                    shifted[cand] = np.roll(values, 1)
                    rebaked = self._bake_step(step, shifted)
                    if rebaked is not None and len(rebaked) == len(after):
                        for col in added:
                            if col not in rebaked.columns:
                                continue
                            if _values_differ(after[col], rebaked[col]):
                                parents_of[col].add(cand)
                                detected = True
                if not detected:
                    for col in added:
                        if col.startswith(f"{cand}_") and not parents_of[col]:
                            parents_of[col].add(cand)

        for col, parents in parents_of.items():
            if not parents:
                continue
            lineage: set = set()
            for parent in parents:
                lineage |= ancestry.get(parent, {parent})
            ancestry[col] = lineage
            self._record_origin(origin_step_map, lineage, cls_name)

    @staticmethod
    def _record_origin(
        origin_step_map: Dict[str, set],
        parents: set,
        cls_name: str,
    ) -> None:
        for parent in parents:
            origin_step_map.setdefault(parent, set()).add(cls_name)

    def _fallback_baked_lookup(self, name: str) -> Optional[VariableBinding]:
        """If ``name`` is itself a baked column, return a singleton binding."""
        baked_cols = self._all_baked_column_names()
        if name not in baked_cols:
            return None
        return VariableBinding(
            name=name,
            baked_columns=(name,),
            primary_column=name,
            is_deterministic=False,
            requires_history=False,
            origin_steps=(),
        )


def _values_differ(a: pd.Series, b: pd.Series) -> bool:
    """True if two aligned columns differ anywhere (NaN-aware)."""
    left = a.to_numpy()
    right = b.to_numpy()
    if left.shape != right.shape:
        return True
    try:
        left_f = left.astype(float)
        right_f = right.astype(float)
        both_nan = np.isnan(left_f) & np.isnan(right_f)
        return bool(np.any(~both_nan & ~np.isclose(left_f, right_f, equal_nan=True)))
    except (TypeError, ValueError):
        return bool(
            np.any(
                pd.Series(left).astype(str).to_numpy() != pd.Series(right).astype(str).to_numpy()
            )
        )
