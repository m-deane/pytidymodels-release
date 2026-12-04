"""
Core Recipe and PreparedRecipe classes for feature engineering

Recipes specify a sequence of preprocessing steps to be applied to data.
They are fitted on training data (prep) and then applied to new data (bake).
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import List, Dict, Any, Optional, Protocol, Union, Callable, Tuple
import pandas as pd
import numpy as np

from py_recipes.errors import MissingOutcomeError
from py_recipes.fold_context import FoldContext, VintageContext
from py_recipes.front_door import RecipeStepFrontDoor


def _get_datetime_columns(data: pd.DataFrame) -> List[str]:
    """
    Get list of datetime columns in dataframe.

    Used internally to exclude datetime columns from normalization/scaling
    operations, as these should be handled by specialized time feature
    extraction steps instead.

    Args:
        data: DataFrame to check for datetime columns

    Returns:
        List of column names with datetime dtype
    """
    return [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]


# Names Workflow.fit treats as the outcome when a recipe has no formula.
# Stamped onto the frame so steps such as step_pca exclude them.
_CONVENTIONAL_OUTCOME_NAMES = ("y", "target", "outcome")


class RecipeStep(Protocol):
    """
    Protocol for recipe steps.

    All recipe steps must implement prep() and return a PreparedStep.
    """

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStep":
        """
        Fit the step to training data.

        Args:
            data: Training data
            training: Whether this is training data (vs application)

        Returns:
            PreparedStep ready to bake new data
        """
        ...


class PreparedStep(Protocol):
    """
    Protocol for fitted recipe steps.

    All prepared steps must implement bake() to transform data.
    """

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted transformation to new data.

        Args:
            data: Data to transform

        Returns:
            Transformed DataFrame
        """
        ...


@dataclass
class StepDescription:
    """
    Static, no-data description of one recipe step's declared inputs/outputs.

    Built entirely from the step's own selector + params (an unprepared
    ``RecipeStep`` object) -- this NEVER runs ``prep()``/``bake()`` against
    real data. When a step's column list can only be resolved against actual
    data (e.g. ``columns=None`` or an explicit runtime selector such as
    ``all_numeric_predictors()``), the corresponding ``*_columns`` field is
    ``None`` and ``*_columns_determined`` is ``False`` -- the matching
    ``*_columns_note`` explains why. Use ``Recipe.preview()`` when you need
    the real, data-resolved answer.

    Attributes:
        index: Position of this step in ``Recipe.steps``.
        step_type: The step's class name (e.g. ``"StepLag"``).
        params: All dataclass fields on the step except ``columns``.
        input_columns: Resolved required input columns, or ``None`` if not
            statically determinable.
        input_columns_determined: Whether ``input_columns`` could be resolved
            without data.
        input_columns_note: Explanation when ``input_columns_determined`` is
            ``False`` (or an informational note even when ``True``).
        output_columns: Statically-predicted produced/affected columns, or
            ``None`` if not statically determinable.
        output_columns_determined: Whether ``output_columns`` could be
            resolved without data.
        output_columns_note: Explanation when ``output_columns_determined``
            is ``False`` (or an informational note even when ``True`` -- e.g.
            flagging that a step drops its source columns from the output).
    """

    index: int
    step_type: str
    params: Dict[str, Any]
    input_columns: Optional[List[str]]
    input_columns_determined: bool
    input_columns_note: Optional[str]
    output_columns: Optional[List[str]]
    output_columns_determined: bool
    output_columns_note: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict rendering, e.g. for JSON serialization."""
        return {
            "index": self.index,
            "step_type": self.step_type,
            "params": self.params,
            "input_columns": self.input_columns,
            "input_columns_determined": self.input_columns_determined,
            "input_columns_note": self.input_columns_note,
            "output_columns": self.output_columns,
            "output_columns_determined": self.output_columns_determined,
            "output_columns_note": self.output_columns_note,
        }


@dataclass
class RecipePreview:
    """
    Before/after diff produced by ``Recipe.preview()``.

    Unlike ``StepDescription``, this DOES run a real ``prep()``+``bake()`` --
    against only the first ``n`` rows of the supplied data, per the "preview"
    contract (fast, small-sample dry run).

    Attributes:
        n_rows: Number of rows the preview ran against.
        columns_before: Columns present before the recipe ran.
        columns_after: Columns present after the recipe ran.
        columns_added: Columns present after but not before.
        columns_removed: Columns present before but not after.
        missingness_pct_before: Per-column % missing before the recipe ran.
        missingness_pct_after: Per-column % missing after the recipe ran.
        missingness_introduced_pct: Per-column (after - before) missingness
            percentage-point delta for columns present after baking; positive
            means the recipe introduced NaNs, negative means it filled some in.
        before: The raw sampled input (``data.head(n)``).
        after: The baked sample.
    """

    n_rows: int
    columns_before: List[str]
    columns_after: List[str]
    columns_added: List[str]
    columns_removed: List[str]
    missingness_pct_before: Dict[str, float]
    missingness_pct_after: Dict[str, float]
    missingness_introduced_pct: Dict[str, float]
    before: pd.DataFrame
    after: pd.DataFrame

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict rendering (excludes the ``before``/``after`` DataFrames)."""
        return {
            "n_rows": self.n_rows,
            "columns_before": self.columns_before,
            "columns_after": self.columns_after,
            "columns_added": self.columns_added,
            "columns_removed": self.columns_removed,
            "missingness_pct_before": self.missingness_pct_before,
            "missingness_pct_after": self.missingness_pct_after,
            "missingness_introduced_pct": self.missingness_introduced_pct,
        }


@dataclass
class StepTrace:
    """
    One snapshot in a ``Recipe.trace_pipeline()`` run.

    ``index=-1`` / ``step_type="__input__"`` denotes the pre-pipeline
    baseline snapshot (before any step ran); every other entry is captured
    immediately after the corresponding ``Recipe.steps[index]`` finished
    baking, so consecutive entries show the CUMULATIVE effect of the
    pipeline so far -- not just the final output.

    Attributes:
        index: Step position (``-1`` for the input baseline).
        step_type: The step's class name, or ``"__input__"`` for the baseline.
        n_rows: Row count at this point in the pipeline.
        n_columns: Column count at this point in the pipeline.
        columns: All columns present at this point.
        columns_added: Columns added by this step (empty for the baseline).
        columns_removed: Columns removed by this step (empty for the baseline).
        missingness_pct: Overall (mean-of-columns) % missing at this point.
        per_column_missingness_pct: Per-column % missing at this point.
    """

    index: int
    step_type: str
    n_rows: int
    n_columns: int
    columns: List[str]
    columns_added: List[str]
    columns_removed: List[str]
    missingness_pct: float
    per_column_missingness_pct: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict rendering, e.g. for JSON serialization."""
        return {
            "index": self.index,
            "step_type": self.step_type,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": self.columns,
            "columns_added": self.columns_added,
            "columns_removed": self.columns_removed,
            "missingness_pct": self.missingness_pct,
            "per_column_missingness_pct": self.per_column_missingness_pct,
        }


def _inplace_or_suffix_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Shared namer for value-changing transforms that default to non-overwrite
    (``step_log``/``step_sqrt``/``step_boxcox``/``step_yeojohnson``/``step_inverse``,
    the 2026-06-24 policy): ``inplace=True`` keeps the original names, otherwise
    each column gets ``suffix`` appended.
    """
    if getattr(step, "inplace", False):
        return list(cols)
    suffix = getattr(step, "suffix", "")
    return [f"{c}{suffix}" for c in cols]


def _same_columns(step: Any, cols: List[str]) -> List[str]:
    """Namer for steps that rescale/transform columns in place (no new columns)."""
    return list(cols)


def _date_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Mirrors StepDate.bake(): one ``{column}_{feature}`` per requested feature."""
    col = cols[0]
    return [f"{col}_{feature}" for feature in step.features]


def _harmonic_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Mirrors StepHarmonic.bake(): sin/cos pair per harmonic 1..frequency."""
    col = cols[0]
    names: List[str] = []
    for k in range(1, step.frequency + 1):
        names.append(f"{col}_sin_{k}")
        names.append(f"{col}_cos_{k}")
    return names


def _cyclic_encode_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Mirrors StepCyclicEncode.bake(): sin/cos (+ optional raw) per feature."""
    col = cols[0]
    names: List[str] = []
    for feature in step.features:
        names.append(f"{col}_{feature}_sin")
        names.append(f"{col}_{feature}_cos")
        if step.include_original:
            names.append(f"{col}_{feature}")
    return names


def _bs_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Mirrors StepBs.prep(): basis count is derived from df/degree/knots
    params alone -- only the fitted knot *positions* need data, not the
    feature *count* or *names*."""
    col = cols[0]
    if step.df is not None:
        n_knots = step.df - step.degree - 1
    elif step.knots is not None:
        n_knots = step.knots
    else:
        n_knots = 5
    n_knots = max(0, n_knots)
    n_features = n_knots + step.degree + 1
    return [f"{col}_bs_{i + 1}" for i in range(n_features)]


def _ns_output_columns(step: Any, cols: List[str]) -> List[str]:
    """Mirrors StepNs.prep(): basis count is derived from df/knots params
    alone -- only the fitted knot *positions* need data, not the feature
    *count* or *names*."""
    col = cols[0]
    if step.df is not None:
        n_knots = step.df - 1
    elif step.knots is not None:
        n_knots = step.knots
    else:
        n_knots = 4
    n_knots = max(0, n_knots)
    n_features = n_knots + 1
    return [f"{col}_ns_{i + 1}" for i in range(n_features)]


def _cumcount_sign_output_columns(step: Any, cols: List[str]) -> Tuple[List[str], Optional[str]]:
    """Namer for ``StepCumcountSign``.

    The produced run-length columns are always ``f"{c}{suffix}"``, but when
    ``keep_original=False`` the source columns are dropped from the output
    entirely (see ``PreparedStepCumcountSign.bake()``) -- a fact the flat
    ``output_columns`` list can't express on its own, so it's surfaced via an
    informational note (determination stays ``True``: whether columns are
    dropped is a declared param, not something discovered from data).
    """
    produced = [f"{c}{step.suffix}" for c in cols]
    if getattr(step, "keep_original", True):
        return produced, None
    return produced, (
        f"keep_original=False: source column(s) {cols} are dropped from the "
        f"output by this step -- they will NOT appear alongside the "
        f"newly created run-length column(s) listed in output_columns."
    )


# Per-step-type static output-column namers, mirroring each step's bake()
# naming logic exactly. Only steps whose produced-column names are fully
# determined by (resolved input columns + declared params) -- i.e. don't
# depend on VALUES observed in the data, like StepDummy's discovered
# categories or StepPca's fitted component count -- are registered here.
# Anything absent from this dict is an honest "not statically determinable"
# in describe_step() rather than a guess; Recipe.preview() gives the real
# answer for those.
_ColumnBuilderResult = Union[List[str], Tuple[List[str], Optional[str]]]
_OUTPUT_COLUMN_BUILDERS: Dict[str, Callable[[Any, List[str]], _ColumnBuilderResult]] = {
    "StepLag": lambda step, cols: [f"{c}_lag_{lag}" for c in cols for lag in step.lags],
    "StepLead": lambda step, cols: [
        f"{step.prefix}{c}_lead_{lead}" for c in cols for lead in step.leads
    ],
    "StepDiff": lambda step, cols: [
        (
            f"{c}_diff_lag_{step.lag}"
            if step.differences == 1
            else f"{c}_diff_lag_{step.lag}_order_{step.differences}"
        )
        for c in cols
    ],
    "StepPctChange": lambda step, cols: [f"{c}_pct_change_{step.periods}" for c in cols],
    "StepRolling": lambda step, cols: [
        f"{c}_rolling_{w}_{s}"
        for c in cols
        for w in getattr(step, "windows", None)
        or (step.window if isinstance(step.window, (list, tuple)) else [step.window])
        for s in step.stats
    ],
    "StepEwm": lambda step, cols: [
        f"{step.prefix}{c}_{s}_{step.span}" for c in cols for s in step.statistics
    ],
    "StepExpanding": lambda step, cols: [
        f"{step.prefix}{c}_{s}" for c in cols for s in step.statistics
    ],
    "StepLog": _inplace_or_suffix_output_columns,
    "StepSqrt": _inplace_or_suffix_output_columns,
    "StepBoxCox": _inplace_or_suffix_output_columns,
    "StepYeoJohnson": _inplace_or_suffix_output_columns,
    "StepInverse": _inplace_or_suffix_output_columns,
    "StepNormalize": _same_columns,
    "StepCenter": _same_columns,
    "StepScale": _same_columns,
    "StepRange": _same_columns,
    "StepCumcountSign": _cumcount_sign_output_columns,
    "StepHampel": lambda step, cols: (
        [f"{c}{step.suffix}" for c in cols] if step.strategy == "flag" else list(cols)
    ),
    "StepDate": _date_output_columns,
    "StepHarmonic": _harmonic_output_columns,
    "StepCyclicEncode": _cyclic_encode_output_columns,
    "StepBs": _bs_output_columns,
    "StepNs": _ns_output_columns,
}


def _declared_outcome_names(step: Any) -> List[str]:
    """Outcome column names a step declares, on itself or one level down.

    Wrapper steps (``StepSelectGeneticRL``) keep the name on an inner step
    (``ga_step.outcome``) or in a config dict (``ga_config["outcome"]``).
    """
    names: List[str] = []
    own = getattr(step, "outcome", None)
    if isinstance(own, str):
        names.append(own)
    attrs = getattr(step, "__dict__", {})
    for value in attrs.values():
        if isinstance(value, dict):
            inner = value.get("outcome")
        else:
            inner = getattr(value, "outcome", None) if hasattr(value, "__dict__") else None
        if isinstance(inner, str):
            names.append(inner)
    return names


# step_* methods are inherited from RecipeStepFrontDoor. Their names and
# signatures live in py_recipes/front_door and are unchanged.
@dataclass
class Recipe(RecipeStepFrontDoor):
    """
    Feature engineering specification.

    A Recipe is a specification of preprocessing steps that can be:
    1. Fitted to training data via prep()
    2. Applied to new data via PreparedRecipe.bake()

    Recipes ensure consistent preprocessing between training and test data,
    preventing data leakage.

    Attributes:
        steps: List of RecipeStep objects to apply
        template: Optional template DataFrame for role inference
        roles: Dictionary mapping role names to column lists

    Examples:
        >>> # Create recipe
        >>> rec = (
        ...     Recipe()
        ...     .step_normalize(["feature1", "feature2"])
        ...     .step_dummy(["category"])
        ... )
        >>>
        >>> # Fit to training data
        >>> rec_fit = rec.prep(train_data)
        >>>
        >>> # Apply to test data
        >>> test_transformed = rec_fit.bake(test_data)
    """

    steps: List[Any] = field(default_factory=list)
    template: Optional[pd.DataFrame] = None
    roles: Dict[str, List[str]] = field(default_factory=dict)
    formula: Optional[str] = None

    def __post_init__(self):
        """Handle incorrect initialization patterns gracefully.

        Detects when a DataFrame is passed as the first positional argument
        (which goes to 'steps') and corrects it by moving to 'template'.
        Also handles when formula is passed as second positional argument
        (which goes to 'template').
        """
        # Case: Recipe(dataframe) - DataFrame incorrectly assigned to steps
        if isinstance(self.steps, pd.DataFrame):
            if self.template is None:
                self.template = self.steps
                self.steps = []
            elif isinstance(self.template, str):
                # Case: Recipe(dataframe, formula) - swap them
                self.formula = self.template
                self.template = self.steps
                self.steps = []
            else:
                # template is also a DataFrame, keep steps as template
                self.template = self.steps
                self.steps = []

        # Case: Recipe(formula, dataframe) - string assigned to steps
        if isinstance(self.steps, str):
            formula_str = self.steps
            self.steps = []
            if self.formula is None:
                self.formula = formula_str

        # Ensure steps is always a list
        if not isinstance(self.steps, list):
            self.steps = []

        # Ensure roles is always a dict
        if not isinstance(self.roles, dict):
            self.roles = {}

    def _extract_outcome_from_formula(self) -> Optional[str]:
        """
        Extract outcome variable name from formula.

        Parses formulas like 'y ~ x1 + x2' and returns 'y'.
        Returns None if no formula is set or format is invalid.

        Returns:
            Outcome column name or None
        """
        if not self.formula or "~" not in self.formula:
            return None
        # Split on ~ and get left side (outcome)
        outcome = self.formula.split("~")[0].strip()
        # Handle case where outcome might have spaces or extra chars
        if outcome:
            return outcome
        return None

    def _resolve_outcome_name(self, data: pd.DataFrame) -> Optional[str]:
        """Name of the outcome column when this recipe can see it.

        Order: formula, role, attribute already on the frame, a name pinned by
        an earlier prep, then the conventional names ``y`` / ``target`` /
        ``outcome`` -- only when the recipe declares no outcome of its own,
        exactly one of them is a column and no role marks it a predictor
        (otherwise ``None``, so supervised steps raise). The first numeric
        column is intentionally not guessed here; the workflow stamps that
        choice before prep.
        """
        columns = getattr(data, "columns", ())
        formula_outcome = self._extract_outcome_from_formula()
        if formula_outcome and formula_outcome in columns:
            return formula_outcome
        roles = self.roles if isinstance(self.roles, dict) else {}
        role_outcome = roles.get("outcome")
        if isinstance(role_outcome, (list, tuple)) and role_outcome:
            if role_outcome[0] in columns:
                return role_outcome[0]
        elif isinstance(role_outcome, str) and role_outcome in columns:
            return role_outcome
        stamped = getattr(data, "_recipe_outcome", None)
        if stamped and stamped in columns:
            return stamped
        pinned = getattr(self, "_pinned_outcome", None)
        if pinned and pinned in columns:
            return pinned
        # A recipe that declares its outcome (formula LHS or an outcome role)
        # whose column is absent has no outcome in this frame: guessing a
        # conventional name here would pick a predictor (``sales ~ y + x``
        # prepped without ``sales`` used to treat predictor ``y`` as the
        # outcome). Guess only when nothing is declared, exactly one
        # conventional name is a column, and no role marks it a predictor.
        if role_outcome:
            return None
        found = [name for name in _CONVENTIONAL_OUTCOME_NAMES if name in columns]
        if formula_outcome:
            # Keep a conventional name only when the formula's left-hand side
            # mentions it (``log(y) ~ x``); a right-hand-side name is a predictor.
            import re

            lhs_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", formula_outcome))
            found = [name for name in found if name in lhs_tokens]
        if len(found) != 1:
            return None
        role_predictors = roles.get("predictor")
        if isinstance(role_predictors, str):
            role_predictors = [role_predictors]
        if isinstance(role_predictors, (list, tuple)) and found[0] in role_predictors:
            return None
        return found[0]

    def _require_outcome_for_step(self, step: Any, data: pd.DataFrame) -> None:
        """Raise ``MissingOutcomeError`` when a supervised step cannot see its outcome.

        Supervision is read from the step's declared ``is_supervised``. The
        outcome is visible when the recipe resolves one in ``data`` or the
        step names its own ``outcome`` column and that column is present.
        """
        if not getattr(step, "is_supervised", False):
            return
        # A step may say that its current configuration does not read the
        # outcome (for example a correlation filter in multicollinearity mode).
        needs = getattr(step, "needs_outcome_for_prep", None)
        if callable(needs) and not needs():
            return
        if self._resolve_outcome_name(data):
            return
        own = getattr(step, "outcome", None)
        columns = getattr(data, "columns", ())
        if any(name in columns for name in _declared_outcome_names(step)):
            return
        formula_outcome = self._extract_outcome_from_formula()
        wanted = own if isinstance(own, str) else formula_outcome
        detail = f" (outcome {wanted!r} is not a column of the data)" if wanted else ""
        raise MissingOutcomeError(
            f"{type(step).__name__} is a supervised step and needs the outcome "
            f"column when it is prepped{detail}. Prep on a frame that includes the "
            "outcome; supervised steps cannot be fitted on predictors alone."
        )

    def _attach_outcome_context(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Attach outcome context to DataFrame for selector resolution.

        This sets a special attribute on the DataFrame that resolve_selector
        can use to pass outcome information to context-aware selectors.

        Args:
            data: DataFrame to attach context to

        Returns:
            DataFrame with _recipe_outcome attribute set
        """
        outcome = self._resolve_outcome_name(data)
        if outcome:
            data._recipe_outcome = outcome  # type: ignore
            self._pinned_outcome = outcome
        return data

    def add_step(self, step: RecipeStep) -> "Recipe":
        """
        Add a preprocessing step to the recipe.

        Args:
            step: RecipeStep to add

        Returns:
            Self for method chaining
        """
        self.steps.append(step)
        return self

    def _resolve_step_ref(self, step_index_or_id: Union[int, str, Any]) -> Tuple[Any, int]:
        """Resolve a describe_step() reference to ``(step, index)``.

        Accepts an int index (supports negative indexing like a Python
        list), a step-type name string (e.g. ``"StepLag"``, matched exactly
        first, then case-insensitively; returns the FIRST match), or a step
        instance already present in ``self.steps``.
        """
        if isinstance(step_index_or_id, int) and not isinstance(step_index_or_id, bool):
            n = len(self.steps)
            idx = step_index_or_id
            if idx < 0:
                idx += n
            if not (0 <= idx < n):
                raise IndexError(
                    f"Recipe has {n} step(s); index {step_index_or_id} is out of range."
                )
            return self.steps[idx], idx

        if isinstance(step_index_or_id, str):
            for i, s in enumerate(self.steps):
                if type(s).__name__ == step_index_or_id:
                    return s, i
            for i, s in enumerate(self.steps):
                if type(s).__name__.lower() == step_index_or_id.lower():
                    return s, i
            raise ValueError(
                f"No step of type '{step_index_or_id}' found in this recipe. "
                f"Available step types: {[type(s).__name__ for s in self.steps]}"
            )

        for i, s in enumerate(self.steps):
            if s is step_index_or_id:
                return s, i
        raise ValueError(
            "step_index_or_id must be an int index, a step-type name string "
            "(e.g. 'StepLag'), or a step instance already present in this recipe."
        )

    @staticmethod
    def _step_params(step: Any) -> Dict[str, Any]:
        """All of a step's dataclass fields except ``columns``."""
        if not is_dataclass(step):
            return {}
        return {f.name: getattr(step, f.name) for f in fields(step) if f.name != "columns"}

    @staticmethod
    def _describe_input_columns(
        step: Any,
    ) -> Tuple[Optional[List[str]], bool, Optional[str]]:
        """Resolve a step's required input column(s) WITHOUT touching any data."""
        # A plain ``getattr(step, "columns", None)`` cannot tell "columns is
        # genuinely the default-selector sentinel None" apart from "this step
        # has no `columns` (plural) field at all" -- both look like `None`.
        # Steps like StepDate/StepBs/StepNs/StepHarmonic/StepCyclicEncode use
        # a REQUIRED singular `column: str` field with no default-selector
        # fallback (their prep() raises immediately if it's absent from the
        # data), so once the step is constructed its `column` value already
        # IS the final, statically known column -- no data needed to resolve
        # it. Only fall into the "depends on prep() data" branch when the
        # step genuinely declares a `columns` (plural) field.
        if not hasattr(step, "columns"):
            single_column = getattr(step, "column", None)
            if isinstance(single_column, str):
                return [single_column], True, None
            return (
                None,
                False,
                (
                    f"{type(step).__name__} has neither a 'columns' selector nor "
                    f"a recognized singular 'column' field; its input column(s) "
                    f"cannot be determined without inspecting its prep()/bake() "
                    f"logic."
                ),
            )

        columns = getattr(step, "columns")

        if columns is None:
            return (
                None,
                False,
                (
                    "columns=None: this step defaults to all_numeric_predictors() "
                    "at prep() time (falling back to all_numeric() for a "
                    "univariate problem with no predictors, per the "
                    "resolve_step_columns() policy). The exact column list "
                    "depends on the DataFrame passed to prep() and cannot be "
                    "resolved without data."
                ),
            )
        if isinstance(columns, str):
            return [columns], True, None
        if isinstance(columns, (list, tuple)):
            return list(columns), True, None
        if callable(columns):
            selector_name = getattr(columns, "__name__", None) or type(columns).__name__
            role = getattr(columns, "role", None)
            mode = getattr(columns, "mode", None)
            detail = f"selector={selector_name!r}"
            if role:
                detail += f", role={role!r}"
            if mode:
                detail += f", mode={mode!r}"
            return (
                None,
                False,
                (
                    f"columns is a runtime selector ({detail}); it resolves "
                    f"against the DataFrame passed to prep() and cannot be "
                    f"determined without data."
                ),
            )
        return (
            None,
            False,
            (f"Unrecognized 'columns' spec ({columns!r}); cannot be determined " f"without data."),
        )

    @staticmethod
    def _describe_output_columns(
        step: Any,
        input_columns: Optional[List[str]],
        input_columns_determined: bool,
    ) -> Tuple[Optional[List[str]], bool, Optional[str]]:
        """Predict a step's produced/affected columns from its own params."""
        step_type = type(step).__name__

        if not input_columns_determined:
            return (
                None,
                False,
                (
                    "output columns depend on the (data-dependent) input column "
                    "list above; cannot be determined without data. Use "
                    "Recipe.preview() to see the actual output columns on a sample."
                ),
            )

        builder = _OUTPUT_COLUMN_BUILDERS.get(step_type)
        if builder is None:
            return (
                None,
                False,
                (
                    f"{step_type} has no static output-column rule registered in "
                    f"describe_step() -- its produced/affected columns depend on "
                    f"step-specific prep()/bake() logic (e.g. values discovered "
                    f"from data, such as StepDummy's categories or StepPca's "
                    f"fitted component count). Use Recipe.preview() to see the "
                    f"actual output columns on a sample."
                ),
            )

        try:
            result = builder(step, input_columns)
        except Exception as exc:  # noqa: BLE001 - surfaced as a description note, not raised
            return None, False, f"Failed to statically derive output columns: {exc}"

        # A builder may return either the plain column list, or a
        # (columns, note) pair when it has something informational to add
        # despite output_columns being fully determined (e.g. StepCumcountSign
        # flagging that keep_original=False drops the source columns).
        if isinstance(result, tuple):
            output_columns, output_note = result
        else:
            output_columns, output_note = result, None

        return output_columns, True, output_note

    def describe_step(self, step_index_or_id: Union[int, str, Any]) -> StepDescription:
        """
        Describe one recipe step's declared required/produced columns WITHOUT
        running prep()/bake() against real data.

        Reads only the step's own selector + params (as recorded when you
        called e.g. ``rec.step_lag(...)``). When a step's column list can
        only be resolved against actual data -- an omitted ``columns``
        (default selector) or an explicit runtime selector such as
        ``all_numeric_predictors()`` -- the returned description says so
        explicitly via ``*_columns_determined=False`` and a ``*_columns_note``,
        rather than guessing. For steps whose produced columns depend on
        values discovered from data (e.g. ``step_dummy``'s categories),
        ``output_columns_determined`` is likewise ``False``.

        Args:
            step_index_or_id: An int index into ``self.steps`` (negative
                indices supported), a step-type name string (e.g.
                ``"StepLag"``, matched to the first occurrence), or a step
                instance already present in this recipe.

        Returns:
            A ``StepDescription`` with the step's type, declared params, and
            (where statically knowable) required/produced columns.

        Examples:
            >>> rec = Recipe().step_lag(["sales"], lags=[1, 7])
            >>> desc = rec.describe_step(0)
            >>> desc.step_type
            'StepLag'
            >>> desc.input_columns
            ['sales']
            >>> desc.output_columns
            ['sales_lag_1', 'sales_lag_7']

            >>> rec2 = Recipe().step_normalize()  # columns=None (default selector)
            >>> desc2 = rec2.describe_step(0)
            >>> desc2.input_columns_determined
            False
        """
        step, index = self._resolve_step_ref(step_index_or_id)
        params = self._step_params(step)
        input_columns, input_known, input_note = self._describe_input_columns(step)
        output_columns, output_known, output_note = self._describe_output_columns(
            step, input_columns, input_known
        )
        return StepDescription(
            index=index,
            step_type=type(step).__name__,
            params=params,
            input_columns=input_columns,
            input_columns_determined=input_known,
            input_columns_note=input_note,
            output_columns=output_columns,
            output_columns_determined=output_known,
            output_columns_note=output_note,
        )

    def preview(self, data: pd.DataFrame, n: int = 5) -> RecipePreview:
        """
        Dry-run the recipe against just the first ``n`` rows of ``data``.

        Unlike ``describe_step()``, this DOES run a real ``prep()``+``bake()``
        -- but only against a small sample, matching the "preview on a fast,
        small dataset" contract: fast enough to call interactively, while
        still showing genuine output (real column adds/removals and real
        missingness), not a guess.

        Note some steps (e.g. those needing enough rows to fit a model,
        estimate correlations, or run PCA) may raise on a very small ``n`` --
        that is a legitimate signal the step needs more sample rows, not a
        bug in preview() to be silently swallowed.

        Args:
            data: The full dataset; only ``data.head(n)`` is used.
            n: Number of rows to preview against (default 5).

        Returns:
            A ``RecipePreview`` with the before/after column diff and
            per-column missingness introduced.

        Examples:
            >>> rec = Recipe().step_lag(["sales"], lags=[1, 7])
            >>> result = rec.preview(df, n=10)
            >>> result.columns_added
            ['sales_lag_1', 'sales_lag_7']
        """
        if n <= 0:
            raise ValueError(f"preview() requires n >= 1, got {n}")

        sample = data.head(n).copy()
        columns_before = list(sample.columns)
        missing_before = {c: float(sample[c].isna().mean() * 100.0) for c in columns_before}

        prepared = self.prep(sample)
        baked = prepared.bake(sample)

        columns_after = list(baked.columns)
        missing_after = {c: float(baked[c].isna().mean() * 100.0) for c in columns_after}

        columns_added = [c for c in columns_after if c not in columns_before]
        columns_removed = [c for c in columns_before if c not in columns_after]
        missingness_introduced = {
            c: missing_after[c] - missing_before.get(c, 0.0) for c in columns_after
        }

        return RecipePreview(
            n_rows=len(sample),
            columns_before=columns_before,
            columns_after=columns_after,
            columns_added=columns_added,
            columns_removed=columns_removed,
            missingness_pct_before=missing_before,
            missingness_pct_after=missing_after,
            missingness_introduced_pct=missingness_introduced,
            before=sample,
            after=baked,
        )

    def trace_pipeline(self, data: pd.DataFrame) -> List[StepTrace]:
        """
        Run prep()+bake() step by step and snapshot the cumulative effect
        after each step completes.

        Unlike ``bake()`` (which only exposes the FINAL output), this walks
        the same prep loop as ``Recipe.prep()`` but records a ``StepTrace``
        after every individual step, so the cumulative growth in columns and
        missingness introduced by the whole pipeline is visible, not just
        the end result.

        Args:
            data: Training data to run the full recipe against (real
                prep()+bake(), like ``Recipe.prep(data).juice()`` but with a
                snapshot recorded after each step).

        Returns:
            A list of ``StepTrace``, one baseline entry (``index=-1``, before
            any step ran) followed by one entry per step in ``self.steps``,
            in order.

        Examples:
            >>> rec = Recipe().step_lag(["sales"], lags=[1]).step_naomit()
            >>> trace = rec.trace_pipeline(df)
            >>> [t.n_columns for t in trace]
            [2, 3, 3]
        """
        current = data.copy()
        self._attach_outcome_context(current)
        original_columns = list(data.columns)

        def _snapshot(
            index: int,
            step_type: str,
            before_columns: List[str],
            frame: pd.DataFrame,
        ) -> StepTrace:
            after_columns = list(frame.columns)
            per_column_missing = {c: float(frame[c].isna().mean() * 100.0) for c in after_columns}
            overall_missing = (
                float(np.mean(list(per_column_missing.values()))) if after_columns else 0.0
            )
            return StepTrace(
                index=index,
                step_type=step_type,
                n_rows=len(frame),
                n_columns=len(after_columns),
                columns=after_columns,
                columns_added=[c for c in after_columns if c not in before_columns],
                columns_removed=[c for c in before_columns if c not in after_columns],
                missingness_pct=overall_missing,
                per_column_missingness_pct=per_column_missing,
            )

        traces = [_snapshot(-1, "__input__", list(current.columns), current)]

        for i, step in enumerate(self.steps):
            current.attrs["_original_columns"] = original_columns
            before_columns = list(current.columns)
            prepared_step = step.prep(current, training=True)
            current = prepared_step.bake(current)
            self._attach_outcome_context(current)
            traces.append(_snapshot(i, type(step).__name__, before_columns, current))

        return traces

    def plot_trace(self, data: pd.DataFrame, figsize: Tuple[float, float] = (10.0, 5.0)):
        """
        Minimal visualization of ``trace_pipeline()``: column count and
        overall missingness % after each step, on twin y-axes.

        Deliberately simple (a single two-line chart, no styling framework)
        -- it exists to make the cumulative effect of ``trace_pipeline()``
        glanceable, not to be a polished dashboard.

        Args:
            data: Passed straight through to ``trace_pipeline()``.
            figsize: Matplotlib figure size.

        Returns:
            The ``matplotlib.figure.Figure`` (not shown automatically --
            caller decides whether to call ``.show()`` / save it / display it
            inline).
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for plot_trace(). Install with: pip install matplotlib"
            ) from exc

        trace = self.trace_pipeline(data)
        labels = ["input" if t.index < 0 else f"{t.index}:{t.step_type}" for t in trace]
        n_columns = [t.n_columns for t in trace]
        missingness = [t.missingness_pct for t in trace]
        x = list(range(len(trace)))

        fig, ax1 = plt.subplots(figsize=figsize)

        color1 = "tab:blue"
        ax1.plot(x, n_columns, marker="o", color=color1, label="Column count")
        ax1.set_xlabel("Pipeline step")
        ax1.set_ylabel("Column count", color=color1)
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=45, ha="right")

        color2 = "tab:red"
        ax2 = ax1.twinx()
        ax2.plot(x, missingness, marker="s", color=color2, label="Missingness %")
        ax2.set_ylabel("Missingness %", color=color2)
        ax2.tick_params(axis="y", labelcolor=color2)

        ax1.set_title("Recipe.trace_pipeline(): cumulative effect per step")
        fig.tight_layout()
        return fig

    # Role Management Methods

    def update_role(
        self, columns: List[str], new_role: str, old_role: Optional[str] = None
    ) -> "Recipe":
        """
        Update the role of specified columns.

        Args:
            columns: Column names to update
            new_role: New role to assign
            old_role: Optional old role to remove from (if None, removes from all roles)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe()
            >>> rec = rec.update_role(['id'], 'ID')
            >>> rec = rec.update_role(['outcome'], 'outcome')
            >>> rec = rec.update_role(['x1', 'x2'], 'predictor')
        """
        # Remove from old role if specified
        if old_role is not None:
            if old_role in self.roles:
                self.roles[old_role] = [col for col in self.roles[old_role] if col not in columns]
        else:
            # Remove from all roles
            for role in self.roles:
                self.roles[role] = [col for col in self.roles[role] if col not in columns]

        # Add to new role
        if new_role not in self.roles:
            self.roles[new_role] = []

        # Add columns that aren't already in the new role
        for col in columns:
            if col not in self.roles[new_role]:
                self.roles[new_role].append(col)

        return self

    def add_role(self, columns: List[str], new_role: str) -> "Recipe":
        """
        Add a role to specified columns (doesn't remove existing roles).

        Args:
            columns: Column names to add role to
            new_role: Role to add

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe()
            >>> rec = rec.add_role(['id'], 'ID')
            >>> rec = rec.add_role(['timestamp'], 'time_index')
        """
        if new_role not in self.roles:
            self.roles[new_role] = []

        # Add columns that aren't already in the role
        for col in columns:
            if col not in self.roles[new_role]:
                self.roles[new_role].append(col)

        return self

    def remove_role(self, columns: List[str], old_role: str) -> "Recipe":
        """
        Remove a role from specified columns.

        Args:
            columns: Column names to remove role from
            old_role: Role to remove

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe()
            >>> rec = rec.remove_role(['x1'], 'predictor')
        """
        if old_role in self.roles:
            self.roles[old_role] = [col for col in self.roles[old_role] if col not in columns]

        return self

    def has_role(self, columns: Optional[List[str]] = None, role: str = "predictor") -> List[str]:
        """
        Get columns with a specific role.

        Args:
            columns: Optional subset of columns to filter (None = all columns)
            role: Role to filter by

        Returns:
            List of column names with the specified role

        Examples:
            >>> rec = Recipe()
            >>> rec = rec.update_role(['x1', 'x2'], 'predictor')
            >>> rec.has_role(role='predictor')
            ['x1', 'x2']
        """
        role_cols = self.roles.get(role, [])

        if columns is None:
            return role_cols
        else:
            return [col for col in columns if col in role_cols]

    def prep(
        self,
        data: pd.DataFrame,
        training: bool = True,
        fold_context: Optional[Any] = None,
        *,
        outcome: Optional[str] = None,
    ) -> "PreparedRecipe":
        """
        Fit recipe to training data.

        Executes each step's prep() method sequentially, fitting parameters
        on the training data.

        Args:
            data: Training data
            training: Whether this is training data
            fold_context: Optional FoldContext (or VintageContext) to thread
                through each step's prep() via data.attrs['_fold_context'].
                When provided, steps can inspect the current fold/vintage
                metadata without requiring a signature change.  Defaults to
                None (preserves all existing behaviour).
            outcome: Column to treat as the outcome when the recipe has no
                formula. ``DataFrame.copy()`` drops this attribute, so it is
                written onto the working frame before the first step. The
                first numeric column is not guessed inside the recipe.

        Returns:
            PreparedRecipe ready to bake new data

        Examples:
            >>> rec = Recipe().step_normalize()
            >>> rec_fit = rec.prep(train_data)
        """
        prepared_steps = []
        current_data = data.copy()
        # copy() drops _recipe_outcome. Put the caller's choice back before steps
        # such as PCA decide which numeric columns are predictors.
        if outcome is not None and outcome in current_data.columns:
            current_data._recipe_outcome = outcome  # type: ignore
        else:
            stamped = getattr(data, "_recipe_outcome", None)
            if stamped and stamped in current_data.columns:
                current_data._recipe_outcome = stamped  # type: ignore

        # The ORIGINAL input columns (before any step ran) — stamped on the data so
        # steps like step_remove_original_predictors() can tell raw inputs from
        # engineered features. Mirrors the _fold_context threading below.
        original_columns = list(data.columns)

        # Attach outcome context for context-aware selectors
        # This allows selectors like all_numeric_predictors() to know which
        # column is the outcome and exclude it automatically
        self._attach_outcome_context(current_data)

        for step in self.steps:
            # Thread fold_context through attrs so steps can read it in their prep()
            current_data.attrs["_fold_context"] = fold_context
            # Re-stamp each iteration (bake() may return a fresh DataFrame that
            # drops attrs) so the original-columns roster is always reachable.
            current_data.attrs["_original_columns"] = original_columns
            if training:
                self._require_outcome_for_step(step, current_data)
            # Prep the step
            prepared_step = step.prep(current_data, training=training)
            prepared_steps.append(prepared_step)

            # Apply step to current data for next step
            current_data = prepared_step.bake(current_data)
            # Re-attach outcome context after bake (bake may create new DataFrame)
            self._attach_outcome_context(current_data)

        prepared = PreparedRecipe(recipe=self, prepared_steps=prepared_steps, template=data)
        prepared.fold_context = fold_context  # bake-side: PreparedRecipe.bake() threads this
        return prepared


@dataclass
class PreparedRecipe:
    """
    Fitted recipe ready to transform new data.

    Created by Recipe.prep(), contains fitted preprocessing steps
    that can be applied to new data via bake().

    Attributes:
        recipe: Original Recipe specification
        prepared_steps: List of fitted PreparedStep objects
        template: Template DataFrame from training

    Examples:
        >>> rec_fit = recipe.prep(train_data)
        >>> test_transformed = rec_fit.bake(test_data)
    """

    recipe: Recipe
    prepared_steps: List[Any]
    template: pd.DataFrame
    fold_context: Optional[Any] = None  # set externally; threaded via data.attrs

    @property
    def steps(self) -> List[Any]:
        """Alias for prepared_steps for convenience."""
        return self.prepared_steps

    def bake(self, new_data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted recipe to new data.

        Applies each prepared step sequentially to transform the data
        using parameters fitted during prep().

        Args:
            new_data: Data to transform

        Returns:
            Transformed DataFrame

        Examples:
            >>> test_transformed = rec_fit.bake(test_data)
        """
        result = new_data.copy()
        result.attrs["_fold_context"] = self.fold_context  # None if not set; steps may inspect

        for prepared_step in self.prepared_steps:
            # Re-attach outcome context before each step's bake so that
            # context-aware selectors (all_predictors, all_numeric_predictors)
            # see the correct outcome column, even for non-conventional outcome
            # names (not in {'y','target','outcome'}). Mirrors Recipe.prep().
            self.recipe._attach_outcome_context(result)
            result = prepared_step.bake(result)

        # Consolidate fragmented DataFrame to prevent PerformanceWarning
        # when many columns are added incrementally by steps
        return result.copy()

    def juice(self) -> pd.DataFrame:
        """
        Extract transformed training data.

        Returns the training data after all transformations have been applied.
        Equivalent to bake(template).

        Returns:
            Transformed training DataFrame
        """
        return self.bake(self.template)

    def selected_features(self) -> Dict[str, List[str]]:
        """Rollup of features retained by each selection step after ``prep()``.

        Per-step selections remain reachable via prepared-step attributes and
        ``Recipe.describe_step()``. This method is the missing aggregation:
        ``{index_StepClass: [column, ...]}`` for every step that exposes a
        selected-feature list. Empty dict if the recipe has no selection steps.
        """
        from py_recipes.selected_features import collect_selected_features

        return collect_selected_features(self.prepared_steps)


def recipe(
    formula_or_data: Optional[Union[str, pd.DataFrame]] = None, data: Optional[pd.DataFrame] = None
) -> Recipe:
    """
    Create a new recipe.

    Supports multiple calling patterns for flexibility:
    - recipe() - empty recipe
    - recipe(data) - recipe with template DataFrame
    - recipe(formula, data) - recipe with formula and template (tidymodels style)
    - recipe(data, formula) - alternative order (also supported)

    Args:
        formula_or_data: Either a formula string or a template DataFrame
        data: Template DataFrame (when formula is first argument)

    Returns:
        Recipe ready for adding steps

    Examples:
        >>> # Empty recipe
        >>> rec = recipe().step_normalize().step_dummy(["category"])
        >>>
        >>> # Recipe with template data
        >>> rec = recipe(train_data).step_normalize(["x1", "x2"])
        >>>
        >>> # Recipe with formula and data (tidymodels style)
        >>> rec = recipe("y ~ x1 + x2", train_data).step_normalize()
    """
    # Handle different calling patterns
    if formula_or_data is None and data is None:
        # recipe()
        return Recipe()
    elif isinstance(formula_or_data, pd.DataFrame):
        if data is None:
            # recipe(data)
            return Recipe(template=formula_or_data)
        elif isinstance(data, str):
            # recipe(data, formula) - swapped order
            return Recipe(template=formula_or_data, formula=data)
        else:
            # recipe(data, data2) - unusual but handle gracefully
            return Recipe(template=formula_or_data)
    elif isinstance(formula_or_data, str):
        # recipe(formula, data)
        return Recipe(template=data, formula=formula_or_data)
    else:
        # Fallback
        return Recipe()
