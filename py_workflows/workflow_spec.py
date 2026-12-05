"""Immutable workflow specification (formula or recipe plus a model)."""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
import copy
import re
import warnings

import pandas as pd

from ._formula_terms import formula_rhs, formula_term

from py_parsnip import ModelSpec
from py_parsnip.utils.time_series_utils import (
    align_values_to_frame,
    attach_source_dates,
    restore_dates,
)
from py_recipes import PreparedRecipe, Recipe

from .calibration import resolve_calibration_frames
from .economic_constraints import (
    predictor_columns,
    spec_with_monotone_constraints,
    validate_expected_signs,
)
from .nested_fit import fit_nested as _fit_nested_owner
from .postprocessor import Postprocessor
from .supervised_steps import _step_is_supervised
from .workflow_fit import WorkflowFit, _estimate_fit_calibrator

if TYPE_CHECKING:
    # nested_workflow_fit imports this module at runtime.
    from .nested_workflow_fit import NestedWorkflowFit


def _resolve_fold_context(fold_context, legacy_fold_context):
    """Return the fold context from the public ``fold_context`` or its ``_fold_context`` alias.

    Raises ``TypeError`` when both are given, because two values would be ambiguous.
    """
    if fold_context is not None and legacy_fold_context is not None:
        raise TypeError(
            "Pass only one of fold_context= and _fold_context=: _fold_context is the "
            "legacy alias for fold_context."
        )
    return fold_context if fold_context is not None else legacy_fold_context


_FORMULA_NAME = re.compile(r"`([^`]+)`|([A-Za-z_][A-Za-z0-9_.]*)")


def _recipe_model_formula(
    orig_formula: Optional[str],
    outcome_col: Optional[str],
    processed_data: pd.DataFrame,
    raw_columns,
) -> str:
    """Model formula for a baked recipe frame, honouring the recipe's own formula.

    Used by ``fit()`` and by every ``fit_nested`` branch so both fit the same
    terms.

    - No recipe formula: every baked non-datetime column except the outcome.
    - ``y ~ .`` or an outcome the bake dropped: the recipe formula as written.
    - Declared predictors all survive the bake: the formula, extended with the
      columns the steps created (``step_lag`` adds ``sales_lag_1``).
    - A declared predictor is gone (``step_poly`` replaced ``x1``, ``step_rm``
      dropped it): the declared terms that survive plus the created columns.
      Raw columns the formula left out are never added.
    """
    raw = set(raw_columns)
    features = [
        col
        for col in processed_data.columns
        if col != outcome_col and not pd.api.types.is_datetime64_any_dtype(processed_data[col])
    ]
    if not orig_formula or "~" not in orig_formula:
        return f"{outcome_col} ~ {formula_rhs(features)}"
    if not outcome_col or outcome_col not in processed_data.columns:
        return orig_formula
    rhs = orig_formula.split("~", 1)[1].strip()
    if not rhs or rhs == ".":
        return orig_formula

    baked = set(processed_data.columns)
    terms = [p.strip() for p in re.split(r"\s*\+\s*", rhs) if p.strip()]

    def _base(term: str) -> str:
        return term.split("(")[-1].rstrip(")").strip() if "(" in term else term

    def _survives(term: str) -> bool:
        if _base(term) in baked:
            return True
        names = [a or b for a, b in _FORMULA_NAME.findall(term)]
        if not names:
            return True  # a constant such as "0" or "1"
        named = [n for n in names if n in raw]
        return bool(named) and all(n in baked for n in named)

    created = [formula_term(col) for col in features if col not in raw]
    if any(_base(term) not in baked for term in terms):
        parts = [term for term in terms if _survives(term)] + created
        if not [p for p in parts if _FORMULA_NAME.search(p)]:
            # Nothing declared survived and no step created a column: keep the
            # historical rebuild from every baked column.
            return f"{outcome_col} ~ {formula_rhs(features)}" if features else orig_formula
    elif created:
        parts = terms + created
    else:
        return orig_formula
    return f"{outcome_col} ~ {' + '.join(dict.fromkeys(parts))}"


def undersized_group_messages(group: Any, n_rows: int, min_group_size: int) -> Tuple[str, str]:
    """Return ``(skip_msg, pooled_msg)`` for a group below ``min_group_size``.

    ``fit_nested`` warns with one of them and records the same text on
    ``NestedWorkflowFit.notices``.
    """
    leak_msg = (
        f"Group '{group}' has only {n_rows} samples "
        f"(minimum: {min_group_size}). The fallback recipe was (or would "
        f"be) prepped on ALL groups pooled together — other groups' rows "
        f"and, for supervised selection, their targets would enter this "
        f"group's preprocessing."
    )
    skip_msg = (
        f"{leak_msg} Skipping this group because "
        f"allow_pooled_fallback=False. Pass allow_pooled_fallback=True "
        f"to restore the leaky pooled fallback, or lower min_group_size."
    )
    pooled_msg = f"{leak_msg} Using that pooled global recipe because allow_pooled_fallback=True."
    return skip_msg, pooled_msg


@dataclass(frozen=True)
class Workflow:
    """
    Immutable workflow composition.

    Workflows combine preprocessing (formula or recipe) with a model specification
    into a single pipeline that can be fitted and used for prediction.

    Attributes:
        preprocessor: Formula string or Recipe object (or None)
        spec: ModelSpec for the model to fit
        post: Optional Postprocessor applied after predict (clip, round, threshold)
        case_weights: Column name for case weights (optional)
        model_name: Optional name for the model (used in extract_outputs())
        model_group_name: Optional group name for organizing models (used in extract_outputs())

    Examples:
        >>> # Create workflow with formula and model
        >>> wf = (
        ...     workflow()
        ...     .add_formula("sales ~ price + advertising")
        ...     .add_model(linear_reg().set_engine("sklearn"))
        ...     .add_model_name("baseline")
        ...     .add_model_group_name("linear_models")
        ... )
        >>>
        >>> # Fit workflow
        >>> wf_fit = wf.fit(train_data)
        >>>
        >>> # Predict on new data
        >>> predictions = wf_fit.predict(test_data)
        >>>
        >>> # Extract outputs with custom model names
        >>> outputs, _, _ = wf_fit.extract_outputs()
        >>> print(outputs["model"].unique())  # ['baseline']
        >>> print(outputs["model_group_name"].unique())  # ['linear_models']
    """

    preprocessor: Optional[Any] = None  # Formula string or Recipe
    spec: Optional[ModelSpec] = None
    post: Optional[Any] = None
    case_weights: Optional[str] = None
    model_name: Optional[str] = None
    model_group_name: Optional[str] = None
    expected_signs: Dict[str, int] = field(default_factory=dict)

    def add_formula(self, formula: str) -> "Workflow":
        """
        Add a formula for preprocessing.

        Args:
            formula: R-style formula string (e.g., "y ~ x1 + x2")

        Returns:
            New Workflow with formula added

        Raises:
            ValueError: If workflow already has a preprocessor

        Examples:
            >>> wf = workflow().add_formula("sales ~ price + advertising")
        """
        if self.preprocessor is not None:
            raise ValueError("Workflow already has a preprocessor")
        return replace(self, preprocessor=formula)

    def add_model(self, spec: ModelSpec) -> "Workflow":
        """
        Add a model specification.

        Args:
            spec: ModelSpec instance (from linear_reg(), rand_forest(), etc.)

        Returns:
            New Workflow with model added

        Raises:
            ValueError: If workflow already has a model

        Examples:
            >>> wf = workflow().add_model(linear_reg().set_engine("sklearn"))
        """
        if self.spec is not None:
            raise ValueError("Workflow already has a model")
        return replace(self, spec=spec)

    def add_postprocessor(
        self,
        clip: Optional[Tuple[Optional[float], Optional[float]]] = None,
        round: Optional[int] = None,
        threshold: Optional[float] = None,
        positive_class: Any = 1,
        negative_class: Any = 0,
        calibrate: Optional[str] = None,
        calibration_prop: Optional[float] = None,
        buffer: Optional[float] = None,
        equivocal_class: str = "equivocal",
        bound_prediction: Optional[Tuple[Optional[float], Optional[float]]] = None,
    ) -> "Workflow":
        """Attach post-processing applied after prediction.

        Untrained adjustments run in order: ``bound_prediction``, clip, round,
        then threshold. ``bound_prediction`` is the R
        ``probably::bound_prediction`` / ``tailor::adjust_numeric_range``
        truncation of numeric ``.pred`` (``(lower, upper)``; either side may
        be ``None`` for an open bound such as ``[0, Inf)``). ``clip`` is the
        same range idea for every numeric prediction column and stays
        supported; when both are set, ``bound_prediction`` owns ``.pred``.
        ``calibrate`` is fit during ``fit`` on rows the model did not train
        on (``data_calibration`` or the time-ordered ``calibration_prop``
        tail) and applied before the range adjustments, round, and threshold.
        ``buffer`` marks predictions with ``abs(score - threshold) <= buffer``
        as ``equivocal_class``.

        Args:
            clip: ``(lower, upper)`` bounds for numeric prediction columns.
                Either bound may be ``None``.
            round: Decimal places for numeric prediction columns.
            threshold: Cutoff that writes ``.pred_class``.
            positive_class: Label at or above ``threshold``.
            negative_class: Label below ``threshold`` when the frame has a
                single ``.pred`` column.
            calibrate: ``"logistic"``, ``"isotonic"``, ``"beta"``, or
                ``"linear"``. Probability methods map the positive-class
                probability. ``"linear"`` maps ``.pred``.
            calibration_prop: Fraction of ``fit`` rows, in date order, held
                out to train the calibrator. The model fits on the head only.
            buffer: Half-width of the equivocal zone around ``threshold``.
            equivocal_class: Label written inside that zone.
            bound_prediction: ``(lower_limit, upper_limit)`` for ``.pred``
                only. ``None`` on a side leaves it open.

        Returns:
            New Workflow with the postprocessor set.

        Raises:
            ValueError: If a postprocessor is already set, or the arguments
                are not a bound pair, a non-negative integer, a threshold,
                or a known calibrator.

        Examples:
            >>> wf = (
            ...     workflow()
            ...     .add_formula("sales ~ price")
            ...     .add_model(linear_reg())
            ...     .add_postprocessor(bound_prediction=(0, None))
            ... )
        """
        if self.post is not None:
            raise ValueError("Workflow already has a postprocessor")
        post = Postprocessor.build(
            clip=clip,
            round_digits=round,
            threshold=threshold,
            positive_class=positive_class,
            negative_class=negative_class,
            calibrate=calibrate,
            calibration_prop=calibration_prop,
            buffer=buffer,
            equivocal_class=equivocal_class,
            bound_prediction=bound_prediction,
        )
        return replace(self, post=post)

    def add_recipe(self, recipe: Any) -> "Workflow":
        """
        Add a recipe for preprocessing.

        Args:
            recipe: Recipe object with preprocessing steps

        Returns:
            New Workflow with recipe added

        Raises:
            ValueError: If workflow already has a preprocessor

        Examples:
            >>> from py_recipes import recipe
            >>> rec = recipe().step_normalize().step_dummy(["category"])
            >>> wf = workflow().add_recipe(rec).add_model(linear_reg())
        """
        if self.preprocessor is not None:
            raise ValueError("Workflow already has a preprocessor")
        return replace(self, preprocessor=recipe)

    def add_model_name(self, name: str) -> "Workflow":
        """
        Add a model name for identification in outputs.

        The model name will appear in the "model" column of DataFrames
        returned by extract_outputs().

        Args:
            name: Name for this model (e.g., "baseline", "poly", "interaction")

        Returns:
            New Workflow with model_name set

        Examples:
            >>> wf = (
            ...     workflow()
            ...     .add_model(linear_reg())
            ...     .add_model_name("baseline")
            ... )
            >>> fit = wf.fit(train_data)
            >>> outputs, _, _ = fit.extract_outputs()
            >>> print(outputs["model"].unique())  # ['baseline']
        """
        return replace(self, model_name=name)

    def add_model_group_name(self, group_name: str) -> "Workflow":
        """
        Add a model group name for organizing related models.

        The model group name will appear in the "model_group_name" column of
        DataFrames returned by extract_outputs(). Useful for organizing models
        into logical groups (e.g., "linear_models", "tree_models", "ensemble").

        Args:
            group_name: Group name for organizing models (e.g., "linear_models", "polynomial")

        Returns:
            New Workflow with model_group_name set

        Examples:
            >>> wf = (
            ...     workflow()
            ...     .add_model(linear_reg())
            ...     .add_model_name("baseline")
            ...     .add_model_group_name("linear_models")
            ... )
            >>> fit = wf.fit(train_data)
            >>> outputs, _, _ = fit.extract_outputs()
            >>> print(outputs["model_group_name"].unique())  # ['linear_models']
        """
        return replace(self, model_group_name=group_name)

    def add_expected_signs(self, signs: Dict[str, int]) -> "Workflow":
        """Record expected coefficient signs.

        ``signs`` maps a variable name to -1 (decreasing), 0 (unconstrained),
        or 1 (increasing). Boosting engines receive the map as
        ``monotone_constraints`` in post-recipe column order. Linear
        coefficients are checked, not constrained.

        Args:
            signs: Variable name to expected sign.

        Returns:
            New Workflow with the signs stored.
        """
        return replace(self, expected_signs=validate_expected_signs(signs))

    def _spec_for_fit(self, data: pd.DataFrame, formula: Optional[str]) -> ModelSpec:
        """Return the spec, with monotone constraints applied when signs are set."""
        if not self.expected_signs or self.spec is None:
            return self.spec
        columns = predictor_columns(formula, data)
        return spec_with_monotone_constraints(self.spec, self.expected_signs, columns)

    def remove_formula(self) -> "Workflow":
        """
        Remove the preprocessor.

        Returns:
            New Workflow without preprocessor
        """
        return replace(self, preprocessor=None)

    def _recipe_requires_outcome(self, recipe: Any) -> bool:
        """
        Check if recipe contains supervised steps that require outcome during prep/bake.

        Supervised feature selection steps need the outcome column to calculate
        feature importance or relevance scores. Whether a step is supervised is
        determined per-step by ``_step_is_supervised``: it trusts a step's
        declared ``is_supervised`` attribute when present (ARCH-02) and otherwise
        falls back to the ``_SUPERVISED_STEP_TYPE_NAMES`` class-name allowlist.

        Args:
            recipe: Recipe or PreparedRecipe object to check

        Returns:
            True if recipe has supervised steps requiring outcome, False otherwise
        """
        # Handle both Recipe and PreparedRecipe
        steps = None
        if hasattr(recipe, "steps"):
            steps = recipe.steps
        elif hasattr(recipe, "prepared_steps"):
            # PreparedRecipe uses prepared_steps
            steps = recipe.prepared_steps

        if steps is None:
            return False

        # ARCH-02: prefer the step's declared ``is_supervised`` contract and
        # fall back to the class-name allowlist when it is absent. See
        # ``_step_is_supervised`` / ``_SUPERVISED_STEP_TYPE_NAMES``.
        for step in steps:
            if _step_is_supervised(step):
                return True

        return False

    def _recipe_replaces_numeric_columns(self, recipe: Any) -> bool:
        """True when a step drops the numeric columns it transforms.

        ``step_pca`` replaces those columns with components. If the recipe has
        no formula, the outcome is still one of those columns and disappears
        before fit can see it. Rescaling steps are not in this set.
        """
        steps = getattr(recipe, "steps", None)
        if not steps:
            return False
        for step in steps:
            if "pca" in type(step).__name__.lower():
                return True
        return False

    def _recipe_names_outcome(
        self, recipe: Any, data: pd.DataFrame, outcome_col: Optional[str]
    ) -> bool:
        """True when a step's own column argument selects the outcome.

        ``step_lag(["sales"], ...)`` or ``step_lag(all_numeric(), ...)`` asks for
        the outcome explicitly (CLAUDE.md: explicit names and ``all_numeric()``
        are never overridden). The nested paths prep a multivariate group on
        its predictors only, so such a recipe must be prepped with the outcome
        instead, as ``fit()`` does. Predictor-role selectors and the omitted
        default never count, so leak protection is unchanged for them.
        """
        steps = getattr(recipe, "steps", None)
        if not steps or not outcome_col or outcome_col not in data.columns:
            return False
        for step in steps:
            for attr in ("columns", "column"):
                spec = getattr(step, attr, None)
                if spec is None:
                    continue
                if isinstance(spec, str):
                    if spec == outcome_col:
                        return True
                elif isinstance(spec, (list, tuple)):
                    if outcome_col in [c for c in spec if isinstance(c, str)]:
                        return True
                elif callable(spec):
                    if getattr(spec, "role", None) in (
                        "predictor",
                        "numeric_predictor",
                        "nominal_predictor",
                    ):
                        continue
                    try:
                        selected = spec(data)
                    except Exception:
                        continue
                    if isinstance(selected, str):
                        selected = [selected]
                    try:
                        if outcome_col in list(selected):
                            return True
                    except TypeError:
                        continue
        return False

    def _get_outcome_from_recipe(self, recipe: Any) -> Optional[str]:
        """
        Extract outcome column name from recipe formula or supervised feature selection steps.

        Args:
            recipe: Recipe or PreparedRecipe object

        Returns:
            Outcome column name if found, None otherwise
        """
        # First, try to extract from formula (most reliable)
        formula = None
        if hasattr(recipe, "formula") and recipe.formula:
            formula = recipe.formula
        elif hasattr(recipe, "recipe") and hasattr(recipe.recipe, "formula"):
            # PreparedRecipe has recipe attribute
            formula = recipe.recipe.formula

        if formula and "~" in formula:
            # Parse LHS of formula: "outcome ~ predictors"
            outcome = formula.split("~")[0].strip()
            if outcome:
                return outcome

        # Handle both Recipe and PreparedRecipe
        steps = None
        if hasattr(recipe, "steps"):
            steps = recipe.steps
        elif hasattr(recipe, "prepared_steps"):
            steps = recipe.prepared_steps

        if steps is None:
            return None

        # Check each step for outcome attribute
        for step in steps:
            if hasattr(step, "outcome") and step.outcome is not None:
                return step.outcome

        return None

    def _detect_outcome(self, original_data: pd.DataFrame) -> str:
        """
        Auto-detect the outcome column from the original data.

        Mirrors ``Recipe._resolve_outcome_name``: an outcome declared by the
        workflow formula, or by the recipe (formula left-hand side or an
        ``outcome`` role), wins. Otherwise
        a conventional name (``y`` / ``target`` / ``outcome``) is guessed only
        when exactly one of them is a column and the recipe does not declare
        it a predictor. With no conventional name, the first numeric column not
        declared a predictor is used (the convention ``fit()`` applies, with a
        warning, to a recipe without a formula).

        Args:
            original_data: Original data before preprocessing

        Returns:
            Name of outcome column

        Raises:
            ValueError: the outcome is ambiguous or absent (several
                conventional names, a conventional name declared a predictor,
                or no numeric column). The message names the candidates.
        """
        columns = list(original_data.columns)
        predictors: set = set()
        if isinstance(self.preprocessor, str) and "~" in self.preprocessor:
            lhs = self.preprocessor.split("~")[0].strip()
            if lhs in columns:
                return lhs
        recipe = self.preprocessor if isinstance(self.preprocessor, Recipe) else None
        if recipe is not None:
            formula = getattr(recipe, "formula", None)
            if isinstance(formula, str) and "~" in formula:
                lhs = formula.split("~")[0].strip()
                if lhs in columns:
                    return lhs
            roles = recipe.roles if isinstance(getattr(recipe, "roles", None), dict) else {}
            role_outcome = roles.get("outcome")
            if isinstance(role_outcome, str):
                role_outcome = [role_outcome]
            if isinstance(role_outcome, (list, tuple)):
                for name in role_outcome:
                    if name in columns:
                        return name
            role_predictors = roles.get("predictor")
            if isinstance(role_predictors, str):
                role_predictors = [role_predictors]
            if isinstance(role_predictors, (list, tuple)):
                predictors = {c for c in role_predictors if isinstance(c, str)}

        hint = (
            "Declare the outcome with a formula left-hand side (add_formula('y ~ ...') "
            "or recipe('y ~ ...', data)) or a recipe 'outcome' role."
        )
        found = [name for name in ("y", "target", "outcome") if name in columns]
        if len(found) > 1:
            raise ValueError(
                f"Could not auto-detect the outcome column: several conventional "
                f"outcome names are columns ({found}). {hint}"
            )
        if len(found) == 1:
            if found[0] in predictors:
                raise ValueError(
                    f"Could not auto-detect the outcome column: {found[0]!r} is declared "
                    f"a predictor by the recipe roles. {hint}"
                )
            return found[0]

        # No conventional name: keep the first-numeric-column convention that
        # ``fit()`` applies to a formula-less recipe (it warns there), so nested
        # and per-group paths agree with it. A column the recipe roles declare a
        # predictor is never taken.
        numeric = [
            col
            for col in columns
            if pd.api.types.is_numeric_dtype(original_data[col])
            and not pd.api.types.is_bool_dtype(original_data[col])
            and col not in predictors
        ]
        if numeric:
            return numeric[0]
        raise ValueError(
            "Could not auto-detect the outcome column: no column is named 'y', "
            f"'target' or 'outcome' and no numeric column is available. {hint}"
        )

    def _is_univariate_numeric(self, data: pd.DataFrame, outcome_col: Optional[str]) -> bool:
        """Return True iff ``outcome_col`` is the ONLY numeric column in ``data``.

        FINDING R2: a univariate series has no numeric predictors, so
        autoregressive recipe steps (``step_lag`` / ``step_rolling`` / …) must
        lag the OUTCOME itself. In that case the nested prep path must thread the
        outcome through prep/bake so ``resolve_step_columns``'s ``all_numeric()``
        fallback fires — exactly the univariate behaviour of the non-nested
        ``fit()`` path. Returns False when the outcome is absent or any other
        numeric column exists (multivariate → the outcome stays out of
        predictor-derived features and leak protection is untouched). Fully
        defensive: any error resolves to False (the leak-safe answer).
        """
        try:
            if outcome_col is None or outcome_col not in data.columns:
                return False
            numeric_cols = [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
            return numeric_cols == [outcome_col]
        except Exception:
            return False

    def _prep_and_bake_with_outcome(
        self, recipe, data: pd.DataFrame, outcome_col: str, *, force_with_outcome: bool = False
    ) -> pd.DataFrame:
        """
        Prep and bake a recipe while preserving the outcome column.

        Args:
            recipe: Recipe or PreparedRecipe
            data: Data to process
            outcome_col: Name of outcome column to preserve
            force_with_outcome: When True, bake the full frame WITH the outcome
                present even if no step is supervised. Used for the univariate
                case (R2) so autoregressive features built from the outcome
                survive the bake. See ``_is_univariate_numeric``.

        Returns:
            Processed data with outcome column preserved
        """
        from py_recipes.recipe import PreparedRecipe

        # Check if recipe has supervised steps that need outcome during bake.
        # ``force_with_outcome`` (univariate R2 case) also routes through the
        # outcome-present branch so the recipe is baked on the full frame.
        needs_outcome = force_with_outcome or self._recipe_requires_outcome(
            recipe if isinstance(recipe, PreparedRecipe) else recipe
        )

        if needs_outcome:
            # Bake with outcome included (for supervised feature selection)
            if isinstance(recipe, PreparedRecipe):
                processed_data = recipe.bake(data)
            else:
                prepped = recipe.prep(data)
                processed_data = prepped.bake(data)
        else:
            # Separate outcome from predictors
            outcome = data[outcome_col]
            predictors = data.drop(columns=[outcome_col])

            # Prep/bake predictors only
            if isinstance(recipe, PreparedRecipe):
                processed_predictors = recipe.bake(predictors)
            else:
                prepped = recipe.prep(predictors)
                processed_predictors = prepped.bake(predictors)

            # Recombine with outcome (align by index in case rows were removed by step_naomit)
            processed_data = processed_predictors.copy()
            processed_data[outcome_col] = outcome.loc[processed_predictors.index].values

        return processed_data

    def remove_model(self) -> "Workflow":
        """
        Remove the model specification.

        Returns:
            New Workflow without model
        """
        return replace(self, spec=None)

    def update_formula(self, formula: str) -> "Workflow":
        """
        Replace the formula.

        Args:
            formula: New formula string

        Returns:
            New Workflow with updated formula
        """
        return replace(self, preprocessor=formula)

    def update_model(self, spec: ModelSpec) -> "Workflow":
        """
        Replace the model specification.

        Args:
            spec: New ModelSpec

        Returns:
            New Workflow with updated model
        """
        return replace(self, spec=spec)

    def fit(
        self,
        data: pd.DataFrame,
        data_calibration: Optional[pd.DataFrame] = None,
        _prepared_recipe: Optional["PreparedRecipe"] = None,
        verbose: bool = False,
        _fold_context=None,
        fold_context=None,
    ) -> "WorkflowFit":
        """
        Fit the entire workflow to training data.

        Args:
            data: Training data DataFrame. When ``calibration_prop`` is set,
                only the time-ordered head is used to fit the model.
            data_calibration: Held-out rows used to fit a ``calibrate``
                postprocessor. Mutually exclusive with ``calibration_prop``.
            _prepared_recipe: Internal - pre-prepared recipe for optimization.
                             When provided (and preprocessor is a Recipe),
                             skips prep() and uses this directly for bake().
                             Used by fit_nested_resamples(pre_prep_recipes=True).
            verbose: If True, display progress messages during fitting
            _fold_context: Legacy alias for ``fold_context``. The tune and
                          backtest resampling loops still pass this name, so
                          workflows that implement ``fit(train, _fold_context=None)``
                          keep working. Accepted without a warning.
            fold_context: Optional FoldContext (or VintageContext) to thread
                          through recipe prep/bake so that steps can read the
                          current fold metadata via data.attrs['_fold_context'].
                          Public name for the fold metadata. Defaults to None.

        Returns:
            WorkflowFit object containing fitted pipeline

        Raises:
            ValueError: If workflow doesn't have a model
            TypeError: If both ``fold_context`` and ``_fold_context`` are given

        Examples:
            >>> wf = (
            ...     workflow()
            ...     .add_formula("sales ~ price")
            ...     .add_model(linear_reg().set_engine("sklearn"))
            ... )
            >>> wf_fit = wf.fit(train_data, verbose=True)
        """
        _fold_context = _resolve_fold_context(fold_context, _fold_context)

        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")

        if self.spec is None:
            raise ValueError("Workflow must have a model specification")

        calibration_frame = None
        if self.post is not None and self.post.calibrate is not None:
            data, calibration_frame = resolve_calibration_frames(
                data, data_calibration, self.post.calibration_prop
            )
        elif data_calibration is not None:
            raise ValueError("data_calibration requires add_postprocessor(calibrate=...)")

        if verbose:
            model_name = getattr(self.spec, "model_type", "model")
            engine_name = getattr(self.spec, "engine", "default")
            print(f"Fitting workflow: {model_name} ({engine_name})")
            print(f"  Data: {data.shape[0]:,} rows, {data.shape[1]:,} columns")

        # Store original training data for engines that need raw datetime/categorical values
        original_data = data.copy()

        # Handle preprocessor
        if self.preprocessor is not None:
            if isinstance(self.preprocessor, str):
                # It's a formula - pass directly to model
                formula = self.preprocessor
                processed_data = data
                fitted_preprocessor = self.preprocessor
            elif isinstance(self.preprocessor, Recipe):
                # It's a recipe - prep and bake
                # Use pre-prepared recipe if available (optimization)
                prep_outcome = None
                # Stamp the detected outcome only when a step would drop every
                # numeric column it sees (PCA). A normalize-only recipe keeps
                # the historical selector behaviour: without a formula, the
                # first numeric column is still scaled.
                if self.preprocessor.formula is None and self._recipe_replaces_numeric_columns(
                    self.preprocessor
                ):
                    try:
                        prep_outcome = self._detect_outcome(data)
                    except ValueError:
                        prep_outcome = None
                if _prepared_recipe is not None:
                    if verbose:
                        print("  Preprocessing: using cached recipe")
                    prepared_recipe = _prepared_recipe  # Skip prep, use cached
                    if _fold_context is not None:
                        # A cached recipe keeps the context it was prepped with;
                        # stamp the CURRENT fold on a shallow copy so bake-time
                        # steps see this fold (caller's object stays untouched).
                        prepared_recipe = copy.copy(_prepared_recipe)
                        prepared_recipe.fold_context = _fold_context
                else:
                    if verbose:
                        n_steps = (
                            len(self.preprocessor.steps)
                            if hasattr(self.preprocessor, "steps")
                            else 0
                        )
                        print(f"  Preprocessing: prep recipe ({n_steps} steps)...")
                    if prep_outcome is not None:
                        prepared_recipe = self.preprocessor.prep(
                            data, fold_context=_fold_context, outcome=prep_outcome
                        )
                    else:
                        prepared_recipe = self.preprocessor.prep(data, fold_context=_fold_context)
                if verbose:
                    print("  Preprocessing: bake...")
                processed_data = prepared_recipe.bake(data)
                processed_data = attach_source_dates(processed_data, original_data)
                if verbose:
                    print(
                        f"  Preprocessed: {processed_data.shape[0]:,} rows, {processed_data.shape[1]:,} columns"
                    )

                # Check if recipe has an explicit formula
                if self.preprocessor.formula is not None:
                    outcome_col = self.preprocessor._extract_outcome_from_formula()
                    formula = _recipe_model_formula(
                        self.preprocessor.formula, outcome_col, processed_data, data.columns
                    )
                    fitted_preprocessor = prepared_recipe
                else:
                    # Auto-detect outcome column
                    # Try common names first, then use first numeric column
                    outcome_col = None
                    found = [
                        name
                        for name in ("y", "target", "outcome")
                        if name in processed_data.columns
                    ]
                    if len(found) > 1:
                        raise ValueError(
                            "Could not auto-detect the outcome column: several conventional "
                            f"outcome names are columns ({found}). Declare the outcome with "
                            "add_formula('y ~ ...'), recipe('y ~ ...', data) or a "
                            "recipe 'outcome' role."
                        )
                    if found:
                        outcome_col = found[0]

                    # If no common name found, use the first column from original data
                    # that's still present and numeric
                    if outcome_col is None:
                        for col in data.columns:
                            if col in processed_data.columns and pd.api.types.is_numeric_dtype(
                                processed_data[col]
                            ):
                                outcome_col = col
                                break

                    if outcome_col is None:
                        raise ValueError(
                            "Could not auto-detect outcome column. Please ensure your data has "
                            "a column named 'y', 'target', or 'outcome', or that the first numeric "
                            "column is the outcome variable."
                        )

                    warnings.warn(
                        f"No formula provided. Auto-detected '{outcome_col}' as outcome column. "
                        f"Use add_formula() to specify explicitly.",
                        UserWarning,
                        stacklevel=2,
                    )

                    # Build explicit formula from recipe-processed columns
                    # Exclude datetime columns - they should be indices, not predictors
                    predictor_cols = [
                        col
                        for col in processed_data.columns
                        if col != outcome_col
                        and not pd.api.types.is_datetime64_any_dtype(processed_data[col])
                    ]
                    if len(predictor_cols) == 0:
                        raise ValueError("No predictor columns found after recipe preprocessing")

                    # Quote every name formulaic cannot read bare (operators, dots, spaces):
                    # a step such as step_fourier(period=365.25) emits "fourier_p365.2_k1_sin".
                    formula = f"{outcome_col} ~ {formula_rhs(predictor_cols)}"
                    fitted_preprocessor = prepared_recipe
            else:
                raise ValueError(f"Unknown preprocessor type: {type(self.preprocessor)}")
        else:
            # No preprocessor - use default formula
            raise ValueError(
                "Workflow must have a formula (via add_formula()) or recipe (via add_recipe())"
            )

        # Fit the model (data first, then formula)
        # Pass original training data for engines that need raw datetime/categorical values
        if verbose:
            print("  Fitting model...")
        model_fit = self._spec_for_fit(processed_data, formula).fit(
            processed_data, formula, original_training_data=original_data
        )
        if verbose:
            print("✓ Workflow fit complete")

        # Set model_name and model_group_name from workflow if provided
        if self.model_name is not None or self.model_group_name is not None:
            model_fit = replace(
                model_fit,
                model_name=self.model_name if self.model_name is not None else model_fit.model_name,
                model_group_name=(
                    self.model_group_name
                    if self.model_group_name is not None
                    else model_fit.model_group_name
                ),
            )

        wf_fit = WorkflowFit(
            workflow=self,
            pre=fitted_preprocessor,
            fit=model_fit,
            post=self.post,
            formula=formula,  # Store formula for easy access
        )
        # Store raw training data for lag-aware baking during evaluate()
        wf_fit._raw_training_data = original_data
        if calibration_frame is not None:
            wf_fit.calibrator = _estimate_fit_calibrator(wf_fit, calibration_frame)
            wf_fit.calibrator.calibration_index = calibration_frame.index.copy()
        return wf_fit

    def _nested_needs_eager_global_recipe(
        self,
        data: pd.DataFrame,
        group_col: str,
        per_group_prep: bool,
        min_group_size: int,
        allow_pooled_fallback: bool,
    ) -> bool:
        """Whether ``fit_nested`` must prep the pooled recipe before group fits.

        Shared prep (``per_group_prep=False``) always needs it. The default
        per-group path does not: undersized groups are skipped, and a group
        whose own prep raises builds the pooled recipe on demand. The pooled
        recipe is eager only when ``allow_pooled_fallback=True`` and at least
        one group is short while another is large enough to make pooling mean
        something. An all-short panel lowers ``min_group_size`` and preps each
        group on its own rows, so the pooled recipe would sit unused.
        """
        if not isinstance(self.preprocessor, Recipe):
            return False
        if not per_group_prep:
            return True
        if not allow_pooled_fallback:
            return False
        sizes = data[group_col].value_counts(dropna=False)
        if len(sizes) == 0:
            return False
        n_short = int((sizes < min_group_size).sum())
        all_short = n_short == len(sizes)
        return n_short > 0 and not all_short

    def _prep_nested_global_recipe(
        self,
        data: pd.DataFrame,
        group_col: str,
        outcome_col: Optional[str],
    ):
        """Prep the pooled recipe on the full panel, matching the historical column set."""
        needs_outcome = self._recipe_requires_outcome(self.preprocessor)
        global_is_univariate = self._is_univariate_numeric(
            data.drop(columns=[group_col]), outcome_col
        )
        names_outcome = self._recipe_names_outcome(
            self.preprocessor, data.drop(columns=[group_col]), outcome_col
        )
        if names_outcome and getattr(self.preprocessor, "formula", None) is None:
            return self.preprocessor.prep(data.drop(columns=[group_col]), outcome=outcome_col)
        if needs_outcome or global_is_univariate or names_outcome:
            return self.preprocessor.prep(data.drop(columns=[group_col]))
        return self.preprocessor.prep(data.drop(columns=[outcome_col, group_col]))

    @staticmethod
    def _group_frames(data: pd.DataFrame, group_col: str, groups) -> list:
        """Split ``data`` once per group.

        ``groupby`` walks the frame a single time. Repeated boolean masks
        rescan every row for every group. ``dropna=False`` keeps a missing
        group label, which ``Series.unique`` also returns.

        ``take`` on the precomputed row positions builds each frame directly.
        On 200 groups x 120,000 rows (Apple M1, pandas 3.0.6) that was 0.025s
        against 0.069s for ``get_group(...).copy()`` and 0.281s for boolean
        masks. ``take`` returns a new frame, so later in-place edits stay
        inside that group.
        """
        positions = data.groupby(group_col, sort=False, dropna=False).indices
        frames = []
        for group in groups:
            # A NaN key does not match itself in a dict lookup.
            if pd.isna(group):
                frame = data.loc[data[group_col].isna()].copy()
            else:
                frame = data.take(positions[group])
            frames.append((group, frame))
        return frames

    def _fit_single_group(
        self,
        group,
        group_data: pd.DataFrame,
        group_col: str,
        per_group_prep: bool,
        min_group_size: int,
        global_recipe: Optional[PreparedRecipe],
        outcome_col_global: Optional[str],
        allow_pooled_fallback: bool = False,
    ) -> Tuple[Any, Any, pd.DataFrame, Optional[str]]:
        """
        Fit model for a single group.

        Helper function for parallel execution in fit_nested.

        Args:
            group: Group identifier
            group_data: Data for this group
            group_col: Name of group column
            per_group_prep: Whether to use per-group preprocessing
            min_group_size: Minimum size for per-group preprocessing
            global_recipe: Pre-prepared global recipe (if any)
            outcome_col_global: Outcome column name
            allow_pooled_fallback: If False (default), skip undersized groups
                rather than baking them through a recipe prepped on other groups.

        Returns:
            Tuple of (group_fit, group_recipe, group_train_data, error_msg)
        """
        try:
            # Import WorkflowFit at function level (needed in multiple paths)
            from py_workflows.workflow import WorkflowFit

            # Store original group training data (will be updated after baking if recipe is used)
            group_train_data = group_data.copy()

            # Helper to restore date column after recipe baking
            def _restore_dates_to_processed(processed_df, original_df):
                """Restore dates onto baked rows.

                Leading lag drops still use the tail. Interior drops keep their
                original labels, so those dates are joined by index instead of
                taking the last N rows.
                """
                if "date" in processed_df.columns:
                    return processed_df
                if "date" in original_df.columns:
                    return restore_dates(processed_df, original_df, "date")
                if isinstance(original_df.index, pd.DatetimeIndex):
                    result = processed_df.copy()
                    source = pd.Series(original_df.index, index=original_df.index)
                    result["date"] = align_values_to_frame(source, processed_df)
                    return result
                return attach_source_dates(processed_df, original_df)

            # Determine if we should use per-group preprocessing
            use_group_recipe = per_group_prep and len(group_data) >= min_group_size

            if not use_group_recipe and per_group_prep and len(group_data) < min_group_size:
                skip_msg, pooled_msg = undersized_group_messages(
                    group, len(group_data), min_group_size
                )
                if not allow_pooled_fallback:
                    warnings.warn(skip_msg, UserWarning)
                    return (None, None, None, f"__skip_undersized__:{skip_msg}")
                warnings.warn(pooled_msg, UserWarning)

            # For recursive models, set date as index if needed
            is_recursive = self.spec and self.spec.model_type == "recursive_reg"
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[group_col])
            else:
                group_data_no_group = group_data.drop(columns=[group_col])

            # Detect outcome column
            outcome_col = (
                self._get_outcome_from_recipe(self.preprocessor)
                if isinstance(self.preprocessor, Recipe)
                else None
            )
            if outcome_col is None:
                outcome_col = outcome_col_global or self._detect_outcome(group_data_no_group)

            # R2: detect a univariate group (outcome is the only numeric column).
            # When True, every prep/bake branch below must thread the outcome
            # through so autoregressive steps lag it (mirrors the non-nested
            # fit() path). Multivariate groups keep the outcome out of
            # predictor-derived features (leak protection intact).
            is_univariate = self._is_univariate_numeric(group_data_no_group, outcome_col)
            # A step that names the outcome (step_lag(["sales"]), all_numeric())
            # needs it through prep and bake too, exactly like a univariate
            # group; otherwise the lag silently has nothing to lag.
            names_outcome = isinstance(self.preprocessor, Recipe) and self._recipe_names_outcome(
                self.preprocessor, group_data_no_group, outcome_col
            )
            keep_outcome = is_univariate or names_outcome
            recipe_formula = (
                self.preprocessor.formula if isinstance(self.preprocessor, Recipe) else None
            )
            # The outcome now reaches prep: a recipe without a formula must be
            # told which column it is, or a later default-selector step (PCA)
            # would take it as a predictor (fit() stamps it the same way).
            prep_kwargs = (
                {"outcome": outcome_col} if names_outcome and recipe_formula is None else {}
            )

            # Fit based on preprocessing strategy
            if use_group_recipe:
                # Prep recipe on THIS group's data only.
                # Track whether prep succeeded so we know whether to use the consistent
                # predictor-only bake path or the generic _prep_and_bake_with_outcome path.
                needs_outcome = self._recipe_requires_outcome(self.preprocessor)
                # R2: univariate groups must prep WITH the outcome too, so the
                # selector's all_numeric() fallback fires and steps lag the
                # outcome (there are no numeric predictors to lag otherwise).
                prep_with_outcome = needs_outcome or keep_outcome
                group_prep_succeeded = False
                predictors_only = group_data_no_group.drop(columns=[outcome_col])
                try:
                    if prep_with_outcome:
                        # Supervised selection OR univariate series: prep (and later
                        # bake) with the outcome present so steps like step_vip /
                        # step_boruta can see the target, and so univariate
                        # autoregressive steps (step_lag/…) lag the outcome.
                        group_recipe = self.preprocessor.prep(group_data_no_group, **prep_kwargs)
                    else:
                        # Multivariate unsupervised steps: prep on predictors-only so no
                        # step ever sees the outcome during prep.  The bake below uses
                        # the same column set.
                        group_recipe = self.preprocessor.prep(predictors_only)
                    group_prep_succeeded = True
                except (NameError, AttributeError, ImportError, SyntaxError):
                    # F-031: programming errors (a typo, a missing import, a broken
                    # step implementation) must NOT be masked as a benign "recipe
                    # prep failed, falling back" warning — that hides real bugs and
                    # silently degrades every group to the global recipe. Re-raise.
                    raise
                except Exception as e:
                    # The pooled recipe is built lazily when this group is the
                    # first one that cannot prep itself. Building it up front
                    # refits every step on the full panel even when every group
                    # is large enough to keep its own recipe.
                    if global_recipe is None:
                        return (
                            None,
                            None,
                            None,
                            f"__deferred_global_prep__:{e}",
                        )
                    warnings.warn(
                        f"Recipe prep failed for group '{group}': {str(e)}\n"
                        f"Falling back to global recipe for this group.",
                        UserWarning,
                    )
                    group_recipe = global_recipe

                # Bake with the column set that is consistent with what the recipe was prepped on.
                #
                #   prep_with_outcome=True (supervised OR univariate), group prep succeeded:
                #       prepped on group_data_no_group (outcome present) → bake with same data
                #       via _prep_and_bake_with_outcome(force_with_outcome=keep_outcome).
                #
                #   prep_with_outcome=False (multivariate unsupervised), group prep succeeded:
                #       prepped on predictors_only (no outcome) → bake on predictors_only,
                #       then reattach outcome so downstream sees a complete frame.
                #       This prevents any step from encountering the outcome for the first time
                #       at bake when it never saw it during prep.
                #
                #   fallback to global_recipe:
                #       global recipe handles its own prep/bake column contract via
                #       _prep_and_bake_with_outcome (which re-checks needs_outcome internally;
                #       force_with_outcome=keep_outcome keeps the univariate frame intact).
                if group_prep_succeeded and not prep_with_outcome:
                    from py_recipes.recipe import PreparedRecipe as _PreparedRecipe

                    if isinstance(group_recipe, _PreparedRecipe):
                        baked_predictors = group_recipe.bake(predictors_only)
                    else:
                        baked_predictors = group_recipe.prep(predictors_only).bake(predictors_only)
                    # Reattach outcome, aligned by surviving index (handles step_naomit etc.)
                    outcome_series = group_data_no_group[outcome_col]
                    processed_data = baked_predictors.copy()
                    processed_data[outcome_col] = outcome_series.loc[baked_predictors.index].values
                else:
                    # prep_with_outcome=True path (supervised or univariate), or
                    # fallback to global_recipe: _prep_and_bake_with_outcome handles
                    # outcome column management. force_with_outcome=keep_outcome
                    # ensures the univariate frame is baked WITH the outcome so its
                    # autoregressive features survive.
                    processed_data = self._prep_and_bake_with_outcome(
                        group_recipe,
                        group_data_no_group,
                        outcome_col,
                        force_with_outcome=keep_outcome,
                    )

                # Restore dates and store processed data for date extraction in extract_outputs()
                group_train_data = _restore_dates_to_processed(processed_data, group_data)

                # Build formula from the recipe's own formula (as fit() does)
                formula = _recipe_model_formula(
                    recipe_formula, outcome_col, processed_data, group_data_no_group.columns
                )

                # Fit model - pass group_train_data (processed data with dates) for correct date extraction
                model_fit = self._spec_for_fit(processed_data, formula).fit(
                    processed_data, formula, original_training_data=group_train_data
                )

                # Set model names
                if self.model_name is not None or self.model_group_name is not None:
                    model_fit = replace(
                        model_fit,
                        model_name=(
                            self.model_name if self.model_name is not None else model_fit.model_name
                        ),
                        model_group_name=(
                            self.model_group_name
                            if self.model_group_name is not None
                            else model_fit.model_group_name
                        ),
                    )

                # Wrap in WorkflowFit
                # M-W2: flag reflects how `group_recipe` was actually prepped.
                # If the recipe needs the outcome (supervised feature selection)
                # OR the group is univariate (R2), it was prepped WITH outcome,
                # so evaluate() must NOT re-separate it.
                group_fit = WorkflowFit(
                    workflow=self,
                    pre=group_recipe,
                    fit=model_fit,
                    post=self.post,
                    formula=formula,
                    recipe_prepped_without_outcome=not prep_with_outcome,
                )
                # Store raw training data for lag-aware baking during evaluate()
                group_fit._raw_training_data = group_data

            elif per_group_prep:
                # Small group - use global recipe
                group_recipe = global_recipe

                # M-W2: global_recipe's prep path branches on needs_outcome —
                # mirror that here so the flag matches reality. R2: a univariate
                # group was baked WITH the outcome (the global recipe is prepped
                # with the outcome for a univariate panel), so fold it into the
                # flag too.
                try:
                    needs_outcome_fallback = self._recipe_requires_outcome(self.preprocessor)
                except Exception:
                    needs_outcome_fallback = False
                fallback_with_outcome = needs_outcome_fallback or keep_outcome

                # Bake data with global recipe. force_with_outcome=keep_outcome
                # keeps the univariate frame intact so outcome lags survive.
                processed_data = self._prep_and_bake_with_outcome(
                    global_recipe,
                    group_data_no_group,
                    outcome_col,
                    force_with_outcome=keep_outcome,
                )

                # Restore dates and store processed data for date extraction in extract_outputs()
                group_train_data = _restore_dates_to_processed(processed_data, group_data)

                # Build formula from the recipe's own formula (as fit() does)
                formula = _recipe_model_formula(
                    recipe_formula, outcome_col, processed_data, group_data_no_group.columns
                )

                # Fit model - pass group_train_data (processed data with dates) for correct date extraction
                model_fit = self._spec_for_fit(processed_data, formula).fit(
                    processed_data, formula, original_training_data=group_train_data
                )

                # Set model names
                if self.model_name is not None or self.model_group_name is not None:
                    model_fit = replace(
                        model_fit,
                        model_name=(
                            self.model_name if self.model_name is not None else model_fit.model_name
                        ),
                        model_group_name=(
                            self.model_group_name
                            if self.model_group_name is not None
                            else model_fit.model_group_name
                        ),
                    )

                # Wrap in WorkflowFit
                # M-W2: flag reflects how global_recipe was actually prepped.
                group_fit = WorkflowFit(
                    workflow=self,
                    pre=global_recipe,
                    fit=model_fit,
                    post=self.post,
                    formula=formula,
                    recipe_prepped_without_outcome=not fallback_with_outcome,
                )
                # Store raw training data for lag-aware baking during evaluate()
                group_fit._raw_training_data = group_data

            else:
                # Standard shared preprocessing
                if global_recipe is not None:
                    # Recipe-based. force_with_outcome=keep_outcome (R2) keeps the
                    # univariate frame's outcome lags intact through the bake.
                    processed_data = self._prep_and_bake_with_outcome(
                        global_recipe,
                        group_data_no_group,
                        outcome_col,
                        force_with_outcome=keep_outcome,
                    )

                    # Restore dates and store processed data for date extraction in extract_outputs()
                    group_train_data = _restore_dates_to_processed(processed_data, group_data)

                    # Build formula from the recipe's own formula (as fit() does)
                    formula = _recipe_model_formula(
                        recipe_formula, outcome_col, processed_data, group_data_no_group.columns
                    )

                    # Fit model - pass group_train_data (processed data with dates) for correct date extraction
                    model_fit = self._spec_for_fit(processed_data, formula).fit(
                        processed_data, formula, original_training_data=group_train_data
                    )

                    # Set model names
                    if self.model_name is not None or self.model_group_name is not None:
                        model_fit = replace(
                            model_fit,
                            model_name=(
                                self.model_name
                                if self.model_name is not None
                                else model_fit.model_name
                            ),
                            model_group_name=(
                                self.model_group_name
                                if self.model_group_name is not None
                                else model_fit.model_group_name
                            ),
                        )

                    # Wrap in WorkflowFit
                    group_fit = WorkflowFit(
                        workflow=self,
                        pre=global_recipe,
                        fit=model_fit,
                        post=self.post,
                        formula=formula,
                    )
                    # Store raw training data for lag-aware baking during evaluate()
                    group_fit._raw_training_data = group_data
                    group_recipe = global_recipe
                else:
                    # Formula-based - self.fit() already stores _raw_training_data
                    group_fit = self.fit(group_data_no_group)
                    group_recipe = None

            return (group_fit, group_recipe, group_train_data, None)

        except Exception as e:
            error_msg = f"Group '{group}' failed with error: {str(e)}"
            return (None, None, None, error_msg)

    def fit_nested(
        self,
        data: pd.DataFrame,
        group_col: str,
        per_group_prep: bool = True,
        min_group_size: int = 30,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        allow_pooled_fallback: bool = False,
    ) -> "NestedWorkflowFit":
        """
        Fit separate models for each group in the data (panel/grouped modeling).

        This method fits one independent model per group value, useful for:
        - Multi-store sales forecasting (one model per store)
        - Multi-product demand forecasting (one model per product)
        - Multi-region time series (one model per region)

        Args:
            data: Training data DataFrame with group column
            group_col: Column name containing group identifiers
            per_group_prep: If True, prep recipe separately for each group.
                           Enables group-specific feature engineering (PCA, feature selection).
                           Default: True (each group gets optimized preprocessing).
            min_group_size: Minimum samples required for per-group preprocessing.
                           Groups smaller than this are skipped unless
                           ``allow_pooled_fallback=True``, or every group is
                           below the threshold. In that all-short case each
                           group is prepped on its own rows (there is no larger
                           group to pool). Default: 30.
            allow_pooled_fallback: If False (default), undersized groups are
                           skipped rather than baked through a recipe prepped on
                           all groups pooled. If True, restore the legacy pooled
                           fallback; the warning then states that other groups'
                           rows (and their targets, for supervised steps) entered
                           the fallback recipe.
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
                    OOM guard: when the group count is large (>= OOM_GROUP_THRESHOLD,
                    default 120), the worker count is automatically capped to
                    MAX_WORKERS_LARGE_GROUPS (default 4) with a warning, so n_jobs=-1
                    cannot OOM. Pass n_jobs=1 for sequential, or an explicit small N
                    to silence the warning.
            verbose: If True, display progress messages

        Returns:
            NestedWorkflowFit containing dict of fitted models per group

        Raises:
            ValueError: If group_col not in data or workflow doesn't have model

        Examples:
            >>> # Fit separate models for each store (shared preprocessing)
            >>> wf = (
            ...     workflow()
            ...     .add_formula("sales ~ date")
            ...     .add_model(recursive_reg(base_model=rand_forest(), lags=7))
            ... )
            >>> nested_fit = wf.fit_nested(data, group_col="store_id")
            >>>
            >>> # Fit with parallel execution
            >>> nested_fit = wf.fit_nested(data, group_col="store_id", n_jobs=-1, verbose=True)
            >>>
            >>> # Fit with per-group feature engineering (e.g., PCA)
            >>> wf_pca = (
            ...     workflow()
            ...     .add_recipe(recipe().step_pca(num_comp=5))
            ...     .add_model(linear_reg())
            ... )
            >>> nested_fit = wf_pca.fit_nested(
            ...     data,
            ...     group_col="store_id",
            ...     per_group_prep=True,  # Each group gets own PCA components
            ...     n_jobs=4  # Use 4 cores
            ... )
            >>>
            >>> # Predict for all groups
            >>> predictions = nested_fit.predict(test_data)
            >>> # Extract outputs with group column
            >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        """
        return _fit_nested_owner(
            self,
            data,
            group_col,
            per_group_prep=per_group_prep,
            min_group_size=min_group_size,
            n_jobs=n_jobs,
            verbose=verbose,
            allow_pooled_fallback=allow_pooled_fallback,
        )

    def fit_global(
        self,
        data: pd.DataFrame,
        group_col: str,
        verbose: bool = False,
        _fold_context=None,
        fold_context=None,
    ) -> "WorkflowFit":
        """
        Fit a single global model using group as a feature.

        This method fits one model using all groups together, with the group
        column as an additional predictor. Useful when:
        - Groups share common patterns
        - Insufficient data per group for separate models
        - Want to capture cross-group effects

        Args:
            data: Training data DataFrame with group column
            group_col: Column name containing group identifiers (used as feature)
            verbose: If True, display progress messages during fitting
            _fold_context: Legacy alias for ``fold_context`` (the resampling loops
                such as ``WorkflowSet.fit_global_resamples`` pass this name).
            fold_context: Optional FoldContext (or VintageContext) threaded to
                ``fit()`` so fold-aware recipe steps see their CV position.

        Returns:
            WorkflowFit with group column included as predictor

        Raises:
            ValueError: If group_col not in data or workflow doesn't have model
            TypeError: If both ``fold_context`` and ``_fold_context`` are given

        Examples:
            >>> # Fit single model using store_id as a feature
            >>> wf = (
            ...     workflow()
            ...     .add_formula("sales ~ date + store_id")
            ...     .add_model(rand_forest())
            ... )
            >>> global_fit = wf.fit_global(data, group_col="store_id", verbose=True)
            >>>
            >>> # Group column is automatically included as predictor
            >>> predictions = global_fit.predict(test_data)
        """
        fold_context = _resolve_fold_context(fold_context, _fold_context)

        if self.spec is None:
            raise ValueError("Workflow must have a model specification")

        if group_col not in data.columns:
            raise ValueError(f"Group column '{group_col}' not found in data")

        if verbose:
            n_groups = data[group_col].nunique()
            model_name = getattr(self.spec, "model_type", "model")
            print(f"Fitting global model: {model_name}")
            print(f"  Data: {data.shape[0]:,} rows, {data.shape[1]:,} columns")
            print(f"  Groups: {n_groups} unique values in '{group_col}'")

        # For hierarchical Bayesian models, add group_col to spec args
        if self.spec.engine == "pymc_hierarchical":
            from dataclasses import replace

            updated_spec = replace(self.spec, args={**self.spec.args, "group_col": group_col})
            updated_workflow = replace(self, spec=updated_spec)
            fit_result = updated_workflow.fit(data, verbose=verbose, fold_context=fold_context)
            # Mark this as a global fit and store the group column
            fit_result.is_global_fit = True
            fit_result.group_col = group_col
            fit_result._train_group_values = (
                data[[group_col]].copy() if group_col in data.columns else None
            )
            return fit_result
        # Update formula to include group column as a feature
        elif isinstance(self.preprocessor, str):
            formula = self.preprocessor

            # Validate formula structure
            if "~" not in formula:
                raise ValueError(f"Invalid formula format: {formula}. Formula must contain '~'")

            # Robust formula parsing with whitespace normalization
            lhs, rhs = formula.split("~", 1)
            outcome = lhs.strip()
            predictors = rhs.strip()

            # For panel_reg models, do NOT add group_col to formula
            # The group column is used internally but not as a predictor
            if self.spec and self.spec.model_type == "panel_reg":
                # Keep original formula, just store group_col in spec args
                updated_formula = formula
            else:
                # For other models (like linear_reg with fit_global), add group_col to formula
                # Check if group_col is already in the formula
                # Split predictors on '+' and check each term
                predictor_terms = [term.strip() for term in predictors.split("+")]

                if group_col in predictor_terms or predictors == ".":
                    # group_col already in formula or using "." notation (includes all columns)
                    updated_formula = formula
                else:
                    # Add group_col explicitly
                    updated_formula = f"{outcome} ~ {predictors} + {group_col}"

            # Update workflow with new formula and store group_col in spec for panel models
            updated_workflow = self.update_formula(updated_formula)
            # For panel models, store group_col in spec args so engine can access it
            if updated_workflow.spec and updated_workflow.spec.model_type == "panel_reg":
                updated_workflow = Workflow(
                    preprocessor=updated_workflow.preprocessor,
                    spec=updated_workflow.spec.set_args(_group_col=group_col),
                    post=updated_workflow.post,
                    case_weights=updated_workflow.case_weights,
                    model_name=updated_workflow.model_name,
                    model_group_name=updated_workflow.model_group_name,
                )
            fit_result = updated_workflow.fit(data, verbose=verbose, fold_context=fold_context)
            # Mark this as a global fit and store the group column
            fit_result.is_global_fit = True
            fit_result.group_col = group_col
            # Store group column values from training data (indexed by original data index)
            fit_result._train_group_values = (
                data[[group_col]].copy() if group_col in data.columns else None
            )
            return fit_result
        elif isinstance(self.preprocessor, Recipe):
            # For recipes, group column will be included automatically if present in data
            # For panel models or hierarchical engines, store group_col in spec args
            if self.spec and (
                self.spec.model_type == "panel_reg" or self.spec.engine == "pymc_hierarchical"
            ):
                updated_workflow = Workflow(
                    preprocessor=self.preprocessor,
                    spec=(
                        self.spec.set_args(_group_col=group_col)
                        if self.spec.model_type == "panel_reg"
                        else self.spec.set_args(group_col=group_col)
                    ),
                    post=self.post,
                    case_weights=self.case_weights,
                    model_name=self.model_name,
                    model_group_name=self.model_group_name,
                )
                fit_result = updated_workflow.fit(data, verbose=verbose, fold_context=fold_context)
            else:
                fit_result = self.fit(data, verbose=verbose, fold_context=fold_context)
            # Mark this as a global fit and store the group column
            fit_result.is_global_fit = True
            fit_result.group_col = group_col
            # Store group column values from training data (indexed by original data index)
            fit_result._train_group_values = (
                data[[group_col]].copy() if group_col in data.columns else None
            )
            return fit_result
        else:
            raise ValueError("Workflow must have a formula or recipe preprocessor")
