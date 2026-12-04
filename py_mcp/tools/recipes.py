"""
Recipe, formula generation, workflow validation, and recipe recommendation tools.

Provides build_recipe (preview recipe transformations), generate_formula
(auto-generate R-style formulas), validate_workflow (dry-run validation),
and recommend_recipe_steps (data-driven recipe step recommendations).
"""

import inspect
import json
import logging
from typing import Literal

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_max_rows, dataframe_to_markdown
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.recipes")


# ---------------------------------------------------------------------------
# Constants and helpers for recommend_recipe_steps
# ---------------------------------------------------------------------------

from py_mcp.recommend_engine import (
    MODEL_GROUPS as _MODEL_GROUPS,
    VALID_INTENTS as _VALID_INTENTS,
    analyze_columns as _analyze_columns,
    build_recommendations as _build_recommendations,
    get_model_group as _get_model_group,
)


def _resolve_step_kwargs(rec, step_method, columns, params: dict) -> dict:
    """Bind ``columns`` (and, where required, ``outcome``) to the correct
    keyword argument of a Recipe step method, instead of assuming ``columns``
    is always the first positional parameter.

    Recipe.step_* methods do not share a common signature: ~68 accept
    ``columns`` first (e.g. step_normalize), some accept it further along
    (e.g. step_vif's first param is ``threshold``), ~70 supervised-selection
    steps (step_pvalue, step_boruta, step_select_corr, ...) take a required
    ``outcome`` as their first parameter and have no ``columns`` concept at
    all -- they select from every available predictor relative to the
    outcome -- and a handful of feature-construction steps take neither
    (step_date's first param is the singular ``column``, step_mutate takes
    ``transformations``, etc). Binding the caller's ``columns`` value
    positionally into whichever parameter happens to come first silently
    corrupts the call for every method outside the first group: a scalar
    ``outcome``/``threshold`` receives a list, and if the caller also passes
    the true parameter by name in ``params`` (the natural way to satisfy a
    required ``outcome``), the call raises "got multiple values for
    argument". Introspecting the real signature and binding by name avoids
    both failure modes.
    """
    kwargs = dict(params)
    sig_params = inspect.signature(step_method).parameters

    if columns is not None and "columns" in sig_params:
        kwargs.setdefault("columns", columns)

    outcome_param = sig_params.get("outcome")
    if outcome_param is not None and outcome_param.default is inspect.Parameter.empty:
        kwargs.setdefault("outcome", rec._extract_outcome_from_formula())

    return kwargs


def _apply_recipe_steps(rec, steps: list[dict]):
    """Apply a list of step dicts to a Recipe, returning the modified Recipe.

    Parameters
    ----------
    rec : Recipe
        An unprepped Recipe instance.
    steps : list[dict]
        Each dict: {"step": "step_normalize", "columns": ["x1"], "params": {}}

    Returns
    -------
    Recipe
        The recipe with all steps added.
    """
    for step_spec in steps:
        step_name = step_spec.get("step")
        if not step_name:
            raise MCPToolError(
                "Recipe step missing 'step' key",
                "Each step dict must have a 'step' key",
                "Example: {'step': 'step_normalize', 'columns': ['x1']}. Use list_recipe_steps to see available steps",
            )
        # H-1: omitted/empty columns must be None so the step's default
        # selector (all_numeric_predictors + univariate fallback) applies.
        # An explicit [] resolves to zero columns -> silent no-op step.
        columns = step_spec.get("columns") or None
        params = step_spec.get("params", {})
        # Recipe.step_corr is the unsupervised filter (no outcome).
        # step_select_corr(outcome) is the supervised filter. The wide-data
        # recommendation emits "step_corr", which now calls Recipe.step_corr.
        step_method = getattr(rec, step_name, None)
        if step_method is None:
            raise MCPToolError(
                f"Unknown recipe step '{step_name}'",
                "No method with that name exists on the Recipe class",
                "Use list_recipe_steps to see available steps",
            )
        kwargs = _resolve_step_kwargs(rec, step_method, columns, params)
        rec = step_method(**kwargs)
    return rec


@mcp.tool()
@handle_tool_error
def build_recipe(
    ctx: Context,
    dataset_id: str,
    formula: str,
    steps: list[dict],
    preview_rows: int = 10,
) -> str:
    """Create a Recipe from formula + steps, prep it, and preview the baked data.

    This is a preview-only tool -- the recipe is not stored. Use it to verify
    that preprocessing steps produce the expected transformations before
    building a full workflow.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".
    steps : list[dict]
        Recipe steps. Each dict has keys "step", "columns", "params".
        Example: [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]
    preview_rows : int
        Number of rows to show in the baked data preview (default 10).

    Returns
    -------
    str
        Markdown summary with steps applied, original/baked shapes, and data preview.
    """
    from py_recipes.recipe import Recipe

    df = ctx.lifespan_context.datasets.get(dataset_id)

    # Build and prep recipe
    rec = Recipe(formula, df)
    rec = _apply_recipe_steps(rec, steps)
    rec = rec.prep(df)
    baked = rec.bake(df)

    # Build response
    step_names = [s.get("step", "?") for s in steps]
    parts = [
        "### Recipe Preview",
        "",
        f"**Formula**: `{formula}`",
        f"**Steps**: {', '.join(step_names)}",
        f"**Original shape**: {df.shape[0]} rows x {df.shape[1]} columns",
        f"**Baked shape**: {baked.shape[0]} rows x {baked.shape[1]} columns",
        "",
    ]

    # Column diff
    orig_cols = set(df.columns)
    baked_cols = set(baked.columns)
    new_cols = baked_cols - orig_cols
    removed_cols = orig_cols - baked_cols
    if new_cols:
        parts.append(f"**New columns**: {', '.join(sorted(new_cols))}")
    if removed_cols:
        parts.append(f"**Removed columns**: {', '.join(sorted(removed_cols))}")
    if new_cols or removed_cols:
        parts.append("")

    parts.append(dataframe_to_markdown(baked, max_rows=preview_rows, title="Baked Data Preview"))

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def generate_formula(
    ctx: Context,
    dataset_id: str,
    outcome: str,
    predictors: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    include_interactions: bool = False,
) -> str:
    """Auto-generate R-style formulas from dataset columns.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    outcome : str
        Name of the outcome/target column.
    predictors : list[str], optional
        Explicit predictor columns. If None, uses all columns except outcome
        and exclude_columns (datetime columns are auto-excluded).
    exclude_columns : list[str], optional
        Columns to exclude from predictors (in addition to outcome).
    include_interactions : bool
        If True, generate an interaction formula (using *) in addition to
        the additive formula.

    Returns
    -------
    str
        Markdown with generated formulas and column information.
    """
    df = ctx.lifespan_context.datasets.get(dataset_id)

    if outcome not in df.columns:
        raise MCPToolError(
            f"Outcome column '{outcome}' not found in dataset",
            f"Available columns: {list(df.columns)}",
            "Check the column name spelling",
        )

    exclude = set(exclude_columns or [])
    exclude.add(outcome)

    if predictors is None:
        # Auto-detect: all columns except outcome, excluded, and datetime
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        predictors = [c for c in df.columns if c not in exclude and c not in datetime_cols]
        auto_excluded_dt = datetime_cols
    else:
        # Validate explicit predictors exist
        missing = [p for p in predictors if p not in df.columns]
        if missing:
            raise MCPToolError(
                f"Predictor columns not found: {missing}",
                f"Available columns: {list(df.columns)}",
                "Check the column name spelling",
            )
        auto_excluded_dt = []

    if not predictors:
        raise MCPToolError(
            "No predictor columns available after exclusions",
            "All columns were excluded or are datetime type",
            "Specify predictors explicitly",
        )

    # Build formulas
    additive_formula = f"{outcome} ~ {' + '.join(predictors)}"
    dot_formula = f"{outcome} ~ ."

    parts = [
        "### Generated Formulas",
        "",
        f"**Outcome**: `{outcome}` ({df[outcome].dtype})",
        f"**Predictors** ({len(predictors)}): {', '.join(predictors)}",
        "",
        "#### Additive Formula",
        f"```\n{additive_formula}\n```",
        "",
        "#### Dot Notation (all predictors)",
        f"```\n{dot_formula}\n```",
    ]

    if include_interactions and len(predictors) >= 2:
        interaction_formula = f"{outcome} ~ {' * '.join(predictors)}"
        parts.append("")
        parts.append("#### Interaction Formula")
        parts.append(f"```\n{interaction_formula}\n```")

    # Gate: every generated formula must pass the same allowlist the modelling
    # layer enforces, so an unusable name (spaces, operators, I(), dunders) is
    # reported here, with a suggestion, rather than failing later at fit time.
    from py_hardhat.formula_safety import check_formula

    safety = check_formula(additive_formula, list(df.columns))
    if include_interactions and len(predictors) >= 2:
        safety += check_formula(interaction_formula, list(df.columns))
    if safety:
        parts.append("")
        parts.append("#### Formula safety: NOT safe to use as written")
        for f in safety:
            hint = f" Did you mean `{f.suggestion}`?" if f.suggestion else ""
            parts.append(f"- `{f.token}` ({f.code}): {f.message}{hint}")
        parts.append('Rename the columns (e.g. with `transform_dataset`) or pass `Q("name")`.')

    # Additional info
    if auto_excluded_dt:
        parts.append("")
        parts.append(f"*Auto-excluded datetime columns*: {', '.join(auto_excluded_dt)}")

    if exclude_columns:
        parts.append(f"*User-excluded columns*: {', '.join(exclude_columns)}")

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def validate_workflow(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str = "sklearn",
    model_params: dict | None = None,
    recipe_steps: list[dict] | None = None,
) -> str:
    """Dry-run validation of a workflow configuration without fitting.

    Checks that the dataset, formula, model, engine, and recipe steps are all
    valid and compatible. Reports PASS/FAIL with detailed check results.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2".
    model_type : str
        Model type name, e.g. "linear_reg", "boost_tree".
    engine : str
        Engine backend, e.g. "sklearn", "xgboost".
    model_params : dict, optional
        Model hyperparameters to validate.
    recipe_steps : list[dict], optional
        Recipe steps to validate.

    Returns
    -------
    str
        Markdown report with PASS/FAIL status and individual check results.
    """
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    from py_recipes.recipe import Recipe

    checks = []
    warnings = []
    has_error = False

    # 1. Dataset check
    try:
        df = ctx.lifespan_context.datasets.get(dataset_id)
        checks.append(("Dataset exists", "PASS", f"{df.shape[0]} rows x {df.shape[1]} columns"))
    except KeyError:
        checks.append(("Dataset exists", "FAIL", f"Dataset '{dataset_id}' not found"))
        has_error = True
        # Cannot continue without data
        return _format_validation_result(checks, warnings, has_error)

    # 2. Formula column check
    outcome_col = formula.split("~")[0].strip()
    if outcome_col not in df.columns:
        checks.append(("Outcome column", "FAIL", f"'{outcome_col}' not found in data"))
        has_error = True
    else:
        checks.append(
            ("Outcome column", "PASS", f"'{outcome_col}' found ({df[outcome_col].dtype})")
        )

    rhs = formula.split("~")[1].strip() if "~" in formula else ""
    if rhs != "." and rhs:
        # Parse individual predictor terms (ignoring interactions/transforms)
        predictor_terms = [t.strip() for t in rhs.replace("*", "+").split("+")]
        # Filter out I() transforms and empty strings
        predictor_cols = [
            t for t in predictor_terms if t and not t.startswith("I(") and not t.startswith("(")
        ]
        missing_cols = [c for c in predictor_cols if c not in df.columns]
        if missing_cols:
            checks.append(("Predictor columns", "FAIL", f"Missing: {missing_cols}"))
            has_error = True
        else:
            checks.append(("Predictor columns", "PASS", f"{len(predictor_cols)} predictors found"))
    else:
        checks.append(("Predictor columns", "PASS", "Dot notation (all columns)"))

    # 3. Check for datetime in formula predictors
    if rhs != "." and rhs:
        for col in predictor_cols:
            if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
                warnings.append(
                    f"Column '{col}' is datetime type -- most models cannot handle datetime directly. "
                    "Consider using recipe steps (step_date, step_holiday) or excluding it."
                )

    # 4. Model type check
    model_engines = [(mt, eng) for mt, eng in ENGINE_REGISTRY.keys() if mt == model_type]
    if not model_engines:
        checks.append(("Model type", "FAIL", f"'{model_type}' not found in ENGINE_REGISTRY"))
        has_error = True
    else:
        available_engines = [eng for _, eng in model_engines]
        checks.append(("Model type", "PASS", f"'{model_type}' has engines: {available_engines}"))

        # 5. Engine check
        if (model_type, engine) not in ENGINE_REGISTRY:
            checks.append(
                (
                    "Engine",
                    "FAIL",
                    f"'{engine}' not registered for '{model_type}'. Available: {available_engines}",
                )
            )
            has_error = True
        else:
            checks.append(("Engine", "PASS", f"'{engine}' registered for '{model_type}'"))

    # 6. Recipe steps check
    if recipe_steps:
        rec_temp = Recipe(formula, df)
        invalid_steps = []
        valid_steps = []
        for step_spec in recipe_steps:
            step_name = step_spec.get("step", "")
            if not step_name:
                invalid_steps.append("(missing 'step' key)")
            elif not hasattr(rec_temp, step_name):
                invalid_steps.append(step_name)
            else:
                valid_steps.append(step_name)
        if invalid_steps:
            checks.append(("Recipe steps", "FAIL", f"Unknown steps: {invalid_steps}"))
            has_error = True
        else:
            checks.append(("Recipe steps", "PASS", f"{len(valid_steps)} steps valid"))
    else:
        checks.append(("Recipe steps", "PASS", "No recipe steps (formula-only workflow)"))

    # 7. Data quality warnings
    if outcome_col in df.columns:
        nan_count = df[outcome_col].isna().sum()
        if nan_count > 0:
            warnings.append(
                f"Target column '{outcome_col}' has {nan_count} NaN values "
                f"({nan_count / len(df) * 100:.1f}%). Consider NaN handling."
            )

    if len(df) < 20:
        warnings.append(
            f"Dataset has only {len(df)} rows. Models may not fit reliably with very small datasets."
        )

    return _format_validation_result(checks, warnings, has_error)


@mcp.tool()
@handle_tool_error
def generate_formula_combinations(
    ctx: Context,
    outcome: str,
    predictors: list[str] | None = None,
    mode: Literal["combination", "leave_one_out", "positional"] = "combination",
    min_predictors: int = 1,
    max_predictors: int | None = None,
    predictor_positions: dict | None = None,
    include_interactions: bool = False,
    include_polynomials: bool = False,
    max_formulas: int = 20,
    sampling_strategy: Literal["first", "random", "stratified"] = "first",
    predictor_subset: list[str] | None = None,
    deduplicate: bool = True,
) -> str:
    """Generate multiple formula combinations for systematic model exploration.

    Supports three modes:
    - "combination": All subsets of predictors (e.g., x1, x1+x2, x1+x2+x3)
    - "leave_one_out": All formulas with one predictor removed
    - "positional": Cartesian product of position groups

    Parameters
    ----------
    outcome : str
        Outcome/target variable name.
    predictors : list[str], optional
        Predictor variable names. Required for combination/leave_one_out modes.
        When ``predictor_subset`` is provided it overrides this list.
    mode : str
        "combination", "leave_one_out", or "positional".
    min_predictors : int
        Minimum predictors per formula (combination mode, default 1).
    max_predictors : int, optional
        Maximum predictors per formula (combination mode).
    predictor_positions : dict, optional
        Positional mode: {1: ["a", "b"], 2: ["c", "d"]}. Keys are position
        numbers (will be converted from string if needed).
    include_interactions : bool
        Add pairwise interaction terms I(x1*x2).
    include_polynomials : bool
        Add polynomial terms I(x1**2).
    max_formulas : int
        Cap output at this many formulas (default 20).
    sampling_strategy : str
        How to select formulas when the total exceeds ``max_formulas``.
        - "first" (default): take the first N formulas (original behaviour).
        - "random": randomly sample N formulas (seed=42 for reproducibility).
        - "stratified": sample proportionally across predictor-count groups,
          guaranteeing at least one formula per distinct predictor count.
          This ensures representation across all complexity levels.
    predictor_subset : list[str], optional
        When provided, restrict formula generation to only these predictor
        names.  Overrides ``predictors`` for combination/leave_one_out modes
        and each position list for positional mode, keeping only names that
        appear in the subset.  Useful for targeted generation from a
        pre-selected set (e.g., top-correlated features).
    deduplicate : bool
        When True (default), remove duplicate formulas from the output.
        Duplicates can arise when combining modes or after subsetting.

    Returns
    -------
    str
        Numbered list of generated formulas with count.
    """
    from py_workflowsets.formula_generator import (
        generate_formula_combinations as _gen_combos,
    )

    # ------------------------------------------------------------------
    # Apply predictor_subset override
    # ------------------------------------------------------------------
    subset_set: set[str] | None = set(predictor_subset) if predictor_subset else None

    def _apply_subset(preds: list[str] | None) -> list[str] | None:
        """Filter a predictor list down to the requested subset."""
        if subset_set is None or preds is None:
            return preds
        filtered = [p for p in preds if p in subset_set]
        return filtered if filtered else preds  # fall back to original if nothing matches

    if mode == "combination":
        effective_predictors = _apply_subset(predictors) if predictor_subset else predictors
        if not effective_predictors:
            raise MCPToolError(
                "predictors required for combination mode",
                "The 'combination' mode generates all subsets of the given predictors",
                "Provide a list of predictor column names",
            )
        formulas = _gen_combos(
            outcome=outcome,
            predictors=effective_predictors,
            min_predictors=min_predictors,
            max_predictors=max_predictors,
            include_interactions=include_interactions,
            include_polynomials=include_polynomials,
        )
    elif mode == "leave_one_out":
        effective_predictors = _apply_subset(predictors) if predictor_subset else predictors
        if not effective_predictors:
            raise MCPToolError(
                "predictors required for leave_one_out mode",
                "The 'leave_one_out' mode generates formulas with one predictor removed at a time",
                "Provide a list of predictor column names",
            )
        formulas = _gen_combos(
            outcome=outcome,
            predictors=effective_predictors,
            min_predictors=len(effective_predictors) - 1,
            max_predictors=len(effective_predictors) - 1,
            include_interactions=include_interactions,
            include_polynomials=include_polynomials,
        )
    elif mode == "positional":
        if not predictor_positions:
            raise MCPToolError(
                "predictor_positions required for positional mode",
                "The 'positional' mode generates Cartesian products of position groups",
                "Provide a dict like {1: ['a', 'b'], 2: ['c', 'd']}",
            )
        # Convert string keys to int (JSON serialization sends string keys)
        positions = {int(k): v for k, v in predictor_positions.items()}
        # Apply predictor_subset to each position group
        if subset_set is not None:
            positions = {k: [p for p in v if p in subset_set] or v for k, v in positions.items()}
        formulas = _gen_combos(
            outcome=outcome,
            predictor_positions=positions,
            include_interactions=include_interactions,
            include_polynomials=include_polynomials,
        )
    else:
        raise MCPToolError(
            f"Unknown mode '{mode}'",
            "Valid modes: 'combination', 'leave_one_out', 'positional'",
            "Use 'combination' for all subsets, 'leave_one_out' for single removal, 'positional' for Cartesian product",
        )

    # ------------------------------------------------------------------
    # Deduplicate
    # ------------------------------------------------------------------
    if deduplicate:
        seen: set[str] = set()
        unique_formulas: list[str] = []
        for f in formulas:
            if f not in seen:
                seen.add(f)
                unique_formulas.append(f)
        formulas = unique_formulas

    total = len(formulas)

    # ------------------------------------------------------------------
    # Apply sampling strategy when total exceeds max_formulas
    # ------------------------------------------------------------------
    if total <= max_formulas:
        selected = formulas
    elif sampling_strategy == "first":
        selected = formulas[:max_formulas]
    elif sampling_strategy == "random":
        rng = np.random.default_rng(42)
        indices = sorted(rng.choice(total, size=max_formulas, replace=False).tolist())
        selected = [formulas[i] for i in indices]
    elif sampling_strategy == "stratified":
        # Group formulas by their predictor count (number of "+" separators + 1
        # in the RHS, ignoring the outcome and "~").
        def _pred_count(formula: str) -> int:
            rhs = formula.split("~", 1)[1].strip() if "~" in formula else formula
            # Count top-level "+" tokens (rough but consistent heuristic)
            return rhs.count("+") + 1

        from collections import defaultdict

        groups: dict[int, list[str]] = defaultdict(list)
        for f in formulas:
            groups[_pred_count(f)].append(f)

        sorted_keys = sorted(groups.keys())
        n_groups = len(sorted_keys)
        # Guarantee at least 1 per group; distribute remaining slots
        # proportionally by group size.
        remaining = max_formulas - n_groups
        if remaining < 0:
            # More groups than max_formulas — take one per group up to cap
            selected = [groups[k][0] for k in sorted_keys[:max_formulas]]
        else:
            group_sizes = [len(groups[k]) for k in sorted_keys]
            total_members = sum(group_sizes)
            extra_alloc = [int(remaining * s / total_members) for s in group_sizes]
            # Distribute any leftover slots due to int truncation
            leftover = remaining - sum(extra_alloc)
            for i in range(leftover):
                extra_alloc[i % n_groups] += 1

            rng = np.random.default_rng(42)
            selected = []
            for k, extra in zip(sorted_keys, extra_alloc):
                slot = 1 + extra
                group_formulas = groups[k]
                if len(group_formulas) <= slot:
                    selected.extend(group_formulas)
                else:
                    indices = sorted(
                        rng.choice(len(group_formulas), size=slot, replace=False).tolist()
                    )
                    selected.extend(group_formulas[idx] for idx in indices)
    else:
        raise MCPToolError(
            f"Unknown sampling_strategy '{sampling_strategy}'",
            "Valid strategies: 'first', 'random', 'stratified'",
            "Use 'first' to take the first N, 'random' for a random sample, 'stratified' for proportional coverage",
        )

    parts = [
        f"### Formula Combinations ({total} total, showing {len(selected)})",
        "",
    ]
    if total > max_formulas:
        parts.append(f"*Sampling strategy: `{sampling_strategy}`*")
        parts.append("")
    for i, f in enumerate(selected, 1):
        parts.append(f"{i}. `{f}`")

    if total > max_formulas:
        parts.append("")
        parts.append(
            f"*{total - max_formulas} more formulas not shown (increase max_formulas to see all)*"
        )

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def prep_recipe(
    ctx: Context,
    dataset_id: str,
    formula: str,
    steps: list[dict],
    store_result: bool = True,
) -> str:
    """Fit (prep) a recipe to training data and optionally store the result.

    Unlike build_recipe (preview only), this tool stores the prepped recipe
    so it can be reused later in workflow composition or data extraction.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".
    steps : list[dict]
        Recipe steps. Each dict has keys "step", "columns", "params".
        Example: [{"step": "step_normalize", "columns": ["x1", "x2"], "params": {}}]
    store_result : bool
        If True (default), store the prepped recipe in the workflow registry
        for later use.

    Returns
    -------
    str
        Markdown summary with formula, steps, column/shape changes, preview,
        and (if stored) the recipe_id for later reference.
    """
    from py_recipes.recipe import Recipe

    df = ctx.lifespan_context.datasets.get(dataset_id)

    # Build, add steps, and prep
    rec = Recipe(formula, df)
    rec = _apply_recipe_steps(rec, steps)
    prepped = rec.prep(df)
    baked = prepped.bake(df)

    # Store if requested
    recipe_id = None
    if store_result:
        # Generate a unique ID
        import hashlib
        import time

        ts = time.strftime("%H%M%S")
        h = hashlib.md5(f"prep_rec_{time.time()}".encode()).hexdigest()[:4]
        recipe_id = f"prep_rec_{h}_{ts}"
        ctx.lifespan_context.workflows[recipe_id] = {
            "prepped_recipe": prepped,
            "formula": formula,
            "steps": [s.get("step", "?") for s in steps],
        }

    # Build response
    step_names = [s.get("step", "?") for s in steps]
    parts = [
        "### Recipe Prepped",
        "",
        f"**Formula**: `{formula}`",
        f"**Steps**: {', '.join(step_names)}",
        f"**Original shape**: {df.shape[0]} rows x {df.shape[1]} columns",
        f"**Baked shape**: {baked.shape[0]} rows x {baked.shape[1]} columns",
        "",
    ]

    # Column diff
    orig_cols = set(df.columns)
    baked_cols = set(baked.columns)
    new_cols = baked_cols - orig_cols
    removed_cols = orig_cols - baked_cols
    if new_cols:
        parts.append(f"**New columns**: {', '.join(sorted(new_cols))}")
    if removed_cols:
        parts.append(f"**Removed columns**: {', '.join(sorted(removed_cols))}")
    if new_cols or removed_cols:
        parts.append("")

    if recipe_id:
        parts.append(f"**Stored as**: `{recipe_id}`")
        parts.append("")

    parts.append(dataframe_to_markdown(baked, max_rows=5, title="Baked Data Preview"))

    return "\n".join(parts)


def _format_validation_result(
    checks: list[tuple[str, str, str]],
    warnings: list[str],
    has_error: bool,
) -> str:
    """Format validation checks into a markdown report."""
    status = "FAIL" if has_error else "PASS"
    parts = [
        f"### Workflow Validation: **{status}**",
        "",
        "| Check | Status | Details |",
        "|-------|--------|---------|",
    ]
    for name, result, detail in checks:
        icon = "PASS" if result == "PASS" else "FAIL"
        parts.append(f"| {name} | {icon} | {detail} |")

    if warnings:
        parts.append("")
        parts.append("#### Warnings")
        for w in warnings:
            parts.append(f"- {w}")

    return "\n".join(parts)


def _format_alternatives(step_name: str) -> list[str]:
    """Markdown lines listing alternatives for a recommended step (may be empty)."""
    from py_mcp.recommend_engine import alternatives_for

    alts = alternatives_for(step_name)
    if not alts:
        return []
    lines = ["**Alternatives**:"]
    for a in alts:
        lines.append(f"- `{a['step']}`: {a['when']}")
    return lines


@mcp.tool()
@handle_tool_error
def recommend_recipe_steps(
    ctx: Context,
    dataset_id: str,
    target: str,
    model_type: str | None = None,
    intent: Literal["prediction", "inference", "feature_engineering"] = "prediction",
) -> str:
    """Analyze a dataset and return prioritized, model-aware recipe step recommendations.

    Use before building a recipe to get data-driven step suggestions. Follow
    with build_recipe to create the recipe.

    Inspects column types, NaN patterns, skewness, scale, and cardinality to
    generate ready-to-use recipe step dicts suitable for build_recipe or
    add_recipe.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    target : str
        Name of the target/outcome column.
    model_type : str, optional
        Model type name (e.g. "linear_reg", "boost_tree"). If provided,
        recommendations are tailored to the model family (e.g. trees skip
        normalization; linear models get dummy encoding).
    intent : str
        Analysis intent: "prediction" (default), "inference", or
        "feature_engineering". Affects optional step suggestions.

    Returns
    -------
    str
        Markdown report with Essential/Recommended/Optional sections, each
        step shown with reason and JSON dict. Ends with a Complete Step List
        JSON array of all essential + recommended steps.
    """
    # Validate inputs
    if intent not in _VALID_INTENTS:
        raise MCPToolError(
            f"Invalid intent '{intent}'",
            f"Valid intents: {sorted(_VALID_INTENTS)}",
            "Use 'prediction', 'inference', or 'feature_engineering'",
        )

    df = ctx.lifespan_context.datasets.get(dataset_id)

    if target not in df.columns:
        raise MCPToolError(
            f"Target column '{target}' not found in dataset",
            f"Available columns: {list(df.columns)}",
            "Check the column name spelling",
        )

    # Analyze
    analysis = _analyze_columns(df, target)
    recommendations = _build_recommendations(analysis, model_type, intent)

    # Group by priority
    essential = [(sd, reason) for pri, sd, reason in recommendations if pri == "essential"]
    recommended = [(sd, reason) for pri, sd, reason in recommendations if pri == "recommended"]
    optional = [(sd, reason) for pri, sd, reason in recommendations if pri == "optional"]

    # Format output
    parts = [
        "## Recipe Step Recommendations",
        "",
        f"**Dataset**: `{dataset_id}` ({df.shape[0]} rows x {df.shape[1]} columns)",
        f"**Target**: `{target}`",
    ]
    if model_type:
        group = _get_model_group(model_type)
        parts.append(f"**Model**: `{model_type}` (group: {group or 'unknown'})")
    parts.append(f"**Intent**: {intent}")
    parts.append(f"**Date columns**: {analysis['date_cols'] or 'none'}")
    parts.append(f"**Numeric predictors**: {len(analysis['numeric_predictors'])}")
    parts.append(f"**Categorical predictors**: {len(analysis['categorical_predictors'])}")
    parts.append("")

    counter = 0

    if essential:
        parts.append("### Essential Steps")
        parts.append("")
        for sd, reason in essential:
            counter += 1
            parts.append(f"#### {counter}. `{sd['step']}`")
            parts.append(f"**Why**: {reason}")
            parts.append(f"```json\n{json.dumps(sd)}\n```")
            parts.extend(_format_alternatives(sd["step"]))
            parts.append("")

    if recommended:
        parts.append("### Recommended Steps")
        parts.append("")
        for sd, reason in recommended:
            counter += 1
            parts.append(f"#### {counter}. `{sd['step']}`")
            parts.append(f"**Why**: {reason}")
            parts.append(f"```json\n{json.dumps(sd)}\n```")
            parts.extend(_format_alternatives(sd["step"]))
            parts.append("")

    if optional:
        parts.append("### Optional Steps")
        parts.append("")
        for sd, reason in optional:
            counter += 1
            parts.append(f"#### {counter}. `{sd['step']}`")
            parts.append(f"**Why**: {reason}")
            parts.append(f"```json\n{json.dumps(sd)}\n```")
            parts.extend(_format_alternatives(sd["step"]))
            parts.append("")

    if not recommendations:
        parts.append(
            "*No preprocessing steps recommended -- the dataset appears clean and ready for modeling.*"
        )
        parts.append("")

    # Complete Step List (essential + recommended as JSON array)
    complete_steps = [sd for sd, _ in essential] + [sd for sd, _ in recommended]
    parts.append("### Complete Step List")
    parts.append("")
    parts.append("All essential and recommended steps as a ready-to-use JSON array:")
    parts.append(f"```json\n{json.dumps(complete_steps, indent=2)}\n```")

    # Alternatives live in a separate block so the Complete Step List above can
    # be passed unchanged to build_recipe / prep_recipe / validate_recipe.
    from py_mcp.recommend_engine import alternatives_for

    alt_map = {
        sd["step"]: alternatives_for(sd["step"])
        for _, sd, _ in recommendations
        if alternatives_for(sd["step"])
    }
    if alt_map:
        parts.append("")
        parts.append("### Alternatives by Step")
        parts.append("")
        parts.append("Not part of the step list above; swap one in if its condition applies:")
        parts.append(f"```json\n{json.dumps(alt_map, indent=2)}\n```")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# juice_recipe, print_recipe, validate_recipe
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def juice_recipe(ctx: Context, recipe_id: str, max_rows: int = 20) -> str:
    """Extract transformed training data from a prepped recipe.

    After using prep_recipe to fit a recipe, use this tool to see the
    transformed training data (the data after all recipe steps are applied).

    Parameters
    ----------
    recipe_id : str
        ID of a prepped recipe from prep_recipe.
    max_rows : int
        Maximum rows to display (default 20).

    Returns
    -------
    str
        Markdown with shape, columns, and data preview.
    """
    check_max_rows(max_rows)
    entry = ctx.lifespan_context.workflows.get(recipe_id)
    if entry is None:
        raise MCPToolError(
            f"Recipe '{recipe_id}' not found",
            "No workflow or recipe entry exists with that ID",
            "Use prep_recipe first to create a prepped recipe, then pass its ID here",
        )

    prepped = entry.get("prepped_recipe") if isinstance(entry, dict) else None
    if prepped is None:
        raise MCPToolError(
            f"Entry '{recipe_id}' is not a prepped recipe",
            "This ID points to a workflow entry that does not contain a prepped recipe",
            "Use prep_recipe to prep a recipe first, then pass its ID here",
        )

    juiced = prepped.juice()

    # Build column info
    col_info = []
    for col in juiced.columns:
        col_info.append(f"- `{col}` ({juiced[col].dtype})")

    parts = [
        "### Juiced Recipe Data",
        "",
        f"**Recipe ID**: `{recipe_id}`",
        f"**Shape**: {juiced.shape[0]} rows x {juiced.shape[1]} columns",
        "",
        "**Columns**:",
        *col_info,
        "",
        dataframe_to_markdown(juiced.head(max_rows), title="Data Preview"),
    ]

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def print_recipe(ctx: Context, recipe_id: str) -> str:
    """Print a human-readable summary of a recipe.

    Shows the formula, steps with parameters, and column roles.
    Works with both prepped (from prep_recipe) and unprepped recipes
    (from workflow composition).

    Parameters
    ----------
    recipe_id : str
        ID of a recipe in the workflow registry.

    Returns
    -------
    str
        Formatted markdown summary.
    """
    entry = ctx.lifespan_context.workflows.get(recipe_id)
    if entry is None:
        raise MCPToolError(
            f"Recipe '{recipe_id}' not found",
            "No workflow or recipe entry exists with that ID",
            "Use prep_recipe or build_and_fit_workflow to create a recipe first",
        )

    parts = ["### Recipe Summary", ""]

    if isinstance(entry, dict) and "prepped_recipe" in entry:
        # Prepped recipe from prep_recipe
        formula = entry.get("formula", "(unknown)")
        step_names = entry.get("steps", [])
        parts.append(f"**Status**: Prepped")
        parts.append(f"**Formula**: `{formula}`")
        parts.append(f"**Steps** ({len(step_names)}):")
        for i, name in enumerate(step_names, 1):
            parts.append(f"  {i}. `{name}`")
        # Show template shape from the prepped recipe
        prepped = entry["prepped_recipe"]
        if hasattr(prepped, "template") and prepped.template is not None:
            parts.append("")
            parts.append(
                f"**Training data shape**: {prepped.template.shape[0]} rows x {prepped.template.shape[1]} columns"
            )
    elif isinstance(entry, dict) and "workflow" in entry:
        # Workflow entry with possible recipe preprocessor
        wf = entry["workflow"]
        preprocessor = getattr(wf, "preprocessor", None)
        recipe_steps = entry.get("recipe_steps", [])
        formula = entry.get("formula", "(unknown)")
        parts.append(f"**Status**: Unprepped (workflow)")
        parts.append(f"**Formula**: `{formula}`")
        if recipe_steps:
            parts.append(f"**Steps** ({len(recipe_steps)}):")
            for i, name in enumerate(recipe_steps, 1):
                parts.append(f"  {i}. `{name}`")
        else:
            parts.append("**Steps**: None (formula-only workflow)")
    else:
        raise MCPToolError(
            f"Entry '{recipe_id}' does not contain a recipe",
            "The workflow registry entry is not a prepped recipe or workflow with a recipe",
            "Use prep_recipe to create a prepped recipe, or build_and_fit_workflow with recipe steps",
        )

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def validate_recipe(
    ctx: Context,
    dataset_id: str,
    formula: str,
    steps: list[dict],
) -> str:
    """Validate a recipe by dry-running it on a small data sample.

    Builds a recipe, preps it on 20 rows, and bakes it to check for errors
    before committing to a full prep. Returns success/failure with details.

    Parameters
    ----------
    dataset_id : str
        ID of a loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2".
    steps : list[dict]
        Recipe steps. Each dict: {"step": "step_normalize", "columns": ["x1"], "params": {}}

    Returns
    -------
    str
        Markdown with validation result, column changes, and any warnings.
    """
    from py_recipes.recipe import Recipe

    df = ctx.lifespan_context.datasets.get(dataset_id)

    sample = df.head(min(20, len(df)))
    original_cols = list(sample.columns)
    original_shape = sample.shape

    # Build the recipe and apply steps
    rec = Recipe(formula, sample)
    try:
        rec = _apply_recipe_steps(rec, steps)
    except MCPToolError:
        raise  # Re-raise known errors (bad step names, etc.)
    except Exception as exc:
        return _format_recipe_validation(
            success=False,
            error_msg=f"Step application failed: {exc}",
            original_cols=original_cols,
            original_shape=original_shape,
            steps=steps,
        )

    # Prep
    try:
        prepped = rec.prep(sample)
    except Exception as exc:
        return _format_recipe_validation(
            success=False,
            error_msg=f"Recipe prep failed: {exc}",
            original_cols=original_cols,
            original_shape=original_shape,
            steps=steps,
        )

    # Bake
    try:
        baked = prepped.bake(sample)
    except Exception as exc:
        return _format_recipe_validation(
            success=False,
            error_msg=f"Recipe bake failed: {exc}",
            original_cols=original_cols,
            original_shape=original_shape,
            steps=steps,
        )

    return _format_recipe_validation(
        success=True,
        original_cols=original_cols,
        original_shape=original_shape,
        baked_cols=list(baked.columns),
        baked_shape=baked.shape,
        steps=steps,
    )


def _format_recipe_validation(
    success: bool,
    original_cols: list[str],
    original_shape: tuple,
    steps: list[dict],
    error_msg: str | None = None,
    baked_cols: list[str] | None = None,
    baked_shape: tuple | None = None,
) -> str:
    """Format recipe validation results as markdown."""
    status = "PASS" if success else "FAIL"
    step_names = [s.get("step", "?") for s in steps]

    parts = [
        f"### Recipe Validation: **{status}**",
        "",
        f"**Steps tested**: {', '.join(step_names)}",
        f"**Sample size**: {original_shape[0]} rows",
        "",
    ]

    if success and baked_cols is not None and baked_shape is not None:
        parts.append(f"**Original columns** ({len(original_cols)}): {', '.join(original_cols)}")
        parts.append(f"**Baked columns** ({len(baked_cols)}): {', '.join(baked_cols)}")
        parts.append(
            f"**Shape change**: {original_shape[0]}x{original_shape[1]} -> {baked_shape[0]}x{baked_shape[1]}"
        )

        orig_set = set(original_cols)
        baked_set = set(baked_cols)
        new_cols = baked_set - orig_set
        removed_cols = orig_set - baked_set
        if new_cols:
            parts.append(f"**New columns**: {', '.join(sorted(new_cols))}")
        if removed_cols:
            parts.append(f"**Removed columns**: {', '.join(sorted(removed_cols))}")

        parts.append("")
        parts.append("Recipe is valid and ready for use.")
    else:
        parts.append(f"**Error**: {error_msg}")
        parts.append("")
        parts.append("Fix the error above and try again.")

    return "\n".join(parts)
