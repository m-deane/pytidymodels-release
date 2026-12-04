"""
Recipe combination generator for systematic preprocessing exploration.

This module provides functions to generate all possible recipe combinations
from grouped step options, enabling systematic comparison of preprocessing
strategies with WorkflowSet.

Example:
    >>> from py_workflowsets import generate_recipe_combinations
    >>> from py_recipes.steps import StepNormalize, StepSelectVif, StepSelectShap
    >>>
    >>> step_groups = [
    ...     [StepNormalize()],  # Group 1: Always normalize
    ...     [StepSelectVif(threshold=5), StepSelectShap(outcome='y', top_n=5)],  # Group 2: VIF or SHAP
    ... ]
    >>> recipes = generate_recipe_combinations("y ~ .", step_groups)
    >>> # Returns dict with 2 recipes: one with VIF, one with SHAP
"""

from typing import List, Dict, Optional, Any, Union
from itertools import product, combinations
import re
import pandas as pd

# Type alias for step options
StepOption = Union[Any, List[Any], None]  # Single step, list of steps, or None
StepGroup = List[StepOption]  # A group of alternative step options


def all_combinations(
    steps: List[Any],
    include_none: bool = True,
    min_steps: int = 0,
    max_steps: Optional[int] = None,
) -> List[StepOption]:
    """
    Generate all possible combinations (power set) of steps.

    Instead of OR (pick one) or AND (use all), this generates every possible
    subset of the provided steps, enabling systematic exploration of which
    step combinations work best.

    Args:
        steps: List of step instances to combine
        include_none: If True, include None as the first option (skip all steps).
            Default: True
        min_steps: Minimum number of steps in each combination. Default: 0
        max_steps: Maximum number of steps in each combination. Default: None (all)

    Returns:
        List of step options suitable for use in generate_recipe_grid:
        - None (if include_none=True and min_steps=0)
        - Individual steps
        - Lists of step combinations

    Examples:
        Basic usage - all combinations of 2 steps:
        >>> from py_workflowsets import all_combinations
        >>> options = all_combinations([StepLag(lags=[1,2,3]), StepDiff(lag=1)])
        >>> # Returns: [None, StepLag(...), StepDiff(...), [StepLag(...), StepDiff(...)]]

        Use in generate_recipe_grid:
        >>> step_options = {
        ...     "lag": all_combinations([
        ...         StepLag(all_numeric_predictors(), lags=[1,2,3,6,12]),
        ...         StepLag(all_numeric_predictors(), lags=[1,2,3]),
        ...     ]),
        ...     "diff": all_combinations([
        ...         StepDiff(all_numeric_predictors(), lag=1),
        ...         StepDiff(all_numeric_predictors(), lag=12),
        ...     ]),
        ... }
        >>> recipes = generate_recipe_grid("y ~ .", step_options)

        Without None option:
        >>> options = all_combinations([StepA(), StepB()], include_none=False)
        >>> # Returns: [StepA(), StepB(), [StepA(), StepB()]]

        Limit combination sizes:
        >>> options = all_combinations([A, B, C], min_steps=1, max_steps=2)
        >>> # Returns: [A, B, C, [A,B], [A,C], [B,C]] - no None, no [A,B,C]

    Notes:
        The number of combinations grows exponentially: 2^n for n steps.
        - 2 steps → 4 options (with None)
        - 3 steps → 8 options
        - 4 steps → 16 options
        - 5 steps → 32 options

        For large step lists, consider using min_steps/max_steps to limit.
    """
    if not steps:
        return [None] if include_none else []

    if max_steps is None:
        max_steps = len(steps)

    result = []

    # Add None option if requested and min_steps allows
    if include_none and min_steps == 0:
        result.append(None)

    # Generate combinations of each size
    for r in range(max(1, min_steps), max_steps + 1):
        for combo in combinations(steps, r):
            if len(combo) == 1:
                # Single step - add directly (not as list)
                result.append(combo[0])
            else:
                # Multiple steps - add as list (AND logic)
                result.append(list(combo))

    return result


def _extract_step_name(step: Any) -> str:
    """
    Extract a short, meaningful name from a step instance.

    Args:
        step: A recipe step instance

    Returns:
        Short name derived from class name (e.g., 'StepSelectVif' -> 'vif')
    """
    if step is None:
        return "skip"

    class_name = step.__class__.__name__

    # Remove common prefixes
    name = class_name
    for prefix in ["PreparedStep", "Step", "Prepared"]:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break

    # Convert CamelCase to snake_case
    name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()

    # Handle common patterns
    name = name.replace("select_", "")  # StepSelectVif -> vif
    name = name.replace("filter_", "")  # StepFilterCorr -> corr

    return name


def _get_option_name(option: StepOption) -> str:
    """
    Get a name for a step option (single step or combo).

    Args:
        option: A step, list of steps, or None

    Returns:
        Name string for this option
    """
    if option is None:
        return "none"

    if isinstance(option, list):
        # Step combo - join names
        names = [_extract_step_name(step) for step in option]
        return "_".join(names)
    else:
        # Single step
        return _extract_step_name(option)


def _make_unique_names(names: List[str]) -> List[str]:
    """
    Ensure all names in a list are unique by adding numeric suffixes.

    Args:
        names: List of potentially duplicate names

    Returns:
        List of unique names
    """
    seen = {}
    unique = []

    for name in names:
        if name not in seen:
            seen[name] = 0
            unique.append(name)
        else:
            seen[name] += 1
            unique.append(f"{name}_{seen[name]}")

    return unique


def _validate_step(step: Any) -> bool:
    """
    Validate that an object is a valid recipe step.

    Args:
        step: Object to validate

    Returns:
        True if valid step, False otherwise
    """
    # Check for common step attributes
    return hasattr(step, "prep") or hasattr(step, "bake")


def _validate_step_groups(step_groups: List[StepGroup]) -> None:
    """
    Validate step_groups structure and contents.

    Args:
        step_groups: The step groups to validate

    Raises:
        ValueError: If structure is invalid
        TypeError: If step types are invalid
    """
    if not isinstance(step_groups, list):
        raise TypeError("step_groups must be a list of lists")

    for i, group in enumerate(step_groups):
        if not isinstance(group, list):
            raise TypeError(f"Group {i} must be a list, got {type(group).__name__}")

        if len(group) == 0:
            raise ValueError(f"Group {i} is empty. Each group must have at least one option.")

        for j, option in enumerate(group):
            if option is None:
                continue  # None is valid (skip option)

            if isinstance(option, list):
                # Validate each step in the combo
                for k, step in enumerate(option):
                    if not _validate_step(step):
                        raise TypeError(
                            f"Invalid step in group {i}, option {j}, position {k}: "
                            f"{type(step).__name__} doesn't have prep/bake methods"
                        )
            else:
                # Single step
                if not _validate_step(option):
                    raise TypeError(
                        f"Invalid step in group {i}, option {j}: "
                        f"{type(option).__name__} doesn't have prep/bake methods"
                    )


def _add_steps_to_recipe(recipe: Any, option: StepOption) -> Any:
    """
    Add step(s) from an option to a recipe.

    Args:
        recipe: Recipe to add steps to
        option: Step, list of steps, or None

    Returns:
        Updated recipe
    """
    if option is None:
        return recipe

    if isinstance(option, list):
        # Add each step in the combo
        for step in option:
            recipe = recipe.add_step(step)
    else:
        # Single step
        recipe = recipe.add_step(option)

    return recipe


def _extract_formula_name(formula: str) -> str:
    """
    Extract a short name from a formula string.

    Args:
        formula: Formula string like "y ~ ." or "sales ~ price + promotion"

    Returns:
        Short name derived from outcome variable
    """
    if "~" in formula:
        outcome = formula.split("~")[0].strip()
        # Clean up the outcome name
        outcome = re.sub(r"[^a-zA-Z0-9_]", "", outcome)
        return outcome if outcome else "formula"
    return "formula"


def generate_recipe_combinations(
    formula: Union[str, List[str], Dict[str, str]],
    step_groups: List[StepGroup],
    group_names: Optional[List[str]] = None,
    recipe_prefix: str = "recipe",
    include_none_options: bool = False,
    template_data: Optional[pd.DataFrame] = None,
    validate: bool = True,
) -> Dict[str, Any]:
    """
    Generate all recipe combinations from grouped step options.

    Creates a cross-product of step options across groups, where each group
    represents a stage in the preprocessing pipeline (e.g., normalization,
    feature selection). Within each group, provide alternative step configurations
    to try.

    Args:
        formula: Recipe formula(s). Can be:
            - A single string: "y ~ ."
            - A list of formulas: ["y ~ .", "y ~ x1 + x2"]
            - A dict mapping names to formulas: {"full": "y ~ .", "subset": "y ~ x1"}
            When multiple formulas provided, each is crossed with all step combinations.

        step_groups: List of step option groups. Each group is a list of options.
            Each option can be:
            - A single step instance (applied as-is)
            - A list of step instances (all applied together in order)
            - None (skip this stage - only if include_none_options=True or
              explicitly included in the group)

            Example:
            ```python
            step_groups = [
                [StepNormalize()],  # Group 1: Single option
                [StepSelectVif(threshold=5),  # Group 2: Two alternatives
                 StepSelectLofo(outcome='y')],
                [[StepSelectVif(), StepSelectShap()],  # Group 3: Combo OR single
                 StepSelectShap(outcome='y')]
            ]
            ```

        group_names: Optional names for each group (used in recipe naming).
            If provided, must have same length as step_groups.
            Example: ["normalize", "filter", "select"]

        recipe_prefix: Prefix for generated recipe names (default: "recipe")

        include_none_options: If True, automatically add None as an option
            to each group, allowing that stage to be skipped.
            Default: False

        template_data: Optional template DataFrame for recipes.
            If provided, passed to Recipe constructor.

        validate: If True, validate step_groups structure before processing.
            Default: True

    Returns:
        Dictionary mapping recipe names to Recipe objects.
        Recipe names are generated from step class names joined by underscores.

        Example output:
        ```python
        {
            "recipe_normalize_vif": Recipe(...),
            "recipe_normalize_lofo": Recipe(...),
            "recipe_normalize_vif_shap": Recipe(...),
        }
        ```

    Raises:
        ValueError: If step_groups is empty or group_names length doesn't match
        TypeError: If step_groups structure is invalid

    Examples:
        Basic usage with single steps:
        >>> step_groups = [
        ...     [StepNormalize()],
        ...     [StepCenter(), StepScale()]
        ... ]
        >>> recipes = generate_recipe_combinations("y ~ .", step_groups)
        >>> len(recipes)  # 1 * 2 = 2 recipes
        2

        With multiple formulas:
        >>> recipes = generate_recipe_combinations(
        ...     ["y ~ .", "y ~ x1 + x2"],
        ...     step_groups
        ... )
        >>> len(recipes)  # 2 formulas * 1 * 2 = 4 recipes
        4

        With named formulas:
        >>> recipes = generate_recipe_combinations(
        ...     {"full": "y ~ .", "subset": "y ~ x1 + x2"},
        ...     step_groups
        ... )

        With step combos (multiple steps applied together):
        >>> step_groups = [
        ...     [StepNormalize()],
        ...     [[StepSelectVif(threshold=5), StepSelectShap(outcome='y')],  # combo
        ...      StepSelectLofo(outcome='y')]  # single
        ... ]
        >>> recipes = generate_recipe_combinations("y ~ .", step_groups)
        >>> len(recipes)  # 1 * 2 = 2 recipes
        2

        With optional groups (allow skipping):
        >>> step_groups = [
        ...     [StepNormalize()],
        ...     [StepPCA(num_comp=5), None]  # PCA or skip
        ... ]
        >>> recipes = generate_recipe_combinations("y ~ .", step_groups)
        >>> len(recipes)  # 1 * 2 = 2 recipes
        2

        With custom group names:
        >>> recipes = generate_recipe_combinations(
        ...     "y ~ .",
        ...     step_groups,
        ...     group_names=["preprocess", "reduce"]
        ... )
    """
    # Import Recipe here to avoid circular imports
    from py_recipes import Recipe

    # Normalize formula input to dict format
    if isinstance(formula, str):
        # Single formula - no formula suffix in names
        formula_dict = {None: formula}  # None key means don't add to name
    elif isinstance(formula, list):
        # List of formulas - extract names from outcome variables
        formula_dict = {}
        for f in formula:
            name = _extract_formula_name(f)
            # Handle duplicates
            if name in formula_dict:
                i = 1
                while f"{name}_{i}" in formula_dict:
                    i += 1
                name = f"{name}_{i}"
            formula_dict[name] = f
    elif isinstance(formula, dict):
        # Dict with explicit names
        formula_dict = formula
    else:
        raise TypeError(f"formula must be str, list, or dict, got {type(formula).__name__}")

    # Validate inputs
    if not step_groups:
        # Empty step_groups - return recipes with just formulas
        recipes = {}
        for fname, fstr in formula_dict.items():
            recipe = Recipe(formula=fstr)
            if fname is None:
                recipes[f"{recipe_prefix}_base"] = recipe
            else:
                recipes[f"{recipe_prefix}_{fname}_base"] = recipe
        return recipes

    if validate:
        _validate_step_groups(step_groups)

    if group_names is not None:
        if len(group_names) != len(step_groups):
            raise ValueError(
                f"group_names length ({len(group_names)}) must match "
                f"step_groups length ({len(step_groups)})"
            )

    # Optionally add None to each group
    if include_none_options:
        step_groups = [group if None in group else group + [None] for group in step_groups]

    # Generate all combinations using cross-product
    all_combinations = list(product(*step_groups))

    # Build recipes for each formula
    recipes = {}

    for formula_name, formula_str in formula_dict.items():
        recipe_names = []

        for combo in all_combinations:
            # Generate name for this combination
            if group_names:
                # Use group names only (skip group name when option is None)
                name_parts = []
                for group_name, option in zip(group_names, combo):
                    if option is not None:
                        # Use just the group name (cleaner than group_name_step_name)
                        name_parts.append(group_name)
                    # Skip None options in naming - group name not included
            else:
                # Use just option names
                name_parts = []
                for option in combo:
                    if option is not None:
                        name_parts.append(_get_option_name(option))

            # Handle case where all options are None
            if not name_parts:
                name_parts = ["base"]

            # Build recipe name with optional formula prefix
            if formula_name is not None:
                recipe_name = f"{recipe_prefix}_{formula_name}_" + "_".join(name_parts)
            else:
                recipe_name = f"{recipe_prefix}_" + "_".join(name_parts)
            recipe_names.append(recipe_name)

        # Make names unique within this formula's recipes
        recipe_names = _make_unique_names(recipe_names)

        # Create recipes for this formula
        for recipe_name, combo in zip(recipe_names, all_combinations):
            # Create base recipe with this formula
            recipe = Recipe(formula=formula_str)

            # Add steps from each group
            for option in combo:
                recipe = _add_steps_to_recipe(recipe, option)

            recipes[recipe_name] = recipe

    return recipes


def generate_recipe_grid(
    formula: Union[str, List[str], Dict[str, str]],
    step_options: Dict[str, List[StepOption]],
    recipe_prefix: str = "recipe",
) -> Dict[str, Any]:
    """
    Generate recipes from a named dictionary of step options.

    Alternative interface to generate_recipe_combinations that uses
    a dictionary with named groups instead of positional lists.

    Args:
        formula: Recipe formula(s). Can be:
            - A single string: "y ~ ."
            - A list of formulas: ["y ~ .", "y ~ x1 + x2"]
            - A dict mapping names to formulas: {"full": "y ~ .", "subset": "y ~ x1"}
            When multiple formulas provided, each is crossed with all step combinations.

        step_options: Dictionary mapping group names to lists of step options.
            Example:
            ```python
            {
                "normalize": [StepNormalize(), StepRange()],
                "select": [StepSelectVif(), StepSelectShap(), None]
            }
            ```

        recipe_prefix: Prefix for generated recipe names

    Returns:
        Dictionary mapping recipe names to Recipe objects

    Examples:
        Basic usage:
        >>> step_options = {
        ...     "scale": [StepNormalize(), StepRange()],
        ...     "reduce": [StepPCA(num_comp=5), None]
        ... }
        >>> recipes = generate_recipe_grid("y ~ .", step_options)
        >>> len(recipes)  # 2 * 2 = 4
        4

        With multiple formulas (list):
        >>> recipes = generate_recipe_grid(
        ...     ["y ~ .", "y ~ x1 + x2"],
        ...     step_options
        ... )
        >>> len(recipes)  # 2 formulas * 2 * 2 = 8
        8

        With named formulas (dict):
        >>> recipes = generate_recipe_grid(
        ...     {"full": "y ~ .", "subset": "y ~ x1 + x2"},
        ...     step_options
        ... )
        >>> # Recipe names: recipe_full_scale_reduce, recipe_subset_scale_reduce, etc.
    """
    group_names = list(step_options.keys())
    step_groups = list(step_options.values())

    return generate_recipe_combinations(
        formula=formula,
        step_groups=step_groups,
        group_names=group_names,
        recipe_prefix=recipe_prefix,
    )


def count_recipe_combinations(
    step_groups: List[StepGroup],
    include_none_options: bool = False,
) -> int:
    """
    Calculate the number of recipe combinations without generating them.

    Useful for checking the size of the grid before generating.

    Args:
        step_groups: List of step option groups
        include_none_options: If True, count an extra skip option for each
            group that does not already contain ``None``, matching
            ``generate_recipe_combinations(..., include_none_options=True)``.

    Returns:
        Number of combinations that would be generated

    Example:
        >>> step_groups = [
        ...     [StepA(), StepB()],  # 2 options
        ...     [StepC(), StepD(), StepE()],  # 3 options
        ...     [StepF()]  # 1 option
        ... ]
        >>> count_recipe_combinations(step_groups)
        6  # 2 * 3 * 1 = 6
        >>> count_recipe_combinations(step_groups, include_none_options=True)
        24  # 3 * 4 * 2
    """
    if not step_groups:
        return 1

    count = 1
    for group in step_groups:
        n = len(group)
        if include_none_options and None not in group:
            n += 1
        count *= n

    return count
