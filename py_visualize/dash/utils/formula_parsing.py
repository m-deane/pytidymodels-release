"""
Formula parsing and variable extraction utilities.

Provides functions to parse model formulas, extract predictor variables,
and filter models based on variable criteria.
"""

import re
import pandas as pd
from typing import List, Dict

from py_visualize.dash.utils.contracts import normalize_coefficient_frame


def extract_variables_from_coefficients(coefficients: pd.DataFrame, model_id: str) -> List[str]:
    """
    Extract predictor variables from coefficients DataFrame.

    This is the primary method for variable extraction as it provides
    the actual variables used in the fitted model.

    Parameters
    ----------
    coefficients : pd.DataFrame
        Coefficients DataFrame with 'variable' and 'model' columns
    model_id : str
        Unique model identifier (model_unique column value)

    Returns
    -------
    List[str]
        Sorted list of variable names (excluding intercept terms)

    Examples
    --------
    >>> coefs = pd.DataFrame({
    ...     'variable': ['(Intercept)', 'brent', 'dubai', 'wti'],
    ...     'model': ['model1'] * 4
    ... })
    >>> extract_variables_from_coefficients(coefs, 'model1')
    ['brent', 'dubai', 'wti']
    """
    if coefficients.empty:
        return []

    coefficients = normalize_coefficient_frame(coefficients)

    # Check for model_unique column (standard in py-tidymodels)
    model_col = "model_unique" if "model_unique" in coefficients.columns else "model"

    # Filter for this model
    model_coefs = coefficients[coefficients[model_col] == model_id]

    if model_coefs.empty or "variable" not in model_coefs.columns:
        return []

    # Intercept terms to exclude (case-insensitive)
    intercept_terms = {
        "(intercept)",
        "intercept",
        "const",
        "(const)",
        "const_",
        "_const",
        "intercept_",
        "_intercept",
    }

    # Extract variables, exclude intercept
    variables = [
        str(v)
        for v in model_coefs["variable"].tolist()
        if str(v).lower().strip() not in intercept_terms and pd.notna(v)
    ]

    # Remove duplicates and sort
    return sorted(set(variables))


def extract_variables_from_formula(formula: str) -> List[str]:
    """
    Parse formula string to extract predictor variables (fallback method).

    Handles standard R-style formulas: "outcome ~ predictor1 + predictor2"

    Parameters
    ----------
    formula : str
        Formula string in R syntax

    Returns
    -------
    List[str]
        Sorted list of variable names

    Examples
    --------
    >>> extract_variables_from_formula("y ~ x1 + x2 + x3")
    ['x1', 'x2', 'x3']

    >>> extract_variables_from_formula("refinery ~ brent + dubai + I(wti*brent)")
    ['I(wti*brent)', 'brent', 'dubai']
    """
    if not formula or pd.isna(formula):
        return []

    formula_str = str(formula).strip()

    # Split on ~ to get predictors side
    if "~" not in formula_str:
        return []

    predictors_side = formula_str.split("~", 1)[1].strip()

    # Handle dot notation (all variables)
    if predictors_side == ".":
        return ["."]

    # Split on + to get individual terms
    # But preserve I(...) expressions
    terms = []
    current_term = []
    paren_depth = 0

    for char in predictors_side + "+":
        if char == "(":
            paren_depth += 1
            current_term.append(char)
        elif char == ")":
            paren_depth -= 1
            current_term.append(char)
        elif char == "+" and paren_depth == 0:
            term = "".join(current_term).strip()
            if term:
                terms.append(term)
            current_term = []
        else:
            current_term.append(char)

    # Clean and sort terms
    cleaned_terms = [t.strip() for t in terms if t.strip()]
    return sorted(set(cleaned_terms))


def build_variable_index(
    stats: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> Dict[str, Dict]:
    """
    Build comprehensive index of variables and their model usage.

    Creates mappings between models and variables for efficient filtering.

    Parameters
    ----------
    stats : pd.DataFrame
        Stats DataFrame with 'model_unique' and 'formula' columns
    coefficients : pd.DataFrame
        Coefficients DataFrame with 'variable' and 'model' columns

    Returns
    -------
    Dict[str, Dict]
        Dictionary with three keys:
        - 'variables_by_model': {model_id: [var1, var2, ...]}
        - 'models_by_variable': {var: [model_id1, model_id2, ...]}
        - 'variable_counts': {var: count}

    Examples
    --------
    >>> stats = pd.DataFrame({
    ...     'model_unique': ['m1', 'm2'],
    ...     'formula': ['y ~ x1 + x2', 'y ~ x1 + x3']
    ... })
    >>> coefs = pd.DataFrame({
    ...     'variable': ['x1', 'x2', 'x1', 'x3'],
    ...     'model_unique': ['m1', 'm1', 'm2', 'm2']
    ... })
    >>> index = build_variable_index(stats, coefs)
    >>> index['variable_counts']
    {'x1': 2, 'x2': 1, 'x3': 1}
    """
    variables_by_model = {}
    models_by_variable = {}

    # Check for model_unique column
    model_col = "model_unique" if "model_unique" in stats.columns else "model"

    # Extract variables for each model
    for model_id in stats[model_col].unique():
        if pd.isna(model_id):
            continue

        # Try to get variables from coefficients (primary method)
        variables = extract_variables_from_coefficients(coefficients, model_id)

        # Fallback to formula parsing if coefficients unavailable
        if not variables and "formula" in stats.columns:
            model_stats = stats[stats[model_col] == model_id]
            if not model_stats.empty:
                formula = model_stats["formula"].iloc[0]
                variables = extract_variables_from_formula(formula)

        variables_by_model[model_id] = variables

        # Build reverse index (variables -> models)
        for var in variables:
            if var not in models_by_variable:
                models_by_variable[var] = []
            models_by_variable[var].append(model_id)

    # Count models per variable
    variable_counts = {var: len(model_ids) for var, model_ids in models_by_variable.items()}

    return {
        "variables_by_model": variables_by_model,
        "models_by_variable": models_by_variable,
        "variable_counts": variable_counts,
    }


def filter_models_by_variables(
    model_ids: List[str],
    variables_by_model: Dict[str, List[str]],
    include_vars: List[str],
    exclude_vars: List[str],
    include_logic: str = "ANY",
    include_contains: str = "",
    exclude_contains: str = "",
) -> List[str]:
    """
    Filter model IDs based on variable inclusion/exclusion rules.

    Parameters
    ----------
    model_ids : List[str]
        List of model IDs to filter
    variables_by_model : Dict[str, List[str]]
        Mapping of model_id to list of variables
    include_vars : List[str]
        Variables to include (models must have these)
    exclude_vars : List[str]
        Variables to exclude (models must NOT have these)
    include_logic : str, default 'ANY'
        Logic for include_vars: 'ANY' (OR) or 'ALL' (AND)
    include_contains : str, default ''
        Comma-separated patterns - models must have variables containing any of these
    exclude_contains : str, default ''
        Comma-separated patterns - models must NOT have variables containing any of these

    Returns
    -------
    List[str]
        Filtered list of model IDs

    Examples
    --------
    >>> vars_by_model = {
    ...     'm1': ['x1', 'x2'],
    ...     'm2': ['x1', 'x3'],
    ...     'm3': ['x2', 'x3']
    ... }
    >>> # Include ANY
    >>> filter_models_by_variables(['m1', 'm2', 'm3'], vars_by_model,
    ...                            ['x1'], [], 'ANY')
    ['m1', 'm2']
    >>> # Include ALL
    >>> filter_models_by_variables(['m1', 'm2', 'm3'], vars_by_model,
    ...                            ['x1', 'x2'], [], 'ALL')
    ['m1']
    >>> # Exclude
    >>> filter_models_by_variables(['m1', 'm2', 'm3'], vars_by_model,
    ...                            [], ['x3'], 'ANY')
    ['m1']
    """
    filtered = set(model_ids)

    # Apply include filter (exact match)
    if include_vars:
        include_set = set(include_vars)

        if include_logic == "ANY":
            # Keep models with at least one include_var
            filtered = {
                mid for mid in filtered if bool(set(variables_by_model.get(mid, [])) & include_set)
            }
        else:  # 'ALL'
            # Keep models with all include_vars
            filtered = {
                mid
                for mid in filtered
                if include_set.issubset(set(variables_by_model.get(mid, [])))
            }

    # Apply exclude filter (exact match)
    if exclude_vars:
        exclude_set = set(exclude_vars)
        filtered = {
            mid for mid in filtered if not bool(set(variables_by_model.get(mid, [])) & exclude_set)
        }

    # Apply include_contains filter (pattern matching)
    if include_contains and include_contains.strip():
        patterns = [p.strip().lower() for p in include_contains.split(",") if p.strip()]
        if patterns:
            filtered = {
                mid
                for mid in filtered
                if any(
                    any(pattern in var.lower() for pattern in patterns)
                    for var in variables_by_model.get(mid, [])
                )
            }

    # Apply exclude_contains filter (pattern matching)
    if exclude_contains and exclude_contains.strip():
        patterns = [p.strip().lower() for p in exclude_contains.split(",") if p.strip()]
        if patterns:
            filtered = {
                mid
                for mid in filtered
                if not any(
                    any(pattern in var.lower() for pattern in patterns)
                    for var in variables_by_model.get(mid, [])
                )
            }

    return sorted(list(filtered))


def count_formula_variables(formula: str) -> int:
    """
    Count number of predictor variables in formula.

    Parameters
    ----------
    formula : str
        Formula string in R syntax

    Returns
    -------
    int
        Number of predictor variables

    Examples
    --------
    >>> count_formula_variables("y ~ x1 + x2 + x3")
    3
    >>> count_formula_variables("y ~ .")
    1
    """
    variables = extract_variables_from_formula(formula)
    return len(variables)


def highlight_formula_variables(
    formula: str, matched_vars: List[str], highlight_color: str = "#10b981"
) -> str:
    """
    Highlight matched variables in formula with HTML spans.

    Wraps matched variable names in styled span tags for visual highlighting
    in the dashboard.

    Parameters
    ----------
    formula : str
        Formula string to highlight
    matched_vars : List[str]
        Variables to highlight
    highlight_color : str, default '#10b981'
        Color for highlighted variables (emerald-500)

    Returns
    -------
    str
        Formula string with HTML spans around matched variables

    Examples
    --------
    >>> formula = "y ~ brent + dubai + wti"
    >>> highlight_formula_variables(formula, ['brent', 'wti'])
    'y ~ <span style="color: #10b981; font-weight: 600;">brent</span> + dubai + <span style="color: #10b981; font-weight: 600;">wti</span>'
    """
    if not formula or pd.isna(formula) or not matched_vars:
        return str(formula) if formula is not None else ""

    highlighted = str(formula)

    # Sort by length (longest first) to prevent partial matches
    # e.g., if vars = ['x', 'x_lag1'], match 'x_lag1' before 'x'
    for var in sorted(matched_vars, key=len, reverse=True):
        # Escape special regex characters in variable name
        escaped_var = re.escape(var)

        # Match whole word only (word boundary)
        pattern = rf"\b{escaped_var}\b"

        replacement = (
            f'<span style="color: {highlight_color}; '
            f"font-weight: 600; background-color: rgba(16, 185, 129, 0.1); "
            f'padding: 1px 3px; border-radius: 2px;">'
            f"{var}</span>"
        )

        highlighted = re.sub(pattern, replacement, highlighted)

    return highlighted


def filter_models_by_variable_count(
    model_ids: List[str],
    variables_by_model: Dict[str, List[str]],
    min_vars: int = 1,
    max_vars: int = 999,
) -> List[str]:
    """
    Filter models by number of predictor variables.

    Useful for quick filters like "1-3 vars", "4-6 vars", "7+ vars".

    Parameters
    ----------
    model_ids : List[str]
        List of model IDs to filter
    variables_by_model : Dict[str, List[str]]
        Mapping of model_id to list of variables
    min_vars : int, default 1
        Minimum number of variables (inclusive)
    max_vars : int, default 999
        Maximum number of variables (inclusive)

    Returns
    -------
    List[str]
        Filtered list of model IDs

    Examples
    --------
    >>> vars_by_model = {
    ...     'm1': ['x1', 'x2'],           # 2 vars
    ...     'm2': ['x1', 'x2', 'x3'],     # 3 vars
    ...     'm3': ['x1']                   # 1 var
    ... }
    >>> filter_models_by_variable_count(['m1', 'm2', 'm3'], vars_by_model, 1, 2)
    ['m1', 'm3']
    """
    filtered = [
        mid for mid in model_ids if min_vars <= len(variables_by_model.get(mid, [])) <= max_vars
    ]

    return sorted(filtered)
