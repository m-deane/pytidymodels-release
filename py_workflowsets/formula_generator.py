"""
Formula combination generator for systematic model exploration.

This module provides functions to generate all possible formula combinations
for use with WorkflowSet, supporting both traditional combination-based
generation and sophisticated positional variable specification.
"""

from typing import List, Dict, Optional, Tuple
from itertools import combinations, product


def generate_formula_combinations(
    outcome: str,
    predictors: Optional[List[str]] = None,
    predictor_positions: Optional[Dict[int, List[str]]] = None,
    max_predictors: Optional[int] = None,
    min_predictors: int = 1,
    max_positions: Optional[int] = None,
    position_mode: str = "sequential",
    include_interactions: bool = False,
    include_polynomials: bool = False,
    polynomial_degree: int = 2,
    interaction_depth: int = 2,
    deduplicate: bool = True,
) -> List[str]:
    """
    Generate all possible formula combinations.

    Supports TWO modes:
    1. COMBINATION MODE: Uses `predictors` parameter - generates all combinations
    2. POSITIONAL MODE: Uses `predictor_positions` parameter - generates positional combinations

    Parameters
    ----------
    outcome : str
        The outcome variable name (e.g., "y", "sales", "target")

    predictors : list of str, optional
        COMBINATION MODE: Flat list of all predictor variables
        Generates all possible combinations of these predictors
        Example: ['price', 'promotion', 'temperature']
        Cannot be used with `predictor_positions`

    predictor_positions : dict of {int: list of str}, optional
        POSITIONAL MODE: Maps position number to list of candidate variables
        Key = position number (1, 2, 3, ...), must be consecutive starting from 1
        Value = list of variable names that can occupy that position
        Example: {1: ['price', 'cost'], 2: ['promotion', 'discount'], 3: ['temp', 'humidity']}
        Cannot be used with `predictors`

    max_predictors : int, optional
        COMBINATION MODE: Maximum number of predictors per formula
        Only applies when using `predictors` parameter

    min_predictors : int, default=1
        COMBINATION MODE: Minimum number of predictors per formula
        Only applies when using `predictors` parameter

    max_positions : int, optional
        POSITIONAL MODE: Maximum position to include (e.g., 2 = use positions 1 and 2 only)
        Only applies when using `predictor_positions` parameter
        If None, uses all positions provided in predictor_positions

    position_mode : str, default='sequential'
        POSITIONAL MODE: How to combine positions
        - 'sequential': Always include position 1, then 1+2, then 1+2+3, etc.
          Example with 3 positions: [pos1], [pos1+pos2], [pos1+pos2+pos3]
        - 'cumulative': Same as sequential (alias for clarity)
        Only applies when using `predictor_positions`

    include_interactions : bool, default=False
        Add 2-way interaction terms using I(var1*var2) syntax
        COMBINATION MODE: All pairwise interactions of predictors in formula
        POSITIONAL MODE: All pairwise interactions of variables in formula

    include_polynomials : bool, default=False
        Add polynomial terms using I(var**degree) syntax
        Applied to all variables in formula

    polynomial_degree : int, default=2
        Degree for polynomial terms (2 = quadratic, 3 = cubic, etc.)

    interaction_depth : int, default=2
        Depth of interactions (2 = pairwise, 3 = three-way, etc.)
        Currently only depth=2 supported

    deduplicate : bool, default=True
        Remove duplicate formulas that may arise from positional combinations
        Example: If 'price' appears in positions 1 and 2, 'y ~ price + price' is deduplicated

    Returns
    -------
    list of str
        List of formula strings, sorted by complexity (number of terms)

    Raises
    ------
    ValueError
        - If both `predictors` and `predictor_positions` are provided
        - If neither `predictors` nor `predictor_positions` are provided
        - If `predictor_positions` keys are not consecutive integers starting from 1
        - If any position list is empty
        - If `position_mode` is not 'sequential' or 'cumulative'
        - If `interaction_depth` is not 2 (only pairwise currently supported)

    Examples
    --------
    Combination mode - all combinations:
    >>> formulas = generate_formula_combinations(
    ...     outcome='sales',
    ...     predictors=['price', 'promotion', 'temperature'],
    ...     max_predictors=2
    ... )
    >>> len(formulas)
    6

    Positional mode - systematic position exploration:
    >>> formulas = generate_formula_combinations(
    ...     outcome='sales',
    ...     predictor_positions={
    ...         1: ['price', 'cost'],
    ...         2: ['promotion', 'discount']
    ...     }
    ... )
    >>> len(formulas)  # 2 (pos1) + 4 (pos1+pos2)
    6

    With interactions and polynomials:
    >>> formulas = generate_formula_combinations(
    ...     outcome='y',
    ...     predictors=['x1', 'x2'],
    ...     include_interactions=True,
    ...     include_polynomials=True
    ... )
    >>> 'y ~ x1 + x2 + I(x1*x2) + I(x1**2) + I(x2**2)' in formulas
    True
    """
    # Validate mode selection
    if predictors is not None and predictor_positions is not None:
        raise ValueError("Cannot specify both 'predictors' and 'predictor_positions'")

    if predictors is None and predictor_positions is None:
        raise ValueError("Must specify either 'predictors' or 'predictor_positions'")

    # Validate interaction depth
    if interaction_depth != 2:
        raise ValueError(
            f"Only interaction_depth=2 is currently supported, got {interaction_depth}"
        )

    # Route to appropriate mode
    if predictors is not None:
        return _generate_combination_formulas(
            outcome=outcome,
            predictors=predictors,
            max_predictors=max_predictors,
            min_predictors=min_predictors,
            include_interactions=include_interactions,
            include_polynomials=include_polynomials,
            polynomial_degree=polynomial_degree,
        )
    else:
        return _generate_positional_formulas(
            outcome=outcome,
            predictor_positions=predictor_positions,
            max_positions=max_positions,
            position_mode=position_mode,
            include_interactions=include_interactions,
            include_polynomials=include_polynomials,
            polynomial_degree=polynomial_degree,
            deduplicate=deduplicate,
        )


def _generate_combination_formulas(
    outcome: str,
    predictors: List[str],
    max_predictors: Optional[int],
    min_predictors: int,
    include_interactions: bool,
    include_polynomials: bool,
    polynomial_degree: int,
) -> List[str]:
    """
    Generate formulas using combination mode (all subsets of predictors).

    Parameters
    ----------
    outcome : str
        Outcome variable name
    predictors : list of str
        List of predictor variables
    max_predictors : int or None
        Maximum number of predictors per formula
    min_predictors : int
        Minimum number of predictors per formula
    include_interactions : bool
        Whether to add interaction terms
    include_polynomials : bool
        Whether to add polynomial terms
    polynomial_degree : int
        Degree for polynomial terms

    Returns
    -------
    list of str
        List of formula strings sorted by complexity
    """
    formulas = []
    n_predictors = len(predictors)

    # Determine range of predictor counts
    max_p = max_predictors if max_predictors is not None else n_predictors
    max_p = min(max_p, n_predictors)  # Can't exceed available predictors

    # Generate formulas for each predictor count
    for n in range(min_predictors, max_p + 1):
        for predictor_combo in combinations(predictors, n):
            # Create base formula
            base_formula = _create_base_formula(outcome, predictor_combo)
            formulas.append(base_formula)

            # Add interaction variant
            if include_interactions and len(predictor_combo) >= 2:
                interaction_formula = _add_interactions(base_formula, predictor_combo)
                formulas.append(interaction_formula)

            # Add polynomial variant
            if include_polynomials:
                poly_formula = _add_polynomials(base_formula, predictor_combo, polynomial_degree)
                formulas.append(poly_formula)

            # Add both interactions and polynomials
            if include_interactions and include_polynomials and len(predictor_combo) >= 2:
                full_formula = _add_interactions(base_formula, predictor_combo)
                full_formula = _add_polynomials(full_formula, predictor_combo, polynomial_degree)
                formulas.append(full_formula)

    # Sort by complexity (number of terms)
    formulas = _sort_by_complexity(formulas)

    return formulas


def _generate_positional_formulas(
    outcome: str,
    predictor_positions: Dict[int, List[str]],
    max_positions: Optional[int],
    position_mode: str,
    include_interactions: bool,
    include_polynomials: bool,
    polynomial_degree: int,
    deduplicate: bool,
) -> List[str]:
    """
    Generate formulas using positional mode (Cartesian product of position lists).

    Parameters
    ----------
    outcome : str
        Outcome variable name
    predictor_positions : dict of {int: list of str}
        Maps position number to list of candidate variables
    max_positions : int or None
        Maximum position to include
    position_mode : str
        How to combine positions ('sequential' or 'cumulative')
    include_interactions : bool
        Whether to add interaction terms
    include_polynomials : bool
        Whether to add polynomial terms
    polynomial_degree : int
        Degree for polynomial terms
    deduplicate : bool
        Whether to remove duplicate variable formulas

    Returns
    -------
    list of str
        List of formula strings sorted by complexity
    """
    # Validate position_mode
    if position_mode not in ["sequential", "cumulative"]:
        raise ValueError(
            f"position_mode must be 'sequential' or 'cumulative', got '{position_mode}'"
        )

    # Validate position numbering
    expected_keys = set(range(1, len(predictor_positions) + 1))
    if set(predictor_positions.keys()) != expected_keys:
        raise ValueError(
            f"Position keys must be consecutive integers starting from 1. "
            f"Expected {expected_keys}, got {set(predictor_positions.keys())}"
        )

    # Validate no empty position lists
    for pos, vars_list in predictor_positions.items():
        if not vars_list:
            raise ValueError(f"Position {pos} has empty variable list")

    formulas = []
    n_positions = len(predictor_positions)
    max_pos = max_positions if max_positions is not None else n_positions

    # Iterate through positions: 1, 1+2, 1+2+3, etc. (sequential mode)
    for n in range(1, max_pos + 1):
        # Get variable lists for positions 1 through n
        position_lists = [predictor_positions[i] for i in range(1, n + 1)]

        # Generate Cartesian product of these position lists
        for var_combination in product(*position_lists):
            # var_combination is tuple like ('price', 'promotion', 'temperature')

            # Check for duplicates if deduplicate=True
            if deduplicate and len(var_combination) != len(set(var_combination)):
                continue  # Skip formulas with duplicate variables

            # Create base formula
            base_formula = _create_base_formula(outcome, var_combination)
            formulas.append(base_formula)

            # Add interaction variant
            if include_interactions and len(var_combination) >= 2:
                interaction_formula = _add_interactions(base_formula, var_combination)
                formulas.append(interaction_formula)

            # Add polynomial variant
            if include_polynomials:
                poly_formula = _add_polynomials(base_formula, var_combination, polynomial_degree)
                formulas.append(poly_formula)

            # Add both interactions and polynomials
            if include_interactions and include_polynomials and len(var_combination) >= 2:
                full_formula = _add_interactions(base_formula, var_combination)
                full_formula = _add_polynomials(full_formula, var_combination, polynomial_degree)
                formulas.append(full_formula)

    # Sort by complexity (number of terms)
    formulas = _sort_by_complexity(formulas)

    return formulas


def _create_base_formula(outcome: str, predictors: Tuple[str, ...]) -> str:
    """
    Create base formula string from outcome and predictor variables.

    Parameters
    ----------
    outcome : str
        Outcome variable name
    predictors : tuple of str
        Predictor variable names

    Returns
    -------
    str
        Formula string like "y ~ x1 + x2"
    """
    predictor_str = " + ".join(predictors)
    return f"{outcome} ~ {predictor_str}"


def _add_interactions(formula: str, predictors: Tuple[str, ...]) -> str:
    """
    Add pairwise interaction terms to formula.

    Parameters
    ----------
    formula : str
        Base formula string
    predictors : tuple of str
        Predictor variables to create interactions from

    Returns
    -------
    str
        Formula with interaction terms added
    """
    interaction_terms = []
    for v1, v2 in combinations(predictors, 2):
        interaction_terms.append(f"I({v1}*{v2})")

    if interaction_terms:
        return f"{formula} + {' + '.join(interaction_terms)}"
    return formula


def _add_polynomials(formula: str, predictors: Tuple[str, ...], degree: int) -> str:
    """
    Add polynomial terms to formula.

    Parameters
    ----------
    formula : str
        Base formula string (may already have interaction terms)
    predictors : tuple of str
        Predictor variables to create polynomial terms from
    degree : int
        Polynomial degree (2 = quadratic, 3 = cubic, etc.)

    Returns
    -------
    str
        Formula with polynomial terms added
    """
    poly_terms = [f"I({var}**{degree})" for var in predictors]
    return f"{formula} + {' + '.join(poly_terms)}"


def _sort_by_complexity(formulas: List[str]) -> List[str]:
    """
    Sort formulas by complexity (number of terms).

    Simpler formulas (fewer terms) come first.

    Parameters
    ----------
    formulas : list of str
        Formula strings to sort

    Returns
    -------
    list of str
        Sorted formula strings
    """

    def count_terms(formula: str) -> int:
        # Count '+' signs on right side of '~' to get term count
        rhs = formula.split("~")[1].strip()
        return rhs.count("+") + 1

    return sorted(formulas, key=count_terms)


# Convenience function aliases
def leave_out_formula_vars(
    outcome: str,
    predictors: List[str],
    max_predictors: Optional[int] = None,
    min_predictors: int = 1,
    include_interactions: bool = False,
    include_polynomials: bool = False,
    polynomial_degree: int = 2,
) -> List[str]:
    """
    Generate formulas by systematically leaving out predictor variables.

    This is an alias for `generate_formula_combinations` in combination mode,
    named to match R's tidymodels workflowsets functionality.

    Parameters
    ----------
    outcome : str
        The outcome variable name
    predictors : list of str
        List of all predictor variables
    max_predictors : int, optional
        Maximum number of predictors per formula
    min_predictors : int, default=1
        Minimum number of predictors per formula
    include_interactions : bool, default=False
        Add 2-way interaction terms
    include_polynomials : bool, default=False
        Add polynomial terms
    polynomial_degree : int, default=2
        Degree for polynomial terms

    Returns
    -------
    list of str
        List of formula strings

    Examples
    --------
    >>> formulas = leave_out_formula_vars(
    ...     outcome='y',
    ...     predictors=['x1', 'x2', 'x3'],
    ...     max_predictors=2
    ... )
    >>> len(formulas)  # C(3,1) + C(3,2) = 3 + 3
    6
    """
    return generate_formula_combinations(
        outcome=outcome,
        predictors=predictors,
        max_predictors=max_predictors,
        min_predictors=min_predictors,
        include_interactions=include_interactions,
        include_polynomials=include_polynomials,
        polynomial_degree=polynomial_degree,
    )
