"""
mold(): Convert formula + data → model-ready format

The mold() function is the core of hardhat's preprocessing. It:
1. Parses the formula using formulaic
2. Creates design matrices for outcomes and predictors
3. Captures metadata in a Blueprint
4. Returns MoldedData ready for model fitting

This ensures consistent data structure and prevents common pitfalls like:
- Misaligned columns between train and test
- Unseen factor levels in test data
- Type mismatches

Note: Formulaic's ModelSpec is fully picklable, enabling true multiprocessing
with loky/joblib (unlike patsy's DesignInfo which was unpicklable).
"""

from typing import Any, Dict, List, Mapping, Tuple
import warnings
import pandas as pd
from formulaic import model_matrix
import re

from py_hardhat.blueprint import Blueprint, MoldedData
from py_hardhat._formula_terms import formula_rhs
from py_hardhat.formula_safety import UnsafeFormulaError, check_formula_expressions

# Canonical dtype selector for datetime columns, including tz-aware variants.
# pandas reports tz-aware columns as "datetimetz" in select_dtypes; "datetime"
# is a broad alias that pandas resolves to datetime64[ns] without tz.  All
# three entries are needed so that tz-aware columns are handled consistently
# in every code path (dot-notation exclusion, _convert_datetime_columns, and
# the forge equivalent).
_DATETIME_DTYPES: list = ["datetime", "datetime64", "datetimetz"]


def _apply_indicator_collapse(
    X_mat,
    source_data,
    indicators,
    factor_levels=None,
    row_index=None,
):
    """Collapse formulaic one-hot columns to integer label codes when indicators=='none'.

    When ``indicators == 'none'`` (used by tree-based models), formulaic's
    one-hot encoded columns ``col[T.level]`` are dropped and replaced with a
    single integer-label column (``pd.Categorical(...).codes + 1``). This keeps
    categorical information in a single column rather than expanding to multiple
    binary columns. No-op when ``indicators != 'none'``.

    This is the SHARED helper used by both mold() (training) and forge()
    (prediction) so that the label-encoding transform is IDENTICAL on both
    paths. Without this, forge()'s get_model_matrix() would regenerate the
    one-hot columns and never collapse them back, breaking the mold/forge
    identical-transform contract (FIX-9 / F-001).

    Args:
        X_mat: Design matrix (DataFrame) produced by formulaic.
        source_data: The original (un-encoded) data containing the raw
            categorical columns (used to detect categorical columns and, on the
            training path, to derive the categories).
        indicators: The encoding strategy ("traditional" or "none").
        factor_levels: Optional mapping of column name -> ordered list of
            training categories. CRITICAL: on the forge/predict path this MUST
            be supplied (from ``blueprint.factor_levels``) so that a given
            category maps to the SAME integer code as during training. When
            omitted (mold/training path) categories are derived from the data.
        row_index: Optional index to align ``source_data`` against (matches the
            rows that survived formulaic NaN-outcome dropping). When omitted,
            ``X_mat.index`` is used.

    Returns:
        The transformed design matrix (same object, mutated in place).
    """
    if indicators != "none":
        return X_mat

    # Index to align the source categorical values against the design matrix.
    if row_index is None:
        row_index = X_mat.index

    # Detect categorical columns in the original (un-encoded) source data.
    categorical_cols = source_data.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        # Find formulaic one-hot encoded columns for this categorical variable,
        # e.g. "col[T.level]".
        encoded_cols = [c for c in X_mat.columns if c.startswith(f"{col}[")]
        if not encoded_cols:
            continue

        # Remove the one-hot encoded columns.
        X_mat = X_mat.drop(columns=encoded_cols)

        # Align the raw categorical values to the surviving rows. Using
        # source_data[col] directly could produce a codes array of the wrong
        # length when formulaic dropped NaN-outcome rows.
        aligned_data = source_data.loc[row_index, col]

        if factor_levels is not None and col in factor_levels:
            # forge/predict path: build the Categorical using the EXACT training
            # categories so that each category maps to the same integer code as
            # training. factor_levels values may be tuples (frozen blueprint);
            # pd.Categorical accepts any sequence.
            cat_series = pd.Categorical(aligned_data, categories=list(factor_levels[col]))
        else:
            # mold/training path: derive categories from the data itself.
            cat_series = pd.Categorical(aligned_data)

        # Use codes + 1 to avoid -1 for NaN / unseen values.
        X_mat[col] = cat_series.codes + 1

    return X_mat


# A standalone ``.`` (dot notation: "all other columns").  A ``.`` inside a
# number (``0.5``, ``.5``) or an attribute/call (``np.log``) is not one.
_DOT_TOKEN = re.compile(r"(?<![\w.\)\]'\"])\.(?![\w.(])")


def _lhs_outcome_columns(lhs: str, columns) -> List[str]:
    """Return every data column the formula's left-hand side refers to.

    ``np.log(y)``, ``I(y * 2)`` and ``Q("a b")`` all name raw columns that must
    never reappear as predictors when ``.`` is expanded. formulaic parses the
    LHS (nothing is evaluated) and lists the variables each term uses; only
    names that are columns of ``data`` are kept, so ``np`` and other callables
    drop out. If formulaic cannot parse the LHS, fall back to splitting on
    ``+`` and unwrapping ``Q("...")``.
    """
    column_set = set(columns)
    try:
        from formulaic import Formula

        required = Formula(f"{lhs} ~ 1").lhs.required_variables
        found = [str(v) for v in required if str(v) in column_set]
    except Exception:
        found = []
    if not found:
        for part in lhs.split("+"):
            part = part.strip()
            q_match = re.match(r'Q\(["\'](.+?)["\']\)', part)
            found.append(q_match.group(1) if q_match else part)
    # Keep data-column order for determinism.
    found_set = set(found)
    ordered = [c for c in columns if c in found_set]
    return ordered + [c for c in found if c not in column_set]


def _uses_dot_notation(rhs: str) -> bool:
    """True when the right-hand side holds a standalone ``.`` term."""
    return bool(_DOT_TOKEN.search(rhs))


def mold(
    formula: str,
    data: pd.DataFrame,
    intercept: bool = True,
    indicators: str = "traditional",
) -> MoldedData:
    """
    Convert formula + data into model-ready format with Blueprint.

    Args:
        formula: R-style formula string (e.g., "y ~ x1 + x2")
            Supports:
            - Dot notation: "y ~ ." (all columns except outcome)
            - Interactions: "y ~ x1 * x2" or "y ~ x1:x2"
            - Transformations: "y ~ I(x1**2)"
            - Categorical: "y ~ C(category)"
        data: pandas DataFrame containing the variables
        intercept: Whether to include intercept (default True)
        indicators: Categorical encoding strategy:
            - "traditional": One-hot encoding with reference category dropped
            - "none": Keep categorical as-is (for tree-based models)

    Returns:
        MoldedData containing:
            - outcomes: DataFrame with outcome variable(s)
            - predictors: DataFrame with predictor variables (design matrix)
            - blueprint: Blueprint for applying same preprocessing to new data
            - extras: Dict with additional metadata

    Example:
        >>> data = pd.DataFrame({
        ...     "sales": [100, 200, 300],
        ...     "price": [10, 20, 30],
        ...     "category": ["A", "B", "A"]
        ... })
        >>> molded = mold("sales ~ price + category", data)
        >>> molded.predictors.columns
        Index(['Intercept', 'price', 'category[T.B]'], dtype='object')

    Raises:
        ValueError: If formula is invalid or references missing columns
        UnsafeFormulaError: (a ``ValueError``) if a term that formulaic would
            evaluate as Python contains anything outside the allow-list of
            ``py_hardhat.check_formula_expressions`` -- e.g. a call to a
            function other than the formula transforms and ``np`` maths.
            Fit inside ``py_hardhat.allow_unsafe_formulas()`` to skip the check
            for a formula you trust.
    """

    # Input type validation
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")

    # Early validation: Check if formula references columns with spaces
    # This catches cases where column names have spaces before formulaic parsing

    # Extract potential column names from raw formula (before expansion)
    # Look for multi-word tokens that might be column names
    raw_tokens = re.findall(r"[\w\s]+", formula)
    raw_cols_with_spaces = [
        token.strip()
        for token in raw_tokens
        if " " in token.strip() and token.strip() in data.columns
    ]

    # Also check for dot notation which expands to all columns except outcome
    # If formula uses "." (dot notation), check all non-outcome columns for spaces
    if "~" in formula:
        lhs, rhs = formula.split("~", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()

        if _uses_dot_notation(rhs):
            # Dot notation is used - check all potential predictor columns for spaces
            # Extract outcome column(s) from LHS
            outcome_cols = _lhs_outcome_columns(lhs, data.columns)

            # Check all non-outcome columns for spaces
            for col in data.columns:
                if col not in outcome_cols and " " in col:
                    raw_cols_with_spaces.append(col)

    # Remove duplicates
    raw_cols_with_spaces = list(set(raw_cols_with_spaces))

    if raw_cols_with_spaces:
        raise ValueError(
            f"Column names used in formula cannot contain spaces. Found {len(raw_cols_with_spaces)} invalid column(s):\n"
            f"  {raw_cols_with_spaces[:5]}\n"  # Show first 5
            f"Please rename these columns before using them in formulas. Example:\n"
            f"  data = data.rename(columns={{'{raw_cols_with_spaces[0]}': '{raw_cols_with_spaces[0].replace(' ', '_')}'}})\n"
            f"Or use: data.columns = data.columns.str.replace(' ', '_')"
        )

    # Check for all-NaN columns which will be silently dropped or cause issues
    all_nan_cols = [col for col in data.columns if data[col].isna().all()]
    if all_nan_cols:
        warnings.warn(
            f"Found {len(all_nan_cols)} column(s) where all values are NaN: "
            f"{all_nan_cols[:5]}{'...' if len(all_nan_cols) > 5 else ''}. "
            f"These columns carry no information and may be silently dropped "
            f"or cause issues during model fitting. Consider removing them "
            f"before modeling.",
            UserWarning,
            stacklevel=2,
        )

    # C6 fix: Check for NaN values in categorical columns before formula parsing
    categorical_cols = data.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if data[col].isna().any():
            nan_count = data[col].isna().sum()
            raise ValueError(
                f"Categorical column '{col}' contains {nan_count} NaN value(s). "
                f"Categorical columns must not contain missing values. "
                f"Please handle missing values before modeling, e.g.:\n"
                f"  data['{col}'] = data['{col}'].fillna('missing')\n"
                f"  # or use py_recipes step_impute_mode()"
            )

    # C5 fix: Auto-exclude datetime columns when dot notation is used
    if "~" in formula:
        lhs_part, rhs_part = formula.split("~", 1)
        if _uses_dot_notation(rhs_part):
            datetime_cols = data.select_dtypes(include=_DATETIME_DTYPES).columns.tolist()
            if datetime_cols:
                # Expand dot to explicit columns, excluding outcome and datetime
                # Every raw column the LHS uses (``np.log(y)`` -> ``y``) is an
                # outcome and must not be expanded into the predictors.
                outcome_names = _lhs_outcome_columns(lhs_part.strip(), data.columns)
                exclude_cols = set(outcome_names) | set(datetime_cols)
                predictor_cols_explicit = [c for c in data.columns if c not in exclude_cols]
                if not predictor_cols_explicit:
                    raise ValueError(
                        "No predictor columns remain after excluding outcome and datetime columns. "
                        f"Excluded datetime columns: {datetime_cols}"
                    )

                # M-F1 fix: quote column names with special characters (e.g.
                # "-", ":", "*") using ``Q("...")`` so formulaic does not
                # misinterpret them as operators. Plain identifiers are left
                # unquoted to preserve downstream column naming.
                rhs_expanded = formula_rhs(predictor_cols_explicit)
                # Replace only the ``.`` term; keep the rest of the right-hand
                # side (``. - x3``, ``. + I(x1**2)``) as written.
                if rhs_part.strip() == ".":
                    new_rhs = rhs_expanded
                else:
                    new_rhs = _DOT_TOKEN.sub(lambda _m: f"({rhs_expanded})", rhs_part.strip())
                formula = f"{lhs_part.strip()} ~ {new_rhs}"

    # Convert any datetime columns referenced in the formula to numeric so
    # formulaic can handle them (formulaic doesn't natively handle datetimes).
    data_for_formula, datetime_cols = _convert_datetime_columns(data, formula)

    # Parse formula and create design matrices using formulaic
    # Formulaic supports dot notation natively, no need for _expand_dot_formula()
    try:
        # formulaic eval()s every factor that is not a plain column lookup
        # (I(...), log(x), C(...), {...}).  Refuse anything outside the
        # allow-list BEFORE evaluation (issue #547); skipped inside
        # ``py_hardhat.allow_unsafe_formulas()``.
        check_formula_expressions(formula, data_for_formula.columns)

        # Create design matrices using formulaic
        # model_matrix returns a ModelMatrices object that can be unpacked
        y_mat, X_mat = model_matrix(formula, data_for_formula)

        # Convert to regular pandas DataFrames while preserving model_spec
        # The model_spec is stored on the ModelMatrix objects
        predictor_model_spec = X_mat.model_spec
        outcome_model_spec = y_mat.model_spec

        # Convert to pandas DataFrame (ModelMatrix is a DataFrame subclass)
        y_mat = pd.DataFrame(y_mat)
        X_mat = pd.DataFrame(X_mat)

        # Check if formulaic dropped NaN outcome rows
        input_row_count = len(data)
        output_row_count = len(y_mat)

    except UnsafeFormulaError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to parse formula '{formula}': {str(e)}") from e

    # Track dropped NaN rows for extras and warn the user
    extras = {}
    if output_row_count < input_row_count:
        dropped_count = input_row_count - output_row_count
        warnings.warn(
            f"mold() dropped {dropped_count} row(s) with NaN values in the outcome or "
            f"predictor columns. "
            f"Input had {input_row_count} rows; output has {output_row_count} rows. "
            f"This is expected behavior when values are missing, but may indicate "
            f"data quality issues. Consider using dropna() before modeling, "
            f"or use Recipe.step_naomit() for explicit handling.",
            UserWarning,
            stacklevel=2,
        )
        # Track which rows were dropped so downstream code can handle alignment.
        #
        # HH-2/HH-3 fix (ultra review 2026-06-10): derive the dropped rows from
        # the INDEX DIFFERENCE — formulaic's na_action='drop' preserves the
        # surviving original index on the design matrices. The previous
        # outcome-NaN re-derivation was wrong when predictor NaNs caused drops
        # (reported zero dropped rows) and raised a raw KeyError for
        # transformed outcomes (column named e.g. 'np.log(y)' is not in data).
        dropped_indices = data.index.difference(y_mat.index).tolist()
        extras["dropped_nan_indices"] = dropped_indices
        extras["nan_drop_count"] = len(dropped_indices)

    # Handle intercept option
    if not intercept and "Intercept" in X_mat.columns:
        X_mat = X_mat.drop(columns=["Intercept"])

    # Handle indicators option
    # For tree-based models (indicators=="none"), replace one-hot encoded
    # columns with label-encoded originals via the shared _apply_indicator_collapse
    # helper. Using the shared helper (instead of inline logic) guarantees the
    # SAME transform runs in forge() at predict time (FIX-9 / F-001).
    #
    # Training path: factor_levels is None so categories are derived from the
    # data itself. row_index=y_mat.index handles M-F4 — when formulaic dropped
    # NaN-outcome rows, X_mat has fewer rows than `data`, so we align on the
    # rows that survived. This is behaviour-identical to the prior inline block.
    X_mat = _apply_indicator_collapse(
        X_mat,
        data,
        indicators,
        factor_levels=None,
        row_index=y_mat.index,
    )

    # Extract roles from formula
    outcome_cols = list(y_mat.columns)
    predictor_cols = list(X_mat.columns)

    roles: Dict[str, Tuple[str, ...]] = {
        "outcome": tuple(outcome_cols),
        "predictor": tuple(predictor_cols),
    }

    # Extract factor levels for categorical variables
    factor_levels: Mapping[str, Tuple[Any, ...]] = {
        col: tuple(levels) for col, levels in _extract_factor_levels(data, X_mat).items()
    }

    # Extract column types (use original data for type info)
    ptypes = {col: str(data[col].dtype) for col in data.columns}

    # Store datetime columns that were converted
    datetime_conversions = datetime_cols

    # Create Blueprint with formulaic ModelSpec (picklable!)
    blueprint = Blueprint(
        formula=formula,
        roles=roles,
        factor_levels=factor_levels,
        column_order=tuple(predictor_cols),
        ptypes=ptypes,
        intercept=intercept,
        indicators=indicators,
        model_spec=predictor_model_spec,
        outcome_spec=outcome_model_spec,
    )

    # Create MoldedData
    molded = MoldedData(
        outcomes=y_mat,
        predictors=X_mat,
        blueprint=blueprint,
        extras=extras,
    )

    return molded


def _extract_factor_levels(data: pd.DataFrame, design_matrix: pd.DataFrame) -> Dict[str, List[Any]]:
    """
    Extract categorical variable levels from design matrix.

    This captures the factor levels used in one-hot encoding so we can
    enforce them in forge() to prevent new levels in test data.

    F1 fix: only categoricals the model actually references are captured. The
    base column name of every design-matrix column is recovered by stripping
    formulaic's ``[...]`` encoding suffix (e.g. ``region[T.B]`` -> ``region``);
    ``indicators=="none"`` collapse keeps the original name (``region``). A
    categorical present in ``data`` but *not* referenced by the formula never
    appears in ``design_matrix``, so it is excluded. This stops the
    over-capture that made ``forge()`` demand unused categoricals at predict
    time on the fallback path (``forge._validate_columns`` updates the required
    set from ``factor_levels`` keys when ``model_spec.required_variables`` is
    unavailable).

    Args:
        data: Original data DataFrame
        design_matrix: Design matrix created by formulaic

    Returns:
        Dict mapping categorical column names to their levels
    """
    factor_levels = {}

    # Identify categorical columns
    categorical_cols = data.select_dtypes(include=["object", "category"]).columns

    # Base column names referenced by the design matrix (used predictors only).
    # Stripping the "[...]" suffix recovers the raw column behind each encoded
    # design column; collapsed (indicators=="none") columns keep their name.
    referenced_bases = {str(c).split("[")[0] for c in design_matrix.columns}

    for col in categorical_cols:
        if col in data.columns and col in referenced_bases:
            # Get unique levels, excluding NaN, sorted for consistency
            unique_vals = data[col].dropna().unique()
            try:
                levels = sorted(unique_vals)
            except TypeError:
                # Mixed types that can't be sorted
                levels = list(unique_vals)
            factor_levels[col] = levels

    return factor_levels


def _convert_datetime_columns(data: pd.DataFrame, formula: str) -> tuple:
    """
    Convert datetime columns used in formula to numeric (ordinal days).

    Formulaic doesn't natively handle datetime columns like patsy did.
    This function identifies datetime columns referenced in the formula
    and converts them to numeric values (days since Unix epoch).

    Args:
        data: Original data DataFrame
        formula: Formula string (e.g., "y ~ date + x1")

    Returns:
        Tuple of (converted_data, datetime_cols_list)
        - converted_data: DataFrame with datetime columns converted to numeric
        - datetime_cols_list: List of column names that were converted
    """
    import numpy as np

    # Find datetime columns in the data (include tz-aware via "datetimetz")
    datetime_cols = data.select_dtypes(include=_DATETIME_DTYPES).columns.tolist()

    if not datetime_cols:
        return data, []

    # Check which datetime columns are used in the formula
    # (either explicitly or via dot notation)
    used_datetime_cols = []

    # Parse formula to find used columns
    if "~" in formula:
        lhs, rhs = formula.split("~", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()

        # Check for dot notation (uses all columns except outcome)
        if _uses_dot_notation(rhs):
            # Dot notation expands to all non-outcome columns
            outcome_cols = [c.strip() for c in lhs.split("+")]
            for col in datetime_cols:
                if col not in outcome_cols:
                    used_datetime_cols.append(col)
        else:
            # Check if datetime columns are explicitly in the formula
            for col in datetime_cols:
                # Check if column name appears in RHS (handling various formula patterns)
                # Simple check: column name as a word
                if re.search(rf"\b{re.escape(col)}\b", rhs):
                    used_datetime_cols.append(col)
    else:
        # No ~ in formula, check all datetime cols
        for col in datetime_cols:
            if re.search(rf"\b{re.escape(col)}\b", formula):
                used_datetime_cols.append(col)

    if not used_datetime_cols:
        return data, []

    # Create a copy and convert datetime columns to numeric
    data_converted = data.copy()

    for col in used_datetime_cols:
        # Convert to ordinal (days since Unix epoch)
        # This preserves the time relationship in a way formulaic can handle
        data_converted[col] = _datetime_to_epoch_days(data_converted[col])

    return data_converted, used_datetime_cols


def _datetime_to_epoch_days(series: pd.Series) -> pd.Series:
    """
    Convert a datetime Series to float days-since-Unix-epoch.

    Computed via Timestamp subtraction rather than `.astype('int64') // 10**9
    // 86400` because that cast returns the raw integer in whatever unit the
    underlying datetime64 array is stored in (ns/us/ms/s — pandas 2.x no
    longer guarantees ns, e.g. DuckDB's `.df()` produces datetime64[us]), so
    dividing by a hard-coded 10**9 (ns->s) silently mis-scales any non-ns
    column. Timestamp/Timedelta arithmetic normalizes the unit internally,
    so this is correct regardless of storage resolution.
    """
    dt_col = pd.to_datetime(series)
    if getattr(dt_col.dt, "tz", None) is not None:
        dt_col = dt_col.dt.tz_convert("UTC").dt.tz_localize(None)
    days = (dt_col - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
    return days.astype("float64")
