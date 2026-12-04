"""
forge(): Apply Blueprint to new data for prediction

The forge() function applies a Blueprint created by mold() to new data.
It ensures that test/prediction data has exactly the same structure as
training data by:
1. Enforcing factor levels (error on unseen categories)
2. Aligning columns in the same order
3. Applying the same formula transformations
4. Validating data types

This prevents common errors like:
- New factor levels appearing in test data
- Columns in different order
- Missing columns
- Type mismatches

Note: Uses formulaic's ModelSpec.get_model_matrix() which maintains
consistent categorical encoding and is fully picklable for parallel processing.
"""

import re
import warnings
from typing import Optional, Tuple

import pandas as pd

from py_hardhat.blueprint import Blueprint, MoldedData
from py_hardhat.mold import _DATETIME_DTYPES, _apply_indicator_collapse, _datetime_to_epoch_days

_QUOTED_TERM = re.compile(r"^Q\(([\"'])(.*)\1\)$")


def _role_base_name(col: str) -> Optional[str]:
    """Raw column name for a design-matrix role, or None for the intercept."""
    base = str(col).split("[")[0]
    if base == "Intercept":
        return None
    quoted = _QUOTED_TERM.match(base)
    return quoted.group(2) if quoted else base


def _predictor_base_columns(blueprint: Blueprint) -> set:
    """Raw predictor column names stored on ``blueprint.roles`` (Q() unwrapped)."""
    bases = set()
    for col in blueprint.roles.get("predictor", []):
        name = _role_base_name(col)
        if name is not None:
            bases.add(name)
    return bases


def _convert_datetime_for_forge(new_data: pd.DataFrame, blueprint: Blueprint) -> pd.DataFrame:
    """Convert datetime columns to numeric (days since epoch), mirroring mold() conversion."""
    # Identify columns that were datetime at training time via ptypes
    datetime_col_names = [
        col
        for col, dtype in blueprint.ptypes.items()
        if "datetime" in str(dtype).lower() and col in new_data.columns
    ]
    # Also catch any datetime columns currently in new_data (include tz-aware via "datetimetz")
    datetime_cols_current = new_data.select_dtypes(include=_DATETIME_DTYPES).columns.tolist()
    all_datetime = list(set(datetime_col_names) | set(datetime_cols_current))

    if not all_datetime:
        return new_data

    # Only convert columns referenced in the blueprint formula
    formula = blueprint.formula
    used_cols = []
    if "~" in formula:
        lhs, rhs = formula.split("~", 1)
        rhs = rhs.strip()
        if "." in rhs:
            used_cols = all_datetime
        else:
            for col in all_datetime:
                if re.search(rf"\b{re.escape(col)}\b", rhs):
                    used_cols.append(col)
    else:
        for col in all_datetime:
            if re.search(rf"\b{re.escape(col)}\b", formula):
                used_cols.append(col)

    if not used_cols:
        return new_data

    data_converted = new_data.copy()
    for col in used_cols:
        # Shared with mold()'s _convert_datetime_columns: must use the same
        # resolution-agnostic conversion, or a blueprint trained on one
        # datetime64 resolution (e.g. [ns] from CSV) silently mis-scales
        # new_data at a different resolution (e.g. [us] from read_sql()).
        data_converted[col] = _datetime_to_epoch_days(data_converted[col])
    return data_converted


def forge(
    new_data: pd.DataFrame,
    blueprint: Blueprint,
    outcomes: bool = False,
) -> MoldedData:
    """
    Apply Blueprint to new data for prediction.

    Args:
        new_data: pandas DataFrame with new data to process
        blueprint: Blueprint created by mold() during training
        outcomes: Whether to expect outcome variables in new_data (default False)

    Returns:
        MoldedData containing:
            - outcomes: DataFrame with outcome variable(s) if outcomes=True, else None
            - predictors: DataFrame with predictor variables (design matrix)
            - blueprint: Original blueprint (unchanged)
            - extras: Dict with additional metadata

    Example:
        >>> # Training
        >>> train = pd.DataFrame({
        ...     "sales": [100, 200, 300],
        ...     "price": [10, 20, 30],
        ...     "category": ["A", "B", "A"]
        ... })
        >>> molded = mold("sales ~ price + category", train)
        >>>
        >>> # Prediction
        >>> test = pd.DataFrame({
        ...     "price": [15, 25],
        ...     "category": ["A", "B"]
        ... })
        >>> forged = forge(test, molded.blueprint)
        >>> forged.predictors.columns
        Index(['Intercept', 'price', 'category[T.B]'], dtype='object')

    Raises:
        ValueError: If new_data has unseen factor levels or missing columns
    """

    # Input type validation
    if not isinstance(new_data, pd.DataFrame):
        raise TypeError(f"new_data must be a pandas DataFrame, got {type(new_data).__name__}")

    # Check for all-NaN columns in new data
    all_nan_cols = [col for col in new_data.columns if new_data[col].isna().all()]
    if all_nan_cols:
        warnings.warn(
            f"Found {len(all_nan_cols)} column(s) in new_data where all values are NaN: "
            f"{all_nan_cols[:5]}{'...' if len(all_nan_cols) > 5 else ''}. "
            f"These columns may cause issues during prediction.",
            UserWarning,
            stacklevel=2,
        )

    # Validate factor levels (no new levels allowed)
    _validate_factor_levels(new_data, blueprint)

    # Validate required columns are present
    _validate_columns(new_data, blueprint)

    # Convert datetime columns to numeric (same as in mold)
    new_data_converted = _convert_datetime_for_forge(new_data, blueprint)

    # Create design matrix using stored ModelSpec for consistency
    # Formulaic's ModelSpec.get_model_matrix() ensures identical structure
    try:
        if outcomes:
            # Has outcome variable - build both outcome and predictor matrices
            if blueprint.outcome_spec is not None:
                y_mat = blueprint.outcome_spec.get_model_matrix(new_data_converted)
                y_mat = pd.DataFrame(y_mat)
            else:
                y_mat = None

            if blueprint.model_spec is not None:
                X_mat = blueprint.model_spec.get_model_matrix(new_data_converted)
                X_mat = pd.DataFrame(X_mat)
            else:
                raise ValueError("Blueprint has no model_spec - cannot forge predictors")

            # HH-4 fix (ultra review 2026-06-10): outcomes and predictors are
            # forged by two INDEPENDENT get_model_matrix calls, each dropping
            # its own NaN rows. A NaN in the outcome of one row and a NaN in a
            # predictor of a different row previously produced equal-length but
            # row-MISALIGNED matrices (passing the length-only check), or an
            # opaque length error on unequal drops. Reindex both to the
            # intersection of their surviving indices and validate index
            # equality, not just length.
            if y_mat is not None and not y_mat.index.equals(X_mat.index):
                common_index = y_mat.index.intersection(X_mat.index)
                y_mat = y_mat.loc[common_index]
                X_mat = X_mat.loc[common_index]
                if not y_mat.index.equals(X_mat.index):
                    raise ValueError(
                        "forge(outcomes=True) could not align outcome and "
                        "predictor rows: indices differ even after "
                        "intersection (duplicate index labels?). "
                        f"Outcome index: {list(y_mat.index)[:10]}..., "
                        f"predictor index: {list(X_mat.index)[:10]}..."
                    )

            outcomes_df = y_mat
        else:
            # No outcome variable - build predictor matrix only
            if blueprint.model_spec is not None:
                X_mat = blueprint.model_spec.get_model_matrix(new_data_converted)
                X_mat = pd.DataFrame(X_mat)
            else:
                raise ValueError("Blueprint has no model_spec - cannot forge predictors")

            outcomes_df = None

    except Exception as e:
        raise ValueError(f"Failed to apply blueprint to new data: {str(e)}") from e

    # FIX-9 / F-001: when the blueprint was molded with indicators=="none",
    # get_model_matrix() above REGENERATES formulaic's one-hot columns
    # (col[T.level]) and never collapses them back to the single integer-label
    # column that training produced. Re-apply the SAME collapse used in mold()
    # via the shared helper so the predict-time design matrix has identical
    # columns to training. CRITICAL: pass blueprint.factor_levels so each
    # category maps to the SAME integer code as during training (otherwise the
    # values would be silently miscoded even if the column names matched).
    X_mat = _apply_indicator_collapse(
        X_mat,
        new_data_converted,
        blueprint.indicators,
        factor_levels=blueprint.factor_levels,
    )

    # Check if formulaic dropped NaN rows from predictors
    extras = {}
    if len(X_mat) < len(new_data):
        dropped_count = len(new_data) - len(X_mat)
        warnings.warn(
            f"forge() dropped {dropped_count} row(s) with NaN values in predictor "
            f"(or, when outcomes=True, outcome) columns. "
            f"Input had {len(new_data)} rows; output has {len(X_mat)} rows. "
            f"Predictions will have fewer rows than the input data.",
            UserWarning,
            stacklevel=2,
        )
        extras["nan_drop_count"] = dropped_count

    # Handle intercept option
    if not blueprint.intercept and "Intercept" in X_mat.columns:
        X_mat = X_mat.drop(columns=["Intercept"])

    # Ensure columns are in the same order as training
    X_mat = _align_columns(X_mat, blueprint)

    # Create MoldedData
    forged = MoldedData(
        outcomes=outcomes_df,
        predictors=X_mat,
        blueprint=blueprint,
        extras=extras,
    )

    return forged


def _validate_factor_levels(data: pd.DataFrame, blueprint: Blueprint) -> None:
    """
    Validate that categorical variables don't have new levels.

    Only validates columns that are actually used as predictors in the blueprint,
    skipping columns that may be in the data but not used in the model
    (e.g., group columns for panel models).

    Raises:
        ValueError: If new levels are found
    """
    # Get list of predictor columns from blueprint (excluding outcome)
    predictor_roles: Tuple[str, ...] = tuple(blueprint.roles.get("predictor", ()))

    def is_used_as_predictor(col_name: str) -> bool:
        """Check if a column is used as a predictor (handles transformed names like category[T.B])"""
        # Direct match
        if col_name in predictor_roles:
            return True
        # Check for transformed categorical columns (e.g., category -> category[T.B])
        for pred_col in predictor_roles:
            if pred_col.startswith(f"{col_name}["):
                return True
        return False

    for col, expected_levels in blueprint.factor_levels.items():
        # Only validate if column is in data AND is used as a predictor
        # Skip columns like group_col that may be in factor_levels but not in predictors
        if col in data.columns and is_used_as_predictor(col):
            # C11 fix: filter NaN from the observed levels before comparing.
            # `pd.Series.unique()` preserves NaN, but `expected_levels` was built
            # from `dropna().unique()` during mold(), so a single NaN would be
            # flagged as a spurious "new factor level".
            actual_levels = set(data[col].dropna().unique())
            expected_levels_set = set(expected_levels)

            # Check for new levels
            new_levels = actual_levels - expected_levels_set
            if new_levels:
                raise ValueError(
                    f"New factor levels found in '{col}': {new_levels}. "
                    f"Expected levels: {expected_levels_set}"
                )


def _validate_columns(data: pd.DataFrame, blueprint: Blueprint) -> None:
    """
    Validate that required base columns are present in new_data.

    Required columns are derived directly from the blueprint rather than by
    parsing the formula string with a regex (which was fragile against
    ``Q("...")``, uppercase tokens, and numeric literals).

    The required set is built from two reliable blueprint attributes that are
    always populated during ``mold()``:

    * ``blueprint.roles["predictor"]`` — the design-matrix column names after
      formulaic encoding (e.g. ``"category[T.B]"``).  The *base* column name
      is recovered by stripping the ``[...]`` suffix so that
      ``{"category[T.A]", "category[T.B]"}`` both resolve to ``"category"``.
    * ``blueprint.factor_levels.keys()`` — the raw column names for all
      categorical variables captured at training time; always base columns.

    Outcome columns are excluded because ``forge()`` is called on prediction
    data that typically does not carry the outcome.

    Raises:
        ValueError: If required base columns are missing from new_data.
    """
    # Build the required *base* column set.
    #
    # Preferred source: formulaic's ``model_spec.required_variables`` — the exact
    # set of raw input columns the design matrix depends on. This correctly
    # resolves functional/transform terms: for ``brent ~ dubai + wti + I(dubai*wti)``
    # it returns ``{"dubai", "wti"}`` (NOT ``"I(dubai * wti)"``) and omits the
    # intercept. The earlier heuristic stripped ``[...]`` off each predictor
    # design column, which works for categoricals (``category[T.B]`` -> ``category``)
    # but NOT for functional terms (``I(dubai * wti)`` has no ``[`` so it survived
    # whole and was wrongly demanded as a literal new_data column — breaking the
    # documented ``I(x1*x2)`` / ``I(x1**2)`` formula feature at predict time).
    required_cols: set = set()
    model_spec = getattr(blueprint, "model_spec", None)
    req_vars = getattr(model_spec, "required_variables", None)
    if req_vars:
        # HH-1 fix (ultra review 2026-06-10): when required_variables is
        # available it is the authoritative, complete set of raw input columns
        # the design matrix depends on — INCLUDING categorical bases. Do NOT
        # also add blueprint.factor_levels keys here: mold() captures levels
        # for EVERY object/category column in the training frame regardless of
        # the formula, so adding them demanded training-time categorical
        # columns the formula never referenced (e.g. an unused 'region'
        # column), breaking prediction with exactly the formula's columns.
        required_cols.update(str(v) for v in req_vars)
    else:
        # Fallback: original heuristic (e.g. blueprint without a formulaic
        # model_spec). Strips categorical ``[...]`` suffix; skips Intercept.
        required_cols.update(_predictor_base_columns(blueprint))
        # factor_levels keys are raw base column names — kept as a safety net
        # ONLY on this fallback path, where the heuristic above may miss a
        # categorical whose design column was collapsed (indicators=='none').
        required_cols.update(blueprint.factor_levels.keys())

    # Exclude outcome base columns (new_data for prediction won't have them)
    outcome_bases = {col.split("[")[0] for col in blueprint.roles.get("outcome", [])}
    required_cols -= outcome_bases

    # Report any columns that are genuinely absent
    missing_cols = required_cols - set(data.columns)
    if missing_cols and req_vars:
        # formulaic's required_variables splits an unquoted dotted column
        # (``feat.one``, ``fourier_p365.2_k1_sin``) into the parent token
        # (``feat``, ``fourier_p365``). The design-matrix roles still hold the
        # real column, and get_model_matrix looks that column up. Map the
        # parent back so predict does not demand a column the training frame
        # never had.
        role_bases = _predictor_base_columns(blueprint)
        rewritten = set()
        leftover = set()
        for name in missing_cols:
            dotted = {base for base in role_bases if base.startswith(f"{name}.")}
            if dotted:
                rewritten.update(dotted)
            else:
                leftover.add(name)
        required_cols -= missing_cols
        required_cols.update(rewritten)
        missing_cols = leftover | (required_cols - set(data.columns))
    if missing_cols:
        raise ValueError(
            f"Required base columns missing from new_data: {missing_cols}. "
            f"Available columns: {list(data.columns)}"
        )


def _extract_predictor_formula(formula: str) -> str:
    """
    Extract predictor side of formula (right side of ~).

    Args:
        formula: Full formula like "y ~ x1 + x2"

    Returns:
        Predictor formula like "x1 + x2"
    """
    parts = formula.split("~")
    if len(parts) != 2:
        raise ValueError(f"Invalid formula format: {formula}")

    predictor_formula = parts[1].strip()
    return predictor_formula


def _align_columns(X_mat: pd.DataFrame, blueprint: Blueprint) -> pd.DataFrame:
    """
    Ensure design matrix columns are in the same order as training.

    Args:
        X_mat: Design matrix from formulaic
        blueprint: Blueprint with expected column order

    Returns:
        Reordered DataFrame with columns matching blueprint

    Raises:
        ValueError: If columns don't match blueprint
    """
    expected_cols = blueprint.column_order
    actual_cols = list(X_mat.columns)

    # Check for missing columns.
    #
    # F-011 fix: previously ANY missing expected column was silently zero-filled.
    # That is correct for categorical *dummy* columns (a category level that did
    # not appear in new_data legitimately produces an all-zero indicator), but it
    # silently fabricated data for a genuinely-missing NUMERIC predictor — e.g. a
    # predictor that was renamed or dropped between training and prediction. The
    # model would then predict on a fabricated all-zero column instead of raising.
    #
    # We distinguish the two cases by base column name: a column whose base name
    # (the part before "[", e.g. "category" in "category[T.B]") is a categorical
    # variable captured at training time (blueprint.factor_levels) is a
    # categorical-dummy-derived column and is safe to zero-fill. This also covers
    # the indicators=="none" path, where the collapsed column is named exactly
    # after the base categorical column (which is still a factor_levels key).
    # Any other missing column is treated as a missing numeric/non-categorical
    # predictor and raises a clear ValueError naming the offending column(s).
    missing = set(expected_cols) - set(actual_cols)
    if missing:
        categorical_bases = set(blueprint.factor_levels.keys())

        def _is_categorical_dummy(col: str) -> bool:
            base = col.split("[")[0]
            return base in categorical_bases

        categorical_missing = {c for c in missing if _is_categorical_dummy(c)}
        numeric_missing = missing - categorical_missing

        if numeric_missing:
            raise ValueError(
                f"Required predictor column(s) missing from the design matrix "
                f"built from new_data: {sorted(numeric_missing)}. These are "
                f"non-categorical predictors expected from training and cannot "
                f"be safely zero-filled (doing so would predict on fabricated "
                f"data). Ensure new_data provides these predictors with the same "
                f"names used at training time. Available design-matrix columns: "
                f"{actual_cols}"
            )

        # Remaining missing columns are categorical-dummy-derived: a category
        # level absent from new_data legitimately yields an all-zero indicator.
        for col in categorical_missing:
            X_mat[col] = 0.0

    # Check for extra columns
    extra = set(actual_cols) - set(expected_cols)
    if extra:
        raise ValueError(
            f"Design matrix has unexpected columns: {extra}. "
            f"This shouldn't happen - check blueprint consistency."
        )

    # Reorder to match blueprint (convert tuple to list for pandas column selection)
    return X_mat[list(expected_cols)]
