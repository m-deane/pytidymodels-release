"""
Column removal step for recipes.

Remove/drop specified columns from the dataset.
"""

from dataclasses import dataclass, field, replace
from typing import List, Union, Optional, Callable
import pandas as pd


@dataclass
class StepRm:
    """
    Remove columns from the dataset.

    This step simply drops specified columns from the data. Useful for
    removing columns that shouldn't be used in modeling (like IDs, dates,
    or other non-predictive features).

    Parameters
    ----------
    columns : str, list of str, or callable
        Column(s) to remove. Can be:
        - Single column name (str)
        - List of column names
        - Selector function (e.g., all_predictors())
    errors : str, default='raise'
        How to handle missing columns:
        - 'raise': Raise ValueError if any columns are missing
        - 'ignore': Silently ignore missing columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>>
    >>> # Remove single column
    >>> rec = recipe().step_rm("id")
    >>>
    >>> # Remove multiple columns
    >>> rec = recipe().step_rm(["id", "date", "timestamp"])
    >>>
    >>> # Remove using selector
    >>> rec = recipe().step_rm(all_datetime())
    >>>
    >>> # Ignore missing columns (useful for fit_nested workflows)
    >>> rec = recipe().step_rm(["date", "country"], errors="ignore")
    """

    columns: Union[str, List[str], Callable]
    errors: str = "raise"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _columns_to_remove: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by resolving which columns to remove."""
        if self.skip or not training:
            return self

        # Validate errors parameter
        if self.errors not in ("raise", "ignore"):
            raise ValueError(f"errors must be 'raise' or 'ignore', got '{self.errors}'")

        # Resolve columns to local variable
        if isinstance(self.columns, str):
            columns_to_remove = [self.columns]
        elif isinstance(self.columns, list):
            columns_to_remove = self.columns
        elif callable(self.columns):
            # Selector function
            columns_to_remove = self.columns(data)
        else:
            raise TypeError(f"columns must be str, list, or callable, got {type(self.columns)}")

        # Check for missing columns
        missing = set(columns_to_remove) - set(data.columns)
        if missing:
            if self.errors == "raise":
                raise ValueError(f"Columns not found in data: {missing}")
            # If errors='ignore', only keep columns that exist
            columns_to_remove = [col for col in columns_to_remove if col in data.columns]

        # Create new prepared instance
        prepared = replace(self)
        prepared._columns_to_remove = columns_to_remove
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove the specified columns."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        # Drop columns that exist in the data
        cols_to_drop = [col for col in self._columns_to_remove if col in data.columns]

        if not cols_to_drop:
            return data

        return data.drop(columns=cols_to_drop)


@dataclass
class StepSelect:
    """
    Select (keep) only specified columns from the dataset.

    This is the inverse of step_rm() - it keeps only the specified columns
    and removes everything else.

    Parameters
    ----------
    columns : str, list of str, or callable
        Column(s) to keep. Can be:
        - Single column name (str)
        - List of column names
        - Selector function (e.g., all_numeric())
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>>
    >>> # Keep only specific columns
    >>> rec = recipe().step_select(["feature1", "feature2", "target"])
    >>>
    >>> # Keep all numeric columns
    >>> rec = recipe().step_select(all_numeric())
    """

    columns: Union[str, List[str], Callable]
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _columns_to_keep: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by resolving which columns to keep."""
        if self.skip or not training:
            return self

        # Resolve columns to local variable
        if isinstance(self.columns, str):
            columns_to_keep = [self.columns]
        elif isinstance(self.columns, list):
            columns_to_keep = self.columns
        elif callable(self.columns):
            # Selector function
            columns_to_keep = self.columns(data)
        else:
            raise TypeError(f"columns must be str, list, or callable, got {type(self.columns)}")

        # Validate columns exist
        missing = set(columns_to_keep) - set(data.columns)
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

        # Create new prepared instance
        prepared = replace(self)
        prepared._columns_to_keep = columns_to_keep
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Keep only the specified columns."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        # Keep only columns that exist in both the prepared list and current data
        cols_to_keep = [col for col in self._columns_to_keep if col in data.columns]

        if not cols_to_keep:
            raise ValueError("No columns to keep after filtering")

        return data[cols_to_keep]


@dataclass
class StepRemoveOriginalPredictors:
    """
    Remove the ORIGINAL predictor columns, keeping only engineered features.

    Drops the columns that were present in the recipe's ORIGINAL input data and
    are predictors — the raw variables you engineered features *from* — while
    keeping the outcome, the time index (datetime columns), and every column
    CREATED by earlier steps (lags, rolling stats, Fourier terms, …).

    The canonical use is "lag everything, then keep only the lagged features":

        rec = (Recipe("sales ~ .")
               .step_lag(all_numeric_predictors(), lags=[1, 7])
               .step_remove_original_predictors())
        # keeps `sales` (outcome) + the *_lag_1 / *_lag_7 features,
        # drops the raw numeric predictors they were built from.

    How "original" is known
    -----------------------
    `Recipe.prep()` stamps the original input columns onto the data
    (``data.attrs['_original_columns']``) before running any step (the same
    mechanism that threads the fold context). This step removes the original
    columns that are still present, EXCLUDING the outcome, EXCLUDING datetime
    columns (so the time index survives), and — by default — excluding
    non-numeric columns (so group / id / categorical columns survive). Columns
    created by earlier steps are never in ``_original_columns``, so they are kept.

    Used OUTSIDE a recipe prep (no ``_original_columns`` stamp), the step removes
    nothing and warns.

    Parameters
    ----------
    keep : list of str, optional
        Extra columns to always keep, even if they are original predictors.
    numeric_only : bool, default=True
        If True, only original NUMERIC columns are removed (the ones you lag);
        original categorical / object columns are preserved. If False, every
        original column except the outcome, the datetime index, and `keep` is
        removed.
    skip : bool, default=False
        Skip this step.
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import Recipe
    >>> from py_recipes.selectors import all_numeric_predictors
    >>> rec = (
    ...     Recipe("sales ~ .")
    ...     .step_lag(all_numeric_predictors(), lags=[1])
    ...     .step_remove_original_predictors()
    ... )
    """

    keep: Optional[List[str]] = None
    numeric_only: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _columns_to_remove: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Resolve which original predictor columns to remove."""
        if self.skip or not training:
            return self

        original_cols = data.attrs.get("_original_columns")
        outcome = getattr(data, "_recipe_outcome", None)

        always_keep = set(self.keep or [])
        if outcome:
            always_keep.add(outcome)

        if original_cols is None:
            import warnings

            warnings.warn(
                "step_remove_original_predictors() needs recipe context: it reads "
                "the original input columns that Recipe.prep() stamps on the data. "
                "Used outside a recipe prep it removes nothing.",
                UserWarning,
                stacklevel=2,
            )
            columns_to_remove: List[str] = []
        else:
            originals = set(original_cols)
            columns_to_remove = []
            for col in data.columns:
                if col not in originals:
                    continue  # created by an earlier step -> keep
                if col in always_keep:
                    continue  # outcome / explicitly kept
                if pd.api.types.is_datetime64_any_dtype(data[col]):
                    continue  # the time index -> always keep
                if self.numeric_only and not pd.api.types.is_numeric_dtype(data[col]):
                    continue  # group / id / categorical -> keep unless numeric_only=False
                columns_to_remove.append(col)

        prepared = replace(self)
        prepared._columns_to_remove = columns_to_remove
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Drop the resolved original-predictor columns."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        cols_to_drop = [col for col in self._columns_to_remove if col in data.columns]
        if not cols_to_drop:
            return data

        return data.drop(columns=cols_to_drop)
