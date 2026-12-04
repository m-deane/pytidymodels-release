"""
Mathematical transformation preprocessing steps

Provides log, sqrt, Box-Cox, and Yeo-Johnson transformations.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Dict, Union, Callable
import pandas as pd
import numpy as np
from ..selectors import resolve_selector, resolve_step_columns, all_numeric, all_numeric_predictors


@dataclass
class StepLog:
    """
    Apply logarithmic transformation.

    Computes log(x + offset) to handle zeros and negatives.

    Attributes:
        columns: Column selector (None = all numeric, str = single column,
                 List[str] = column list, Callable = selector function)
        base: Logarithm base (default: natural log)
        offset: Value added before transformation (default: 0)
        signed: If True, preserves sign (default: False)
        inplace: If True, replace original columns; if False, create new columns
                 with the ``suffix`` (default: False). Value-changing transforms
                 default to ``inplace=False`` so the original (untransformed)
                 column is preserved and the transform is non-destructive.
        suffix: Suffix appended to new column names when ``inplace=False``
                (default ``"_log"``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    base: float = np.e
    offset: float = 0.0
    signed: bool = False
    inplace: bool = False
    suffix: str = "_log"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepLog":
        """
        Prepare log transformation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepLog ready to transform data
        """
        cols = resolve_step_columns(self.columns, data)

        # Calculate safe offset if data has negative values and offset is provided
        safe_offset = self.offset
        if not self.signed and training:
            # Check minimum value across all selected columns
            min_val = min([data[col].min() for col in cols if col in data.columns], default=0)
            if min_val < 0:
                # Need offset to make all values positive
                required_offset = abs(min_val) + 1e-10
                if self.offset < required_offset:
                    import warnings

                    warnings.warn(
                        f"Log transform: offset={self.offset} is insufficient for negative values "
                        f"(min={min_val:.4f}). Using offset={required_offset:.4f} instead. "
                        f"Consider using signed=True for signed log transform.",
                        UserWarning,
                    )
                    safe_offset = required_offset

        return PreparedStepLog(
            columns=cols,
            base=self.base,
            offset=safe_offset,
            signed=self.signed,
            inplace=self.inplace,
            suffix=self.suffix,
        )


@dataclass
class PreparedStepLog:
    """
    Fitted log transformation step.

    Attributes:
        columns: Columns to transform
        base: Logarithm base
        offset: Offset value
        signed: Preserve sign
        inplace: Replace original columns or create new ones
        suffix: Suffix for new column names when ``inplace=False``
    """

    columns: List[str]
    base: float
    offset: float
    signed: bool
    inplace: bool
    suffix: str = "_log"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply log transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with log-transformed columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                if self.signed:
                    # Preserve sign: sign(x) * log(abs(x) + offset)
                    transformed = (
                        np.sign(result[col])
                        * np.log(np.abs(result[col]) + self.offset)
                        / np.log(self.base)
                    )
                else:
                    transformed = np.log(result[col] + self.offset) / np.log(self.base)

                if self.inplace:
                    result[col] = transformed
                else:
                    result[f"{col}{self.suffix}"] = transformed

        return result


@dataclass
class StepSqrt:
    """
    Apply square root transformation.

    Computes sqrt(x) for non-negative values.

    Attributes:
        columns: Column selector (None = all numeric, str = single column,
                 List[str] = column list, Callable = selector function)
        inplace: If True, replace original columns; if False, create new columns
                 with the ``suffix`` (default: False). Value-changing transforms
                 default to ``inplace=False`` so the original column is preserved.
        suffix: Suffix appended to new column names when ``inplace=False``
                (default ``"_sqrt"``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    inplace: bool = False
    suffix: str = "_sqrt"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSqrt":
        """
        Prepare sqrt transformation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSqrt ready to transform data
        """
        cols = resolve_step_columns(self.columns, data)

        return PreparedStepSqrt(columns=cols, inplace=self.inplace, suffix=self.suffix)


@dataclass
class PreparedStepSqrt:
    """
    Fitted sqrt transformation step.

    Attributes:
        columns: Columns to transform
        inplace: Replace original columns or create new ones
        suffix: Suffix for new column names when ``inplace=False``
    """

    columns: List[str]
    inplace: bool
    suffix: str = "_sqrt"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply sqrt transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with sqrt-transformed columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                transformed = np.sqrt(result[col])

                if self.inplace:
                    result[col] = transformed
                else:
                    result[f"{col}{self.suffix}"] = transformed

        return result


@dataclass
class StepBoxCox:
    """
    Apply Box-Cox transformation.

    Applies power transformation to make data more normally distributed.
    Uses sklearn's PowerTransformer.

    Attributes:
        columns: Column selector (None = all numeric, str = single column,
                 List[str] = column list, Callable = selector function)
        lambdas: Dict of column -> lambda parameter (None = estimate from data)
        limits: Tuple of (lower, upper) limits for lambda search
        inplace: If True, replace original columns; if False, create new columns
                 with the ``suffix`` (default: False). Value-changing transforms
                 default to ``inplace=False`` so the original column is preserved.
        suffix: Suffix appended to new column names when ``inplace=False``
                (default ``"_boxcox"``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    lambdas: Optional[Dict[str, float]] = None
    limits: tuple = (-5, 5)
    inplace: bool = False
    suffix: str = "_boxcox"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepBoxCox":
        """
        Prepare Box-Cox transformation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepBoxCox with fitted lambda values
        """
        from scipy.stats import boxcox_normmax

        cols = resolve_step_columns(self.columns, data)

        lambdas_fitted = {}
        valid_cols = []
        skipped = []

        for col in cols:
            # Box-Cox requires positive values
            if (data[col] > 0).all():
                if self.lambdas is not None and col in self.lambdas:
                    # User-supplied fixed lambda -- skip estimation entirely,
                    # and honor it as-is (limits only bounds the ESTIMATED
                    # search, not an explicit user override).
                    lam = self.lambdas[col]
                else:
                    # method='mle' matches sklearn's PowerTransformer(method=
                    # 'box-cox') estimation exactly. brack=self.limits seeds
                    # the search, but scipy's underlying Brent optimizer can
                    # still converge outside that bracket -- clip the result
                    # to actually honor the documented `limits` bound
                    # (previously accepted but never actually used at all).
                    lam = boxcox_normmax(data[col].to_numpy(), brack=self.limits, method="mle")
                    lam = np.clip(lam, self.limits[0], self.limits[1])
                lambdas_fitted[col] = float(lam)
                valid_cols.append(col)
            else:
                # Box-Cox is undefined for non-positive values; skip the column
                # but say so, instead of silently leaving it untransformed.
                skipped.append(col)

        if skipped:
            warnings.warn(
                f"step_boxcox skipped columns with non-positive values: {skipped}. "
                "Use step_yeojohnson, or shift the data, to transform them.",
                UserWarning,
                stacklevel=2,
            )

        return PreparedStepBoxCox(
            columns=valid_cols,
            lambdas=lambdas_fitted,
            inplace=self.inplace,
            suffix=self.suffix,
        )


@dataclass
class PreparedStepBoxCox:
    """
    Fitted Box-Cox transformation step.

    Attributes:
        columns: Columns to transform
        lambdas: Dict of fitted (or user-supplied) lambda values
        inplace: Replace original columns or create new ones
        suffix: Suffix for new column names when ``inplace=False``
    """

    columns: List[str]
    lambdas: Dict[str, float]
    inplace: bool
    suffix: str = "_boxcox"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Box-Cox transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with Box-Cox transformed columns
        """
        from scipy.special import boxcox as _boxcox_transform

        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in self.lambdas:
                col_values = result[col]
                non_positive = col_values <= 0
                transformed = np.full(len(col_values), np.nan)

                if (~non_positive).any():
                    transformed[~non_positive.to_numpy()] = _boxcox_transform(
                        col_values[~non_positive].to_numpy(), self.lambdas[col]
                    )

                if non_positive.any():
                    # Box-Cox is only defined for strictly positive data.
                    # Positivity was only checked on TRAINING data at prep
                    # time; a batch with non-positive values at bake time
                    # would otherwise crash the transform outright. NaN is
                    # more honest than clipping to a fabricated value.
                    warnings.warn(
                        f"step_boxcox: column '{col}' has {int(non_positive.sum())} "
                        "non-positive value(s) at bake time; Box-Cox requires "
                        "strictly positive data, so these rows are set to NaN.",
                        UserWarning,
                    )

                if self.inplace:
                    result[col] = transformed
                else:
                    result[f"{col}{self.suffix}"] = transformed

        return result


@dataclass
class StepYeoJohnson:
    """
    Apply Yeo-Johnson transformation.

    Similar to Box-Cox but handles negative values.
    Uses sklearn's PowerTransformer.

    Attributes:
        columns: Column selector (None = all numeric, str = single column,
                 List[str] = column list, Callable = selector function)
        lambdas: Dict of column -> lambda parameter (None = estimate from data)
        limits: Tuple of (lower, upper) limits for lambda search
        inplace: If True, replace original columns; if False, create new columns
                 with the ``suffix`` (default: False). Value-changing transforms
                 default to ``inplace=False`` so the original column is preserved.
        suffix: Suffix appended to new column names when ``inplace=False``
                (default ``"_yeojohnson"``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    lambdas: Optional[Dict[str, float]] = None
    limits: tuple = (-5, 5)
    inplace: bool = False
    suffix: str = "_yeojohnson"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepYeoJohnson":
        """
        Prepare Yeo-Johnson transformation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepYeoJohnson with fitted lambda values
        """
        from scipy.stats import yeojohnson_normmax

        cols = resolve_step_columns(self.columns, data)

        lambdas_fitted = {}

        for col in cols:
            if self.lambdas is not None and col in self.lambdas:
                # User-supplied fixed lambda -- skip estimation entirely, and
                # honor it as-is (limits only bounds the ESTIMATED search,
                # not an explicit user override).
                lam = self.lambdas[col]
            else:
                # brack=self.limits seeds the search (matches sklearn's
                # PowerTransformer estimation, which also uses
                # yeojohnson_normmax) -- but scipy's underlying Brent
                # optimizer can still converge outside that bracket, so clip
                # the result to actually honor the documented `limits` bound
                # (previously accepted but never actually used at all).
                lam = yeojohnson_normmax(data[col].to_numpy(), brack=self.limits)
                lam = np.clip(lam, self.limits[0], self.limits[1])
            lambdas_fitted[col] = float(lam)

        return PreparedStepYeoJohnson(
            columns=cols,
            lambdas=lambdas_fitted,
            inplace=self.inplace,
            suffix=self.suffix,
        )


@dataclass
class PreparedStepYeoJohnson:
    """
    Fitted Yeo-Johnson transformation step.

    Attributes:
        columns: Columns to transform
        lambdas: Dict of fitted (or user-supplied) lambda values
        inplace: Replace original columns or create new ones
        suffix: Suffix for new column names when ``inplace=False``
    """

    columns: List[str]
    lambdas: Dict[str, float]
    inplace: bool
    suffix: str = "_yeojohnson"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Yeo-Johnson transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with Yeo-Johnson transformed columns
        """
        from scipy.stats import yeojohnson as _yeojohnson_transform

        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in self.lambdas:
                transformed = _yeojohnson_transform(result[col].to_numpy(), self.lambdas[col])

                if self.inplace:
                    result[col] = transformed
                else:
                    result[f"{col}{self.suffix}"] = transformed

        return result


@dataclass
class StepInverse:
    """
    Apply inverse transformation (1/x).

    Transforms variables by computing their reciprocal, useful for
    modeling relationships where the effect decreases with magnitude.

    Attributes:
        columns: Column selector (None = all numeric, str = single column,
                 List[str] = column list, Callable = selector function)
        offset: Value added before inversion to avoid division by zero (default: 0)
        inplace: If True, replace original columns; if False, create new columns
                 with the ``suffix`` (default: False). Value-changing transforms
                 default to ``inplace=False`` so the original column is preserved.
        suffix: Suffix appended to new column names when ``inplace=False``
                (default ``"_inverse"``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    offset: float = 0.0
    inplace: bool = False
    suffix: str = "_inverse"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepInverse":
        """
        Prepare inverse transformation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepInverse ready to transform data
        """
        cols = resolve_step_columns(self.columns, data)

        return PreparedStepInverse(
            columns=cols,
            offset=self.offset,
            inplace=self.inplace,
            suffix=self.suffix,
        )


@dataclass
class PreparedStepInverse:
    """
    Fitted inverse transformation step.

    Attributes:
        columns: Columns to transform
        offset: Offset value
        inplace: Replace original columns or create new ones
        suffix: Suffix for new column names when ``inplace=False``
    """

    columns: List[str]
    offset: float
    inplace: bool
    suffix: str = "_inverse"

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply inverse transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with inverse-transformed columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                # Apply inverse: 1 / (x + offset)
                transformed = 1.0 / (result[col] + self.offset)

                if self.inplace:
                    result[col] = transformed
                else:
                    result[f"{col}{self.suffix}"] = transformed

        return result
