"""
Quantile-based target encoding for categorical variables.

Encodes categorical features using target quantiles instead of means,
providing more robust encoding for skewed targets.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import pandas as pd
import numpy as np


@dataclass
class StepQuantileEncode:
    """
    Encode categorical variables with target quantile values.

    For each category level, computes the specified quantile of the target
    variable and uses it as the encoding. More robust than mean-based target
    encoding for skewed targets.

    Parameters
    ----------
    outcome : str
        Name of the target/outcome variable (supervised step)
    columns : list of str or selector, optional
        Categorical columns to encode. Default: all non-numeric columns.
    quantile : float, default=0.5
        Quantile to compute (0.5 = median encoding)
    smoothing : float, default=1.0
        Bayesian smoothing weight. Higher = more shrinkage toward global quantile.
        smoothing=0 means no smoothing. Formula:
        encoded = (n * category_quantile + smoothing * global_quantile) / (n + smoothing)
    handle_unknown : str, default='global'
        How to handle unseen categories at bake time:
        'global' = use global quantile, 'nan' = insert NaN, 'raise' = raise error
    min_samples : int, default=1
        Minimum number of samples per category to compute category-specific quantile.
        Categories with fewer samples use the global quantile.
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_quantile_encode(
    ...     outcome='price',
    ...     columns=['color', 'brand'],
    ...     quantile=0.5,
    ...     smoothing=5.0
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    quantile: float = 0.5
    smoothing: float = 1.0
    handle_unknown: Literal["global", "nan", "raise"] = "global"
    min_samples: int = 1
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (stored after prep)
    _encoding_maps: Dict[str, Dict[Any, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _global_quantile: float = field(default=0.0, init=False, repr=False)
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if not (0.0 < self.quantile < 1.0):
            raise ValueError(
                f"quantile must be in the open interval (0, 1), got "
                f"{self.quantile}. "
                f"Use 0.5 for median, 0.25 / 0.75 for quartiles, "
                f"0.1 / 0.9 for deciles. The exact boundaries 0.0 and 1.0 "
                f"are degenerate (= min / max); use step_normalize or a "
                f"custom statistic instead."
            )
        if self.smoothing < 0:
            raise ValueError(f"smoothing must be >= 0, got {self.smoothing}")
        if self.handle_unknown not in ("global", "nan", "raise"):
            raise ValueError(
                f"handle_unknown must be 'global', 'nan', or 'raise', "
                f"got '{self.handle_unknown}'"
            )
        if self.min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step by computing target quantile per category.

        Parameters
        ----------
        data : DataFrame
            Training data containing predictors and outcome
        training : bool
            Whether this is training data

        Returns
        -------
        self
            Prepared step with encoding maps stored
        """
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns")

        y = data[self.outcome]

        # Resolve columns
        from py_recipes.selectors import resolve_selector

        if self.columns is None:
            # All non-numeric columns (categorical/object/string) except outcome
            candidate_cols = [
                c
                for c in data.columns
                if c != self.outcome and not pd.api.types.is_numeric_dtype(data[c])
            ]
        elif isinstance(self.columns, str):
            candidate_cols = [self.columns]
        elif callable(self.columns):
            candidate_cols = resolve_selector(self.columns, data)
            candidate_cols = [c for c in candidate_cols if c != self.outcome]
        else:
            candidate_cols = [c for c in list(self.columns) if c != self.outcome]

        if len(candidate_cols) == 0:
            raise ValueError("No categorical columns found for quantile encoding")

        # Compute global quantile of the outcome
        global_q = float(y.quantile(self.quantile))

        # Compute per-category quantile for each column
        encoding_maps: Dict[str, Dict[Any, float]] = {}
        for col in candidate_cols:
            col_map: Dict[Any, float] = {}
            grouped = data.groupby(col)[self.outcome]

            for category, group_vals in grouped:
                # Drop NaN-target rows before counting: a raw row count would
                # let an all-NaN category pass the min_samples gate (a
                # groupby group always has >=1 row) and store NaN directly
                # in col_map (quantile() silently skips NaN), and would
                # overweight partial-NaN categories in the smoothing formula.
                valid_vals = group_vals.dropna()
                n = len(valid_vals)
                if n < self.min_samples:
                    # Not enough real samples: use global quantile
                    col_map[category] = global_q
                else:
                    cat_q = float(valid_vals.quantile(self.quantile))
                    # Apply Bayesian smoothing
                    if self.smoothing > 0:
                        smoothed = (n * cat_q + self.smoothing * global_q) / (n + self.smoothing)
                        col_map[category] = smoothed
                    else:
                        col_map[category] = cat_q

            encoding_maps[col] = col_map

        # Create prepared instance
        prepared = replace(self)
        prepared._encoding_maps = encoding_maps
        prepared._global_quantile = global_q
        prepared._selected_columns = candidate_cols
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply quantile encoding to new data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Transformed data with categorical columns replaced by quantile encodings
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for col in self._selected_columns:
            if col not in result.columns:
                continue

            col_map = self._encoding_maps[col]

            def _encode(val):
                if pd.isna(val):
                    return np.nan
                if val in col_map:
                    return col_map[val]
                # Handle unknown categories
                if self.handle_unknown == "global":
                    return self._global_quantile
                elif self.handle_unknown == "nan":
                    return np.nan
                else:  # 'raise'
                    raise ValueError(
                        f"Unknown category '{val}' in column '{col}'. "
                        f"Set handle_unknown='global' or 'nan' to handle this."
                    )

            result[col] = result[col].map(_encode).astype(float)

        return result

    def get_encoding_maps(self) -> Dict[str, Dict[Any, float]]:
        """
        Get the computed encoding maps.

        Returns
        -------
        dict
            Dictionary mapping column names to {category: encoded_value} dicts
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing encoding maps")
        return self._encoding_maps.copy()
