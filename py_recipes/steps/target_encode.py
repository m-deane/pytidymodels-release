"""
Step for target encoding categorical columns.

Wraps sklearn.preprocessing.TargetEncoder for encoding categoricals
using the mean of the target variable per category.
"""

from dataclasses import dataclass
from typing import List, Union, Optional, Any, Callable
import pandas as pd
import numpy as np


@dataclass
class StepTargetEncode:
    """
    Target-encode categorical columns using the target variable mean.

    Uses sklearn's TargetEncoder which smooths category means toward the
    global mean to reduce overfitting.

    Attributes:
        columns: Columns to encode. Can be:
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function
        outcome: Name of the target/outcome column (required)
        smooth: Smoothing parameter (default: "auto")
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    columns: Union[str, List[str], Callable[[pd.DataFrame], List[str]]]
    outcome: str
    smooth: Union[str, float] = "auto"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepTargetEncode":
        """
        Fit TargetEncoder on training data.

        Args:
            data: Training data (must include outcome column)
            training: Whether this is training data

        Returns:
            PreparedStepTargetEncode with fitted encoder
        """
        from py_recipes.selectors import resolve_selector

        cols = resolve_selector(self.columns, data)

        if self.outcome not in data.columns:
            raise ValueError(
                f"Outcome column '{self.outcome}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        from sklearn.preprocessing import TargetEncoder

        encoder = TargetEncoder(smooth=self.smooth)

        if len(cols) > 0:
            encoder.fit(data[cols], data[self.outcome])
        else:
            encoder = None

        return PreparedStepTargetEncode(
            columns=cols,
            encoder=encoder,
            outcome=self.outcome,
        )


@dataclass
class PreparedStepTargetEncode:
    """
    Fitted target encoding step.

    Attributes:
        columns: Columns to encode
        encoder: Fitted sklearn TargetEncoder
        outcome: Name of the outcome column
    """

    columns: List[str]
    encoder: Optional[Any]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted target encoding to new data.

        Args:
            data: Data to transform

        Returns:
            DataFrame with encoded columns
        """
        result = data.copy()

        if self.encoder is not None and len(self.columns) > 0:
            existing_cols = [c for c in self.columns if c in result.columns]

            if len(existing_cols) > 0:
                if set(existing_cols) == set(self.columns):
                    # All fitted columns present - use transform directly
                    encoded = self.encoder.transform(result[self.columns])
                    for i, col in enumerate(self.columns):
                        result[col] = encoded[:, i]
                else:
                    # Subset of columns - use per-category mean from encoder
                    for col in existing_cols:
                        col_idx = self.columns.index(col)
                        categories = self.encoder.categories_[col_idx]
                        encodings = self.encoder.encodings_[col_idx]
                        cat_map = dict(zip(categories, encodings))
                        target_mean = np.mean(list(cat_map.values()))
                        result[col] = result[col].map(cat_map).fillna(target_mean)

        return result
