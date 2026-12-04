"""
Step for MICE (Multiple Imputation by Chained Equations) imputation.

Wraps sklearn's IterativeImputer for multivariate imputation of missing values.
"""

from dataclasses import dataclass
from typing import List, Union, Optional, Any, Callable
import pandas as pd
import numpy as np


@dataclass
class StepImputeMice:
    """
    Impute missing values using MICE (Iterative Imputer).

    Each feature with missing values is modeled as a function of
    other features, and missing values are imputed iteratively.

    Attributes:
        columns: Columns to impute. Can be:
            - None: defaults to all numeric columns
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function
        max_iter: Maximum number of imputation rounds (default: 10)
        random_state: Random seed for reproducibility
        estimator: Estimator to use for imputation (default: BayesianRidge)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    max_iter: int = 10
    random_state: Optional[int] = None
    estimator: Optional[Any] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeMice":
        """
        Fit IterativeImputer on training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeMice with fitted imputer
        """
        from py_recipes.selectors import (
            resolve_selector,
            resolve_step_columns,
            all_numeric,
            all_numeric_predictors,
        )

        cols = resolve_step_columns(self.columns, data)

        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        imputer = IterativeImputer(
            max_iter=self.max_iter,
            random_state=self.random_state,
            estimator=self.estimator,
        )

        if len(cols) > 0:
            imputer.fit(data[cols])
        else:
            imputer = None

        return PreparedStepImputeMice(
            columns=cols,
            imputer=imputer,
        )


@dataclass
class PreparedStepImputeMice:
    """
    Fitted MICE imputation step.

    Attributes:
        columns: Columns to impute
        imputer: Fitted sklearn IterativeImputer
    """

    columns: List[str]
    imputer: Optional[Any]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted MICE imputation to new data.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        if self.imputer is not None and len(self.columns) > 0:
            existing_cols = [c for c in self.columns if c in result.columns]

            if len(existing_cols) > 0:
                col_indices = [self.columns.index(c) for c in existing_cols]

                # Build array with all fitted columns; a column absent from this
                # batch is structurally missing, not observed-as-zero, so it must
                # be NaN — IterativeImputer treats NaN as "to be estimated" and
                # would otherwise treat a fabricated 0.0 as a real predictor value,
                # corrupting the multivariate imputation of the columns that ARE present.
                full_arr = np.full((len(result), len(self.columns)), np.nan)
                for i, col in enumerate(self.columns):
                    if col in result.columns:
                        full_arr[:, i] = result[col].values

                imputed = self.imputer.transform(full_arr)

                for i, col in enumerate(existing_cols):
                    orig_idx = self.columns.index(col)
                    result[col] = imputed[:, orig_idx]

        return result
