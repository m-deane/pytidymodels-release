"""Recipe.step_* front door: normalization.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsNormalization:
    """``Recipe.step_*`` methods."""

    def step_normalize(
        self, columns: Optional[List[str]] = None, method: str = "zscore"
    ) -> "Recipe":
        """
        Normalize numeric columns.

        Centers and scales numeric features using StandardScaler (zscore)
        or MinMaxScaler (minmax).

        Args:
            columns: Columns to normalize (None = all numeric)
            method: Normalization method ("zscore" or "minmax")

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_normalize(["feature1", "feature2"])
            >>> rec = Recipe().step_normalize(method="minmax")
        """
        from py_recipes.steps.normalize import StepNormalize

        return self.add_step(StepNormalize(columns=columns, method=method))

    def step_log(
        self,
        columns: Optional[List[str]] = None,
        base: float = np.e,
        offset: float = 0.0,
        signed: bool = False,
        inplace: bool = False,
        suffix: str = "_log",
    ) -> "Recipe":
        """
        Apply logarithmic transformation.

        Args:
            columns: Columns to transform (None = all numeric)
            base: Logarithm base (default: natural log)
            offset: Value added before transformation (default: 0)
            signed: If True, preserves sign (default: False)
            inplace: If True, overwrite original columns; if False (default),
                create new columns with ``suffix``. The default preserves the
                original column because log is a value-changing transform.
            suffix: Suffix for new columns when ``inplace=False`` (default "_log")

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.transformations import StepLog

        return self.add_step(
            StepLog(
                columns=columns,
                base=base,
                offset=offset,
                signed=signed,
                inplace=inplace,
                suffix=suffix,
            )
        )

    def step_sqrt(
        self,
        columns: Optional[List[str]] = None,
        inplace: bool = False,
        suffix: str = "_sqrt",
    ) -> "Recipe":
        """
        Apply square root transformation.

        Args:
            columns: Columns to transform (None = all numeric)
            inplace: If True, overwrite original columns; if False (default),
                create new columns with ``suffix``. The default preserves the
                original column because sqrt is a value-changing transform.
            suffix: Suffix for new columns when ``inplace=False`` (default "_sqrt")

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.transformations import StepSqrt

        return self.add_step(StepSqrt(columns=columns, inplace=inplace, suffix=suffix))

    def step_boxcox(
        self,
        columns: Optional[List[str]] = None,
        lambdas: Optional[Dict[str, float]] = None,
        limits: tuple = (-5, 5),
        inplace: bool = False,
        suffix: str = "_boxcox",
    ) -> "Recipe":
        """
        Apply Box-Cox power transformation.

        Args:
            columns: Columns to transform (None = all numeric)
            lambdas: Optional dict of column -> fixed lambda (skips estimation
                for that column)
            limits: Tuple of (lower, upper) bounds for the lambda search when
                a column has no fixed lambda in ``lambdas``
            inplace: If True, overwrite original columns; if False (default),
                create new columns with ``suffix``. The default preserves the
                original column because Box-Cox is a value-changing transform.
            suffix: Suffix for new columns when ``inplace=False`` (default "_boxcox")

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.transformations import StepBoxCox

        return self.add_step(
            StepBoxCox(
                columns=columns, lambdas=lambdas, limits=limits, inplace=inplace, suffix=suffix
            )
        )

    def step_yeojohnson(
        self,
        columns: Optional[List[str]] = None,
        lambdas: Optional[Dict[str, float]] = None,
        limits: tuple = (-5, 5),
        inplace: bool = False,
        suffix: str = "_yeojohnson",
    ) -> "Recipe":
        """
        Apply Yeo-Johnson power transformation.

        Args:
            columns: Columns to transform (None = all numeric)
            lambdas: Optional dict of column -> fixed lambda (skips estimation
                for that column)
            limits: Tuple of (lower, upper) bounds for the lambda search when
                a column has no fixed lambda in ``lambdas``
            inplace: If True, overwrite original columns; if False (default),
                create new columns with ``suffix``. The default preserves the
                original column because Yeo-Johnson is a value-changing transform.
            suffix: Suffix for new columns when ``inplace=False`` (default "_yeojohnson")

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.transformations import StepYeoJohnson

        return self.add_step(
            StepYeoJohnson(
                columns=columns, lambdas=lambdas, limits=limits, inplace=inplace, suffix=suffix
            )
        )

    def step_inverse(
        self,
        columns: Optional[List[str]] = None,
        offset: float = 0.0,
        inplace: bool = False,
        suffix: str = "_inverse",
    ) -> "Recipe":
        """
        Apply inverse transformation (1/x).

        Args:
            columns: Columns to transform (None = all numeric)
            offset: Value added before inversion to avoid division by zero (default: 0)
            inplace: If True, overwrite original columns; if False (default),
                create new columns with ``suffix``. The default preserves the
                original column because inverse is a value-changing transform.
            suffix: Suffix for new columns when ``inplace=False`` (default "_inverse")

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.transformations import StepInverse

        return self.add_step(
            StepInverse(columns=columns, offset=offset, inplace=inplace, suffix=suffix)
        )

    def step_center(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Center numeric columns to have mean zero.

        Args:
            columns: Columns to center (None = all numeric)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.scaling import StepCenter

        return self.add_step(StepCenter(columns=columns))

    def step_scale(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Scale numeric columns to have standard deviation of one.

        Args:
            columns: Columns to scale (None = all numeric)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.scaling import StepScale

        return self.add_step(StepScale(columns=columns))

    def step_range(
        self, columns: Optional[List[str]] = None, min_val: float = 0.0, max_val: float = 1.0
    ) -> "Recipe":
        """
        Scale numeric columns to a custom range.

        Args:
            columns: Columns to scale (None = all numeric)
            min_val: Minimum value of scaled range
            max_val: Maximum value of scaled range

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.scaling import StepRange

        return self.add_step(StepRange(columns=columns, min_val=min_val, max_val=max_val))

    def step_percentile(
        self, columns: Optional[List[str]] = None, num_breaks: int = 100, as_integer: bool = True
    ) -> "Recipe":
        """
        Convert numeric columns to percentile ranks.

        Args:
            columns: Columns to convert (None = all numeric)
            num_breaks: Number of percentile bins (default: 100 for 0-100 scale)
            as_integer: Return integer percentiles (default: True)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.discretization import StepPercentile

        return self.add_step(
            StepPercentile(columns=columns, num_breaks=num_breaks, as_integer=as_integer)
        )

    def step_cs_rank(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        date_column: str = "date",
    ) -> "Recipe":
        """
        Percentile-rank numeric columns within each date.

        Matches qs-omega ``_cross_sectional_rank`` (``groupby(date).rank(pct=True)``):
        each finite value becomes its average-tie percentile rank inside that date,
        in ``(0, 1]``. ``prep`` stores no training distribution. ``bake`` ranks only
        the rows in the frame it is given, so a date-blocked fold cannot see another
        date. Pass the full cross-section for each date.

        Unlike ``step_percentile``, this does not bin against training breakpoints.

        Args:
            columns: Columns to rank (None = numeric predictors, outcome excluded)
            date_column: Cross-section key (default ``"date"``)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe("fwd_ret ~ .").step_cs_rank(["mom", "vol"])
            >>> rec = Recipe("fwd_ret ~ .").step_cs_rank(date_column="trade_date")
        """
        from py_recipes.steps.cs_rank import StepCsRank

        return self.add_step(StepCsRank(columns=columns, date_column=date_column))

    def step_best_normalize(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        date_col: Optional[str] = None,
        normality_test: str = "shapiro",
        transforms: Optional[List[str]] = None,
        standardize: bool = True,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Cross-validated best normalizing transformation selection.

        Evaluates multiple normalizing transformations and selects the best
        per column based on normality test scores.

        Args:
            columns: Numeric columns. Default: all numeric.
            cv_folds: Number of cross-validation folds.
            cv_type: ``'timeseries'`` (default) or ``'blocked'`` score each
                transform only on rows after the ones it was fitted on;
                ``'kfold'`` shuffles the rows and warns.
            date_col: Column giving the time order. Rows are sorted by it before
                the folds are cut; when omitted, row order is used.
            normality_test: Test for normality ('shapiro', 'dagostino', 'anderson').
            transforms: Subset of transforms to consider.
            standardize: Whether to standardize after transformation.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.best_normalize import StepBestNormalize

        return self.add_step(
            StepBestNormalize(
                columns=columns,
                cv_folds=cv_folds,
                cv_type=cv_type,
                date_col=date_col,
                normality_test=normality_test,
                transforms=transforms,
                standardize=standardize,
                skip=skip,
                id=id,
            )
        )
