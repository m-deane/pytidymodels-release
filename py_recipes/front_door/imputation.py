"""Recipe.step_* front door: imputation.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsImputation:
    """``Recipe.step_*`` methods."""

    def step_impute_mean(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Impute missing values using mean.

        Replaces NA values in numeric columns with the training mean.

        Args:
            columns: Columns to impute (None = all numeric with NA)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_impute_mean(["feature1", "feature2"])
        """
        from py_recipes.steps.impute import StepImputeMean

        return self.add_step(StepImputeMean(columns=columns))

    def step_impute_median(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Impute missing values using median.

        Replaces NA values in numeric columns with the training median.

        Args:
            columns: Columns to impute (None = all numeric with NA)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeMedian

        return self.add_step(StepImputeMedian(columns=columns))

    def step_indicate_na(
        self, columns: Optional[List[str]] = None, prefix: str = "na_ind"
    ) -> "Recipe":
        """
        Create indicator columns for missing values.

        Args:
            columns: Columns to create indicators for (None = all with NA)
            prefix: Prefix for indicator columns

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.categorical_extended import StepIndicateNa

        return self.add_step(StepIndicateNa(columns=columns, prefix=prefix))

    def step_impute_mode(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Impute missing values using mode (most frequent value).

        Args:
            columns: Columns to impute (None = all with NA)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeMode

        return self.add_step(StepImputeMode(columns=columns))

    def step_impute_knn(
        self, columns: Optional[List[str]] = None, neighbors: int = 5, weights: str = "uniform"
    ) -> "Recipe":
        """
        Impute missing values using K-Nearest Neighbors.

        Args:
            columns: Columns to impute (None = all numeric with NA)
            neighbors: Number of neighbors
            weights: Weight function ('uniform' or 'distance')

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeKnn

        return self.add_step(StepImputeKnn(columns=columns, neighbors=neighbors, weights=weights))

    def step_impute_linear(
        self,
        columns: Optional[List[str]] = None,
        limit: Optional[int] = None,
        limit_direction: str = "both",
    ) -> "Recipe":
        """
        Impute missing values using linear interpolation.

        Args:
            columns: Columns to impute (None = all numeric with NA)
            limit: Maximum consecutive NAs to fill
            limit_direction: Direction to fill ('forward', 'backward', 'both')

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeLinear

        return self.add_step(
            StepImputeLinear(columns=columns, limit=limit, limit_direction=limit_direction)
        )

    def step_impute_bag(
        self, columns: Optional[List[str]] = None, trees: int = 25, seed_val: Optional[int] = None
    ) -> "Recipe":
        """
        Impute missing values using bagged tree models.

        Args:
            columns: Columns to impute (None = all with NA)
            trees: Number of bagged trees (default 25)
            seed_val: Random seed for reproducibility

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeBag

        return self.add_step(StepImputeBag(columns=columns, trees=trees, seed_val=seed_val))

    def step_impute_roll(
        self,
        columns: Optional[List[str]] = None,
        window: int = 5,
        statistic: Any = None,
        center: bool = True,
    ) -> "Recipe":
        """
        Impute missing values using a rolling window statistic.

        Useful for time series data where nearby observations can inform
        imputation. Uses nanmedian by default.

        Args:
            columns: Columns to impute (None = all numeric with NA)
            window: Rolling window size (odd integer >= 3, default 5)
            statistic: How to compute within the window — a NaN-aware string
                shortcut ('mean' | 'median' | 'max' | 'min'), any callable, or
                None for the default (np.nanmedian)
            center: If True (default, matches R recipes::step_impute_roll),
                the window spans both sides of the missing point — imputed
                values depend on FUTURE observations (leakage in forecasting).
                Pass False for a trailing (past-only) window.

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeRoll

        return self.add_step(
            StepImputeRoll(columns=columns, window=window, statistic=statistic, center=center)
        )

    def step_impute_locf(
        self,
        columns: Optional[List[str]] = None,
        direction: str = "forward",
        max_gap: Optional[int] = None,
        group_by: Optional[Union[str, List[str]]] = None,
    ) -> "Recipe":
        """
        Impute missing values by carrying the last observed value across gaps.

        ``direction='forward'`` (default) is last-observation-carried-forward
        (LOCF) and is causal / leak-safe for time series. ``direction='backward'``
        (NOCB) and ``'both'`` import future values into earlier rows and emit a
        leakage ``UserWarning`` — avoid them for forecasting. Provide ``group_by``
        for panel data so the fill resets at each series boundary. Assumes the
        data is sorted in time order.

        Args:
            columns: Columns to impute (None = numeric predictors with NA;
                outcome excluded, per the default-selector policy)
            direction: 'forward' (LOCF) | 'backward' (NOCB) | 'both'
            max_gap: Max consecutive NaNs to fill (pandas ffill/bfill limit);
                None = unlimited
            group_by: Optional panel/group id column(s); fill resets per group

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.impute import StepImputeLocf

        return self.add_step(
            StepImputeLocf(columns=columns, direction=direction, max_gap=max_gap, group_by=group_by)
        )

    def step_impute_mice(
        self,
        columns=None,
        max_iter: int = 10,
        random_state=None,
        estimator=None,
    ) -> "Recipe":
        """
        Impute missing values using MICE (Iterative Imputer).

        Each feature with missing values is modeled as a function of other
        features, and missing values are imputed iteratively.

        Args:
            columns: Columns to impute (None = all numeric)
            max_iter: Maximum imputation rounds (default: 10)
            random_state: Random seed for reproducibility
            estimator: Estimator for imputation (default: BayesianRidge)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_impute_mice(["x1", "x2"])
        """
        from py_recipes.steps.impute_mice import StepImputeMice

        return self.add_step(
            StepImputeMice(
                columns=columns,
                max_iter=max_iter,
                random_state=random_state,
                estimator=estimator,
            )
        )
