"""Recipe.step_* front door: discretization.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsDiscretization:
    """``Recipe.step_*`` methods."""

    def step_discretize(
        self,
        columns: Optional[List[str]] = None,
        num_breaks: int = 4,
        method: str = "quantile",
        labels: Optional[List[str]] = None,
    ) -> "Recipe":
        """
        Discretize numeric columns into bins.

        Args:
            columns: Columns to discretize (None = all numeric)
            num_breaks: Number of bins
            method: Binning method ('quantile' or 'width')
            labels: Custom bin labels

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.discretization import StepDiscretize

        return self.add_step(
            StepDiscretize(columns=columns, num_breaks=num_breaks, method=method, labels=labels)
        )

    def step_cut(
        self,
        columns: Union[str, List[str], Callable],
        breaks: dict,
        labels: Optional[dict] = None,
        include_lowest: bool = True,
    ) -> "Recipe":
        """
        Cut numeric columns at specified thresholds.

        Args:
            columns: Columns to cut (names or selector callable)
            breaks: Dict of column -> list of breakpoints
            labels: Dict of column -> list of labels
            include_lowest: Include lowest value in first bin

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.discretization import StepCut

        return self.add_step(
            StepCut(columns=columns, breaks=breaks, labels=labels, include_lowest=include_lowest)
        )

    def step_dt_discretiser(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        cv: int = 3,
        scoring: str = "neg_mean_squared_error",
        regression: bool = True,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Discretize continuous variables using decision trees.

        Uses feature-engine's DecisionTreeDiscretiser to bin numeric variables
        based on decision tree splits optimized for predicting the outcome.

        Args:
            outcome: Name of outcome column
            columns: Column selector (None = all numeric except outcome)
            cv: Cross-validation folds
            scoring: Scoring metric
            regression: True for regression tree, False for classification
            random_state: Random state for reproducibility

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_dt_discretiser(outcome='target', cv=5)
        """
        from py_recipes.steps.feature_engine_steps import StepDtDiscretiser

        return self.add_step(
            StepDtDiscretiser(
                outcome=outcome,
                columns=columns,
                cv=cv,
                scoring=scoring,
                regression=regression,
                random_state=random_state,
            )
        )

    def step_optimal_bin(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        max_n_bins: int = 5,
        min_bin_size: float = 0.05,
        monotonic_trend: Optional[str] = None,
        strategy: str = "cart",
        output_type: str = "bin_index",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Supervised optimal binning with monotonicity constraints.

        Args:
            outcome: Outcome variable name.
            columns: Numeric columns to bin. Default: all numeric predictors.
            max_n_bins: Maximum number of bins.
            min_bin_size: Minimum fraction of observations per bin.
            monotonic_trend: Monotonicity constraint ('ascending', 'descending',
                'auto', 'auto_heuristic', 'peak', 'valley', None).
            strategy: Binning strategy ('cart', 'quantile', 'uniform', 'mdlp').
            output_type: Output type ('bin_index', 'woe', 'bin_mean', 'boundaries').
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.optimal_bin import StepOptimalBin

        return self.add_step(
            StepOptimalBin(
                outcome=outcome,
                columns=columns,
                max_n_bins=max_n_bins,
                min_bin_size=min_bin_size,
                monotonic_trend=monotonic_trend,
                strategy=strategy,
                output_type=output_type,
                skip=skip,
                id=id,
            )
        )
