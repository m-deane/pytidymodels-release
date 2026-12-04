"""Recipe.step_* front door: ensemble selection.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, List, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsEnsembleSelection:
    """``Recipe.step_*`` methods."""

    def step_best_lag(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        max_lag: int = 12,
        test: str = "ssr_ftest",
        alpha: float = 0.05,
        add_const: bool = True,
    ) -> "Recipe":
        """
        Select optimal lags using Granger causality test.

        Tests multiple lags and creates features for significant ones.

        Args:
            outcome: Name of outcome variable
            columns: Columns to create lags for (None = all numeric except outcome)
            max_lag: Maximum lag to test
            test: Granger test type ('ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest')
            alpha: Significance level
            add_const: Add constant to regression

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_best_lag(
            ...     outcome='sales',
            ...     max_lag=12,
            ...     alpha=0.05
            ... )
        """
        from py_recipes.steps.timeseries_transformations import StepBestLag

        return self.add_step(
            StepBestLag(
                outcome=outcome,
                columns=columns,
                max_lag=max_lag,
                test=test,
                alpha=alpha,
                add_const=add_const,
            )
        )
