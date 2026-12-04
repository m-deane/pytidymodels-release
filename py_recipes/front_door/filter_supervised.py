"""Recipe.step_* front door: filter supervised.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsFilterSupervised:
    """``Recipe.step_*`` methods."""

    def step_filter_anova(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        use_pvalue: bool = True,
        combine: str = "and",
        case_weights: Optional[str] = None,
    ) -> "Recipe":
        """
        Filter features using ANOVA F-test.

        Args:
            outcome: Outcome column name
            threshold: Minimum score to keep (either F-statistic or -log10(p-value))
            top_n: Keep top N features
            top_p: Keep top proportion of features (0-1)
            use_pvalue: Use -log10(p-value) if True, else F-statistic
            combine: How ``threshold`` combines with ``top_n``/``top_p`` when both
                are given: ``"and"`` (default) keeps the intersection, ``"or"`` the union
            case_weights: Optional name of a non-negative numeric case-weight
                column. It is never scored and passes through ``bake`` untouched;
                zero-weight rows are ignored when scoring

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filter_supervised import StepFilterAnova

        return self.add_step(
            StepFilterAnova(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                use_pvalue=use_pvalue,
                combine=combine,
                case_weights=case_weights,
            )
        )

    def step_filter_rf_importance(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        trees: int = 100,
        mtry: Optional[int] = None,
        min_n: int = 2,
        random_state: Optional[int] = None,
        combine: str = "and",
        case_weights: Optional[str] = None,
    ) -> "Recipe":
        """
        Filter features using Random Forest feature importance.

        Args:
            outcome: Outcome column name
            threshold: Minimum importance score to keep
            top_n: Keep top N features
            top_p: Keep top proportion of features (0-1)
            trees: Number of trees in random forest
            mtry: Number of variables to sample at each split
            min_n: Minimum number of samples in leaf nodes
            combine: How ``threshold`` combines with ``top_n``/``top_p`` when both
                are given: ``"and"`` (default) keeps the intersection, ``"or"`` the union
            random_state: Seed for the scorer's randomness, so scores repeat run to run
            case_weights: Optional name of a non-negative numeric case-weight
                column. It is never scored and passes through ``bake`` untouched;
                zero-weight rows are ignored when scoring

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filter_supervised import StepFilterRfImportance

        return self.add_step(
            StepFilterRfImportance(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                trees=trees,
                mtry=mtry,
                min_n=min_n,
                combine=combine,
                random_state=random_state,
                case_weights=case_weights,
            )
        )

    def step_filter_mutual_info(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        n_neighbors: int = 3,
        random_state: Optional[int] = None,
        combine: str = "and",
        case_weights: Optional[str] = None,
    ) -> "Recipe":
        """
        Filter features using mutual information (information gain).

        Args:
            outcome: Outcome column name
            threshold: Minimum mutual information score to keep
            top_n: Keep top N features
            top_p: Keep top proportion of features (0-1)
            n_neighbors: Number of neighbors for MI estimation
            combine: How ``threshold`` combines with ``top_n``/``top_p`` when both
                are given: ``"and"`` (default) keeps the intersection, ``"or"`` the union
            random_state: Seed for the scorer's randomness, so scores repeat run to run
            case_weights: Optional name of a non-negative numeric case-weight
                column. It is never scored and passes through ``bake`` untouched;
                zero-weight rows are ignored when scoring

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filter_supervised import StepFilterMutualInfo

        return self.add_step(
            StepFilterMutualInfo(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                n_neighbors=n_neighbors,
                combine=combine,
                random_state=random_state,
                case_weights=case_weights,
            )
        )

    def step_filter_roc_auc(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        multiclass_strategy: str = "ovr",
        combine: str = "and",
        case_weights: Optional[str] = None,
    ) -> "Recipe":
        """
        Filter features using ROC AUC scores (classification only).

        Args:
            outcome: Outcome column name
            threshold: Minimum ROC AUC score to keep
            top_n: Keep top N features
            top_p: Keep top proportion of features (0-1)
            multiclass_strategy: 'ovr' (one-vs-rest) or 'ovo' (one-vs-one)
            combine: How ``threshold`` combines with ``top_n``/``top_p`` when both
                are given: ``"and"`` (default) keeps the intersection, ``"or"`` the union
            case_weights: Optional name of a non-negative numeric case-weight
                column. It is never scored and passes through ``bake`` untouched;
                zero-weight rows are ignored when scoring

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filter_supervised import StepFilterRocAuc

        return self.add_step(
            StepFilterRocAuc(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                multiclass_strategy=multiclass_strategy,
                combine=combine,
                case_weights=case_weights,
            )
        )

    def step_filter_chisq(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        method: str = "chisq",
        use_pvalue: bool = True,
        combine: str = "and",
        case_weights: Optional[str] = None,
        random_state: int = 0,
    ) -> "Recipe":
        """
        Filter features using chi-squared or Fisher exact test.

        Args:
            outcome: Outcome column name
            threshold: Minimum score to keep
            top_n: Keep top N features
            top_p: Keep top proportion of features (0-1)
            method: 'chisq' or 'fisher'
            use_pvalue: Use -log10(p-value) if True, else test statistic
            combine: How ``threshold`` combines with ``top_n``/``top_p`` when both
                are given: ``"and"`` (default) keeps the intersection, ``"or"`` the union
            case_weights: Optional name of a non-negative numeric case-weight
                column. It is never scored and passes through ``bake`` untouched;
                zero-weight rows are ignored when scoring
            random_state: Seed for the r x c Fisher Monte-Carlo p-value (unused otherwise)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filter_supervised import StepFilterChisq

        return self.add_step(
            StepFilterChisq(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                method=method,
                use_pvalue=use_pvalue,
                combine=combine,
                case_weights=case_weights,
                random_state=random_state,
            )
        )
