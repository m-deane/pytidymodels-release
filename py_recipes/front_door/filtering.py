"""Recipe.step_* front door: filtering.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, List, Optional, Union

from py_recipes.steps.corr import StepCorr

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsFiltering:
    """``Recipe.step_*`` methods."""

    def step_corr(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        threshold: float = 0.9,
        method: str = "pearson",
        use: str = "pairwise.complete.obs",
    ) -> "Recipe":
        """
        Remove highly correlated predictors without using an outcome.

        This is ``recipes::step_corr``. It is unsupervised. For each pair of
        screened columns whose absolute correlation is greater than
        ``threshold``, the column with the higher mean absolute correlation
        is removed. When those means tie, including two identical predictors,
        the earlier column is removed. The decision is learned on the training
        frame and reused at bake. The outcome is not an argument and is not
        used to choose which column of a pair survives.

        ``step_select_corr(outcome)`` is the other filter. It requires an
        outcome. ``method="multicollinearity"`` drops the predictor less
        correlated with that outcome (and, on a tie, the later column).
        ``method="outcome"`` keeps predictors correlated with the outcome.

        Args:
            columns: Predictors to screen. ``None`` uses numeric predictors
                and leaves the outcome column in place. A selector such as
                ``all_numeric_predictors()`` is accepted.
            threshold: Strict cutoff on absolute correlation. Default 0.9.
                Must be between 0 and 1.
            method: ``"pearson"`` (default), ``"spearman"``, or ``"kendall"``.
            use: How pairwise correlations treat missing values. Same choices
                as ``stats::cor``: ``"pairwise.complete.obs"`` (default),
                ``"complete.obs"``, ``"na.or.complete"``, ``"everything"``,
                ``"all.obs"``.

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe(train, "y ~ .").step_corr(threshold=0.9)
            >>> rec = recipe(train, "y ~ .").step_corr(
            ...     all_numeric_predictors(), threshold=0.5, method="spearman"
            ... )
        """
        return self.add_step(StepCorr(columns=columns, threshold=threshold, method=method, use=use))

    def step_select_corr(
        self,
        outcome: str,
        threshold: float = 0.9,
        method: str = "multicollinearity",
        corr_method: str = "pearson",
        drop_policy: str = "lower_corr",
    ) -> "Recipe":
        """
        Select features based on correlation.

        Requires ``outcome``. This is not ``step_corr``. ``step_corr`` is the
        unsupervised recipes filter and does not look at an outcome; on a
        tie between identical predictors it removes the earlier column.
        ``method="multicollinearity"`` here removes the predictor with the
        weaker absolute correlation to ``outcome``, and on a tie removes the
        later column. ``method="outcome"`` keeps predictors whose absolute
        correlation with ``outcome`` exceeds ``threshold``.

        Args:
            outcome: Outcome column name
            threshold: Correlation threshold (default 0.9 for multicollinearity)
            method: Selection method - "multicollinearity" or "outcome"
            corr_method: Correlation coefficient method.
                - ``'pearson'`` (default): Pearson product-moment correlation.
                - ``'spearman'``: Spearman rank correlation.
                - ``'kendall'``: Kendall tau rank correlation.
                - ``'spearman_ts'``: Spearman rank correlation on first-differenced
                  series.  Each column (and the outcome) is differenced with
                  ``.diff().dropna()`` before computing Spearman correlation,
                  removing shared trends and making the measure suitable for
                  autocorrelated time-series data.
            drop_policy: Which column to drop when a correlated pair exceeds the
                threshold (applies to ``method='multicollinearity'``).
                - ``'lower_corr'`` (default): drop the feature with lower absolute
                  correlation to the outcome ``y``.  Falls back to dropping the
                  higher-index column when the outcome is absent.
                - ``'higher_index'``: always drop the feature with the higher column
                  index — deterministic and order-stable regardless of outcome.

        Returns:
            Self for method chaining

        Examples:
            >>> # Remove highly correlated predictors
            >>> rec = Recipe().step_select_corr("sales", threshold=0.9, method="multicollinearity")
            >>> # Keep only features correlated with outcome
            >>> rec = Recipe().step_select_corr("sales", threshold=0.3, method="outcome")
            >>> # Use Spearman TS correlation for time-series data
            >>> rec = Recipe().step_select_corr("sales", threshold=0.85,
            ...                                  corr_method="spearman_ts", drop_policy="higher_index")
        """
        from py_recipes.steps.feature_selection import StepSelectCorr

        return self.add_step(
            StepSelectCorr(
                outcome=outcome,
                threshold=threshold,
                method=method,
                corr_method=corr_method,
                drop_policy=drop_policy,
            )
        )

    def step_select_corr_cluster(
        self,
        outcome: str,
        threshold: float = 0.8,
        corr_method: str = "pearson",
        linkage: str = "ward",
        representative: str = "max_target_corr",
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Order-independent correlation-cluster feature selection.

        Groups correlated predictors via Ward hierarchical clustering on a
        correlation-distance matrix (D = 1 - |corr|) and picks one
        representative per cluster.  Unlike ``step_select_corr``, which uses
        greedy pair-pruning whose result depends on column order, this step
        always selects the same features regardless of how the columns are
        arranged.

        Args:
            outcome: Name of the outcome column.
            threshold: Correlation threshold that defines cluster boundaries.
                Features with absolute pairwise correlation > threshold are
                grouped together.  Default 0.8.
            corr_method: ``"pearson"`` (default) or ``"spearman"``.
            linkage: Linkage method for ``scipy.cluster.hierarchy.linkage``.
                Default ``"ward"``.
            representative: How to choose one feature per cluster.
                ``"max_target_corr"`` (default) picks the feature most
                correlated with *outcome*; ``"first"`` picks the
                lowest-index feature deterministically.
            random_state: Reserved for future use.

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe(df, "y ~ .").step_select_corr_cluster("y", threshold=0.8)
            >>> rec = recipe(df, "y ~ .").step_select_corr_cluster(
            ...     "y", threshold=0.7, representative="first"
            ... )
        """
        from py_recipes.steps.corr_cluster_selection import StepSelectCorrCluster

        return self.add_step(
            StepSelectCorrCluster(
                outcome=outcome,
                threshold=threshold,
                corr_method=corr_method,
                linkage=linkage,
                representative=representative,
                random_state=random_state,
            )
        )

    def step_zv(self, columns: Optional[List[str]] = None) -> "Recipe":
        """
        Remove zero variance columns.

        Args:
            columns: Columns to check (None = all numeric)

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filters import StepZv

        return self.add_step(StepZv(columns=columns))

    def step_nzv(
        self, columns: Optional[List[str]] = None, freq_cut: float = 19.0, unique_cut: float = 10.0
    ) -> "Recipe":
        """
        Remove near-zero variance columns.

        Args:
            columns: Columns to check (None = all numeric)
            freq_cut: Frequency ratio threshold
            unique_cut: Unique value percentage threshold

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filters import StepNzv

        return self.add_step(StepNzv(columns=columns, freq_cut=freq_cut, unique_cut=unique_cut))

    def step_lincomb(
        self, columns: Optional[List[str]] = None, threshold: float = 1e-5
    ) -> "Recipe":
        """
        Remove linearly dependent columns.

        Args:
            columns: Columns to check (None = all numeric)
            threshold: Tolerance for linear dependency detection

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filters import StepLinComb

        return self.add_step(StepLinComb(columns=columns, threshold=threshold))

    def step_filter_missing(
        self, columns: Optional[List[str]] = None, threshold: float = 0.5
    ) -> "Recipe":
        """
        Remove columns with high proportion of missing values.

        Args:
            columns: Columns to check (None = all columns)
            threshold: Maximum proportion of missing values

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.filters import StepFilterMissing

        return self.add_step(StepFilterMissing(columns=columns, threshold=threshold))

    def step_select_smart_corr(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        threshold: float = 0.8,
        method: str = "pearson",
        selection_method: str = "variance",
    ) -> "Recipe":
        """
        Select features using smart correlation selection.

        Uses feature-engine's SmartCorrelatedSelection to remove correlated features
        intelligently by keeping the one most correlated with the outcome.

        Args:
            outcome: Name of outcome column
            columns: Column selector (None = all numeric except outcome)
            threshold: Correlation threshold (0-1)
            method: 'pearson', 'spearman', or 'kendall'
            selection_method: 'variance', 'cardinality', or 'model_performance'

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_select_smart_corr(
            ...     outcome='target', threshold=0.9, selection_method='model_performance'
            ... )
        """
        from py_recipes.steps.feature_engine_steps import StepSelectSmartCorr

        return self.add_step(
            StepSelectSmartCorr(
                outcome=outcome,
                columns=columns,
                threshold=threshold,
                method=method,
                selection_method=selection_method,
            )
        )

    def step_vif(
        self,
        threshold: float = 10.0,
        columns: Union[None, str, List[str], Callable] = None,
        outcome: Optional[str] = None,
        method: str = "standard",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Remove features with high Variance Inflation Factor (VIF).

        VIF measures multicollinearity by quantifying how much the variance of a
        coefficient is inflated due to collinearity with other features. Features
        with VIF > threshold are iteratively removed.

        Args:
            threshold: VIF threshold (default 10.0). Common: VIF < 5 (stringent), VIF < 10 (moderate)
            columns: Which columns to check for VIF
            outcome: Name of outcome variable (excluded from VIF calculation)
            method: VIF computation method. ``'standard'`` (default) uses OLS
                auxiliary regressions; ``'ts'`` uses HAC-corrected (Newey-West)
                auxiliary regressions so the R² used to derive VIF is robust to
                serial correlation in time-series data.
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Note:
            ``StepVif.prep()`` follows the frozen-dataclass pattern: it returns a
            NEW fitted instance (via ``replace(self)``) rather than mutating the
            original step. This is intentional and correct — the recipe stores
            the returned prepared step.

        Examples:
            >>> rec = recipe().step_vif(threshold=10.0, outcome='target')
            >>> rec = recipe().step_vif(threshold=5.0)  # Stricter threshold
            >>> rec = recipe().step_vif(threshold=5.0, method='ts')  # HAC for TS
        """
        from py_recipes.steps.advanced_selection import StepVif

        return self.add_step(
            StepVif(
                threshold=threshold,
                columns=columns,
                outcome=outcome,
                method=method,
                skip=skip,
                id=id,
            )
        )

    def step_select_variance_threshold(
        self,
        threshold: float = 0.0,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Remove low-variance features.

        Features with variance below threshold are removed. Useful for
        removing near-constant features.

        Args:
            threshold: Variance threshold (default 0.0 = remove only constants)
            columns: Which columns to check
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_variance_threshold(threshold=0.01)
            >>> rec = recipe().step_select_variance_threshold()  # Remove constants
        """
        from py_recipes.steps.practical_selection import StepSelectVarianceThreshold

        return self.add_step(
            StepSelectVarianceThreshold(threshold=threshold, columns=columns, skip=skip, id=id)
        )
