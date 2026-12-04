"""Recipe.step_* front door: row ops.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Union

from py_recipes.steps.arrange import ArrangeKey, StepArrange

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsRowOps:
    """``Recipe.step_*`` methods."""

    def step_arrange(
        self,
        columns: Union[None, ArrangeKey, Sequence[ArrangeKey]] = None,
        *keys: ArrangeKey,
        ascending: Union[bool, Sequence[bool]] = True,
        na_position: str = "last",
    ) -> "Recipe":
        """
        Sort rows by columns or expressions.

        Matches ``recipes::step_arrange`` / ``dplyr::arrange``. The sort runs
        on the training frame during ``prep``, so later steps see that order,
        and it runs again on whatever frame ``bake`` receives. It does not
        store a permutation of the training rows.

        Ties are deterministic: the sort is stable, so rows that compare
        equal on every key keep the order they arrived in. Missing keys sort
        last (``na_position="last"``), matching dplyr.

        Args:
            columns: A column name, ``desc("column")``, a callable expression
                that returns one value per row, a selector that returns column
                names, or a list of those.
            *keys: Further sort keys, applied left to right.
            ascending: ``True`` (default) or ``False`` for every key that is
                not wrapped in ``desc()``. A sequence applies one direction
                per key, in the same order as the keys before selectors are
                expanded. ``desc()`` always sorts descending.
            na_position: ``"last"`` (default) or ``"first"``.

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe(train, "y ~ .").step_arrange("date", "id")
            >>> rec = recipe(train, "y ~ .").step_arrange(["brent"], ascending=False)
            >>> rec = recipe(train, "y ~ .").step_arrange(desc("date"), "id")
            >>> rec = recipe(train, "y ~ .").step_arrange(
            ...     lambda frame: 1 / frame["Petal.Length"]
            ... )
        """
        if isinstance(ascending, bool):
            ascending_value: Union[bool, tuple] = ascending
        else:
            ascending_value = tuple(ascending)
        return self.add_step(
            StepArrange(
                columns=columns,
                extra=tuple(keys),
                ascending=ascending_value,
                na_position=na_position,
            )
        )

    def step_rm(self, columns: Union[str, List[str], Callable]) -> "Recipe":
        """
        Remove/drop columns from the dataset.

        This step removes specified columns from the data. Useful for
        removing columns that shouldn't be used in modeling (like IDs, dates,
        or other non-predictive features).

        Args:
            columns: Column(s) to remove. Can be a string, list of strings,
                    or selector function

        Returns:
            Self for method chaining

        Examples:
            >>> # Remove single column
            >>> rec = recipe().step_rm("date")
            >>>
            >>> # Remove multiple columns
            >>> rec = recipe().step_rm(["id", "date", "timestamp"])
        """
        from py_recipes.steps.remove import StepRm

        return self.add_step(StepRm(columns=columns))

    def step_select(self, columns: Union[str, List[str], Callable]) -> "Recipe":
        """
        Select (keep) only specified columns from the dataset.

        This is the inverse of step_rm() - it keeps only the specified
        columns and removes everything else.

        Args:
            columns: Column(s) to keep. Can be a string, list of strings,
                    or selector function

        Returns:
            Self for method chaining

        Examples:
            >>> # Keep only specific columns
            >>> rec = recipe().step_select(["feature1", "feature2", "target"])
        """
        from py_recipes.steps.remove import StepSelect

        return self.add_step(StepSelect(columns=columns))

    def step_remove_original_predictors(
        self,
        keep: Optional[List[str]] = None,
        numeric_only: bool = True,
    ) -> "Recipe":
        """
        Remove the original predictor columns, keeping only engineered features.

        Drops the raw variables that were present in the recipe's ORIGINAL input
        and that you engineered features from (e.g. with ``step_lag`` /
        ``step_rolling``), while keeping the outcome, the datetime time-index, and
        every column created by earlier steps. The canonical "lag everything, then
        keep only the lags" pattern::

            rec = (Recipe("sales ~ .")
                   .step_lag(all_numeric_predictors(), lags=[1, 7])
                   .step_remove_original_predictors())

        Originality is determined from the input columns ``Recipe.prep()`` stamps
        on the data, so this step must run AFTER the feature-engineering steps it
        is meant to clean up (place it last, or after your lag/rolling steps).

        Args:
            keep: Extra columns to always keep, even if original predictors.
            numeric_only: If True (default), only original NUMERIC columns are
                removed (the ones you lag); original categorical/object columns
                are kept. If False, every original column except the outcome, the
                datetime index, and ``keep`` is removed.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.remove import StepRemoveOriginalPredictors

        return self.add_step(StepRemoveOriginalPredictors(keep=keep, numeric_only=numeric_only))

    def step_naomit(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        min_rows: int = 0,
        error_on_empty: bool = False,
    ) -> "Recipe":
        """
        Remove rows with missing values.

        Filters out rows containing NA/NaN values in specified columns.
        Commonly used after creating lag features which introduce NaN at
        the beginning of time series.

        Args:
            columns: Columns to check for NAs (None = check all columns).
                Accepts names or a selector callable such as
                ``all_numeric_predictors()``.
            min_rows: If > 0, warn when fewer than this many rows survive a bake — guards a
                CV assessment fold against lag/rolling warm-up wiping it out (G2). 0 (default)
                only guards against a fully-empty result.
            error_on_empty: If True, raise ``ValueError`` instead of warning when a bake removes
                every row (use when an empty fold must fail loudly rather than score on nothing).

        Returns:
            Self for method chaining

        Examples:
            >>> # Remove rows with any NA values
            >>> recipe().step_lag(['value'], lags=[1, 7]).step_naomit()
            >>>
            >>> # Remove rows with NA in specific lag columns
            >>> recipe().step_naomit(columns=['value_lag_1', 'value_lag_7'])
            >>>
            >>> # Fail loudly if warm-up wipes out a short assessment fold
            >>> recipe().step_lag(['value'], lags=[1, 7, 14]).step_naomit(min_rows=12, error_on_empty=True)
        """
        from py_recipes.steps.naomit import StepNaOmit

        return self.add_step(
            StepNaOmit(columns=columns, min_rows=min_rows, error_on_empty=error_on_empty)
        )

    def step_winsorizer(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        capping_method: str = "iqr",
        tail: str = "both",
        fold: float = 1.5,
        quantiles: Optional[tuple] = None,
    ) -> "Recipe":
        """
        Cap extreme values using Winsorization.

        Uses feature-engine's Winsorizer to replace extreme values with less
        extreme values at specified percentiles.

        Args:
            columns: Column selector (None = all numeric)
            capping_method: 'iqr', 'gaussian', or 'quantiles'
            tail: 'right', 'left', or 'both'
            fold: Multiplier for IQR or number of std deviations
            quantiles: For 'quantiles' method: (lower, upper)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_winsorizer(
            ...     columns=['income', 'age'], capping_method='iqr', fold=1.5
            ... )
        """
        from py_recipes.steps.feature_engine_steps import StepWinsorizer

        return self.add_step(
            StepWinsorizer(
                columns=columns,
                capping_method=capping_method,
                tail=tail,
                fold=fold,
                quantiles=quantiles,
            )
        )

    def step_outlier_trimmer(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        capping_method: str = "iqr",
        tail: str = "both",
        fold: float = 1.5,
        quantiles: Optional[tuple] = None,
    ) -> "Recipe":
        """
        Remove observations with outliers.

        Uses feature-engine's OutlierTrimmer to remove rows containing outliers
        in specified columns.

        Args:
            columns: Column selector (None = all numeric)
            capping_method: 'iqr', 'gaussian', or 'quantiles'
            tail: 'right', 'left', or 'both'
            fold: Multiplier for IQR or number of std deviations
            quantiles: For 'quantiles' method: (lower, upper)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_outlier_trimmer(
            ...     columns=['score'], capping_method='gaussian', tail='right', fold=3.0
            ... )

        Warnings:
            This step removes rows, which can cause index misalignment.
            Use early in recipe pipeline.
        """
        from py_recipes.steps.feature_engine_steps import StepOutlierTrimmer

        return self.add_step(
            StepOutlierTrimmer(
                columns=columns,
                capping_method=capping_method,
                tail=tail,
                fold=fold,
                quantiles=quantiles,
            )
        )

    def step_outlier(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        method: str = "iqr",
        strategy: str = "flag",
        factor: float = 1.5,
        threshold: float = 3.0,
        contamination: float = 0.05,
        n_neighbors: int = 20,
    ) -> "Recipe":
        """
        Detect and treat outliers in numeric columns.

        Unified outlier step with 5 detection methods and 4 treatment strategies.

        Args:
            columns: Columns to check (None = all numeric predictors)
            method: Detection method - "iqr", "zscore", "isolation_forest",
                "lof", or "dbscan"
            strategy: Treatment - "flag" (add boolean columns), "remove" (drop rows),
                "cap" (winsorize at boundary), or "impute" (replace with median)
            factor: IQR multiplier (for method="iqr", default 1.5)
            threshold: Z-score threshold (for method="zscore", default 3.0)
            contamination: Expected outlier fraction (for isolation_forest, default 0.05)
            n_neighbors: Neighbor count (for method="lof", default 20)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_outlier(["x1", "x2"], method="iqr", strategy="cap")
            >>> rec = Recipe().step_outlier(method="zscore", strategy="remove", threshold=2.5)
            >>> rec = Recipe().step_outlier(method="isolation_forest", strategy="flag")
        """
        from py_recipes.steps.outlier import StepOutlier

        return self.add_step(
            StepOutlier(
                columns=columns,
                method=method,
                strategy=strategy,
                factor=factor,
                threshold=threshold,
                contamination=contamination,
                n_neighbors=n_neighbors,
            )
        )

    def step_hampel(
        self,
        columns: Union[None, str, List[str]] = None,
        window: int = 7,
        n_sigmas: float = 3.0,
        strategy: str = "flag",
        center: bool = False,
        suffix: str = "_hampel_outlier",
        group_by: Optional[Union[str, List[str]]] = None,
    ) -> "Recipe":
        """
        Detect/treat spikes with a rolling-median + scaled-MAD (Hampel) filter.

        Flags a point when ``|x - rolling_median| > n_sigmas * 1.4826 * MAD``.
        A robust, purely local despiker that complements ``step_outlier`` (global
        detectors) and ``step_clean_anomalies`` (seasonal decomposition). The
        default ``center=False`` uses a trailing window (current + prior points),
        so it is leak-safe for forecasting; ``center=True`` uses future points
        and is for offline EDA only. Pass ``group_by`` for panel data.

        Args:
            columns: Columns to filter (None = all_numeric_predictors())
            window: Rolling window length (>= 3, default 7)
            n_sigmas: Scaled-MADs beyond the local median that marks an anomaly
            strategy: 'flag' (add a 0/1 indicator ``f"{col}{suffix}"``),
                'impute' (replace flagged points with the rolling median), or
                'cap' (clip flagged points to the nearest bound)
            center: Trailing window (False, default, leak-safe) vs centered (True)
            suffix: Indicator-column suffix for the 'flag' strategy
            group_by: Optional panel/group id column(s); window resets per group

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_hampel(["sales"], window=7, strategy="impute")
            >>> rec = Recipe().step_hampel(["price"], n_sigmas=3.0, strategy="cap")
        """
        from py_recipes.steps.hampel import StepHampel

        return self.add_step(
            StepHampel(
                columns=columns,
                window=window,
                n_sigmas=n_sigmas,
                strategy=strategy,
                center=center,
                suffix=suffix,
                group_by=group_by,
            )
        )

    def step_clean_anomalies(
        self,
        date_column: str,
        value_columns: Union[None, str, List[str], Callable] = None,
        period: Optional[int] = None,
        trend: Optional[int] = None,
        method: str = "stl",
        decomp: str = "additive",
        clean: str = "min_max",
        iqr_alpha: float = 0.05,
        clean_alpha: float = 0.75,
        max_anomalies: float = 0.2,
    ) -> "Recipe":
        """
        Detect and clean anomalies in time series data.

        Uses pytimetk's anomalize to detect and clean anomalies via STL decomposition
        or Twitter's AnomalyDetection algorithm.

        Args:
            date_column: Name of date/time column
            value_columns: Columns to check (None = all numeric)
            period: Seasonal period (auto-detected if None)
            trend: Trend window for STL (auto-detected if None)
            method: 'stl' or 'twitter'
            decomp: 'additive' or 'multiplicative'
            clean: 'min_max' or 'linear'
            iqr_alpha: Alpha for IQR detection (lower = more sensitive)
            clean_alpha: Cleaning strength 0-1 (higher = more aggressive)
            max_anomalies: Max proportion of anomalies 0-1

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_clean_anomalies(
            ...     date_column='date',
            ...     value_columns=['sales'],
            ...     method='stl'
            ... )
        """
        from py_recipes.steps.timeseries_transformations import StepCleanAnomalies

        return self.add_step(
            StepCleanAnomalies(
                date_column=date_column,
                value_columns=value_columns,
                period=period,
                trend=trend,
                method=method,
                decomp=decomp,
                clean=clean,
                iqr_alpha=iqr_alpha,
                clean_alpha=clean_alpha,
                max_anomalies=max_anomalies,
            )
        )
