"""Recipe.step_* front door: encoding.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Callable, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsEncoding:
    """``Recipe.step_*`` methods."""

    def step_dummy(
        self,
        columns: Union[List[str], Callable],
        one_hot: bool = True,
        contrasts: str = "treatment",
    ) -> "Recipe":
        """
        Create dummy variables from categorical columns.

        Converts categorical variables to numeric using one-hot encoding
        or integer encoding.

        Args:
            columns: Categorical columns to encode (list or selector function)
            one_hot: Use one-hot encoding (True) or integer encoding (False).
                Ignored when ``contrasts`` is ``sum``, ``helmert``, or ``poly``.
            contrasts: ``treatment`` (full one-hot, the default), ``sum``,
                ``helmert``, or ``poly``. ``poly`` requires an ordered categorical.
                ``treatment`` keeps every level. The other codings match R's
                ``contr.sum``, ``contr.helmert``, and ``contr.poly`` and emit
                one fewer column than there are levels.

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_dummy(["category", "group"])
            >>> rec = Recipe().step_dummy(all_nominal_predictors())
        """
        from py_recipes.steps.dummy import StepDummy

        return self.add_step(StepDummy(columns=columns, one_hot=one_hot, contrasts=contrasts))

    def step_splitwise(
        self,
        outcome: str,
        transformation_mode: str = "univariate",
        min_support: float = 0.1,
        min_improvement: float = 3.0,
        criterion: str = "AIC",
        feature_type: str = "dummies",
        exclude_vars: Optional[List[str]] = None,
        columns: Union[None, str, List[str], Callable] = None,
    ) -> "Recipe":
        """
        Adaptive dummy encoding for numeric predictors using shallow decision trees.

        SplitWise automatically transforms numeric predictors into either binary
        dummy variables (with 1 or 2 split points) or keeps them linear based on
        AIC/BIC improvement. This is a supervised transformation step.

        Args:
            outcome: Outcome column name (required for supervised transformation)
            transformation_mode: 'univariate' (independent) or 'iterative' (adaptive)
            min_support: Minimum fraction of observations in each dummy group (0-0.5)
            min_improvement: Minimum AIC/BIC improvement to prefer dummy over linear
            criterion: 'AIC' or 'BIC' for model selection
            feature_type: 'dummies' (binary only), 'interactions' (dummy*value), or 'both'
            exclude_vars: Variables forced to stay linear (no transformation)
            columns: Columns to consider (None = all numeric except outcome)

        Returns:
            Self for method chaining

        Examples:
            >>> # Basic usage - dummies only
            >>> rec = recipe().step_splitwise(outcome='price')
            >>>
            >>> # With interactions
            >>> rec = recipe().step_splitwise(
            ...     outcome='sales',
            ...     feature_type='interactions'
            ... )
            >>>
            >>> # Both dummies and interactions
            >>> rec = recipe().step_splitwise(
            ...     outcome='price',
            ...     feature_type='both',
            ...     min_support=0.15
            ... )

        References:
            Kurbucz et al. (2025). SplitWise Regression: Stepwise Modeling with
            Adaptive Dummy Encoding. arXiv:2505.15423
        """
        from py_recipes.steps.splitwise import StepSplitwise

        return self.add_step(
            StepSplitwise(
                outcome=outcome,
                transformation_mode=transformation_mode,
                min_support=min_support,
                min_improvement=min_improvement,
                criterion=criterion,
                feature_type=feature_type,
                exclude_vars=exclude_vars,
                columns=columns,
            )
        )

    def step_other(
        self,
        columns: Optional[List[str]] = None,
        threshold: float = 0.05,
        other_label: str = "other",
    ) -> "Recipe":
        """
        Pool infrequent categorical levels into "other".

        Args:
            columns: Categorical columns (None = all categorical)
            threshold: Minimum frequency to keep level
            other_label: Label for pooled category

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.categorical_extended import StepOther

        return self.add_step(
            StepOther(columns=columns, threshold=threshold, other_label=other_label)
        )

    def step_novel(self, columns: Optional[List[str]] = None, novel_label: str = "new") -> "Recipe":
        """
        Handle novel categorical levels in new data.

        Args:
            columns: Categorical columns (None = all categorical)
            novel_label: Label for novel levels

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.categorical_extended import StepNovel

        return self.add_step(StepNovel(columns=columns, novel_label=novel_label))

    def step_unknown(
        self, columns: Optional[List[str]] = None, unknown_label: str = "_unknown_"
    ) -> "Recipe":
        """
        Assign missing categorical values to "unknown" level.

        Args:
            columns: Categorical columns (None = all categorical)
            unknown_label: Label for missing values

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.categorical_extended import StepUnknown

        return self.add_step(StepUnknown(columns=columns, unknown_label=unknown_label))

    def step_integer(
        self, columns: Union[None, str, List[str], Callable] = None, zero_based: bool = True
    ) -> "Recipe":
        """
        Integer encode categorical variables.

        Args:
            columns: Categorical columns (None = all categorical).
                Accepts names or a selector callable.
            zero_based: Use zero-based indexing

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.categorical_extended import StepInteger

        return self.add_step(StepInteger(columns=columns, zero_based=zero_based))

    def step_target_encode(
        self,
        columns: Union[List[str], Callable],
        outcome: str,
        smooth: Union[str, float] = "auto",
    ) -> "Recipe":
        """
        Target-encode categorical columns using the target variable mean.

        Uses sklearn's TargetEncoder which smooths category means toward
        the global mean to reduce overfitting.

        Args:
            columns: Categorical columns to encode (list or selector function)
            outcome: Name of the target/outcome column
            smooth: Smoothing parameter (default: "auto")

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_target_encode(["category"], outcome="y")
        """
        from py_recipes.steps.target_encode import StepTargetEncode

        return self.add_step(StepTargetEncode(columns=columns, outcome=outcome, smooth=smooth))

    def step_lencode_bayes(
        self,
        columns: Union[List[str], Callable, None] = None,
        outcome: str = "",
        prior_count: float = 5.0,
    ) -> "Recipe":
        """Empirical-Bayes level means. Does not replace ``step_target_encode``."""
        from py_recipes.steps.likelihood_encode import StepLencodeBayes

        return self.add_step(
            StepLencodeBayes(columns=columns, outcome=outcome, prior_count=prior_count)
        )

    def step_lencode_glm(
        self,
        columns: Union[List[str], Callable, None] = None,
        outcome: str = "",
        alpha: float = 1.0,
    ) -> "Recipe":
        """Ridge-on-one-hot level encodings. Numeric outcome, not a binomial GLM."""
        from py_recipes.steps.likelihood_encode import StepLencodeGLM

        return self.add_step(StepLencodeGLM(columns=columns, outcome=outcome, alpha=alpha))

    def step_lencode_mixed(
        self,
        columns: Union[List[str], Callable, None] = None,
        outcome: str = "",
    ) -> "Recipe":
        """Method-of-moments partial pooling. Not a MixedLM / lme4 fit."""
        from py_recipes.steps.likelihood_encode import StepLencodeMixed

        return self.add_step(StepLencodeMixed(columns=columns, outcome=outcome))

    def step_woe(
        self,
        columns: Union[List[str], Callable],
        outcome: str,
        min_bin_size: int = 10,
    ) -> "Recipe":
        """
        Weight of Evidence encoding for binary classification targets.

        WoE = ln(% of events / % of non-events) per category.

        Args:
            columns: Categorical columns to encode (list or selector function)
            outcome: Name of the binary target column (0/1)
            min_bin_size: Min observations per category (default: 10)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_woe(["category"], outcome="target")
        """
        from py_recipes.steps.woe import StepWoe

        return self.add_step(StepWoe(columns=columns, outcome=outcome, min_bin_size=min_bin_size))

    def step_quantile_encode(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        quantile: float = 0.5,
        smoothing: float = 1.0,
        handle_unknown: str = "global",
        min_samples: int = 1,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Target quantile encoding with Bayesian smoothing.

        Args:
            outcome: Outcome variable name.
            columns: Categorical columns to encode. Default: all object/category.
            quantile: Quantile to compute (0.5 = median encoding).
            smoothing: Bayesian smoothing weight (higher = more regularization).
            handle_unknown: How to handle unseen categories ('global', 'nan', 'raise').
            min_samples: Minimum samples per category for category-specific quantile.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.quantile_encode import StepQuantileEncode

        return self.add_step(
            StepQuantileEncode(
                outcome=outcome,
                columns=columns,
                quantile=quantile,
                smoothing=smoothing,
                handle_unknown=handle_unknown,
                min_samples=min_samples,
                skip=skip,
                id=id,
            )
        )

    def step_cyclic_encode(
        self,
        column: str,
        features: Optional[List[str]] = None,
        include_original: bool = False,
        keep_original_date: bool = False,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Create cyclic (sin/cos) encodings for circular/periodic datetime features.

        Represents periodic features (month, day-of-week, hour, etc.) using
        sin/cos pairs so that adjacent cycle positions (e.g. December and
        January) are close in feature space rather than far apart.

        Args:
            column: Datetime column to extract and encode features from.
            features: Features to encode cyclically. If None, defaults to
                ['month', 'dayofweek', 'hour']. Supported: 'month', 'dayofweek',
                'dayofyear', 'hour', 'minute', 'second', 'quarter', 'week'.
            include_original: Also include the original integer-encoded features.
            keep_original_date: Keep the original datetime column.
            skip: Skip this step.
            id: Unique identifier for this step.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.timeseries import StepCyclicEncode

        return self.add_step(
            StepCyclicEncode(
                column=column,
                features=features,
                include_original=include_original,
                keep_original_date=keep_original_date,
                skip=skip,
                id=id,
            )
        )
