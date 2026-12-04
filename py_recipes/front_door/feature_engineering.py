"""Recipe.step_* front door: feature engineering.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

import warnings
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsFeatureEngineering:
    """``Recipe.step_*`` methods."""

    def step_mutate(self, transformations: Dict[str, callable]) -> "Recipe":
        """
        Create or modify columns using custom functions.

        Args:
            transformations: Dict mapping column names to transformation functions

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_mutate({
            ...     "log_feature": lambda df: np.log(df["feature"] + 1),
            ...     "interaction": lambda df: df["x1"] * df["x2"]
            ... })
        """
        from py_recipes.steps.mutate import StepMutate

        return self.add_step(StepMutate(transformations=transformations))

    def step_pca(
        self,
        columns: Optional[List[str]] = None,
        num_comp: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> "Recipe":
        """
        Principal Component Analysis (PCA) transformation.

        Reduces dimensionality by projecting data onto principal components.

        Args:
            columns: Columns to apply PCA to (None = all numeric)
            num_comp: Number of components to keep
            threshold: Variance threshold (alternative to num_comp)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_pca(num_comp=5)
            >>> rec = Recipe().step_pca(["x1", "x2", "x3"], num_comp=2)
            >>> rec = Recipe().step_pca(threshold=0.95)  # Keep 95% of variance
        """
        from py_recipes.steps.feature_selection import StepPCA

        return self.add_step(StepPCA(columns=columns, num_comp=num_comp, threshold=threshold))

    def step_pca_sparse(
        self,
        columns: Optional[List[str]] = None,
        num_comp: Optional[int] = None,
        alpha: float = 1.0,
    ) -> "Recipe":
        """Sparse PCA (sklearn ``SparsePCA``). Unsupervised; not ordinary PCA."""
        from py_recipes.steps.sparse_pca import StepPCASparse

        return self.add_step(StepPCASparse(columns=columns, num_comp=num_comp, alpha=alpha))

    def step_umap(
        self,
        columns: Optional[List[str]] = None,
        n_neighbors: int = 15,
        n_components: int = 2,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 42,
    ) -> "Recipe":
        """UMAP embedding. Requires the optional ``umap`` extra at ``prep`` time."""
        from py_recipes.steps.umap_step import StepUMAP

        return self.add_step(
            StepUMAP(
                columns=columns,
                n_neighbors=n_neighbors,
                n_components=n_components,
                min_dist=min_dist,
                metric=metric,
                random_state=random_state,
            )
        )

    def step_safe(
        self,
        surrogate_model,
        outcome: str,
        penalty: float = 3.0,
        pelt_model: str = "l2",
        no_changepoint_strategy: str = "median",
        feature_type: str = "dummies",
        keep_original_cols: bool = False,
        top_n: Optional[int] = None,
        grid_resolution: int = 1000,
    ) -> "Recipe":
        """
        Surrogate Assisted Feature Extraction (SAFE) for interpretable models.

        SAFE uses a complex surrogate model to guide feature transformation,
        creating interpretable features by:
        - Detecting changepoints in numeric variable partial dependence plots
        - Merging similar categorical levels via hierarchical clustering

        The transformed features retain information from the complex surrogate
        while being more interpretable for simpler models.

        Args:
            surrogate_model: Pre-fitted surrogate model (e.g., GradientBoostingRegressor)
                Must implement predict() for regression or predict_proba() for classification
            outcome: Name of outcome variable (required for supervised transformation)
            penalty: Penalty for adding changepoints (default: 3.0).
                Higher values = fewer intervals. Typical range: 0.1-10.0
            pelt_model: Cost function for Pelt algorithm ('l2', 'l1', 'rbf')
            no_changepoint_strategy: Strategy when no changepoint detected:
                - 'median': Create one split at median
                - 'drop': Remove feature from output
            feature_type: 'dummies' (binary only), 'interactions' (dummy*value), or 'both'
            keep_original_cols: Whether to keep original columns alongside
                transformed features (default: False)
            top_n: If specified, select only top N most important transformed
                features based on variance explained in surrogate predictions
            grid_resolution: Number of points for partial dependence grid (default: 1000)

        Returns:
            Recipe with step_safe added

        Examples:
            >>> from sklearn.ensemble import GradientBoostingRegressor
            >>> surrogate = GradientBoostingRegressor(n_estimators=100)
            >>> surrogate.fit(train_data.drop('target', axis=1), train_data['target'])
            >>>
            >>> # Basic usage - dummies only
            >>> rec = recipe().step_safe(
            ...     surrogate_model=surrogate,
            ...     outcome='target',
            ...     penalty=3.0
            ... )
            >>>
            >>> # With interactions
            >>> rec = recipe().step_safe(
            ...     surrogate_model=surrogate,
            ...     outcome='target',
            ...     feature_type='interactions',
            ...     top_n=10
            ... )
            >>>
            >>> # Both dummies and interactions
            >>> rec = recipe().step_safe(
            ...     surrogate_model=surrogate,
            ...     outcome='target',
            ...     feature_type='both'
            ... )

        Notes:
            - Requires ruptures, scipy, and kneed packages
            - Surrogate model must be pre-fitted
            - Numeric features: changepoint detection via Pelt algorithm
            - Categorical features: hierarchical clustering (Ward linkage)
            - Output is one-hot encoded with p-1 scheme

        References:
            SAFE library: https://github.com/ModelOriented/SAFE

        Deprecation:
            step_safe() now uses StepSafeV2 internally. Parameters pelt_model and
            no_changepoint_strategy are ignored. Consider using step_safe_v2() directly
            for more control and clarity.
        """
        import warnings
        from py_recipes.steps.feature_extraction import StepSafeV2

        # Deprecation warning
        warnings.warn(
            "step_safe() is deprecated and now uses step_safe_v2() internally. "
            "Parameters 'pelt_model' and 'no_changepoint_strategy' are ignored. "
            "Consider using step_safe_v2() directly for more control. "
            "Old step_safe() with PELT will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Parameter mapping:
        # - Old feature_type (dummies/interactions/both) → new output_mode
        # - Set new feature_type='both' (always process numeric + categorical)
        # - Ignore pelt_model and no_changepoint_strategy (not in V2)

        # Map penalty default: old=3.0, new=10.0
        # If user didn't specify (using default 3.0), use new default 10.0
        if penalty == 3.0:
            penalty_v2 = 10.0
        else:
            penalty_v2 = penalty

        # Map grid_resolution default: old=1000, new=100
        if grid_resolution == 1000:
            grid_resolution_v2 = 100
        else:
            grid_resolution_v2 = grid_resolution

        return self.add_step(
            StepSafeV2(
                surrogate_model=surrogate_model,
                outcome=outcome,
                penalty=penalty_v2,
                top_n=top_n,
                max_thresholds=5,  # V2 default
                keep_original_cols=keep_original_cols,
                grid_resolution=grid_resolution_v2,
                feature_type="both",  # V2: process both numeric and categorical
                output_mode=feature_type,  # OLD feature_type → NEW output_mode
                columns=None,
            )
        )

    def step_safe_v2(
        self,
        surrogate_model,
        outcome: str,
        penalty: float = 10.0,
        top_n: Optional[int] = None,
        max_thresholds: int = 5,
        keep_original_cols: bool = True,
        grid_resolution: int = 100,
        feature_type: str = "both",
        output_mode: str = "dummies",
        importance_method: str = "lasso",
        columns=None,
    ) -> "Recipe":
        """
        SAFE v2: Surrogate Assisted Feature Extraction with UNFITTED model.

        This version accepts an UNFITTED surrogate model (fitted during prep()),
        adds max_thresholds parameter to control threshold quantity, sanitizes
        feature names for compatibility, and recalculates importances
        on TRANSFORMED features using multiple methods.

        Key differences from step_safe:
        - Accepts UNFITTED surrogate model (fitted during prep)
        - Adds max_thresholds parameter (default=5)
        - Sanitizes feature names with regex
        - Recalculates importances on TRANSFORMED features using lasso/ridge/permutation/hybrid

        Args:
            surrogate_model: UNFITTED sklearn-compatible model (will be fitted during prep)
            outcome: Name of outcome variable (required)
            penalty: Changepoint penalty (default: 10.0). Higher = fewer thresholds
            top_n: Select top N most important TRANSFORMED features (None = keep all)
            max_thresholds: Maximum thresholds per numeric feature (default: 5)
            keep_original_cols: Keep original features alongside transformations (default: True)
            grid_resolution: PDP grid points (default: 100)
            feature_type: Which variable types to process - 'numeric', 'categorical', or 'both' (default: 'both')
            output_mode: Type of features to create - 'dummies', 'interactions', or 'both' (default: 'dummies')
            importance_method: Method for feature importance - 'lasso', 'ridge', 'permutation', or 'hybrid' (default: 'lasso')
            columns: Which columns to transform (None = all except outcome)

        Returns:
            Recipe with step_safe_v2 added

        Examples:
            >>> from sklearn.ensemble import GradientBoostingRegressor
            >>>
            >>> # UNFITTED model - fitted during prep()
            >>> surrogate = GradientBoostingRegressor(n_estimators=100)
            >>>
            >>> # Basic usage
            >>> rec = recipe().step_safe_v2(
            ...     surrogate_model=surrogate,
            ...     outcome='target',
            ...     penalty=10.0,
            ...     max_thresholds=5
            ... )
            >>>
            >>> # Select top 10 most important transformed features
            >>> rec = recipe().step_safe_v2(
            ...     surrogate_model=surrogate,
            ...     outcome='target',
            ...     top_n=10,
            ...     keep_original_cols=False
            ... )

        Notes:
            - Requires ruptures package (pip install ruptures)
            - Surrogate model fitted during prep() - do NOT fit beforehand
            - Creates binary threshold features (feature > threshold)
            - Feature names sanitized for compatibility
            - Importances calculated on TRANSFORMED features using lasso/ridge/permutation/hybrid
        """
        from py_recipes.steps.feature_extraction import StepSafeV2

        return self.add_step(
            StepSafeV2(
                surrogate_model=surrogate_model,
                outcome=outcome,
                penalty=penalty,
                top_n=top_n,
                max_thresholds=max_thresholds,
                keep_original_cols=keep_original_cols,
                grid_resolution=grid_resolution,
                feature_type=feature_type,
                output_mode=output_mode,
                importance_method=importance_method,
                columns=columns,
            )
        )

    def step_eix(
        self,
        tree_model,
        outcome: str,
        option: str = "both",
        top_n: Optional[int] = None,
        min_gain: float = 0.0,
        create_interactions: bool = True,
        keep_original_cols: bool = False,
    ) -> "Recipe":
        """
        EIX - Explain Interactions in XGBoost/LightGBM for feature selection.

        Analyzes tree structure from XGBoost or LightGBM models to identify
        important variable interactions and creates interaction features based
        on tree model gain.

        Args:
            tree_model: Pre-fitted XGBoost or LightGBM model (REQUIRED)
            outcome: Outcome variable name (REQUIRED for data validation)
            option: What to extract - 'variables', 'interactions', or 'both' (default: 'both')
            top_n: Select top N most important features/interactions (None = keep all)
            min_gain: Minimum sumGain threshold for keeping features (default: 0.0)
            create_interactions: Whether to create interaction features (parent × child) (default: True)
            keep_original_cols: Keep the unselected EIX input columns (the tree model's
                features) alongside EIX features (default: False). Columns that are not
                EIX inputs (outcome, ids, dates, columns the tree model was not trained
                on) always pass through bake unchanged.

        Returns:
            Self for method chaining

        Notes:
            - Requires pre-fitted XGBoost or LightGBM model
            - Model must be trained on the same variables in the data
            - Creates interaction features by multiplying parent × child variables
            - Interactions are identified where child gain > parent gain
            - Strong interactions indicate the child variable adds significant
              information beyond the parent variable

        Algorithm:
            1. Extract tree structure from XGBoost/LightGBM model
            2. For each tree, analyze parent-child node relationships
            3. Identify strong interactions: child gain > parent gain
            4. Calculate importance metrics: sumGain, frequency, meanGain
            5. Select top features/interactions by importance
            6. Create interaction features: parent × child

        Examples:
            >>> from xgboost import XGBRegressor
            >>> from py_recipes import recipe
            >>>
            >>> # Fit tree model (REQUIRED)
            >>> tree_model = XGBRegressor(n_estimators=100, max_depth=3)
            >>> tree_model.fit(X_train, y_train)
            >>>
            >>> # Basic usage - find and create top interactions
            >>> rec = recipe().step_eix(
            ...     tree_model=tree_model,
            ...     outcome='target',
            ...     option='interactions',
            ...     top_n=10
            ... )
            >>>
            >>> # Conservative - only strong interactions
            >>> rec = recipe().step_eix(
            ...     tree_model=tree_model,
            ...     outcome='sales',
            ...     option='interactions',
            ...     min_gain=0.1,
            ...     top_n=5
            ... )
            >>>
            >>> # Select important variables only (no interactions)
            >>> rec = recipe().step_eix(
            ...     tree_model=tree_model,
            ...     outcome='revenue',
            ...     option='variables',
            ...     top_n=15,
            ...     create_interactions=False
            ... )
            >>>
            >>> # Both variables and interactions
            >>> rec = recipe().step_eix(
            ...     tree_model=tree_model,
            ...     outcome='target',
            ...     option='both',
            ...     top_n=20,
            ...     min_gain=0.05
            ... )
            >>>
            >>> # Inspect importance after prep
            >>> prepped = rec.prep(train_data)
            >>> eix_step = prepped.prepared_steps[0]
            >>>
            >>> # Get importance table
            >>> importance = eix_step.get_importance()
            >>> print(importance)
            >>>
            >>> # Get interactions to be created
            >>> interactions = eix_step.get_interactions()
            >>> for inter in interactions:
            ...     print(f"{inter['parent']} × {inter['child']} → {inter['name']}")

        Use cases:
            - Feature selection based on tree model analysis
            - Identifying important variable interactions
            - Creating interaction features for linear models
            - Transfer knowledge from tree models to simpler models
            - Understanding which variable pairs are most informative

        Comparison:
            - vs. step_interact(): EIX uses tree model gain (data-driven),
              step_interact() creates all pairwise interactions (exhaustive)
            - vs. step_safe(): EIX uses tree structure directly,
              SAFE uses partial dependence plots (PDP)
            - vs. step_poly(): EIX creates multiplicative interactions,
              step_poly() creates polynomial features

        Dependencies:
            Requires: xgboost or lightgbm

            >>> pip install xgboost lightgbm
        """
        from py_recipes.steps.interaction_detection import StepEIX

        return self.add_step(
            StepEIX(
                tree_model=tree_model,
                outcome=outcome,
                option=option,
                top_n=top_n,
                min_gain=min_gain,
                create_interactions=create_interactions,
                keep_original_cols=keep_original_cols,
            )
        )

    def step_bs(
        self, column: str, degree: int = 3, df: Optional[int] = None, knots: Optional[int] = None
    ) -> "Recipe":
        """
        Create B-spline basis functions.

        Args:
            column: Column to create splines for
            degree: Degree of spline
            df: Degrees of freedom
            knots: Number of internal knots

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.basis import StepBs

        return self.add_step(StepBs(column=column, degree=degree, df=df, knots=knots))

    def step_ns(
        self, column: str, df: Optional[int] = None, knots: Optional[int] = None
    ) -> "Recipe":
        """
        Create natural spline basis functions.

        Args:
            column: Column to create splines for
            df: Degrees of freedom
            knots: Number of internal knots

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.basis import StepNs

        return self.add_step(StepNs(column=column, df=df, knots=knots))

    def step_poly(
        self,
        columns: List[str],
        degree: int = 2,
        include_interactions: bool = False,
        inplace: bool = True,
        preserve_sign: bool = False,
    ) -> "Recipe":
        """
        Create polynomial features.

        Args:
            columns: Columns to create polynomials for
            degree: Maximum polynomial degree
            include_interactions: Include cross terms
            inplace: If True, replace original columns; if False, keep originals (default: True)
            preserve_sign: If True, single-variable even-degree terms use a
                signed power ``sign(x) * |x|**d`` so the input's sign is retained
                (odd-degree and interaction terms are unchanged). Default False
                reproduces the previous output exactly.

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.basis import StepPoly

        return self.add_step(
            StepPoly(
                columns=columns,
                degree=degree,
                include_interactions=include_interactions,
                inplace=inplace,
                preserve_sign=preserve_sign,
            )
        )

    def step_interact(
        self, interactions: Union[List[tuple], List[str], Callable], separator: str = "_x_"
    ) -> "Recipe":
        """
        Create interaction features between columns.

        Args:
            interactions: Can be:
                - List of column pairs: [("x1", "x2"), ("x1", "x3")]
                - List of columns: ["x1", "x2", "x3"] (creates all pairwise interactions)
                - Selector function: all_numeric_predictors() (creates all pairwise interactions)
            separator: Separator for interaction names (default: "_x_")

        Returns:
            Self for method chaining

        Examples:
            >>> # Specific pairs
            >>> rec.step_interact([("x1", "x2"), ("x1", "x3")])
            >>>
            >>> # All pairs from list
            >>> rec.step_interact(["x1", "x2", "x3"])
            >>>
            >>> # All pairs from selector
            >>> rec.step_interact(all_numeric_predictors())
        """
        from py_recipes.steps.interactions import StepInteract

        # Pass directly to StepInteract - it will handle resolution during prep()
        return self.add_step(StepInteract(interactions=interactions, separator=separator))

    def step_ratio(
        self, ratios: List[tuple], offset: float = 1e-10, separator: str = "_per_"
    ) -> "Recipe":
        """
        Create ratio features between columns.

        Args:
            ratios: List of (numerator, denominator) pairs
            offset: Small value to avoid division by zero
            separator: Separator for ratio names

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.interactions import StepRatio

        return self.add_step(StepRatio(ratios=ratios, offset=offset, separator=separator))

    def step_ica(
        self,
        columns: Optional[List[str]] = None,
        num_comp: Optional[int] = None,
        algorithm: str = "parallel",
        max_iter: int = 200,
    ) -> "Recipe":
        """
        Independent Component Analysis transformation.

        Args:
            columns: Columns to apply ICA to (None = all numeric)
            num_comp: Number of components
            algorithm: ICA algorithm ('parallel', 'deflation')
            max_iter: Maximum iterations

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.reduction import StepIca

        return self.add_step(
            StepIca(columns=columns, num_comp=num_comp, algorithm=algorithm, max_iter=max_iter)
        )

    def step_kpca(
        self,
        columns: Optional[List[str]] = None,
        num_comp: Optional[int] = None,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
    ) -> "Recipe":
        """
        Kernel Principal Component Analysis.

        Args:
            columns: Columns to apply kernel PCA to (None = all numeric)
            num_comp: Number of components
            kernel: Kernel type ('linear', 'poly', 'rbf', 'sigmoid')
            gamma: Kernel coefficient

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.reduction import StepKpca

        return self.add_step(
            StepKpca(columns=columns, num_comp=num_comp, kernel=kernel, gamma=gamma)
        )

    def step_pls(
        self,
        columns: Optional[List[str]] = None,
        outcome: str = None,
        num_comp: Optional[int] = None,
    ) -> "Recipe":
        """
        Partial Least Squares transformation.

        Args:
            columns: Predictor columns (None = all numeric except outcome)
            outcome: Outcome column name
            num_comp: Number of components

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.reduction import StepPls

        return self.add_step(StepPls(columns=columns, outcome=outcome, num_comp=num_comp))

    def step_dt_features(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        features_to_combine: Union[int, None] = None,
        cv: int = 3,
        scoring: str = "neg_mean_squared_error",
        regression: bool = True,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Create new features using decision trees.

        Uses feature-engine's DecisionTreeFeatures to create engineered features
        by combining existing features through decision tree models.

        Args:
            outcome: Name of outcome column
            columns: Column selector (None = all numeric except outcome)
            features_to_combine: Number of features to combine (None = all combinations)
            cv: Cross-validation folds
            scoring: Scoring metric
            regression: True for regression tree, False for classification
            random_state: Random state for reproducibility

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_dt_features(
            ...     outcome='price', features_to_combine=5, cv=5
            ... )
        """
        from py_recipes.steps.feature_engine_steps import StepDtFeatures

        return self.add_step(
            StepDtFeatures(
                outcome=outcome,
                columns=columns,
                features_to_combine=features_to_combine,
                cv=cv,
                scoring=scoring,
                regression=regression,
                random_state=random_state,
            )
        )

    def step_h_stat(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        top_n: int = 10,
        threshold: Optional[float] = None,
        n_estimators: int = 100,
        max_depth: int = 5,
        grid_resolution: int = 20,
        sample_size: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Detect interactions using Friedman's H-statistic.

        Fits a gradient boosting model and computes the *real* pairwise Friedman
        H-statistic (Friedman & Popescu, 2008) from its partial-dependence
        functions. H measures the fraction of a pair's joint variation due to
        their interaction (0 = purely additive, ~1 = strong interaction).

        Args:
            outcome: Name of outcome variable
            columns: Columns to check (None = all numeric except outcome)
            top_n: Number of top interactions to keep
            threshold: H-statistic threshold (alternative to top_n)
            n_estimators: Number of gradient boosting trees
            max_depth: Maximum tree depth
            grid_resolution: Grid points per feature for partial dependence
            sample_size: Optional cap on rows used for partial dependence
                (subsampled with random_state) to bound compute cost
            random_state: Random state for reproducibility

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_h_stat(
            ...     outcome='target',
            ...     top_n=10
            ... )
        """
        from py_recipes.steps.timeseries_transformations import StepHStat

        return self.add_step(
            StepHStat(
                outcome=outcome,
                columns=columns,
                top_n=top_n,
                threshold=threshold,
                n_estimators=n_estimators,
                max_depth=max_depth,
                grid_resolution=grid_resolution,
                sample_size=sample_size,
                random_state=random_state,
            )
        )

    def step_sir(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        n_directions: int = 2,
        n_slices: int = 10,
        standardize: bool = True,
        prefix: str = "SIR",
        drop_original: bool = True,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Sliced Inverse Regression for supervised dimension reduction.

        Args:
            outcome: Outcome variable name.
            columns: Numeric columns to reduce. Default: all numeric predictors.
            n_directions: Number of SIR directions to extract.
            n_slices: Number of slices for the response variable.
            standardize: Whether to standardize predictors first.
            prefix: Prefix for output column names.
            drop_original: Whether to drop original predictor columns.
            skip: Skip this step during prep/bake.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.sir import StepSIR

        return self.add_step(
            StepSIR(
                outcome=outcome,
                columns=columns,
                n_directions=n_directions,
                n_slices=n_slices,
                standardize=standardize,
                prefix=prefix,
                drop_original=drop_original,
                skip=skip,
                id=id,
            )
        )

    def step_scaled_pca(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        n_components: int = 2,
        scale_method: str = "ols",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """PCA with predictors pre-scaled by regression slope.

        Args:
            outcome: Outcome variable name.
            columns: Numeric columns. Default: all numeric predictors.
            n_components: Number of PCA components.
            scale_method: Scaling method ('ols', 'ridge', 'correlation', 'abs_correlation').
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.scaled_pca import StepScaledPCA

        return self.add_step(
            StepScaledPCA(
                outcome=outcome,
                columns=columns,
                n_components=n_components,
                scale_method=scale_method,
                skip=skip,
                id=id,
            )
        )

    def step_fpca(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        n_components: int = 2,
        smooth: bool = False,
        n_basis: int = 10,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Functional PCA for windowed/panel data.

        Args:
            columns: Numeric columns (treated as functional observations).
            n_components: Number of FPCA components.
            smooth: Whether to apply B-spline smoothing.
            n_basis: Number of B-spline basis functions if smooth=True.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.fpca import StepFPCA

        return self.add_step(
            StepFPCA(
                columns=columns,
                n_components=n_components,
                smooth=smooth,
                n_basis=n_basis,
                skip=skip,
                id=id,
            )
        )

    def step_math_features(
        self,
        columns: Union[str, List[str], Callable],
        functions: List[Union[str, Callable]],
        drop_original: bool = False,
        prefix: Optional[str] = None,
        missing_values: str = "ignore",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Row-wise mathematical aggregation across columns.

        Args:
            columns: Columns to aggregate.
            functions: Aggregation functions ('sum', 'mean', 'prod', 'min',
                'max', 'std', 'median', 'range', or callable).
            drop_original: Whether to drop original columns.
            prefix: Prefix for new column names.
            missing_values: NaN handling ('ignore', 'raise', 'propagate').
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.math_features import StepMathFeatures

        return self.add_step(
            StepMathFeatures(
                columns=columns,
                functions=functions,
                drop_original=drop_original,
                prefix=prefix,
                missing_values=missing_values,
                skip=skip,
                id=id,
            )
        )

    def step_relative_features(
        self,
        columns: Union[str, List[str], Callable],
        reference: str,
        functions: List[str],
        drop_original: bool = False,
        fill_value: float = np.nan,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Create features relative to a reference column.

        Computes ratio, difference, or percentage change relative to reference.

        Args:
            columns: Columns to transform.
            reference: Reference column name.
            functions: Operations ('ratio', 'difference', 'pct_diff').
            drop_original: Whether to drop original columns.
            fill_value: Value for division by zero.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.relative_features import StepRelativeFeatures

        return self.add_step(
            StepRelativeFeatures(
                columns=columns,
                reference=reference,
                functions=functions,
                drop_original=drop_original,
                fill_value=fill_value,
                skip=skip,
                id=id,
            )
        )

    def step_dt_pred_features(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        variables_per_tree: Union[int, str] = "all",
        max_depth: int = 3,
        min_samples_leaf: int = 20,
        task: str = "regression",
        n_trees: int = 1,
        random_state: Optional[int] = None,
        drop_original: bool = False,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Decision tree prediction features.

        Creates new features using predictions from small decision trees
        fitted on subsets of predictors.

        Args:
            outcome: Outcome variable name.
            columns: Predictor columns. Default: all numeric predictors.
            variables_per_tree: Variables per tree ('all' or int).
            max_depth: Maximum tree depth.
            min_samples_leaf: Minimum samples in each leaf.
            task: 'regression' or 'classification'.
            n_trees: Number of trees to fit.
            random_state: Random state for reproducibility.
            drop_original: Whether to drop original columns.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.dt_pred_features import StepDtPredFeatures

        return self.add_step(
            StepDtPredFeatures(
                outcome=outcome,
                columns=columns,
                variables_per_tree=variables_per_tree,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                task=task,
                n_trees=n_trees,
                random_state=random_state,
                drop_original=drop_original,
                skip=skip,
                id=id,
            )
        )
