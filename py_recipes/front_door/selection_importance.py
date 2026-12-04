"""Recipe.step_* front door: selection importance.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsSelectionImportance:
    """``Recipe.step_*`` methods."""

    def step_select_shap(
        self,
        outcome: str,
        model: Any,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        shap_samples: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Filter features using SHAP (SHapley Additive exPlanations) values.

        Uses SHAP values to measure feature importance. Works with tree-based
        models (fast TreeExplainer) and other models (slower KernelExplainer).

        IMPORTANT: By default, uses time series CV (cv_type='timeseries') to
        prevent temporal data leakage. SHAP values are computed on CV test sets
        and averaged across folds.

        Args:
            outcome: Outcome column name
            model: Scikit-learn compatible model (will be cloned and fitted)
            threshold: Minimum absolute SHAP value to keep feature
            top_n: Keep top N features by mean absolute SHAP value
            top_p: Keep top proportion of features (0-1)
            cv_folds: Number of CV folds (default 5)
            cv_type: Type of CV - 'timeseries' (default), 'blocked', or 'kfold'
            cv_gap: Gap between train/test for 'blocked' cv_type
            cv_initial: Initial training-window size in rows (time_series_cv-style).
                When set (with cv_assess/cv_slice_limit/cv_skip), the internal CV
                uses an expanding/rolling window instead of a plain TimeSeriesSplit.
            cv_assess: Assessment (test) window size in rows.
            cv_skip: Extra rows advanced between folds (stride = assess + skip).
            cv_slice_limit: Maximum number of CV folds (slices).
            cv_window: 'expanding' (cumulative, default) or 'rolling' (fixed window).
            shap_samples: Number of samples for KernelExplainer (None = all)
            random_state: Random seed for sampling

        Returns:
            Self for method chaining

        Examples:
            >>> from sklearn.ensemble import RandomForestRegressor
            >>> rf = RandomForestRegressor(n_estimators=100, random_state=42)
            >>> rec = recipe(data, "price ~ .").step_select_shap(
            ...     outcome='price', model=rf, top_n=10
            ... )
            >>> # Use blocked CV with gap
            >>> rec = recipe(data, "price ~ .").step_select_shap(
            ...     outcome='price', model=rf, top_n=10,
            ...     cv_type='blocked', cv_gap=5
            ... )

        Notes:
            Requires shap package: pip install shap
        """
        from py_recipes.steps.filter_supervised import StepSelectShap

        return self.add_step(
            StepSelectShap(
                outcome=outcome,
                model=model,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                cv_folds=cv_folds,
                cv_type=cv_type,
                cv_gap=cv_gap,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                shap_samples=shap_samples,
                random_state=random_state,
            )
        )

    def step_select_permutation(
        self,
        outcome: str,
        model: Any,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        n_repeats: int = 10,
        scoring: Optional[Union[str, Callable]] = None,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        random_state: Optional[int] = None,
        n_jobs: int = -1,
    ) -> "Recipe":
        """
        Filter features using permutation importance with time series CV.

        Measures feature importance by shuffling each feature and measuring
        the resulting decrease in model performance. Model-agnostic.

        IMPORTANT: By default uses time series cross-validation (cv_type='timeseries')
        to prevent temporal data leakage. The model is trained on each CV fold's
        training data and permutation importance is computed on the test data.

        Args:
            outcome: Outcome column name
            model: scikit-learn compatible model (will be cloned and fitted per fold)
            threshold: Minimum permutation importance to keep feature
            top_n: Keep top N features by permutation importance
            top_p: Keep top proportion of features (0-1)
            n_repeats: Number of times to permute each feature (default: 10)
            scoring: Scoring metric (e.g., 'r2', 'neg_mean_squared_error', 'accuracy')
            cv_folds: Number of cross-validation folds (default: 5)
            cv_type: Type of CV - 'timeseries' (default), 'blocked', or 'kfold'
            cv_gap: Gap between train/test sets for 'blocked' cv_type (default: 0)
            cv_initial: Initial training-window size in rows (time_series_cv-style).
            cv_assess: Assessment (test) window size in rows.
            cv_skip: Extra rows advanced between folds (stride = assess + skip).
            cv_slice_limit: Maximum number of CV folds (slices).
            cv_window: 'expanding' (cumulative, default) or 'rolling' (fixed window).
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs (-1 = all cores)

        Returns:
            Self for method chaining

        Examples:
            >>> from sklearn.ensemble import RandomForestRegressor
            >>> rf = RandomForestRegressor(n_estimators=100, random_state=42)
            >>> # Default: uses time series CV to prevent data leakage
            >>> rec = recipe(data, "price ~ .").step_select_permutation(
            ...     outcome='price', model=rf, top_n=15, n_repeats=10
            ... )
            >>> # Use blocked CV with gap
            >>> rec = recipe(data, "price ~ .").step_select_permutation(
            ...     outcome='price', model=rf, top_n=15,
            ...     cv_type='blocked', cv_gap=5
            ... )

        Notes:
            Computationally expensive (cv_folds × n_repeats × n_features evaluations).
            Parallel execution recommended for large datasets.
        """
        from py_recipes.steps.filter_supervised import StepSelectPermutation

        return self.add_step(
            StepSelectPermutation(
                outcome=outcome,
                model=model,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                n_repeats=n_repeats,
                scoring=scoring,
                cv_folds=cv_folds,
                cv_type=cv_type,
                cv_gap=cv_gap,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                random_state=random_state,
                n_jobs=n_jobs,
            )
        )

    def step_select_genetic_algorithm(
        self,
        outcome: str,
        model: Any,
        columns: Optional[Union[List[str], Callable]] = None,
        metric: str = "rmse",
        maximize: bool = False,
        top_n: Optional[int] = None,
        constraints: Optional[Dict[str, Dict[str, Any]]] = None,
        mandatory_features: Optional[List[str]] = None,
        forbidden_features: Optional[List[str]] = None,
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        use_nsga2: bool = False,
        nsga2_objectives: Optional[List[str]] = None,
        random_state: Optional[int] = None,
        verbose: bool = False,
        **kwargs,
    ) -> "Recipe":
        """
        Select features using genetic algorithm optimization.

        Uses a genetic algorithm to find an optimal subset of features that
        maximizes model performance. Supports multi-objective optimization
        via NSGA-II for balancing performance, sparsity, and cost.

        Args:
            outcome: Outcome column name
            model: Parsnip model specification for fitness evaluation (a bare sklearn
                estimator raises TypeError)
            columns: Columns to consider (None = all numeric predictors). Only the
                numeric, non-outcome resolved columns are GA candidates / model inputs;
                datetime and other non-candidate columns pass through bake unchanged.
            metric: Metric to optimize ('rmse', 'mae', 'r_squared', etc.)
            maximize: Whether to maximize metric (True for R²) or minimize (False for RMSE)
            top_n: Number of features to select (None = GA determines)
            constraints: Statistical constraints dict (p_value, vif, coef_stability, etc.)
            mandatory_features: Features that must be included
            forbidden_features: Features that must not be included
            population_size: GA population size (default: 50)
            generations: Maximum number of generations (default: 100)
            mutation_rate: Mutation probability (default: 0.1)
            crossover_rate: Crossover probability (default: 0.8)
            cv_folds: Cross-validation folds for fitness evaluation (default: 5)
            use_nsga2: Use multi-objective NSGA-II algorithm (default: False)
            nsga2_objectives: Objectives for NSGA-II (['performance', 'sparsity', 'cost'])
            random_state: Random seed for reproducibility
            verbose: Print GA progress (default: False)
            **kwargs: Additional parameters (elitism, tournament_size, n_jobs, etc.)

        Returns:
            Self for method chaining

        Examples:
            >>> from py_recipes import recipe
            >>> from py_parsnip import linear_reg
            >>>
            >>> # Basic usage: Select top 10 features optimizing RMSE
            >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
            ...     outcome='y',
            ...     model=linear_reg(),
            ...     metric='rmse',
            ...     top_n=10,
            ...     generations=50
            ... )
            >>>
            >>> # With statistical constraints
            >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
            ...     outcome='y',
            ...     model=linear_reg(),
            ...     metric='rmse',
            ...     top_n=15,
            ...     constraints={
            ...         'p_value': {'max': 0.05, 'method': 'bonferroni'},
            ...         'vif': {'max': 5.0}
            ...     },
            ...     cv_folds=5,
            ...     verbose=True
            ... )
            >>>
            >>> # Multi-objective optimization with NSGA-II
            >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
            ...     outcome='y',
            ...     model=linear_reg(),
            ...     use_nsga2=True,
            ...     nsga2_objectives=['performance', 'sparsity'],
            ...     generations=100
            ... )

        Notes:
            - Computationally expensive; uses CV for each chromosome evaluation
            - Supports parallel execution via n_jobs parameter
            - For large feature sets, consider using warm_start='importance'
            - NSGA-II finds Pareto-optimal trade-offs between objectives
        """
        from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

        # Set defaults for optional parameters
        if constraints is None:
            constraints = {}
        if mandatory_features is None:
            mandatory_features = []
        if forbidden_features is None:
            forbidden_features = []
        if nsga2_objectives is None:
            nsga2_objectives = ["performance", "sparsity"]

        return self.add_step(
            StepSelectGeneticAlgorithm(
                outcome=outcome,
                model=model,
                columns=columns,
                metric=metric,
                maximize=maximize,
                top_n=top_n,
                constraints=constraints,
                mandatory_features=mandatory_features,
                forbidden_features=forbidden_features,
                population_size=population_size,
                generations=generations,
                mutation_rate=mutation_rate,
                crossover_rate=crossover_rate,
                cv_folds=cv_folds,
                cv_type=cv_type,
                cv_gap=cv_gap,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                use_nsga2=use_nsga2,
                nsga2_objectives=nsga2_objectives,
                random_state=random_state,
                verbose=verbose,
                **kwargs,
            )
        )

    def step_vip(
        self,
        outcome: str,
        threshold: float = 1.0,
        num_comp: int = 2,
        top_n: Optional[int] = None,
    ) -> "Recipe":
        """
        Variable Importance in Projection (VIP) feature selection.

        Calculates VIP scores from a PLS model and selects features based on
        ``threshold`` OR keeps the ``top_n`` highest-scoring variables (new in
        v0.9.8 — the latter path overrides ``threshold`` when set).

        Args:
            outcome: Name of outcome column (required for supervised selection)
            threshold: VIP threshold for feature selection (default 1.0).
                Variables with VIP > threshold are kept. Ignored when ``top_n``
                is supplied.
            num_comp: Number of PLS components to use (default 2)
            top_n: If set, keep the ``top_n`` variables by VIP score.

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_vip(outcome='y', threshold=1.0, num_comp=2)
            >>> rec = rec.step_vip(outcome='y', top_n=5)
        """
        from py_recipes.steps.feature_selection_advanced import StepVip

        return self.add_step(
            StepVip(
                threshold=threshold,
                num_comp=num_comp,
                outcome=outcome,
                top_n=top_n,
            )
        )

    def step_boruta(
        self,
        outcome: str,
        max_iter: int = 100,
        random_state: Optional[int] = None,
        perc: int = 100,
        alpha: float = 0.05,
        n_estimators: Any = "auto",
    ) -> "Recipe":
        """
        Boruta all-relevant feature selection.

        Uses Boruta algorithm to identify all features that are statistically relevant
        to the outcome. Creates shadow features and compares real feature importance
        to maximum shadow importance.

        Args:
            outcome: Name of outcome column (required)
            max_iter: Maximum number of iterations (default 100)
            random_state: Random seed for reproducibility (default None)
            perc: Percentile of shadow feature importance to compare against (default 100)
            alpha: P-value threshold for feature importance test (default 0.05)
            n_estimators: Number of trees in the internal RandomForest.
                Accepts int (e.g. 100) or ``"auto"``. Default ``"auto"``
                defers to BorutaPy's adaptive count; the sklearn fallback
                path coerces ``"auto"`` to 100. New in v0.9.8.

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_boruta(outcome='y', max_iter=100)
            >>> rec = rec.step_boruta(outcome='y', n_estimators=200)
        """
        from py_recipes.steps.feature_selection_advanced import StepBoruta

        return self.add_step(
            StepBoruta(
                outcome=outcome,
                max_iter=max_iter,
                random_state=random_state,
                perc=perc,
                alpha=alpha,
                n_estimators=n_estimators,
            )
        )

    def step_rfe(
        self,
        outcome: str,
        n_features: Optional[int] = None,
        step: int = 1,
        estimator: Optional[Any] = None,
    ) -> "Recipe":
        """
        Recursive Feature Elimination (RFE) feature selection.

        Recursively removes features and builds models to find the optimal subset.
        Uses model coefficients or feature importances to rank features.

        Args:
            outcome: Name of outcome column (required)
            n_features: Number of features to select (default None = select half)
            step: Number of features to remove at each iteration (default 1)
            estimator: Sklearn estimator to use (default None = LogisticRegression/LinearRegression)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_rfe(outcome='y', n_features=10)
        """
        from py_recipes.steps.feature_selection_advanced import StepRfe

        return self.add_step(
            StepRfe(outcome=outcome, n_features=n_features, step=step, estimator=estimator)
        )

    def step_select_psi(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        threshold: float = 0.25,
        bins: int = 10,
        strategy: str = "equal_frequency",
    ) -> "Recipe":
        """
        Remove features with high Population Stability Index (PSI).

        Uses feature-engine's DropHighPSIFeatures to identify and remove features
        with high PSI, indicating distribution shifts between training and test data.

        Args:
            columns: Column selector (None = all numeric)
            threshold: PSI threshold (>0.25 = significant change)
            bins: Number of bins for discretization
            strategy: 'equal_frequency' or 'equal_width'

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_select_psi(threshold=0.25, bins=10)
        """
        from py_recipes.steps.feature_engine_steps import StepSelectPsi

        return self.add_step(
            StepSelectPsi(columns=columns, threshold=threshold, bins=bins, strategy=strategy)
        )

    def step_pvalue(
        self,
        outcome: str,
        threshold: float = 0.05,
        model_type: Literal["auto", "linear", "logistic"] = "auto",
        fdr_method: Optional[str] = "by",
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features based on p-values from statistical models.

        Fits a linear or logistic regression model and selects features with
        p-values below the threshold.

        Args:
            outcome: Name of outcome variable
            threshold: P-value threshold (default 0.05)
            model_type: 'auto', 'linear', or 'logistic'
            fdr_method: Multiple-testing correction — 'by' (Benjamini-Yekutieli,
                default, controls FDR under arbitrary dependence) or 'bh'
                (Benjamini-Hochberg, only valid under PRDS). Pass ``None`` to
                disable FDR correction entirely.
            columns: Which columns to test
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_pvalue(outcome='target', threshold=0.05)
            >>> rec = recipe().step_pvalue(outcome='species', model_type='logistic')
            >>> rec = recipe().step_pvalue(outcome='target', fdr_method='by')
        """
        if fdr_method == "bh":
            warnings.warn(
                "fdr_method='bh' is deprecated under correlated predictors; use 'by'",
                DeprecationWarning,
                stacklevel=2,
            )
        from py_recipes.steps.advanced_selection import StepPvalue

        return self.add_step(
            StepPvalue(
                outcome=outcome,
                threshold=threshold,
                model_type=model_type,
                fdr_method=fdr_method,
                columns=columns,
                skip=skip,
                id=id,
            )
        )
