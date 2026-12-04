"""Recipe.step_* front door: selection advanced.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsSelectionAdvanced:
    """``Recipe.step_*`` methods."""

    def step_select_sgl(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        groups: Union[None, List[int], dict] = None,
        alpha: float = 0.05,
        l1_ratio: float = 0.5,
        penalization: str = "sgl",
        model_type: str = "lm",
        max_iter: int = 500,
        role: str = "predictor",
    ) -> "Recipe":
        """
        Sparse Group LASSO feature selection.

        Selects features using a penalty that combines group-level sparsity
        (Group LASSO) and individual-level sparsity (LASSO). Entire groups of
        features can be zeroed out, and within surviving groups individual
        features may also be zeroed out.

        Requires the ``asgl`` package: ``pip install asgl``.

        Args:
            outcome: Outcome variable name (required).
            columns: Columns to consider. Default: all numeric predictors.
            groups: Group assignment.  One of:
                - ``None`` (default): auto-detect from column name patterns
                  (``_lag_``, ``__``, repeated ``_`` prefix).
                - ``list``: ``groups[i]`` = integer group ID for column *i*.
                - ``dict``: ``{col_name: group_id}`` explicit mapping.
            alpha: Regularization strength (default 0.05).  Larger = more
                sparsity.
            l1_ratio: Balance between individual and group sparsity
                (default 0.5).  0 = pure Group LASSO, 1 = pure LASSO.
            penalization: One of ``"sgl"`` (default), ``"gl"``, ``"lasso"``.
            model_type: ``"lm"`` (default) or ``"logit"``.
            max_iter: Kept for API consistency (default 500).
            role: Column role label (default ``"predictor"``).

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_select_sgl(outcome='target', alpha=0.05)
        """
        from py_recipes.steps.sparse_group_lasso import StepSelectSGL

        return self.add_step(
            StepSelectSGL(
                outcome=outcome,
                columns=columns,
                groups=groups,
                alpha=alpha,
                l1_ratio=l1_ratio,
                penalization=penalization,
                model_type=model_type,
                max_iter=max_iter,
                role=role,
            )
        )

    def step_mrmr(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        n_features: Union[int, float] = 10,
        relevance_method: str = "f_regression",
        redundancy_method: str = "correlation",
        scheme: str = "MID",
        ts_mode: bool = False,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Minimum Redundancy Maximum Relevance feature selection.

        Args:
            outcome: Outcome variable name.
            columns: Candidate columns. Default: all numeric predictors.
            n_features: Number of features to select (int or float fraction).
            relevance_method: 'f_regression', 'mutual_info', or 'correlation'.
            redundancy_method: 'correlation' or 'mutual_info'.
            scheme: MRMR scheme: 'MID' or 'MIQ'.
            ts_mode: When True, uses PACF-based (first-differenced cross-correlation)
                relevance scoring to remove unit-root autocorrelation from relevance
                estimates.  Redundancy scoring is unchanged.  Default False.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.mrmr import StepMRMR

        return self.add_step(
            StepMRMR(
                outcome=outcome,
                columns=columns,
                n_features=n_features,
                relevance_method=relevance_method,
                redundancy_method=redundancy_method,
                scheme=scheme,
                ts_mode=ts_mode,
                skip=skip,
                id=id,
            )
        )

    def step_select_powershap(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        model: Optional[Any] = None,
        iterations: int = 10,
        power_alpha: float = 0.01,
        role: str = "predictor",
    ) -> "Recipe":
        """PowerSHAP feature selection using bootstrap SHAP hypothesis testing.

        Identifies features whose SHAP values are statistically significantly
        greater than a random noise baseline over multiple bootstrap iterations.

        Args:
            outcome: Name of outcome column (required).
            columns: Candidate columns. Default: all numeric predictors.
            model: sklearn-compatible estimator. If None, auto-selected based
                on task type (tries LightGBM first, then RandomForest).
            iterations: Number of bootstrap iterations (default 10).
            power_alpha: Significance level for hypothesis test (default 0.01).
            role: Role label for this step (default 'predictor').

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_select_powershap(outcome='y', iterations=10)
        """
        from py_recipes.steps.powershap_selection import StepSelectPowershap

        return self.add_step(
            StepSelectPowershap(
                outcome=outcome,
                columns=columns,
                model=model,
                iterations=iterations,
                power_alpha=power_alpha,
                role=role,
            )
        )

    def step_select_shaprfecv(
        self,
        outcome: str,
        columns: Union[None, str, List[str], Callable] = None,
        model: Optional[Any] = None,
        step: Union[float, int] = 0.2,
        cv: int = 5,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        scoring: Optional[str] = None,
        n_jobs: int = 1,
        n_features_to_select: Optional[int] = None,
        role: str = "predictor",
    ) -> "Recipe":
        """
        SHAP-based Recursive Feature Elimination with Cross-Validation.

        Uses probatus ShapRFECV to iteratively eliminate the lowest-importance
        features based on SHAP values computed via cross-validation. Requires
        ``pip install probatus``.

        Args:
            outcome: Name of outcome column (required).
            columns: Candidate columns. Default: all numeric predictors.
            model: sklearn-compatible estimator. If None, auto-selected based
                on task type (tries LightGBM first with n_estimators=50, then
                RandomForest with n_estimators=50).
            step: Fraction (float in (0,1)) or number (int >= 1) of features
                to remove per iteration. Default 0.2.
            cv: Number of cross-validation folds (default 5).
            scoring: Scoring metric. If None, auto-selected: "r2" for
                regression, "accuracy" for classification.
            n_jobs: Number of parallel jobs for CV (default 1).
            n_features_to_select: Number of features in final set. If None,
                uses "best" automatic selection (highest CV score).
            role: Role label for this step (default 'predictor').

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe()
            >>> rec = rec.step_select_shaprfecv(outcome='y', cv=3, step=0.5)
        """
        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV

        return self.add_step(
            StepSelectShapRFECV(
                outcome=outcome,
                columns=columns,
                model=model,
                step=step,
                cv=cv,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                scoring=scoring,
                n_jobs=n_jobs,
                n_features_to_select=n_features_to_select,
                role=role,
            )
        )

    def step_select_fold_aware_importance(
        self,
        outcome: str,
        method: str = "permutation",
        guard: str = "inner_cv",
        n_splits: int = 3,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        holdout_frac: float = 0.2,
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        estimator: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Leakage-safe feature selection using fold-aware importance computation.

        Unlike ``step_select_shap`` and ``step_select_permutation``, this step
        always computes importances on data the fitted estimator has **not** seen
        during fitting.  Safe to use inside tuning loops and backtests.

        Args:
            outcome: Name of outcome column.
            method: Importance method — ``'permutation'`` (default), ``'shap'``,
                or ``'f_regression'``.
            guard: Leakage guard — ``'inner_cv'`` (default) uses
                ``TimeSeriesSplit``; ``'holdout'`` reserves the last
                ``holdout_frac`` rows temporally.
            n_splits: Number of inner CV splits for ``guard='inner_cv'``
                (default 3).
            holdout_frac: Fraction of rows reserved as holdout for
                ``guard='holdout'`` (default 0.2).  Holdout is always the
                **last** rows — never a random subsample.
            threshold: Minimum importance score to retain a feature (default
                0.0). Ignored when ``n_features_to_select`` is set.
            n_features_to_select: If set, keep exactly this many top features
                (takes priority over ``threshold``).
            estimator: sklearn-compatible estimator. Defaults to
                ``RandomForestRegressor(n_estimators=50, random_state=42)``.
                Ignored when ``method='f_regression'``.
            random_state: Random seed for reproducibility.

        Returns:
            Self for method chaining.

        Examples:
            >>> rec = recipe(data, "y ~ .").step_select_fold_aware_importance(
            ...     outcome='y', method='f_regression', guard='inner_cv'
            ... )
            >>> rec = recipe(data, "y ~ .").step_select_fold_aware_importance(
            ...     outcome='y', method='permutation', guard='holdout',
            ...     holdout_frac=0.2, n_features_to_select=5
            ... )
        """
        from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

        return self.add_step(
            StepSelectFoldAwareImportance(
                outcome=outcome,
                method=method,
                guard=guard,
                n_splits=n_splits,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                holdout_frac=holdout_frac,
                threshold=threshold,
                n_features_to_select=n_features_to_select,
                estimator=estimator,
                random_state=random_state,
            )
        )

    def step_select_ts_cv(
        self,
        outcome: str,
        cv: Any,
        importance_method: str = "permutation",
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        estimator: Optional[Any] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Feature selection aligned to an external time-series CV object.

        Computes feature importances fold-by-fold using ``cv``'s split
        structure, averages across folds, and selects features above
        ``threshold`` (or top-N when ``n_features_to_select`` is set).

        This prevents point-in-time leakage: importances are computed only on
        correctly time-bounded train/test pairs rather than on a fixed split
        that may span future data relative to some outer fold boundary.

        Args:
            outcome: Name of outcome column (required).
            cv: Any sklearn-compatible splitter exposing ``.split(X, y)`` **or**
                a py_rsample ``TimeSeriesCV`` / py_backtest ``VintageCV`` object
                (iterable of RSplit / VintageRSplit).
            importance_method: One of ``"permutation"`` (default),
                ``"f_regression"``, or ``"shap"``.
            threshold: Keep features with mean fold importance > threshold
                (default 0.0).  Overridden when ``n_features_to_select`` is set.
            n_features_to_select: Keep this many top features (overrides
                ``threshold`` when set).
            estimator: sklearn estimator for permutation / SHAP methods.
                Defaults to ``RandomForestRegressor(n_estimators=50)``.
            columns: Candidate columns.  Defaults to all numeric predictors.
            skip: If True, bake is a no-op.
            id: Optional step identifier.
            random_state: Random seed passed to estimator and permutation
                importance.

        Returns:
            Self for method chaining.

        Examples:
            >>> from py_rsample import time_series_cv
            >>> cv = time_series_cv(data=df, date_column="date",
            ...                     initial=50, assess=10)
            >>> rec = recipe("y ~ .").step_select_ts_cv(
            ...     outcome="y", cv=cv,
            ...     importance_method="f_regression",
            ...     n_features_to_select=5,
            ... )
        """
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        return self.add_step(
            StepSelectTsCv(
                outcome=outcome,
                cv=cv,
                importance_method=importance_method,
                threshold=threshold,
                n_features_to_select=n_features_to_select,
                estimator=estimator,
                columns=columns,
                skip=skip,
                id=id,
                random_state=random_state,
            )
        )

    def step_select_block_permutation(
        self,
        outcome: str,
        feature_groups: Union[Dict[str, List[str]], str, None] = None,
        block_size: Union[int, str] = "auto",
        n_repeats: int = 30,
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        fdr_method: Optional[str] = "by",
        alpha: float = 0.10,
        estimator: Optional[Any] = None,
        scoring: str = "neg_mean_squared_error",
        cv_splitter: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Select features using block permutation importance (time-series aware).

        Supports two corrections over basic permutation importance:

        **Grouped PFI (joint-shuffle invariant)**: pass ``feature_groups`` as a
        ``dict[str, list[str]]`` mapping group names to lists of feature columns,
        or ``'auto'`` to auto-cluster correlated features.  All columns in a
        group are permuted with the *same* row-index vector per repeat.  ``None``
        (default) treats each feature as its own singleton group.

        **Stationary bootstrap (Politis-White auto block length)**:
        ``block_size="auto"`` (default) uses ``arch.bootstrap.optimal_block_length``
        for automatic block-length selection, taking the column-wise maximum for
        grouped features.

        Args:
            outcome:               Name of the outcome (target) column.
            feature_groups:        ``dict[str, list[str]]``, ``'auto'``, or ``None``.
            block_size:            ``"auto"`` (default) or integer rows per block.
            n_repeats:             Permutation repeats per (group, fold) (default 30).
            threshold:             Keep group when mean importance > threshold.
            n_features_to_select:  Keep exactly this many top groups.
            fdr_method:            Multiple-testing correction applied to per-group
                                   importance p-values — ``'by'`` (Benjamini-Yekutieli,
                                   default) or ``'bh'`` (Benjamini-Hochberg). Pass
                                   ``None`` to disable FDR correction.
            alpha:                 FDR significance level (default 0.10).
            estimator:             sklearn-compatible estimator.
            scoring:               Scoring metric string (default
                                   ``'neg_mean_squared_error'``).
            cv_splitter:           Optional time-series cross-validator for
                                   per-fold stability diagnostics.
            random_state:          Random seed for reproducibility.

        Examples:
            >>> rec = recipe(data, "y ~ .").step_select_block_permutation(
            ...     outcome='y', block_size="auto", n_repeats=30
            ... )
            >>> # Grouped PFI
            >>> rec = recipe(data, "y ~ .").step_select_block_permutation(
            ...     outcome='y',
            ...     feature_groups={"momentum": ["mom_1m", "mom_3m", "mom_6m"]},
            ...     block_size="auto", n_repeats=30,
            ... )
            >>> # Auto-cluster with FDR
            >>> rec = recipe(data, "y ~ .").step_select_block_permutation(
            ...     outcome='y', feature_groups='auto', fdr_method='by', alpha=0.10,
            ... )
        """
        from py_recipes.steps.block_permutation import StepSelectBlockPermutation

        return self.add_step(
            StepSelectBlockPermutation(
                outcome=outcome,
                feature_groups=feature_groups,
                block_size=block_size,
                n_repeats=n_repeats,
                threshold=threshold,
                n_features_to_select=n_features_to_select,
                fdr_method=fdr_method,
                alpha=alpha,
                estimator=estimator,
                scoring=scoring,
                cv_splitter=cv_splitter,
                random_state=random_state,
            )
        )

    def step_select_purged_background_shap(
        self,
        outcome: str,
        n_background: int = 256,
        embargo_rows: int = 0,
        background_mode: str = "expanding",
        rolling_window: int = 500,
        feature_perturbation: str = "interventional",
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        estimator: Optional[Any] = None,
        cv_splitter: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Select features using SHAP with a per-fold purged background dataset.

        Enforces the purged-background invariant (Ch. 5 §5.8): the SHAP
        background set B is drawn exclusively from the *purged training fold*
        and the explainer is rebuilt per fold.

        Args:
            outcome:               Name of the outcome (target) column.
            n_background:          Background sample size (default 256).
            embargo_rows:          Rows to drop from the end of the training fold
                                   before sampling the background, matching the
                                   CV embargo setting (default 0).
            background_mode:       ``"expanding"`` (default) or ``"rolling"``.
            rolling_window:        Background pool size when
                                   ``background_mode="rolling"`` (default 500).
            feature_perturbation:  ``"interventional"`` (default) or
                                   ``"tree_path_dependent"``.
            threshold:             Minimum mean-|SHAP| to retain a feature.
            n_features_to_select:  Keep exactly this many top features.
            estimator:             sklearn-compatible tree estimator.
            cv_splitter:           Optional time-series cross-validator for
                                   per-fold stability diagnostics.
            random_state:          Random seed.

        Examples:
            >>> rec = recipe(data, "y ~ .").step_select_purged_background_shap(
            ...     outcome='y', n_background=256, embargo_rows=5,
            ...     n_features_to_select=10, random_state=0
            ... )
        """
        from py_recipes.steps.purged_background_shap import StepSelectPurgedBackgroundSHAP

        return self.add_step(
            StepSelectPurgedBackgroundSHAP(
                outcome=outcome,
                n_background=n_background,
                embargo_rows=embargo_rows,
                background_mode=background_mode,
                rolling_window=rolling_window,
                feature_perturbation=feature_perturbation,
                threshold=threshold,
                n_features_to_select=n_features_to_select,
                estimator=estimator,
                cv_splitter=cv_splitter,
                random_state=random_state,
            )
        )

    def step_select_sage(
        self,
        outcome: str,
        estimator: Optional[Any] = None,
        loss: str = "mse",
        n_background: int = 256,
        embargo_rows: int = 0,
        threshold: float = 0.0,
        top_n: Optional[int] = None,
        feature_groups: Optional[Dict] = None,
        n_permutations: int = 512,
        random_state: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using SAGE (Shapley Additive Global importancE).

        SAGE measures each feature's contribution to the model's total loss
        reduction as Shapley values, computed using a purged-background
        MarginalImputer.  Unlike mean-|SHAP|, SAGE is zero for features that
        carry no global predictive value (e.g. regime-flipping noise), and
        its values sum to the total loss reduction (efficiency axiom).

        Requires: ``pip install sage-importance``

        Args:
            outcome:         Name of the outcome (target) column.
            estimator:       sklearn-compatible model (required).
            loss:            Loss function — ``'mse'``, ``'cross_entropy'``,
                             or ``'accuracy'`` (default ``'mse'``).
            n_background:    Background sample size for the MarginalImputer
                             (default 256).
            embargo_rows:    Rows to drop from the end of the training fold
                             before sampling the background (default 0).
            threshold:       Minimum SAGE value to retain a feature; overridden
                             by ``top_n`` (default 0.0).
            top_n:           Keep top N features by SAGE value (default
                             ``None``).
            feature_groups:  Optional ``{group_name: [col1, col2, ...]}``
                             mapping for group-level SAGE (values are summed
                             within each group).
            n_permutations:  Convergence budget for the PermutationEstimator
                             (default 512).
            random_state:    Random seed.
            skip:            Skip this step (default ``False``).
            id:              Unique identifier for this step.

        Returns:
            Recipe with step added.

        Examples:
            >>> from sklearn.ensemble import RandomForestRegressor
            >>> rec = recipe(data, "y ~ .").step_select_sage(
            ...     outcome='y',
            ...     estimator=RandomForestRegressor(n_estimators=100, random_state=0),
            ...     top_n=10,
            ...     n_permutations=256,
            ...     random_state=0,
            ... )
        """
        from py_recipes.steps.sage_selection import StepSelectSAGE

        return self.add_step(
            StepSelectSAGE(
                outcome=outcome,
                estimator=estimator,
                loss=loss,
                n_background=n_background,
                embargo_rows=embargo_rows,
                threshold=threshold,
                top_n=top_n,
                feature_groups=feature_groups,
                n_permutations=n_permutations,
                random_state=random_state,
                skip=skip,
                id=id,
            )
        )
