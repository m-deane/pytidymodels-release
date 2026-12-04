"""Recipe.step_* front door: selection panel.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsSelectionPanel:
    """``Recipe.step_*`` methods."""

    def step_select_aggregator(
        self,
        outcome: str,
        steps: Optional[List[Any]] = None,
        aggregation: Literal["voting", "intersection", "union", "weighted"] = "voting",
        min_votes: Optional[int] = None,
        weights: Optional[List[float]] = None,
        weighted_threshold: float = 0.5,
        top_n: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Aggregate results from multiple already-prepared selection steps.

        Meta-step that combines the ``_selected_features`` from a list of
        pre-prepared selection steps using a chosen consensus strategy.

        Args:
            outcome: Name of the outcome variable (always retained in output).
            steps: List of already-prepared selection steps; each must expose
                a ``_selected_features`` attribute.
            aggregation: How to combine selections — 'voting' (features in at
                least ``min_votes`` steps), 'intersection' (in all steps),
                'union' (in any step), or 'weighted' (weighted vote proportion).
            min_votes: For 'voting', minimum number of steps that must select a
                feature. Defaults to ceil(n_steps / 2).
            weights: For 'weighted', a weight per step (defaults to equal).
            weighted_threshold: For 'weighted', minimum weighted vote proportion.
            top_n: If set, keep only the top N features after aggregation.
            skip: Skip this step.
            id: Unique identifier for this step.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectAggregator

        return self.add_step(
            StepSelectAggregator(
                outcome=outcome,
                steps=steps if steps is not None else [],
                aggregation=aggregation,
                min_votes=min_votes,
                weights=weights,
                weighted_threshold=weighted_threshold,
                top_n=top_n,
                skip=skip,
                id=id,
            )
        )

    def step_select_consensus_boruta(
        self,
        outcome: str,
        n_runs: int = 10,
        consensus_threshold: float = 0.8,
        max_iter: int = 100,
        perc: int = 100,
        alpha: float = 0.05,
        sample_fraction: float = 0.8,
        random_state: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        n_jobs: int = 1,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Multi-run Boruta with bootstrap aggregation for robust feature selection.

        Runs the Boruta all-relevant selection algorithm on multiple bootstrap
        samples and keeps features confirmed in at least ``consensus_threshold``
        of the runs. Falls back to a random-forest shadow-feature implementation
        when the optional ``boruta`` package is not installed.

        Args:
            outcome: Name of the outcome variable (required; supervised step).
            n_runs: Number of Boruta runs on different bootstrap samples.
            consensus_threshold: Proportion of runs (0-1) in which a feature must
                be selected to be confirmed.
            max_iter: Maximum iterations per Boruta run.
            perc: Percentile of shadow feature importance (typically 100).
            alpha: Significance level for the Boruta decision.
            sample_fraction: Fraction of data used in each bootstrap sample.
            random_state: Random seed for reproducibility.
            columns: Columns to consider. If None, uses all numeric columns
                excluding the outcome.
            n_jobs: Number of parallel jobs for the underlying forests
                (-1 for all cores).
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectConsensusBoruta

        return self.add_step(
            StepSelectConsensusBoruta(
                outcome=outcome,
                n_runs=n_runs,
                consensus_threshold=consensus_threshold,
                max_iter=max_iter,
                perc=perc,
                alpha=alpha,
                sample_fraction=sample_fraction,
                random_state=random_state,
                columns=columns,
                n_jobs=n_jobs,
                skip=skip,
                id=id,
            )
        )

    def step_select_ensemble(
        self,
        outcome: str,
        methods: Optional[List[str]] = None,
        aggregation: str = "voting",
        min_votes: Optional[int] = None,
        top_n: Optional[int] = None,
        features_per_method: Union[int, float, None] = None,
        random_state: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Combine multiple feature-selection methods via voting or rank aggregation.

        Runs several selection methods (lasso, ridge, elastic_net, rf_importance,
        mutual_info, correlation, anova, variance) and aggregates their results for
        more robust feature selection than any single method.

        Args:
            outcome: Name of the outcome (target) column. Required (supervised step).
            methods: Selection methods to combine (>= 2 required). Defaults to
                ['lasso', 'rf_importance', 'mutual_info'].
            aggregation: How to combine results: 'voting', 'rank_sum', 'borda',
                'intersection', or 'union'.
            min_votes: For 'voting', minimum number of methods that must select a
                feature. Defaults to ceil(len(methods)/2) (majority).
            top_n: Keep only the top N features after aggregation.
            features_per_method: Features to take from each method; a float in (0,1)
                is treated as a proportion. None uses each method's default.
            random_state: Random seed for reproducibility.
            columns: Columns to consider. If None, uses all numeric columns
                (excluding the outcome).
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectEnsemble

        if methods is None:
            methods = ["lasso", "rf_importance", "mutual_info"]
        return self.add_step(
            StepSelectEnsemble(
                outcome=outcome,
                methods=methods,
                aggregation=aggregation,
                min_votes=min_votes,
                top_n=top_n,
                features_per_method=features_per_method,
                random_state=random_state,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_genetic_rl(
        self,
        ga_step: Optional[Any] = None,
        ga_config: Optional[Dict[str, Any]] = None,
        rl_policy_class: str = "MLPPolicy",
        rl_policy_config: Optional[Dict[str, Any]] = None,
        rl_offline_algorithm: str = "cql",
        rl_offline_train: bool = True,
        rl_offline_epochs: int = 50,
        rl_offline_batch_size: int = 32,
        rl_replay_buffer_size: int = 10_000,
        rl_cql_alpha: float = 1.0,
        rl_iql_expectile: float = 0.7,
        rl_iql_temperature: float = 3.0,
        rl_online_train: bool = False,
        rl_importance_method: str = "permutation",
        rl_importance_refresh_every: int = 1,
        rl_seed: int = 42,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """GA+RL hybrid feature selection (learned RL mutation policy over a GA).

        Wraps a StepSelectGeneticAlgorithm and replaces its uniform bit-flip
        mutation with a learned RL policy; all GA mechanics (selection,
        crossover, elitism, constraints, CV fitness) are preserved. Supply the
        underlying GA exactly one of two ways: a pre-built ``ga_step``, or a
        ``ga_config`` dict of StepSelectGeneticAlgorithm kwargs (must include the
        required ``outcome`` and ``model``). Passing both, or neither, raises.

        Args:
            ga_step: Pre-configured StepSelectGeneticAlgorithm. Mutually exclusive with ga_config.
            ga_config: Kwargs for StepSelectGeneticAlgorithm (requires ``outcome`` and ``model``). Used only when ga_step is None.
            rl_policy_class: Policy network class; only "MLPPolicy" is supported in v1.
            rl_policy_config: Kwargs forwarded to MLPPolicy (e.g. hidden_dims).
            rl_offline_algorithm: Offline trainer: "cql" (default), "iql", or "bc".
            rl_offline_train: If True, train the policy offline on the replay buffer (requires PyTorch).
            rl_offline_epochs: Offline training epochs.
            rl_offline_batch_size: Offline training batch size.
            rl_replay_buffer_size: Max transitions retained during evolution (FIFO eviction).
            rl_cql_alpha: Conservative-Q penalty weight (CQL only).
            rl_iql_expectile: IQL expectile (IQL only).
            rl_iql_temperature: IQL temperature (IQL only).
            rl_online_train: If True, re-run the GA with the trained policy (requires PyTorch).
            rl_importance_method: Static feature-importance signal: "permutation" (default), "shap", or "none".
            rl_importance_refresh_every: Reserved for future per-generation refresh; no-op in v1.
            rl_seed: Seed for the policy network's torch initialisation.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.genetic_rl_selection import StepSelectGeneticRL

        step = StepSelectGeneticRL(
            ga_step=ga_step,
            ga_config=ga_config or {},
            rl_policy_class=rl_policy_class,
            rl_policy_config=rl_policy_config or {},
            rl_offline_algorithm=rl_offline_algorithm,
            rl_offline_train=rl_offline_train,
            rl_offline_epochs=rl_offline_epochs,
            rl_offline_batch_size=rl_offline_batch_size,
            rl_replay_buffer_size=rl_replay_buffer_size,
            rl_cql_alpha=rl_cql_alpha,
            rl_iql_expectile=rl_iql_expectile,
            rl_iql_temperature=rl_iql_temperature,
            rl_online_train=rl_online_train,
            rl_importance_method=rl_importance_method,
            rl_importance_refresh_every=rl_importance_refresh_every,
            rl_seed=rl_seed,
        )
        # StepSelectGeneticRL does not accept skip/id in its constructor; set them
        # as attributes so the wrapper's public API stays consistent with other steps.
        step.skip = skip
        step.id = id
        return self.add_step(step)

    def step_select_monotonic(
        self,
        outcome: str,
        threshold: float = 0.5,
        direction: str = "any",
        top_n: Optional[int] = None,
        test_significance: bool = True,
        alpha: float = 0.05,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Select features with a monotonic relationship to the outcome.

        Uses Spearman rank correlation to measure monotonicity (robust to
        outliers and non-linear relationships), keeping features whose
        relationship to the outcome is consistently increasing or decreasing.

        Args:
            outcome: Name of the outcome variable (required).
            threshold: Minimum absolute Spearman correlation to consider
                monotonic, range [0, 1]. Higher = stricter.
            direction: Required direction of the relationship: 'any',
                'positive', or 'negative'.
            top_n: Keep the top N features by monotonicity strength
                (overrides threshold when set).
            test_significance: Also require statistical significance of the
                correlation.
            alpha: Significance level for the correlation test (used when
                test_significance is True).
            columns: Columns to test. If None, uses all numeric columns
                except the outcome.
            skip: Skip this step.
            id: Unique identifier for this step.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectMonotonic

        return self.add_step(
            StepSelectMonotonic(
                outcome=outcome,
                threshold=threshold,
                direction=direction,
                top_n=top_n,
                test_significance=test_significance,
                alpha=alpha,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_regime_aware(
        self,
        outcome: str,
        n_regimes: int = 2,
        regime_method: str = "volatility",
        selection_method: str = "rf_importance",
        top_n_per_regime: int = 10,
        aggregate: bool = True,
        min_regime_samples: int = 30,
        regime_column: Optional[str] = None,
        random_state: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Regime-switching feature selection for time series.

        Detects market/data regimes (volatility, trend, k-means, or HMM) and
        selects the features most important within each regime. Useful when
        feature relevance varies across market conditions or economic cycles.

        Args:
            outcome: Name of the outcome/target column (required; supervised step).
            n_regimes: Number of regimes to detect (must be >= 2).
            regime_method: Regime detection: 'hmm', 'kmeans', 'volatility', or 'trend'.
            selection_method: Within-regime selection: 'rf_importance', 'lasso', or 'correlation'.
            top_n_per_regime: Number of features to select per regime.
            aggregate: If True, return the union of features across regimes;
                if False, keep regime-specific (majority) selections.
            min_regime_samples: Minimum samples required per regime (must be >= 10).
            regime_column: Optional pre-existing regime column (skips detection).
            random_state: Random seed for reproducibility.
            columns: Columns to consider. If None, uses all numeric columns except the outcome.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectRegimeAware

        return self.add_step(
            StepSelectRegimeAware(
                outcome=outcome,
                n_regimes=n_regimes,
                regime_method=regime_method,
                selection_method=selection_method,
                top_n_per_regime=top_n_per_regime,
                aggregate=aggregate,
                min_regime_samples=min_regime_samples,
                regime_column=regime_column,
                random_state=random_state,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_screening(
        self,
        outcome: str,
        screening_method: str = "correlation",
        screening_top_n: int = 100,
        screening_top_p: Optional[float] = None,
        refined_method: str = "lasso",
        refined_top_n: Optional[int] = None,
        refined_threshold: Optional[float] = None,
        random_state: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        n_jobs: int = 1,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Two-stage feature selection: fast screening then refined selection.

        For p >> n problems, first applies a cheap univariate filter to screen down
        to a manageable number of features, then applies a more expensive multivariate
        method for the final selection. Supervised — requires an ``outcome`` column.

        Args:
            outcome: Name of the outcome (target) column.
            screening_method: Fast screening filter:
                'correlation', 'mutual_info', 'variance', or 'anova'.
            screening_top_n: Number of features to keep after screening.
            screening_top_p: Alternative to screening_top_n — proportion in (0, 1].
            refined_method: Refined selector: 'lasso', 'rf_importance', 'boruta', or 'rfe'.
            refined_top_n: Final number of features to select.
            refined_threshold: Alternative to refined_top_n — score threshold.
                One of refined_top_n / refined_threshold must be set.
            random_state: Random seed for reproducibility.
            columns: Columns to consider. If None, uses all numeric columns
                except the outcome.
            n_jobs: Number of parallel jobs for the refined estimator.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.ensemble_selection import StepSelectScreening

        return self.add_step(
            StepSelectScreening(
                outcome=outcome,
                screening_method=screening_method,
                screening_top_n=screening_top_n,
                screening_top_p=screening_top_p,
                refined_method=refined_method,
                refined_top_n=refined_top_n,
                refined_threshold=refined_threshold,
                random_state=random_state,
                columns=columns,
                n_jobs=n_jobs,
                skip=skip,
                id=id,
            )
        )

    def step_select_autocorr_filter(
        self,
        outcome: str,
        p: Optional[int] = None,
        threshold: float = 0.1,
        max_lag_ccf: int = 5,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
        random_state: Optional[int] = None,
    ) -> "Recipe":
        """
        Remove features whose correlation with the target is purely
        autocorrelation-confounded.

        In time series, a feature's raw correlation with the target can be
        inflated by shared autocorrelation (both series following a common
        trend or seasonal pattern).  This step:

        1. Fits AR(p) to each feature series and to the target series.
        2. Computes the cross-correlation function (CCF) of the two AR
           residual series at lags 0..``max_lag_ccf``.
        3. Keeps the feature only if ``max(|CCF|) >= threshold``.

        A feature is dropped only when there is virtually **no** residual
        cross-signal — i.e. the raw correlation was entirely driven by the
        shared autocorrelation structure already removed by AR filtering.

        Parameters
        ----------
        outcome : str
            Name of the target column.
        p : int or None
            AR lag order.  ``None`` (default) triggers AIC-based
            auto-selection over lags 1..min(12, n//4).
        threshold : float
            Minimum residual CCF to retain a feature (default 0.1).
            Deliberately low — only wholly spurious features are removed.
        max_lag_ccf : int
            Number of CCF lags to check including lag 0 (default 5).
        columns : list, str, callable, or None
            Candidate columns.  Default: all numeric predictor columns.
        skip : bool
            Skip this step during bake (default False).
        id : str or None
            Optional unique identifier for this step.
        random_state : int or None
            Reserved for API consistency; not currently used.

        Returns
        -------
        Recipe
            Self for method chaining.

        Examples
        --------
        >>> rec = recipe("y ~ .", train_df)
        >>> rec = rec.step_select_autocorr_filter(outcome="y", threshold=0.1)
        >>> prepped = rec.prep(train_df)
        >>> baked = prepped.bake(train_df)
        """
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        return self.add_step(
            StepSelectAutocorrFilter(
                outcome=outcome,
                p=p,
                threshold=threshold,
                max_lag_ccf=max_lag_ccf,
                columns=columns,
                skip=skip,
                id=id,
                random_state=random_state,
            )
        )

    def step_select_ts_stability(
        self,
        outcome: str,
        base_step,
        cv_folds: int = 5,
        initial: Union[int, str] = 100,
        assess: Union[int, str] = 20,
        skip: int = 0,
        slice_limit: Optional[int] = None,
        cumulative: bool = True,
        frequency_threshold: float = 0.6,
        pool_mode: str = "independent",
        columns: Optional[List[str]] = None,
    ) -> "Recipe":
        """
        Wrap any supervised selection step and keep only features that are
        consistently selected across rolling time-series CV folds.

        After a rolling CV sweep with ``cv_folds`` folds, features selected in
        >= ``frequency_threshold`` fraction of folds form the stable set.  The
        final ``base_step`` is re-fitted on the full training data using only
        that stable set.

        Parameters
        ----------
        outcome : str
            Name of the target column.
        base_step : object
            Any step with ``.prep(data, training=True)``, ``.bake(X)``, and
            ``._selected_features`` attributes (e.g. ``StepSelectCorr``).
        cv_folds : int
            Number of rolling CV folds (default 5).
        initial : int or str
            Minimum training rows for the first fold.  Only ``int`` supported
            in this release.
        assess : int or str
            Test-set size per fold.  Only ``int`` supported in this release.
        frequency_threshold : float
            Fraction-of-folds threshold for stability (default 0.6).
        pool_mode : str
            ``'independent'`` (default) or ``'pooled'`` (reserved).
        columns : list of str or None
            Candidate predictor columns.  ``None`` = all numeric non-outcome
            non-datetime columns.

        Returns
        -------
        Recipe
            Self for method chaining.

        Examples
        --------
        >>> from py_recipes.steps.feature_selection import StepSelectCorr
        >>> base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        >>> rec = recipe(data, "y ~ .").step_select_ts_stability(
        ...     outcome="y", base_step=base, cv_folds=3, frequency_threshold=0.5
        ... )
        """
        from py_recipes.steps.ts_stability_selection import StepSelectTsStability

        return self.add_step(
            StepSelectTsStability(
                outcome=outcome,
                base_step=base_step,
                cv_folds=cv_folds,
                initial=initial,
                assess=assess,
                skip=skip,
                slice_limit=slice_limit,
                cumulative=cumulative,
                frequency_threshold=frequency_threshold,
                pool_mode=pool_mode,
                columns=columns,
            )
        )

    def step_select_hsic_lasso(
        self,
        outcome: str,
        n_features: int = 10,
        B: int = 20,
        M: int = 3,
        kernel: str = "Gaussian",
        discrete_x: bool = False,
        columns: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Nonlinear joint relevance-redundancy feature selection via HSIC Lasso.

        Wraps ``pyHSICLasso`` to select features using the Hilbert-Schmidt
        Independence Criterion (HSIC) with group LASSO regularisation.
        Unlike Pearson correlation or F-statistic methods, HSIC captures
        nonlinear statistical dependencies without assuming any parametric
        relationship between features and the target.

        Requires the ``[hsic]`` optional extra::

            pip install pyHSICLasso

        Parameters
        ----------
        outcome : str
            Name of the target column.
        n_features : int
            Number of features to select (default 10).  Automatically capped
            at the number of available candidate columns.
        B : int
            Block size for Block HSIC Lasso (default 20).  Larger values use
            more memory but can improve accuracy on large datasets.
        M : int
            Number of permutations for approximate p-values (default 3).
            Use ``M=1`` to skip permutation testing and run faster.
        kernel : str
            Kernel for features: ``'Gaussian'`` (default) or ``'Delta'``
            (for discrete features).
        discrete_x : bool
            Convenience flag — when ``True``, uses the ``'Delta'`` kernel for
            all feature columns.
        columns : list of str or None
            Candidate columns.  Default: all numeric non-datetime predictors.
        skip : bool
            Skip this step during bake (default False).
        id : str or None
            Optional unique step identifier.

        Returns
        -------
        Recipe
            Self for method chaining.

        Examples
        --------
        >>> rec = recipe("y ~ .", train_df)
        >>> rec = rec.step_select_hsic_lasso(outcome="y", n_features=5)
        >>> prepped = rec.prep(train_df)
        >>> baked = prepped.bake(train_df)
        """
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        return self.add_step(
            StepSelectHsicLasso(
                outcome=outcome,
                n_features=n_features,
                B=B,
                M=M,
                kernel=kernel,
                discrete_x=discrete_x,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_domain_constraints(
        self,
        must_keep: Optional[List[str]] = None,
        forbidden: Optional[List[str]] = None,
        monotonic_increasing: Optional[List[str]] = None,
        monotonic_decreasing: Optional[List[str]] = None,
        on_violation: str = "remove",
        columns: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Enforce domain constraints as a final gate on the feature set."""
        from py_recipes.steps.domain_constraints import StepSelectDomainConstraints

        return self.add_step(
            StepSelectDomainConstraints(
                must_keep=must_keep or [],
                forbidden=forbidden or [],
                monotonic_increasing=monotonic_increasing or [],
                monotonic_decreasing=monotonic_decreasing or [],
                on_violation=on_violation,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_for_model(
        self,
        outcome: str,
        model_type: str,
        top_n: int = 20,
        vif_threshold: float = 5.0,
        adf_p_threshold: float = 0.05,
        columns: Optional[List[str]] = None,
        estimator: Any = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Model-type-aware automatic feature selection routing.

        Args:
            outcome: Name of the target column.
            model_type: Model type string (routes to tree / linear / timeseries
                / neural / passthrough selection strategy).
            top_n: Max features to keep on the tree and neural paths.
            vif_threshold: VIF threshold for the linear path.
            adf_p_threshold: ADF p-value threshold for the time-series path.
            columns: Explicit candidate columns (None = all numeric except outcome).
            estimator: Optional override for the tree-importance path. Accepts
                EITHER a sklearn estimator exposing ``feature_importances_``
                (used directly after ``clone``) OR a parsnip ``ModelSpec``
                (coerced to an equivalent sklearn tree/forest estimator).
                When None (default) the tree path uses
                ``RandomForestRegressor(n_estimators=50)``. Non-tree ModelSpecs
                raise a clear, actionable error.
            skip: Skip this step.
            id: Unique identifier.
        """
        from py_recipes.steps.model_coupling import StepSelectForModel

        return self.add_step(
            StepSelectForModel(
                outcome=outcome,
                model_type=model_type,
                top_n=top_n,
                vif_threshold=vif_threshold,
                adf_p_threshold=adf_p_threshold,
                columns=columns,
                estimator=estimator,
                skip=skip,
                id=id,
            )
        )

    def step_select_knockoff(
        self,
        outcome: str,
        fdr_level: float = 0.1,
        ko_type: str = "gaussian",
        statistic: str = "lasso",
        seed: int = 42,
        columns: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Model-X knockoff filter for FDR-controlled feature selection."""
        from py_recipes.steps.knockoff_selection import StepSelectKnockoff

        return self.add_step(
            StepSelectKnockoff(
                outcome=outcome,
                fdr_level=fdr_level,
                ko_type=ko_type,
                statistic=statistic,
                seed=seed,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_grouped(
        self,
        outcome: str,
        group_col: str,
        global_step: Any,
        local_step: Optional[Any] = None,
        min_global_features: int = 3,
        min_local_features: int = 1,
        pool_mode: str = "pooled_then_prune",
        columns: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Two-phase grouped feature selection for panel/hierarchical data."""
        from py_recipes.steps.grouped_selection import StepSelectGrouped

        return self.add_step(
            StepSelectGrouped(
                outcome=outcome,
                group_col=group_col,
                global_step=global_step,
                local_step=local_step,
                min_global_features=min_global_features,
                min_local_features=min_local_features,
                pool_mode=pool_mode,
                columns=columns,
                skip=skip,
                id=id,
            )
        )
