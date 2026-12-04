"""Recipe.step_* front door: selection causal.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsSelectionCausal:
    """``Recipe.step_*`` methods."""

    def step_select_stability(
        self,
        outcome: str,
        threshold: float = 0.8,
        n_bootstrap: int = 100,
        sample_fraction: float = 0.5,
        estimator: Optional[Any] = None,
        n_features_per_bootstrap: Optional[int] = None,
        cv_type: str = "timeseries",
        block_size: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Stability selection for robust feature selection.

        Performs feature selection on multiple bootstrap samples and selects
        features that appear frequently across samples.

        IMPORTANT: By default, uses block bootstrap (cv_type='timeseries') to
        preserve temporal structure in time series data.

        Args:
            outcome: Name of outcome variable
            threshold: Selection frequency threshold (0-1, default 0.8)
            n_bootstrap: Number of bootstrap samples (default 100)
            sample_fraction: Fraction of data per bootstrap (default 0.5)
            estimator: Sklearn estimator (default RandomForest)
            n_features_per_bootstrap: Features to select per bootstrap
            cv_type: Bootstrap type - 'timeseries' (default), 'blocked', or 'kfold'
            block_size: Size of blocks for block bootstrap (auto-calculated if None)
            columns: Which columns to test
            random_state: Random seed
            n_jobs: Parallel jobs for bootstrap loop. None=1 (sequential), -1=all cores.
                Default None preserves existing behaviour.
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_stability(
            ...     outcome='target', threshold=0.8, n_bootstrap=100
            ... )
            >>> rec = recipe().step_select_stability(
            ...     outcome='target', threshold=0.7, cv_type='kfold'  # non-time-series
            ... )
            >>> rec = recipe().step_select_stability(
            ...     outcome='target', threshold=0.7, n_bootstrap=200, n_jobs=-1
            ... )
        """
        from py_recipes.steps.advanced_selection import StepSelectStability

        return self.add_step(
            StepSelectStability(
                outcome=outcome,
                threshold=threshold,
                n_bootstrap=n_bootstrap,
                sample_fraction=sample_fraction,
                estimator=estimator,
                n_features_per_bootstrap=n_features_per_bootstrap,
                cv_type=cv_type,
                block_size=block_size,
                columns=columns,
                random_state=random_state,
                n_jobs=n_jobs,
                skip=skip,
                id=id,
            )
        )

    def step_select_lofo(
        self,
        outcome: str,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        estimator: Optional[Any] = None,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        embargo: int = 0,
        feature_groups: Optional[Dict[str, List[str]]] = None,
        scoring: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        random_state: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Leave-One-Feature-Out (LOFO) importance for feature selection.

        Measures each feature's importance by comparing model performance with
        and without that feature.

        IMPORTANT: By default, uses time series CV (cv_type='timeseries') to
        prevent temporal data leakage when working with time series data.

        Args:
            outcome: Name of outcome variable
            threshold: Minimum importance to keep feature
            top_n: Keep top N features by importance
            top_p: Keep top proportion of features
            estimator: Sklearn estimator (default RandomForest)
            cv_folds: Number of CV folds (default 5)
            cv_type: Type of CV - 'timeseries' (default), 'blocked', or 'kfold'
            cv_gap: Gap between train/test for 'blocked' cv_type
            cv_initial: Initial training-window size in rows (time_series_cv-style).
            cv_assess: Assessment (test) window size in rows.
            cv_skip: Extra rows advanced between folds (stride = assess + skip).
            cv_slice_limit: Maximum number of CV folds (slices).
            cv_window: 'expanding' (cumulative, default) or 'rolling' (fixed window).
            embargo: Rows to drop at training side of each fold boundary for
                purged CV — eliminates label-overlap and autocorrelation
                bleed-through (default 0).
            feature_groups: Group-level LOFO. Each group is dropped as a whole;
                importance is split equally among members. When None,
                per-feature LOFO is used (default None).
            scoring: Scoring metric
            columns: Which columns to test
            random_state: Random seed
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_lofo(outcome='target', top_n=10)
            >>> rec = recipe().step_select_lofo(
            ...     outcome='target', threshold=0.01, cv_type='blocked', cv_gap=5
            ... )
            >>> rec = recipe().step_select_lofo(
            ...     outcome='target', top_n=5, embargo=5
            ... )
            >>> rec = recipe().step_select_lofo(
            ...     outcome='target', top_n=3,
            ...     feature_groups={'macro': ['gdp', 'cpi'], 'tech': ['rsi', 'macd']}
            ... )
        """
        from py_recipes.steps.advanced_selection import StepSelectLofo

        return self.add_step(
            StepSelectLofo(
                outcome=outcome,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                estimator=estimator,
                cv_folds=cv_folds,
                cv_type=cv_type,
                cv_gap=cv_gap,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                embargo=embargo,
                feature_groups=feature_groups,
                scoring=scoring,
                columns=columns,
                random_state=random_state,
                skip=skip,
                id=id,
            )
        )

    def step_select_granger(
        self,
        outcome: str,
        max_lag: int = 5,
        test: str = "ssr_ftest",
        alpha: float = 0.05,
        bidirectional: bool = False,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Granger causality test.

        Tests if past values of each feature help predict the outcome.
        Features that Granger-cause the outcome are selected.

        Args:
            outcome: Name of outcome variable
            max_lag: Maximum number of lags to test (default 5)
            test: Test type ('ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest')
            alpha: Significance level (default 0.05)
            bidirectional: If True, also test the reverse direction (outcome -> feature)
                and flag features with bidirectional/feedback causality (default False)
            columns: Which columns to test
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_granger(
            ...     outcome='sales', max_lag=5, alpha=0.05
            ... )
        """
        from py_recipes.steps.advanced_selection import StepSelectGranger

        return self.add_step(
            StepSelectGranger(
                outcome=outcome,
                max_lag=max_lag,
                test=test,
                alpha=alpha,
                bidirectional=bidirectional,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_pcmci(
        self,
        outcome: str,
        tau_max: int = 3,
        pc_alpha: float = 0.05,
        top_n: int = 10,
        method: str = "parcorr",
        algorithm: str = "pcmci",
        verbosity: int = 0,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using PCMCI causal discovery algorithm.

        PCMCI (PC algorithm with Momentary Conditional Independence) is designed
        specifically for time series causal discovery. It identifies causal
        relationships by testing conditional independence while accounting for
        temporal structure and confounders.

        Best for: Multivariate time series with potential confounding
        Assumptions: Stationarity, causal sufficiency, faithfulness

        Args:
            outcome: Name of outcome variable
            tau_max: Maximum time lag to consider (default 3)
            pc_alpha: Significance level for CI tests (default 0.05)
            top_n: Number of top causal parents to select (default 10)
            method: CI test method - 'parcorr', 'gpdc', 'cmi_knn' (default 'parcorr')
            algorithm: PCMCI variant - 'pcmci' or 'pcmci+' (default 'pcmci')
                      PCMCI+ is faster for large datasets
            verbosity: Verbosity level 0-2 (default 0)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_pcmci(
            ...     outcome='sales', tau_max=5, pc_alpha=0.01, top_n=10, algorithm='pcmci+'
            ... )

        Note:
            Requires tigramite package: pip install tigramite
        """
        from py_recipes.steps.causal_selection import StepSelectPCMCI

        return self.add_step(
            StepSelectPCMCI(
                outcome=outcome,
                tau_max=tau_max,
                pc_alpha=pc_alpha,
                top_n=top_n,
                method=method,
                algorithm=algorithm,
                verbosity=verbosity,
                skip=skip,
                id=id,
            )
        )

    def step_select_varlingam(
        self,
        outcome: str,
        lags: int = 1,
        top_n: int = 10,
        prune: bool = True,
        threshold: float = 0.1,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using VARLiNGAM causal discovery algorithm.

        VARLiNGAM (Vector Autoregressive Linear Non-Gaussian Acyclic Model)
        discovers causal relationships in multivariate time series by leveraging
        non-Gaussianity. Unlike Granger causality, it can discover contemporaneous
        (instantaneous) causal relationships.

        Best for: Non-Gaussian time series with instantaneous effects
        Assumptions: Non-Gaussianity, linearity, acyclicity, no hidden confounders

        Args:
            outcome: Name of outcome variable
            lags: Number of time lags to consider (default 1)
            top_n: Number of top causal parents to select (default 10)
            prune: Whether to prune insignificant edges (default True)
            threshold: Threshold for pruning edges (default 0.1)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_varlingam(
            ...     outcome='sales', lags=3, prune=True, top_n=10
            ... )

        Note:
            Uses custom implementation based on sklearn's FastICA and
            statsmodels' VAR, avoiding external dependency issues.
        """
        from py_recipes.steps.causal_selection import StepSelectVARLiNGAM

        return self.add_step(
            StepSelectVARLiNGAM(
                outcome=outcome,
                lags=lags,
                top_n=top_n,
                prune=prune,
                threshold=threshold,
                skip=skip,
                id=id,
            )
        )

    def step_select_transfer_entropy(
        self,
        outcome: str,
        k: int = 5,
        embedding_dim: int = 1,
        delay: int = 1,
        top_n: int = 10,
        significance_level: float = 0.05,
        n_permutations: int = 100,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Transfer Entropy for nonlinear causal detection.

        Transfer Entropy quantifies directed information transfer from source
        to target variables, detecting nonlinear causal relationships without
        assuming specific functional forms.

        Best for: Nonlinear time series causality, complex dynamics

        Args:
            outcome: Name of outcome variable
            k: Number of bins for discretization (default 5)
            embedding_dim: Embedding dimension for history (default 1)
            delay: Time delay for embedding (default 1)
            top_n: Number of top features to select (default 10)
            significance_level: Significance threshold (default 0.05)
            n_permutations: Number of permutation test iterations (default 100)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_transfer_entropy(
            ...     outcome='y', k=5, embedding_dim=2, top_n=10
            ... )
        """
        from py_recipes.steps.causal_selection_extended import StepSelectTransferEntropy

        return self.add_step(
            StepSelectTransferEntropy(
                outcome=outcome,
                k=k,
                embedding_dim=embedding_dim,
                delay=delay,
                top_n=top_n,
                significance_level=significance_level,
                n_permutations=n_permutations,
                skip=skip,
                id=id,
            )
        )

    def step_select_causal_impact(
        self,
        outcome: str,
        intervention_index: Union[int, str],
        top_n: int = 10,
        prior_level_sd: float = 0.01,
        n_samples: int = 1000,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Causal Impact analysis for intervention effects.

        Analyzes treatment effects by constructing synthetic controls from
        predictors. Features with strong predictive power are selected.

        Best for: Intervention analysis, treatment effect estimation

        Args:
            outcome: Name of outcome variable
            intervention_index: Index/date where intervention occurred
            top_n: Number of top features to select (default 10)
            prior_level_sd: Prior std for level component (default 0.01)
            n_samples: Number of MCMC samples (default 1000)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_causal_impact(
            ...     outcome='sales', intervention_index=100, top_n=5
            ... )
        """
        from py_recipes.steps.causal_selection_extended import StepSelectCausalImpact

        return self.add_step(
            StepSelectCausalImpact(
                outcome=outcome,
                intervention_index=intervention_index,
                top_n=top_n,
                prior_level_sd=prior_level_sd,
                n_samples=n_samples,
                skip=skip,
                id=id,
            )
        )

    def step_select_ccm(
        self,
        outcome: str,
        embedding_dim: int = 3,
        tau: int = 1,
        lib_sizes: Optional[List[int]] = None,
        top_n: int = 10,
        n_neighbors: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Convergent Cross Mapping for nonlinear dynamical systems.

        CCM detects causality in coupled dynamical systems by testing if the
        historical record of one variable can estimate the other.

        Best for: Nonlinear dynamical systems, ecological data

        Args:
            outcome: Name of outcome variable
            embedding_dim: Embedding dimension for attractor reconstruction (default 3)
            tau: Time delay for embedding (default 1)
            lib_sizes: Library sizes for convergence test (default None = auto)
            top_n: Number of top features to select (default 10)
            n_neighbors: Number of nearest neighbors (default None = E+1)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_ccm(
            ...     outcome='y', embedding_dim=3, tau=1, top_n=5
            ... )

        Reference:
            Sugihara et al. (2012). "Detecting Causality in Complex Ecosystems". Science.
        """
        from py_recipes.steps.causal_selection_extended import StepSelectCCM

        return self.add_step(
            StepSelectCCM(
                outcome=outcome,
                embedding_dim=embedding_dim,
                tau=tau,
                lib_sizes=lib_sizes,
                top_n=top_n,
                n_neighbors=n_neighbors,
                skip=skip,
                id=id,
            )
        )

    def step_select_ci_tests(
        self,
        outcome: str,
        tests: Optional[List[str]] = None,
        alpha: float = 0.05,
        top_n: int = 10,
        conditioning_set_size: int = 2,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using multiple Conditional Independence tests.

        Applies a suite of CI tests to identify features that remain
        dependent on the outcome after conditioning on other features.

        Best for: Robust causal discovery, general feature selection

        Args:
            outcome: Name of outcome variable
            tests: List of tests - 'parcorr', 'chi2', 'mutual_info' (default ['parcorr', 'mutual_info'])
            alpha: Significance level (default 0.05)
            top_n: Number of top features to select (default 10)
            conditioning_set_size: Maximum conditioning set size (default 2)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_ci_tests(
            ...     outcome='y', tests=['parcorr', 'mutual_info'], alpha=0.01
            ... )
        """
        from py_recipes.steps.causal_selection_advanced import StepSelectCITests

        return self.add_step(
            StepSelectCITests(
                outcome=outcome,
                tests=tests,
                alpha=alpha,
                top_n=top_n,
                conditioning_set_size=conditioning_set_size,
                skip=skip,
                id=id,
            )
        )

    def step_select_ges(
        self,
        outcome: str,
        score_type: str = "bic",
        top_n: int = 10,
        max_parents: int = 5,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Greedy Equivalence Search (GES/GIES) algorithm.

        GES searches over DAG structures to find the graph that best explains
        the data. Features that are ancestors of the outcome are selected.

        Best for: Discovering causal structure, general data

        Args:
            outcome: Name of outcome variable
            score_type: Scoring function - 'bic', 'aic', 'cv' (default 'bic')
            top_n: Number of top features to select (default 10)
            max_parents: Maximum number of parents per node (default 5)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_ges(
            ...     outcome='y', score_type='bic', top_n=5
            ... )

        Note:
            Simplified implementation. For production use, consider
            causal-learn library.
        """
        from py_recipes.steps.causal_selection_advanced import StepSelectGES

        return self.add_step(
            StepSelectGES(
                outcome=outcome,
                score_type=score_type,
                top_n=top_n,
                max_parents=max_parents,
                skip=skip,
                id=id,
            )
        )

    def step_select_dynotears(
        self,
        outcome: str,
        max_lag: int = 1,
        top_n: int = 10,
        lambda_1: float = 0.01,
        lambda_2: float = 0.01,
        max_iter: int = 100,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using DYNOTEARS algorithm for DAG learning.

        DYNOTEARS extends NOTEARS to time series by learning contemporaneous
        and temporal DAG structures via continuous optimization.

        Best for: Time series causal structure learning

        Args:
            outcome: Name of outcome variable
            max_lag: Maximum time lag to consider (default 1)
            top_n: Number of top features to select (default 10)
            lambda_1: L1 regularization parameter (default 0.01)
            lambda_2: Acyclicity penalty parameter (default 0.01)
            max_iter: Maximum optimization iterations (default 100)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_dynotears(
            ...     outcome='y', max_lag=2, top_n=5
            ... )

        Note:
            Simplified implementation. For production use, consider
            original DYNOTEARS/NOTEARS libraries.
        """
        from py_recipes.steps.causal_selection_advanced import StepSelectDYNOTEARS

        return self.add_step(
            StepSelectDYNOTEARS(
                outcome=outcome,
                max_lag=max_lag,
                top_n=top_n,
                lambda_1=lambda_1,
                lambda_2=lambda_2,
                max_iter=max_iter,
                skip=skip,
                id=id,
            )
        )

    def step_select_dowhy(
        self,
        outcome: str,
        treatment_cols: Optional[List[str]] = None,
        method: str = "backdoor",
        top_n: int = 10,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using DoWhy causal inference framework.

        Identifies features with significant causal effects on the outcome
        using backdoor adjustment or other causal inference methods.

        Best for: When treatment/intervention variables are known

        Args:
            outcome: Name of outcome variable
            treatment_cols: List of treatment variables (default None = all)
            method: Identification method - 'backdoor', 'iv', 'frontdoor' (default 'backdoor')
            top_n: Number of top features to select (default 10)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_dowhy(
            ...     outcome='y', treatment_cols=['x1', 'x2'], method='backdoor'
            ... )

        Note:
            Simplified implementation. For full functionality,
            install dowhy: pip install dowhy
        """
        from py_recipes.steps.causal_selection_advanced import StepSelectDoWhy

        return self.add_step(
            StepSelectDoWhy(
                outcome=outcome,
                treatment_cols=treatment_cols,
                method=method,
                top_n=top_n,
                skip=skip,
                id=id,
            )
        )

    def step_select_iv(
        self,
        outcome: str,
        treatment_col: str,
        instrument_cols: List[str],
        top_n: int = 10,
        min_f_stat: float = 10.0,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Instrumental Variables for causal inference.

        IV estimation identifies causal effects in the presence of unmeasured
        confounding by using instrumental variables.

        Best for: When valid instruments are available

        Args:
            outcome: Name of outcome variable
            treatment_col: Treatment variable name
            instrument_cols: List of instrument variable names
            top_n: Number of top features to select (default 10)
            min_f_stat: Minimum F-statistic for relevance (default 10)
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_iv(
            ...     outcome='y', treatment_col='treatment', instrument_cols=['z1', 'z2']
            ... )
        """
        from py_recipes.steps.causal_selection_advanced import StepSelectIV

        return self.add_step(
            StepSelectIV(
                outcome=outcome,
                treatment_col=treatment_col,
                instrument_cols=instrument_cols,
                top_n=top_n,
                min_f_stat=min_f_stat,
                skip=skip,
                id=id,
            )
        )
