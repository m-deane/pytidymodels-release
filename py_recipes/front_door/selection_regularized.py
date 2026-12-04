"""Recipe.step_* front door: selection regularized.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsSelectionRegularized:
    """``Recipe.step_*`` methods."""

    def step_select_stepwise(
        self,
        outcome: str,
        direction: Literal["forward", "backward", "both"] = "both",
        criterion: Literal["aic", "bic"] = "aic",
        max_steps: Optional[int] = None,
        model_type: Literal["auto", "linear", "logistic"] = "auto",
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Stepwise feature selection based on AIC/BIC.

        Performs forward, backward, or bidirectional stepwise selection by
        iteratively adding/removing features based on information criteria.

        Args:
            outcome: Name of outcome variable
            direction: 'forward', 'backward', or 'both' (default 'both')
            criterion: 'aic' or 'bic' (default 'aic')
            max_steps: Maximum number of steps
            model_type: 'auto', 'linear', or 'logistic'
            columns: Which columns to consider
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_stepwise(
            ...     outcome='target', direction='forward', criterion='aic'
            ... )
        """
        from py_recipes.steps.advanced_selection import StepSelectStepwise

        return self.add_step(
            StepSelectStepwise(
                outcome=outcome,
                direction=direction,
                criterion=criterion,
                max_steps=max_steps,
                model_type=model_type,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_probe(
        self,
        outcome: str,
        n_probes: int = 10,
        estimator: Optional[Any] = None,
        threshold_percentile: float = 100,
        columns: Union[None, str, List[str], Callable] = None,
        random_state: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Probe feature selection using random features.

        Creates random "probe" features and compares real feature importances to
        probe importances. Selects only real features with importance greater than
        the maximum probe importance.

        Args:
            outcome: Name of outcome variable
            n_probes: Number of random probe features (default 10)
            estimator: Sklearn estimator (default RandomForest)
            threshold_percentile: Percentile of probe importances (0-100, default 100)
            columns: Which columns to test
            random_state: Random seed
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_probe(outcome='target', n_probes=10)
            >>> rec = recipe().step_select_probe(
            ...     outcome='target', n_probes=20, threshold_percentile=95
            ... )
        """
        from py_recipes.steps.advanced_selection import StepSelectProbe

        return self.add_step(
            StepSelectProbe(
                outcome=outcome,
                n_probes=n_probes,
                estimator=estimator,
                threshold_percentile=threshold_percentile,
                columns=columns,
                random_state=random_state,
                skip=skip,
                id=id,
            )
        )

    def step_select_two_stage(
        self,
        first: Any,
        second: Any,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Run selector ``first`` then selector ``second`` on the remainder.

        Named helper for the two-stage pattern notebooks currently chain as
        sequential ``step_select_*`` calls. Both arguments are recipe-step
        instances (e.g. ``StepSelectVif(threshold=5)`` then
        ``StepSelectLasso(outcome='y')``).
        """
        from py_recipes.steps.two_stage_selection import StepSelectTwoStage

        return self.add_step(
            StepSelectTwoStage(
                first=first,
                second=second,
                skip=skip,
                id=id,
            )
        )

    def step_select_auto(
        self,
        scores: Optional[List[str]] = None,
        prop_terms: Optional[float] = None,
        top_n: Optional[int] = None,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
        desirability: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> "Recipe":
        """Blend training-only column scores and keep the highest.

        ``scores`` may include ``"corr"``, ``"variance"``, ``"mutual_info"``
        or any ``py_recipes.filter_scores`` registry name (``cor_spearman``,
        ``aov_pval``, ``gain_ratio``, ``imp_rf_permutation`` ...). ``top_n``
        and ``prop_terms`` accept ``tune()``. Scores are fit on the rows passed
        to ``prep`` (the training split).

        ``desirability`` maps score names to Derringer-Suich specs with keys
        ``goal`` (``maximize`` / ``minimize`` / ``target``; default the score's
        direction), ``low`` / ``high`` (default the observed training range),
        ``target``, ``exponent`` (alias ``scale``) and ``weight`` (alias
        ``importance``). The per-score desirabilities are combined by a
        weighted geometric mean; a zero on any weighted score zeroes the
        composite. Example::

            rec.step_select_auto(
                desirability={
                    "cor_spearman": {"goal": "maximize", "low": 0.1, "high": 0.6},
                    "aov_pval": {"goal": "minimize", "low": 0.001, "high": 0.05,
                                 "weight": 2},
                },
                top_n=5,
            )
        """
        from py_recipes.steps.select_auto import StepSelectAuto

        return self.add_step(
            StepSelectAuto(
                scores=list(scores) if scores is not None else None,
                prop_terms=prop_terms,
                top_n=top_n,
                outcome=outcome,
                columns=columns,
                skip=skip,
                id=id,
                desirability=desirability,
            )
        )

    def step_predictors_best(
        self,
        scores: Optional[List[str]] = None,
        prop_terms: Optional[float] = None,
        top_n: Optional[int] = None,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Keep the highest-scoring predictors.

        Delegates to ``step_select_auto`` with the same arguments, so the
        selected columns match. The default score is absolute correlation.
        """
        return self.step_select_auto(
            scores=scores,
            prop_terms=prop_terms,
            top_n=top_n,
            outcome=outcome,
            columns=columns,
            skip=skip,
            id=id,
        )

    def step_predictor_best(
        self,
        scores: Optional[List[str]] = None,
        prop_terms: Optional[float] = None,
        top_n: Optional[int] = None,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Singular spelling of ``step_predictors_best``."""
        return self.step_predictors_best(
            scores=scores,
            prop_terms=prop_terms,
            top_n=top_n,
            outcome=outcome,
            columns=columns,
            skip=skip,
            id=id,
        )

    def step_predictors_desirability(
        self,
        scores: Optional[List[str]] = None,
        prop_terms: Optional[float] = None,
        top_n: Optional[int] = None,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
        desirability: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> "Recipe":
        """Blend predictor scores with Derringer desirability.

        Delegates to ``step_select_auto``. When both ``scores`` and
        ``desirability`` are omitted the blend uses correlation, variance, and
        mutual information over their observed ranges. ``desirability`` gives
        per-score specs (``goal`` / ``low`` / ``high`` / ``target`` /
        ``exponent`` / ``weight``) over ``py_recipes.filter_scores`` registry
        names, combined by a weighted geometric mean with the zero-tolerance
        gate (see ``step_select_auto``).
        """
        if scores is None and desirability is None:
            scores = ["corr", "variance", "mutual_info"]
        return self.step_select_auto(
            scores=scores,
            prop_terms=prop_terms,
            top_n=top_n,
            outcome=outcome,
            columns=columns,
            skip=skip,
            id=id,
            desirability=desirability,
        )

    def step_predictor_desirability(
        self,
        scores: Optional[List[str]] = None,
        prop_terms: Optional[float] = None,
        top_n: Optional[int] = None,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
        desirability: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> "Recipe":
        """Singular spelling of ``step_predictors_desirability``."""
        return self.step_predictors_desirability(
            scores=scores,
            prop_terms=prop_terms,
            top_n=top_n,
            outcome=outcome,
            columns=columns,
            skip=skip,
            id=id,
            desirability=desirability,
        )

    def step_predictor_retain(
        self,
        expression: str,
        outcome: Optional[str] = None,
        columns: Union[None, str, List[str], Callable] = None,
        score_options: Optional[Dict[str, Dict[str, Any]]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Keep predictors whose filter scores satisfy a boolean expression.

        ``expression`` combines ``py_recipes.filter_scores`` registry names
        with comparisons and R-style logic, e.g.
        ``"cor_pearson > 0.3 | roc_auc > 0.6"`` or
        ``"aov_pval < 0.05 & gain_ratio >= 0.1"``. Scores are recomputed on the
        rows passed to ``prep`` (fold-safe inside resampling). The outcome is
        never scored; ``columns`` defaults to all numeric predictors.
        ``score_options`` passes keyword options per score, e.g.
        ``{"imp_rf": {"trees": 200}}``.
        """
        from py_recipes.steps.predictor_retain import StepPredictorRetain

        return self.add_step(
            StepPredictorRetain(
                expression=expression,
                outcome=outcome,
                columns=columns,
                score_options=score_options,
                skip=skip,
                id=id,
            )
        )

    def step_select_lasso(
        self,
        outcome: str,
        alpha: Optional[float] = None,
        n_alphas: int = 100,
        cv: int = 5,
        cv_type: str = "timeseries",
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        threshold: Union[float, str] = "mean",
        top_n: Optional[int] = None,
        max_iter: int = 10000,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Lasso (L1 regularization) with automatic alpha selection.

        Uses LassoCV (cross-validation to select alpha) by default, or a fixed-alpha
        Lasso when ``alpha`` is specified.  Supports time-series-safe CV splitting
        to prevent future data leaking into alpha selection.

        Args:
            outcome: Name of outcome variable
            alpha: Regularization strength.  When None (default), LassoCV selects
                alpha automatically via cross-validation.  When a float, Lasso is
                used with that fixed alpha.
            n_alphas: Number of alphas for LassoCV path (default 100).
                Ignored when alpha is not None.
            cv: Number of CV folds for LassoCV (default 5).
                Ignored when alpha is not None.
            cv_type: CV strategy — "timeseries" (default, forward-chaining) or
                "kfold".  Ignored when alpha is not None.
            threshold: Feature-importance threshold for SelectFromModel — "mean"
                (default), "median", or a float cutoff.  Overridden by top_n.
            top_n: Keep top N features by |coefficient|.  Overrides threshold.
            max_iter: Maximum iterations for Lasso solver (default 10000).
            columns: Which columns to consider (default: all numeric predictors).
            skip: Skip this step during bake (default False).
            id: Unique identifier for this step.

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_lasso(outcome='target')
            >>> rec = recipe().step_select_lasso(outcome='target', alpha=0.1)
            >>> rec = recipe().step_select_lasso(outcome='target', top_n=10)
            >>> rec = recipe().step_select_lasso(outcome='target', cv_type='kfold')
        """
        from py_recipes.steps.lasso_selection import StepSelectLasso

        return self.add_step(
            StepSelectLasso(
                outcome=outcome,
                alpha=alpha,
                n_alphas=n_alphas,
                cv=cv,
                cv_type=cv_type,
                cv_initial=cv_initial,
                cv_assess=cv_assess,
                cv_skip=cv_skip,
                cv_slice_limit=cv_slice_limit,
                cv_window=cv_window,
                threshold=threshold,
                top_n=top_n,
                max_iter=max_iter,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_ridge(
        self,
        outcome: str,
        alpha: float = 1.0,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        normalize: bool = True,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Ridge (L2 regularization) regression.

        Ridge provides stable coefficient estimates. Features ranked by
        absolute coefficient values.

        Args:
            outcome: Name of outcome variable
            alpha: Regularization strength (default 1.0)
            threshold: Keep features with |coefficient| >= threshold
            top_n: Keep top N features by |coefficient|
            normalize: Normalize features before fitting
            columns: Which columns to consider
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_ridge(outcome='target', alpha=0.5)
            >>> rec = recipe().step_select_ridge(outcome='target', top_n=15)
        """
        from py_recipes.steps.practical_selection import StepSelectRidge

        return self.add_step(
            StepSelectRidge(
                outcome=outcome,
                alpha=alpha,
                threshold=threshold,
                top_n=top_n,
                normalize=normalize,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_elastic_net(
        self,
        outcome: str,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        normalize: bool = True,
        max_iter: int = 1000,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using Elastic Net (L1 + L2 regularization).

        Combines Lasso and Ridge benefits - can zero out coefficients
        while maintaining stability.

        Args:
            outcome: Name of outcome variable
            alpha: Overall regularization strength (default 1.0)
            l1_ratio: L1 vs L2 balance - 1.0=Lasso, 0.0=Ridge (default 0.5)
            threshold: Keep features with |coefficient| >= threshold
            top_n: Keep top N features by |coefficient|
            normalize: Normalize features before fitting
            max_iter: Maximum iterations for solver
            columns: Which columns to consider
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_elastic_net(outcome='target', l1_ratio=0.7)
            >>> rec = recipe().step_select_elastic_net(outcome='target', top_n=10)
        """
        from py_recipes.steps.practical_selection import StepSelectElasticNet

        return self.add_step(
            StepSelectElasticNet(
                outcome=outcome,
                alpha=alpha,
                l1_ratio=l1_ratio,
                threshold=threshold,
                top_n=top_n,
                normalize=normalize,
                max_iter=max_iter,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_univariate(
        self,
        outcome: str,
        score_func: str = "f_regression",
        threshold: Optional[float] = None,
        top_n: Optional[int] = None,
        top_p: Optional[float] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features using univariate statistical tests.

        Tests each feature independently using f_classif, f_regression,
        chi2, or mutual information.

        Args:
            outcome: Name of outcome variable
            score_func: Scoring function ('f_regression', 'f_classif', 'chi2',
                       'mutual_info_regression', 'mutual_info_classif')
            threshold: Keep features with score >= threshold
            top_n: Keep top N features by score
            top_p: Keep top proportion of features (0-1)
            columns: Which columns to consider
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_univariate(outcome='target', top_n=10)
            >>> rec = recipe().step_select_univariate(
            ...     outcome='class', score_func='f_classif', top_p=0.5
            ... )
        """
        from py_recipes.steps.practical_selection import StepSelectUnivariate

        return self.add_step(
            StepSelectUnivariate(
                outcome=outcome,
                score_func=score_func,
                threshold=threshold,
                top_n=top_n,
                top_p=top_p,
                columns=columns,
                skip=skip,
                id=id,
            )
        )

    def step_select_stationary(
        self,
        alpha: float = 0.05,
        max_lag: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select stationary time series features using ADF test.

        Tests each feature for stationarity using Augmented Dickey-Fuller test.
        Only stationary features (p-value < alpha) are kept.

        Args:
            alpha: Significance level for ADF test (default 0.05)
            max_lag: Maximum lag for ADF test (default None = auto)
            columns: Which columns to test
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_stationary(alpha=0.05)
            >>> rec = recipe().step_select_stationary(alpha=0.01, max_lag=12)
        """
        from py_recipes.steps.practical_selection import StepSelectStationary

        return self.add_step(
            StepSelectStationary(alpha=alpha, max_lag=max_lag, columns=columns, skip=skip, id=id)
        )

    def step_select_cointegration(
        self,
        outcome: str,
        alpha: float = 0.05,
        max_lag: Optional[int] = None,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features cointegrated with outcome (time series).

        Tests for cointegration between each feature and outcome using
        Engle-Granger test. Features with p-value < alpha are kept.

        Args:
            outcome: Name of outcome variable
            alpha: Significance level (default 0.05)
            max_lag: Maximum lag for cointegration test (default None = auto)
            columns: Which columns to test
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_cointegration(outcome='target', alpha=0.05)
            >>> rec = recipe().step_select_cointegration(
            ...     outcome='target', alpha=0.01, max_lag=12
            ... )
        """
        from py_recipes.steps.practical_selection import StepSelectCointegration

        return self.add_step(
            StepSelectCointegration(
                outcome=outcome, alpha=alpha, max_lag=max_lag, columns=columns, skip=skip, id=id
            )
        )

    def step_select_seasonal(
        self,
        period: Optional[int] = None,
        threshold: float = 0.1,
        columns: Union[None, str, List[str], Callable] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Select features with significant seasonal patterns.

        Tests for seasonality using FFT to detect periodic patterns.
        Features with strong seasonality are kept.

        Args:
            period: Expected seasonal period (e.g., 12 for monthly, 7 for daily)
                   If None, automatically detects dominant period
            threshold: Minimum spectral power ratio (default 0.1)
            columns: Which columns to test
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_select_seasonal(period=12, threshold=0.1)
            >>> rec = recipe().step_select_seasonal()  # Auto-detect period
        """
        from py_recipes.steps.practical_selection import StepSelectSeasonal

        return self.add_step(
            StepSelectSeasonal(
                period=period, threshold=threshold, columns=columns, skip=skip, id=id
            )
        )
