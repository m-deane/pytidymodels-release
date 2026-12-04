"""Recipe.step_* front door: timeseries transform.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Union

from py_recipes.front_door.aliases import (
    _resolve_date_column_name,
)

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsTimeseriesTransform:
    """``Recipe.step_*`` methods."""

    def step_stationary(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        max_diff: int = 2,
        test: str = "adf",
        alpha: float = 0.05,
        seasonal_diff: bool = False,
        seasonal_period: Optional[int] = None,
        group_by: Union[None, str, List[str]] = None,
        suffix: Optional[str] = "_diff",
        keep_original: bool = True,
    ) -> "Recipe":
        """
        Transform time series to make it stationary.

        Applies differencing verified by ADF/KPSS test until stationary.

        Args:
            columns: Columns to transform (None = all numeric)
            max_diff: Maximum differencing order (1 or 2)
            test: 'adf', 'kpss', or 'both'
            alpha: Significance level for test
            seasonal_diff: Apply seasonal differencing first
            seasonal_period: Seasonal period (required if seasonal_diff=True)
            group_by: Optional panel/group id column(s); differencing resets
                per group in bake() (no cross-series leakage on stacked panels)
            suffix: When set (default ``"_diff"``), the differenced result is
                written to a NEW column ``<col>_diff`` so the original is
                preserved (differencing is a value-changing transform). Pass
                ``suffix=None`` to overwrite the source column in place (legacy).
            keep_original: Only meaningful when ``suffix`` is not None. If
                ``False``, drop the original undifferenced column.

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_stationary(
            ...     columns=['sales'],
            ...     max_diff=2,
            ...     test='adf'
            ... )
            >>> # Legacy in-place overwrite:
            >>> rec = recipe().step_stationary(columns=['sales'], suffix=None)
        """
        from py_recipes.steps.timeseries_transformations import StepStationary

        return self.add_step(
            StepStationary(
                columns=columns,
                max_diff=max_diff,
                test=test,
                alpha=alpha,
                seasonal_diff=seasonal_diff,
                seasonal_period=seasonal_period,
                group_by=group_by,
                suffix=suffix,
                keep_original=keep_original,
            )
        )

    def step_deseasonalize(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        period: Optional[int] = None,
        model: str = "additive",
        method: str = "stl",
        extrapolate_trend: int = 0,
    ) -> "Recipe":
        """
        Remove seasonal component from time series.

        Uses STL or classical decomposition to extract and remove seasonality.

        Args:
            columns: Columns to deseasonalize (None = all numeric)
            period: Seasonal period (auto-detected if None)
            model: 'additive' or 'multiplicative'
            method: 'stl' or 'classical'
            extrapolate_trend: Points to extrapolate at boundaries

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_deseasonalize(
            ...     columns=['sales'],
            ...     period=12,
            ...     model='additive'
            ... )
        """
        from py_recipes.steps.timeseries_transformations import StepDeseasonalize

        return self.add_step(
            StepDeseasonalize(
                columns=columns,
                period=period,
                model=model,
                method=method,
                extrapolate_trend=extrapolate_trend,
            )
        )

    def step_detect_regime(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        model: str = "l2",
        n_bkps: Optional[int] = None,
        penalty: float = 3.0,
        min_size: int = 10,
        prefix: str = "regime_",
        date_column: Optional[str] = None,
    ) -> "Recipe":
        """
        Detect structural breaks / regime changes in time series.

        Uses the ruptures library for change point detection. Adds a categorical
        column indicating the regime for each observation.

        Args:
            columns: Columns to analyze for regime changes (None = all numeric)
            model: Ruptures cost model ("l2", "l1", "rbf", "normal", "ar")
            n_bkps: Number of breakpoints (None = penalty-based)
            penalty: Penalty for detection (higher = fewer breakpoints)
            min_size: Minimum segment size
            prefix: Prefix for output column names
            date_column: Date column for date-based breakpoint storage

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_detect_regime(
            ...     columns=['sales'],
            ...     model='l2',
            ...     n_bkps=3
            ... )
        """
        from py_recipes.steps.step_regime import StepDetectRegime

        return self.add_step(
            StepDetectRegime(
                columns=columns,
                model=model,
                n_bkps=n_bkps,
                penalty=penalty,
                min_size=min_size,
                prefix=prefix,
                date_column=date_column,
            )
        )

    def step_detect_regime_causal(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        model: str = "l2",
        n_bkps: Optional[int] = None,
        penalty: float = 3.0,
        min_size: int = 10,
        prefix: str = "regime_",
        date_column: Optional[str] = None,
    ) -> "Recipe":
        """
        Label regimes from an expanding window that ends at the current row.

        ``step_detect_regime`` fits ruptures once on the whole series, so a
        later level shift can relabel earlier rows. This step fits one window
        per row, using only values at positions ``<= t``, and writes the
        segment of that window's last point. Output names are
        ``f"{prefix}{column}"`` (default ``regime_``). Run both steps only
        with different prefixes, or the columns collide.

        Args:
            columns: Columns to analyze for regime changes (None = all numeric)
            model: Ruptures cost model ("l2", "l1", "rbf", "normal", "ar")
            n_bkps: Number of breakpoints (None = penalty-based Pelt)
            penalty: Penalty for Pelt detection (higher = fewer breakpoints)
            min_size: Minimum segment size. Rows before the first window take
                that first window's label.
            prefix: Prefix for output column names
            date_column: Accepted for parity with ``step_detect_regime``.
                Labels follow frame order. The step does not sort on this column.

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_detect_regime_causal(
            ...     columns=['sales'],
            ...     model='l2',
            ...     n_bkps=1,
            ...     min_size=5,
            ... )
        """
        from py_recipes.steps.step_regime_causal import StepDetectRegimeCausal

        return self.add_step(
            StepDetectRegimeCausal(
                columns=columns,
                model=model,
                n_bkps=n_bkps,
                penalty=penalty,
                min_size=min_size,
                prefix=prefix,
                date_column=date_column,
            )
        )

    def step_detrend(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        method: str = "linear",
        breakpoints: Union[int, List[int]] = 0,
    ) -> "Recipe":
        """
        Remove trend from time series.

        Fits and subtracts linear or constant trend.

        Args:
            columns: Columns to detrend (None = all numeric)
            method: 'linear' or 'constant'
            breakpoints: 0 for single line, int for number of breaks, list for positions

        Returns:
            Self for method chaining

        Examples:
            >>> rec = recipe().step_detrend(
            ...     columns=['sales'],
            ...     method='linear'
            ... )
        """
        from py_recipes.steps.timeseries_transformations import StepDetrend

        return self.add_step(StepDetrend(columns=columns, method=method, breakpoints=breakpoints))

    def step_fractional_diff(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        d: Optional[float] = 0.5,
        auto_d: bool = False,
        d_range: Optional[List[float]] = None,
        stationarity_test: str = "adf",
        alpha: float = 0.05,
        threshold: float = 1e-5,
        window: Optional[int] = None,
        date_col: Optional[str] = None,
        group_col: Optional[str] = None,
        prefix: str = "frac_diff_",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Apply fractional differentiation to achieve stationarity while preserving memory.

        Uses Fixed-Width Window Fractional Differentiation (FFD) method to transform
        time series to be stationary while preserving long-term memory.

        Args:
            columns: Columns to differentiate (None = all numeric)
            d: Fractional differentiation order (0-1, default: 0.5). If None and auto_d=True, auto-calculates optimal d.
            auto_d: If True, automatically finds optimal d using stationarity tests (default: False)
            d_range: Range of d values to test when auto_d=True (default: [0.1, 0.2, ..., 0.9])
            stationarity_test: Test to use for stationarity ('adf' or 'kpss', default: 'adf')
            alpha: Significance level for stationarity test (default: 0.05)
            threshold: Threshold for determining optimal window (default: 1e-5)
            window: Window size for FFD (None = auto-determined)
            date_col: Optional date/time column for ordering
            group_col: Optional grouping column for panel data
            prefix: Prefix for created columns (default: 'frac_diff_')
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> # Manual d value
            >>> rec = recipe().step_fractional_diff(['price'], d=0.5, date_col='date')
            >>>
            >>> # Auto-calculate optimal d
            >>> rec = recipe().step_fractional_diff(['price'], auto_d=True, date_col='date')
            >>>
            >>> # Custom d range for testing
            >>> rec = recipe().step_fractional_diff(['price'], auto_d=True, d_range=[0.3, 0.4, 0.5, 0.6], date_col='date')
        """
        from py_recipes.steps.financial_ml import StepFractionalDiff

        return self.add_step(
            StepFractionalDiff(
                columns=columns,
                d=d,
                auto_d=auto_d,
                d_range=d_range,
                stationarity_test=stationarity_test,
                alpha=alpha,
                threshold=threshold,
                window=window,
                date_col=date_col,
                group_col=group_col,
                prefix=prefix,
            )
        )

    def step_permutation_entropy(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        window: Optional[int] = None,
        order: int = 3,
        normalize: bool = True,
        date_col: Optional[str] = None,
        group_col: Optional[str] = None,
        prefix: str = "perm_entropy_",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Calculate permutation entropy for time series.

        Measures complexity and predictability of time series by analyzing ordinal patterns.
        More robust to noise than Shannon entropy.

        Args:
            columns: Columns to calculate entropy for (None = all numeric)
            window: Rolling window (None = full series)
            order: Order of permutations (default: 3)
            normalize: Whether to normalize entropy (default: True)
            date_col: Optional date/time column for ordering
            group_col: Optional grouping column for panel data
            prefix: Prefix for created columns (default: 'perm_entropy_')
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_permutation_entropy(['returns'], window=60, order=3)
            >>> rec = recipe().step_permutation_entropy(order=4, normalize=False)
        """
        from py_recipes.steps.financial_ml import StepPermutationEntropy

        return self.add_step(
            StepPermutationEntropy(
                columns=columns,
                window=window,
                order=order,
                normalize=normalize,
                date_col=date_col,
                group_col=group_col,
                prefix=prefix,
            )
        )

    def step_weight_time_decay(
        self,
        date_col: str,
        decay_rate: float = 0.1,
        method: Literal["linear", "exponential", "piecewise"] = "exponential",
        base_weight: float = 1.0,
        weight_col_name: str = "weight",
        group_col: Optional[str] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Apply time decay weighting to observations.

        Assigns higher weights to more recent observations, reflecting the adaptive
        nature of financial markets.

        Args:
            date_col: Date/time column for determining observation age
            decay_rate: Decay rate (higher = faster decay, default: 0.1)
            method: Decay method - 'linear', 'exponential', or 'piecewise' (default: 'exponential')
            base_weight: Base weight for oldest observations (default: 1.0)
            weight_col_name: Name for the weight column (default: 'weight')
            group_col: Optional grouping column for panel data
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_weight_time_decay('date', decay_rate=0.1, method='exponential')
            >>> rec = recipe().step_weight_time_decay('date', decay_rate=0.2, method='linear')
        """
        from py_recipes.steps.financial_ml import StepWeightTimeDecay

        return self.add_step(
            StepWeightTimeDecay(
                date_col=date_col,
                decay_rate=decay_rate,
                method=method,
                base_weight=base_weight,
                weight_col_name=weight_col_name,
                group_col=group_col,
            )
        )

    def step_vmd(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        K: int = 3,
        alpha: float = 2000.0,
        tau: float = 0.0,
        tol: float = 1e-7,
        max_iter: int = 500,
        init: int = 1,
        drop_original: bool = False,
        prefix: Optional[str] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Variational Mode Decomposition for multi-scale features.

        Decomposes time series columns into K intrinsic mode functions (IMFs).

        Args:
            columns: Time series columns to decompose.
            K: Number of modes (IMFs) to extract.
            alpha: Bandwidth constraint penalty.
            tau: Noise tolerance.
            tol: Convergence tolerance.
            max_iter: Maximum ADMM iterations.
            init: Initialization: 0=zeros, 1=uniform, 2=random.
            drop_original: Whether to drop original columns.
            prefix: Prefix for new column names.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.vmd import StepVMD

        return self.add_step(
            StepVMD(
                columns=columns,
                K=K,
                alpha=alpha,
                tau=tau,
                tol=tol,
                max_iter=max_iter,
                init=init,
                drop_original=drop_original,
                prefix=prefix,
                skip=skip,
                id=id,
            )
        )

    def step_lag_auto(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        outcome: Optional[str] = None,
        max_lag: int = 20,
        alpha: float = 0.05,
        method: str = "acf",
        min_lags: int = 1,
        max_lags: Optional[int] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Automatically select and create lag features via ACF/PACF/CCF significance.

        Identifies statistically significant lags using autocorrelation (ACF),
        partial autocorrelation (PACF), or cross-correlation with the outcome (CCF),
        then creates ``<col>_lag_<n>`` features for those lags only.

        Args:
            columns: Columns to create auto-lags for. If None, uses all numeric columns.
            outcome: Outcome variable for cross-correlation analysis. Required when method='ccf'.
            max_lag: Maximum lag to test for significance.
            alpha: Significance level for the ACF/PACF/CCF confidence intervals.
            method: Lag-selection method: 'acf', 'pacf', or 'ccf'.
            min_lags: Minimum number of lags to select per feature.
            max_lags: Maximum number of lags to select per feature (None = no cap).
            skip: Skip this step during prep/bake.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.timeseries_auto import StepLagAuto

        return self.add_step(
            StepLagAuto(
                columns=columns,
                outcome=outcome,
                max_lag=max_lag,
                alpha=alpha,
                method=method,
                min_lags=min_lags,
                max_lags=max_lags,
                skip=skip,
                id=id,
            )
        )

    def step_degree_days(
        self,
        temperature_column: str = "temperature",
        kind: str = "hdd",
        base: Optional[float] = None,
        base_grid: Optional[List[float]] = None,
        outcome: Optional[str] = None,
        alpha: float = 0.05,
        suffix: Optional[str] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Add heating/cooling degree days; base chosen by fit unless ``base`` is given.

        Supervised. The prepared step exposes ``diagnostics`` including the kink test
        (does a hinge beat linear temperature?).
        """
        from py_recipes.steps.degree_days import StepDegreeDays

        return self.add_step(
            StepDegreeDays(
                temperature_column, kind, base, base_grid, outcome, alpha, suffix, skip, id
            )
        )

    def step_ragged_edge(
        self,
        date_column: Optional[str] = None,
        rule: str = "M",
        as_of: Optional[Union[str, Any]] = None,
        agg: Union[str, Dict[str, str]] = "mean",
        columns: Union[None, str, List[str], Callable] = None,
        group_by: Union[None, str, List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
        date_col: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> "Recipe":
        """Aggregate to ``rule`` periods using only observations dated <= ``as_of``.

        The date column is ``date_column`` (default ``"date"``); ``date_col`` and
        ``time_column`` are accepted aliases.
        """
        from py_recipes.steps.ragged_edge import StepRaggedEdge

        date_column = _resolve_date_column_name(
            "step_ragged_edge",
            date_column=date_column,
            date_col=date_col,
            time_column=time_column,
            default="date",
        )

        return self.add_step(
            StepRaggedEdge(date_column, rule, as_of, agg, columns, group_by, skip, id)
        )

    def step_inverse_log(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        smearing: Union[float, str] = 1.0,
        residual_column: Optional[str] = None,
        offset: float = 0.0,
        suffix: str = "_orig",
        inplace: bool = False,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Back-transform log-scale columns with optional Duan smearing (``smearing='duan'``)."""
        from py_recipes.steps.smearing import StepInverseLog

        return self.add_step(
            StepInverseLog(columns, smearing, residual_column, offset, suffix, inplace, skip, id)
        )

    def step_spectral(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        fft_coefficients: int = 10,
        include_phase: bool = False,
        welch_psd: bool = True,
        welch_nperseg: Optional[int] = None,
        spectral_entropy: bool = True,
        dominant_frequencies: int = 3,
        band_powers: Optional[List[tuple]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Extract frequency-domain (FFT / spectral) features from numeric columns.

        Computes FFT magnitude (and optional phase) coefficients, Welch power
        spectral density, dominant frequencies, band powers, and spectral entropy.
        Each feature is a per-column scalar broadcast to all rows.

        Args:
            columns: Columns to extract spectral features from. If None, uses all numeric predictors.
            fft_coefficients: Number of FFT magnitude coefficients to include as features.
            include_phase: Whether to also include FFT phase coefficients.
            welch_psd: Whether to compute Welch power spectral density features.
            welch_nperseg: Segment length for Welch PSD. If None, uses len(data) // 4.
            spectral_entropy: Whether to compute spectral entropy of the magnitude spectrum.
            dominant_frequencies: Number of dominant frequencies (by power) to extract.
            band_powers: Frequency bands as a list of (low, high) tuples to compute band power for.
            skip: Skip this step during prep/bake.
            id: Unique identifier for this step.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.spectral import StepSpectral

        return self.add_step(
            StepSpectral(
                columns=columns,
                fft_coefficients=fft_coefficients,
                include_phase=include_phase,
                welch_psd=welch_psd,
                welch_nperseg=welch_nperseg,
                spectral_entropy=spectral_entropy,
                dominant_frequencies=dominant_frequencies,
                band_powers=band_powers,
                skip=skip,
                id=id,
            )
        )

    def step_tsfresh(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        id_column: Optional[str] = None,
        time_column: Optional[str] = None,
        feature_set: str = "efficient",
        select_features: bool = True,
        outcome: Optional[str] = None,
        fdr_level: float = 0.05,
        n_jobs: int = 1,
        disable_progressbar: bool = True,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Automated time series feature extraction using tsfresh.

        Extracts statistical, temporal, and frequency-domain features from
        time series columns, with optional hypothesis-test-based feature
        selection against the outcome.

        Args:
            columns: Columns to extract features from. Defaults to all numeric.
            id_column: Column identifying time series instances (panel data).
            time_column: Column containing the time index. Uses row index if None.
            feature_set: 'minimal' (~10), 'efficient' (~100), or 'comprehensive' (~800).
            select_features: Use tsfresh hypothesis-test feature selection.
            outcome: Outcome variable for selection. Required if select_features=True.
            fdr_level: False discovery rate for selection (Benjamini-Hochberg).
            n_jobs: Parallel jobs for extraction (-1 = all cores).
            disable_progressbar: Disable the tsfresh progress bar.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.tsfresh_integration import StepTsfresh

        return self.add_step(
            StepTsfresh(
                columns=columns,
                id_column=id_column,
                time_column=time_column,
                feature_set=feature_set,
                select_features=select_features,
                outcome=outcome,
                fdr_level=fdr_level,
                n_jobs=n_jobs,
                disable_progressbar=disable_progressbar,
                skip=skip,
                id=id,
            )
        )

    def step_wavelet(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        wavelet: str = "db4",
        level: int = 4,
        features: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Extract wavelet transform features (time-frequency decomposition).

        Decomposes numeric columns via discrete wavelet transform (PyWavelets)
        and extracts per-level statistics from the coefficients.

        Args:
            columns: Columns to extract wavelet features from. Defaults to
                all numeric predictors when omitted.
            wavelet: Wavelet family (e.g. 'db4', 'haar', 'sym5', 'coif3').
            level: Decomposition level.
            features: Features to extract from coefficients; any of
                'energy', 'entropy', 'mean', 'std'. Defaults to
                ['energy', 'entropy'].
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.spectral import StepWavelet

        if features is None:
            features = ["energy", "entropy"]
        return self.add_step(
            StepWavelet(
                columns=columns,
                wavelet=wavelet,
                level=level,
                features=features,
                skip=skip,
                id=id,
            )
        )

    def step_breakpoint_dummies(
        self,
        columns: Union[None, str, List[str], Callable] = None,
        n_breakpoints: Union[int, str] = "auto",
        method: str = "pelt",
        cost_model: str = "l2",
        min_segment_size: int = 10,
        penalty: Optional[float] = None,
        encoding: str = "dummies",
        drop_original: bool = False,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """Create dummy features from structural breakpoints.

        Detects structural breakpoints in numeric predictors and creates
        segment membership features.

        Args:
            columns: Numeric columns to analyze. Default: all numeric.
            n_breakpoints: Number of breakpoints ('auto' or int).
            method: Detection algorithm ('pelt', 'binseg', 'bottomup', 'window').
            cost_model: Cost function ('l2', 'l1', 'rbf', 'normal').
            min_segment_size: Minimum observations per segment.
            penalty: Penalty for adding breakpoints (used with 'auto').
            encoding: Output encoding ('dummies' or 'ordinal').
            drop_original: Whether to drop original columns.
            skip: Skip this step.
            id: Unique identifier.

        Returns:
            Self for method chaining.
        """
        from py_recipes.steps.breakpoint_dummies import StepBreakpointDummies

        return self.add_step(
            StepBreakpointDummies(
                columns=columns,
                n_breakpoints=n_breakpoints,
                method=method,
                cost_model=cost_model,
                min_segment_size=min_segment_size,
                penalty=penalty,
                encoding=encoding,
                drop_original=drop_original,
                skip=skip,
                id=id,
            )
        )
