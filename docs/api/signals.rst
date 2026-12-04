py-signals
==========

..
   api-read-next:start

The import name is ``py_signals``. ``align`` joins a vintaged forecast to a forward curve.

* :doc:`Simulating trades from signals <../examples/simulating_trades_from_signals>`
* Textbook chapter ``51-signals-core-concepts`` (Signals core concepts)
* Textbook chapter ``100-simulating-trades-from-signals`` (Simulating trades from signals)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   VintagedForecast(data: 'pd.DataFrame', validate: 'bool' = True, product_type: "Literal['outright', 'spread', 'margin']" = 'outright', allow_look_ahead: 'bool' = False, grouped: 'bool' = False) -> 'None'
       Fundamental model forecast with vintage discipline. This class represents model forecasts with explicit vintage tracking to ensure no look-ahead bias. It enforces that data_vintage <= observation_date for all rows, en...
   ForwardCurve(data: 'pd.DataFrame', observation_date_col: 'str', target_period_col: 'str', value_col: 'str', roll_convention: 'str' = 'last_business_day', calendar: 'str | None' = None, product_type: "Literal['outright', 'spread', 'margin']" = 'outright', grouped: 'bool' = False) -> 'None'
       Represents forward/futures prices with roll convention handling. This class manages forward curve data with observation dates, target periods, and values. It supports multiple roll conventions for futures contracts an...
   Settlements(data: 'pd.DataFrame', product_type: "Literal['outright', 'spread', 'margin']" = 'outright', grouped: 'bool' = False) -> 'None'
       Settlement prices for completed delivery periods. Supports revision tracking (preliminary vs final settlements) and provides immutable transformations for filtering and querying settlement data. Parameters ----------...
   DivergencePanel(data: 'pd.DataFrame', validate: 'bool' = True) -> 'None'
       Main container for aligned fundamental-forward data with divergence. This is the primary user-facing class after alignment. It holds aligned fundamental-forward data with computed divergence values and provides compre...
   Cohort(target_period: 'str', data: 'pd.DataFrame') -> 'None'
       Single settlement month tracked through time. Tracks how divergence for a specific settlement month (target_period) evolves from early observation horizons through to settlement. Parameters ---------- target_period :...
   CohortCollection(cohorts: 'list[Cohort]') -> 'None'
       Collection of cohorts for aggregate analysis. Manages multiple cohorts and provides methods for filtering and analyzing convergence patterns across settlement months. Parameters ---------- cohorts : list[Cohort] List...
   align(fundamentals: 'VintagedForecast', forwards: 'ForwardCurve', settlements: 'Settlements | None' = None, *, match_on: 'list[str] | None' = None, vintage_lag_days: 'int' = 0, how: 'str' = 'inner', validate: 'bool' = True, compute_divergence: 'str | bool' = 'simple', allow_look_ahead: 'bool' = False) -> 'DivergencePanel'
       Align fundamental forecasts with forward curve prices. This function merges VintagedForecast data with ForwardCurve data, optionally including Settlements, to create a DivergencePanel for analysis. It enforces vintage...
   simulate_trades(panel, entry_horizon: 'int', entry_threshold: 'float', cost_per_trade: 'float' = 0.0, exit_fraction: 'float' = 0.5, stop_multiple: 'float' = 2.0, slippage_frac: 'float' = 0.0, entry_date_range: 'tuple | None' = None) -> 'TradeResult'
       Simulate one spread position per (group, target period). Parameters ---------- panel : DivergencePanel or DataFrame A ''DivergencePanel'' or its ''to_dataframe()'' frame (optionally with a ''group'' column and stacked...
   default_trade_params(panel, tuning_fraction: 'float' = 0.75, entry_horizon: 'int | None' = None) -> 'dict'
       Data-scaled default parameters computed on the TUNING slice only. ''panel'' is a ''DivergencePanel'' or its ''to_dataframe()'' frame; the keyword ''panel_df='' is a deprecated alias (''DeprecationWarning''). entry_thr...
   random_entry_baseline(result: 'TradeResult', n_sims: 'int' = 1000, seed: 'int | None' = 0) -> 'dict'
       Compare a simulation to random entries with the same trade count. Each simulation draws ''n_trades'' of the same candidate target periods (all candidates, not only those above threshold) with random direction, applies...
   split_as_of_dates(panel, tuning_fraction: 'float' = 0.75)
       Return ''(cutoff, tuning_mask)'': the first ''tuning_fraction'' of distinct as-of dates are the tuning slice (''observation_date <= cutoff''); the rest is the holdout. Parameters ---------- panel : DivergencePanel or...
   TradeResult(ledger: 'pd.DataFrame', metrics: 'dict', params: 'dict', skipped_incomplete: 'int' = 0, n_candidates: 'int' = 0, _paths: 'list' = <factory>) -> None
       Output of :func:'simulate_trades'.
   assess_signal(panel: 'DivergencePanel', target_period: 'str', *, as_of: 'pd.Timestamp | str | None' = None, observation_date: 'pd.Timestamp | str | None' = None, reference_price: 'float | None' = None, regime_aware: 'bool' = True, relative_threshold: 'float | None' = None, absolute_threshold: 'float | None' = None, convergence_threshold: 'float | None' = None, pooling: "Literal['pooled', 'hierarchical']" = 'pooled', group: 'str | None' = None) -> 'AssessmentResult'
       Assess signal for a specific observation. Convenience function that creates an assessor and assesses in one step. Parameters ---------- panel : DivergencePanel Panel with computed divergence target_period : str Target...
   assess_signal_evolution(panel: 'DivergencePanel', target_period: 'str', start_date: 'str | pd.Timestamp | None' = None, end_date: 'str | pd.Timestamp | None' = None, freq: 'str' = 'MS') -> 'pd.DataFrame'
       Track signal assessment evolution over time for a fixed target. Generates point-in-time snapshots of ''assess_signal'' at regular intervals, showing how the recommendation, confidence, and key metrics change as the ta...
   AssessmentResult(observation_date: 'pd.Timestamp', target_period: 'str', horizon: 'int', current_divergence: 'float', recommendation: 'Recommendation', confidence: 'Confidence', direction: 'SignalDirection', strength: 'SignalStrength', historical_context: 'HistoricalContext', convergence_probability: 'float', expected_return: 'float', risk_reward_ratio: 'float', key_factors: 'list[str]' = <factory>, warnings: 'list[str]' = <factory>, convergence_posterior: 'BetaPosterior | HierarchicalPosterior | None' = None, statistical_significance: 'float' = 0.0, economic_significance: 'float' = 0.0, regime_break_detected: 'bool' = False, relative_threshold: 'float' = 0.5, absolute_threshold: 'float' = 0.5, pooling: 'str' = 'pooled', calibration_ece: 'float | None' = None) -> None
       Complete signal assessment result. Attributes ---------- observation_date : pd.Timestamp Date of assessment target_period : str Target period assessed horizon : int Relative horizon current_divergence : float Current...
   SignalAssessor(panel: 'DivergencePanel', convergence_threshold: 'float | None' = None, strong_signal_threshold: 'float' = 2.5, moderate_signal_threshold: 'float' = 1.5, min_historical_cohorts: 'int' = 10, reference_price: 'float | None' = None, capture_rate: 'float | None' = None, risk_expansion: 'float' = 0.5, regime_aware: 'bool' = True, regime_window: 'int' = 24, regime_threshold: 'float' = 4.0, regime_metric: 'str' = 'mean_divergence', regime_recency: 'int' = 6, *, relative_threshold: 'float | None' = None, absolute_threshold: 'float | None' = None, pooling: "Literal['pooled', 'hierarchical']" = 'pooled') -> 'None'
       Comprehensive signal assessment combining multiple analyses. Parameters ---------- panel : DivergencePanel Panel with computed divergence relative_threshold : float, default 0.5 **Relative** fraction in ''(0, 1)'' pas...
   Recommendation(*values)
       Trading recommendation (9-value detailed API). For a simplified view use .trade_action (TradeAction) and .direction (SignalDirection).
   Confidence(*values)
       Confidence level in assessment.
   TradeAction(*values)
       Simplified trade action (practitioner shortcut).
   TidySignalsError <type>
       Base exception for py-tidysignals.
   VintageIntegrityError(message: str, violations: list[dict] | None = None)
       Raised when vintage discipline is violated (look-ahead detected). This occurs when data_vintage > observation_date for any row, indicating that data was used before it was actually available. Attributes ---------- mes...
   AlignmentError(message: str, details: dict | None = None)
       Raised when alignment fails. This can occur when: - No matching rows found between fundamentals and forwards - Mismatched date ranges - Missing required columns Attributes ---------- message : str Description of the a...
   InsufficientDataError(message: str, required: int | None = None, actual: int | None = None)
       Raised when insufficient data for analysis. This occurs when: - Too few observations for statistical tests - Missing required horizons - Incomplete cohorts when complete ones are required Attributes ---------- message...
   ConfigurationError(message: str, parameter: str | None = None)
       Raised for invalid configuration. This occurs when: - Invalid parameter combinations - Mutually exclusive options both specified - Missing required parameters Also subclasses the built-in ''ValueError'' so that code (...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_signals.VintagedForecast
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.ForwardCurve
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.Settlements
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.DivergencePanel
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.Cohort
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.CohortCollection
   :no-members:
   :no-inherited-members:

.. autofunction:: py_signals.align

.. autofunction:: py_signals.simulate_trades

.. autofunction:: py_signals.default_trade_params

.. autofunction:: py_signals.random_entry_baseline

.. autofunction:: py_signals.split_as_of_dates

.. autoclass:: py_signals.TradeResult
   :no-members:
   :no-inherited-members:

.. autofunction:: py_signals.assess_signal

.. autofunction:: py_signals.assess_signal_evolution

.. autoclass:: py_signals.AssessmentResult
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.SignalAssessor
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.Recommendation
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.Confidence
   :no-members:
   :no-inherited-members:

.. autoclass:: py_signals.TradeAction
   :no-members:
   :no-inherited-members:

.. autoexception:: py_signals.TidySignalsError
   :no-members:
   :no-inherited-members:

.. autoexception:: py_signals.VintageIntegrityError
   :no-members:
   :no-inherited-members:

.. autoexception:: py_signals.AlignmentError
   :no-members:
   :no-inherited-members:

.. autoexception:: py_signals.InsufficientDataError
   :no-members:
   :no-inherited-members:

.. autoexception:: py_signals.ConfigurationError
   :no-members:
   :no-inherited-members:

..
   api-autodoc-missing:end
