# Py-Tidymodels Textbook Extras: Chapter Plan (24-32)

This document outlines 9 new comprehensive chapters covering advanced and specialized features of py-tidymodels not yet covered in the first 23 chapters.

---

## Chapter 24: Panel Data and Nested Modeling

**Learning Objectives:**
- Understand panel/grouped data structures and nested modeling approaches
- Fit separate models per group (nested modeling)
- Implement fixed/random effects estimation
- Compare global vs group-aware preprocessing
- Extract and interpret per-group results

**Sections:**
1. Panel Data Fundamentals
   - Definition: Multiple observations per group/entity/location over time
   - Examples: Sales by store, Stock returns by ticker, Air quality by city
   - Data structure requirements and validation

2. Nested Modeling with `Workflow.fit_nested()`
   - Separate model per group concept
   - Function signature:
     ```python
     fit_nested(
         data: pd.DataFrame,
         group_col: str,
         prop: float = 0.8,
         date_column: Optional[str] = None,
         target: Optional[str] = None,
         drop_na_target: bool = True,
         per_group_prep: bool = True,
         n_jobs: int = 1,
         verbose: int = 0
     ) -> NestedWorkflowFit
     ```
   - Per-group vs global preprocessing: When to use each
   - Balancing computation (per_group_prep=False for many groups)

3. Panel Regression Model
   - `panel_reg()` model specification with fixed/random effects
   - Effect types: fixed effects, random intercepts, random slopes
   - Engine selection and implementation details
   - Use cases: Controlling for unobserved heterogeneity

4. NestedWorkflowFit Class and Methods
   - Key attributes:
     - `group_col`: Grouping variable name
     - `group_fits`: Dict mapping group → ModelFit
     - `group_recipes`: Dict mapping group → fitted Recipe
     - `group_train_data`, `group_test_data`: Per-group splits
   - Key methods:
     - `predict(data)`: Per-group predictions
     - `evaluate(test_data, metrics=None)`: Per-group metrics
     - `extract_outputs()`: Per-group outputs/coefficients/stats
     - `conformal_predict()`: Per-group conformal intervals
     - `forecast()`: Per-group h-step forecasts
     - `get_feature_comparison()`: Rank features across groups
     - `explain()`: SHAP values per group
     - `reconcile()`: Hierarchical reconciliation

5. Extracting and Comparing Per-Group Results
   - `extract_outputs()` with reconciliation
   - Comparison tables and visualizations
   - `get_feature_comparison()` with ranking

6. Practical Example: Multi-Location Forecasting
   - Real-world scenario with multiple stores
   - Data preparation and validation
   - Model fitting and evaluation
   - Group-specific insights

**Key Classes/Functions:**
- `Workflow.fit_nested()`
- `NestedWorkflowFit` (all methods above)
- `panel_reg()` model
- `panel_reg(effects="fixed")`, `panel_reg(effects="random")`

**Source Files:**
- `py_workflows/workflow.py` (NestedWorkflowFit: lines 2033-3413)
- `py_parsnip/models/panel_reg.py`

---

## Chapter 25: Advanced Feature Selection

**Learning Objectives:**
- Master multiple feature selection strategies
- Understand supervised vs unsupervised selection
- Implement ensemble selection for stability
- Apply regime-aware selection for non-stationary data
- Assess feature stability across models

**Sections:**
1. Feature Selection Landscape
   - Categories: correlation, variance, supervised, genetic, ensemble
   - Trade-offs: Interpretability, computation, stability
   - When to apply: EDA, preprocessing, model tuning

2. Basic and Supervised Selection
   - Filter-based: VIF, p-value, variance filters
   - Supervised: SHAP, permutation importance, RF importance, mutual info
   - `step_select_vif()`: Multicollinearity detection
   - `step_select_pvalue()`: Statistical significance filtering
   - Boruta algorithm via `step_select_boruta()`

3. Advanced Supervised Selection
   - LOFO (Leave-One-Feature-Out)
   - Stability selection (cross-validation stability)
   - Granger causality (time series)
   - Stepwise regression and probe selection

4. Genetic Algorithm Selection
   - `step_select_genetic_algorithm()` for single/multi-objective optimization
   - Single-objective: Maximize R², minimize RMSE
   - Multi-objective NSGA-II: Pareto frontier of models
   - Population, mutation, crossover tuning
   - Selection strategies: roulette wheel, SUS, tournament

5. Ensemble Selection Methods
   - Voting ensemble: Multiple selection methods
   - Borda count rank aggregation
   - Consensus Boruta: Robust feature voting
   - Aggregator: Combine heterogeneous selectors
   - Regime-aware: Non-stationary data handling

6. Screening and Filtering
   - Two-stage screening: Fast filter → slow refined
   - Outlier detection integration
   - Column-wise selection vs interactions

7. Practical Example: Financial Feature Selection
   - Time series with drift and regime changes
   - Ensemble selection across 5 methods
   - Stability assessment

**Key Classes/Functions:**
- `step_select_vif(threshold=5)`
- `step_select_pvalue(threshold=0.05)`
- `step_select_shap()` (supervised SHAP-based)
- `step_select_permutation()` (RF importance, time series CV)
- `step_select_boruta()`
- `step_select_genetic_algorithm(objective="rmse", multi_objective=False)`
- `step_select_stability()` (CV-based stability)
- `step_select_lofo()` (leave-one-feature-out)
- `step_select_granger()` (Granger causality)
- `step_select_stepwise()`
- `step_select_ensemble(methods=[...], voting="hard")`
- `step_select_consensus_boruta()`
- `step_select_aggregator(selectors=[...])`
- `step_select_regime_aware()`
- `step_select_screening(fast=[...], refined=[...])`

**Source Files:**
- `py_recipes/steps/feature_selection.py`
- `py_recipes/steps/feature_selection_advanced.py`
- `py_recipes/steps/genetic_selection.py`
- `py_recipes/steps/ensemble_selection.py`
- `py_recipes/steps/advanced_selection.py`
- `py_recipes/steps/practical_selection.py`

---

## Chapter 26: Causal Inference

**Learning Objectives:**
- Distinguish causal vs predictive modeling
- Apply causal forests for heterogeneous treatment effects
- Estimate treatment effects and CATE (Conditional ATE)
- Implement meta-learners (T, S, X)
- Validate causal assumptions

**Sections:**
1. Causal vs Predictive Modeling
   - DAGs and causal graphs
   - Confounders, mediators, colliders
   - When you need causal inference
   - py-tidymodels integration

2. Causal Forest Model
   - `causal_forest()` specification
   - econml CausalForestDML engine
   - Treatment effect heterogeneity
   - CATE (Conditional Average Treatment Effect)
   - Three-DataFrame output: outputs, coefficients, stats

3. Meta-Learners
   - T-Learner: Separate models for treatment/control
   - S-Learner: Single model with treatment as feature
   - X-Learner: Cross-fitting meta-learner
   - Implementation via `py_causal` package
   - When to use each

4. Treatment Effect Estimation
   - `estimate_ate()`: Average Treatment Effect
   - `estimate_cate()`: Conditional ATE by subgroup
   - Confidence intervals and bootstrap
   - Sensitivity to unobserved confounding

5. Causal Diagnostics
   - `balance_check()`: Covariate balance assessment
   - `overlap_check()`: Propensity score overlap
   - `refutation_test()`: Placebo/falsification tests
   - Unconfoundedness assumption validation

6. Visualization and Interpretation
   - `plot_cate_distribution()`: Effect heterogeneity
   - `plot_treatment_balance()`: Pre-post balance
   - `plot_propensity_overlap()`: Common support assessment
   - Effect heterogeneity exploration

7. Practical Example: A/B Test Analysis
   - Randomized treatment assignment
   - Heterogeneous effects by customer segment
   - Diagnostics and sensitivity

**Key Classes/Functions:**
- `causal_forest()` model specification
- `CausalEstimate` class
- `TLearner(model_spec=linear_reg())`
- `SLearner(model_spec=boost_tree())`
- `XLearner(model_spec=linear_reg())`
- `estimate_ate(treatment, outcome, confounders=[...])`
- `estimate_cate(treatment, outcome, confounders=[], effect_modifiers=[])`
- `balance_check(data, treatment, covariates)`
- `overlap_check(data, treatment, confounders)`
- `refutation_test(estimator, treatment, outcome, placebo_var)`
- `plot_cate_distribution()`, `plot_treatment_balance()`, `plot_propensity_overlap()`

**Source Files:**
- `py_causal/__init__.py`
- `py_causal/meta_learners.py` (TLearner, SLearner, XLearner, CausalEstimate)
- `py_causal/effects.py` (estimate_ate, estimate_cate)
- `py_causal/diagnostics.py` (balance_check, overlap_check, refutation_test)
- `py_causal/visualizations.py`
- `py_parsnip/models/causal_forest.py`
- `py_parsnip/engines/econml_causal_forest.py`

---

## Chapter 27: Model Storytelling and Reporting

**Learning Objectives:**
- Generate stakeholder-friendly explanations
- Create interactive dashboards for non-technical audiences
- Distinguish causal vs predictive relationships
- Generate feature importance narratives
- Export reports (HTML/PDF/PPTX)

**Sections:**
1. Storytelling Principles
   - Audience-centric explanations
   - Causal vs predictive language
   - Actionable insights extraction
   - Simplification without oversimplification

2. ModelStory Class
   - Single model narrative generation
   - Constructor: ModelStory(fit, data, target_col)
   - Analysis methods:
     - `analyze_importance()`: Feature importance with categories
     - `analyze_relationships()`: PDPs, ICE, ALE plots
     - `distinguish_causal_predictive()`: Causal classification
     - `analyze_interactions()`: Feature interactions
   - Narrative methods:
     - `generate_executive_summary()`: C-suite ready
     - `generate_feature_stories()`: Individual feature narratives
     - `get_analysis_summary()`: Structured findings
   - Visualization methods:
     - `plot_importance()`: Ranked features
     - `plot_relationships()`: Relationship visualizations
     - `create_dashboard()`: Interactive Dash app

3. Report Export
   - `export_report(format="html", path=None)`
   - HTML reports: Self-contained interactive
   - PDF reports: Print-ready with charts
   - PPTX reports: Executive presentations
   - Custom templates

4. StorySet: Multi-Model Comparison
   - Compare multiple models narratively
   - Methods:
     - `generate_all_stories()`: Individual stories
     - `compare_importance()`: Feature importance consensus
     - `identify_stable_features()`: Robust features
     - `generate_consensus_story()`: Aggregate narrative
     - `compare_relationships()`: Effect consistency
   - Agreement metrics and disagreement flagging

5. Feature Importance Analysis
   - Methods: auto, SHAP, permutation, coefficients
   - Importance categories: critical, moderate, minor
   - Robustness across methods
   - Feature interaction analysis

6. Causal Attribution
   - Causal vs predictive classification
   - Domain knowledge integration
   - Confounding consideration
   - Mediation effects

7. Practical Example: Sales Forecast Story
   - Model explanation for marketing team
   - Actionable recommendations
   - Multi-model comparison

**Key Classes/Functions:**
- `ModelStory.__init__(fit, data, target_col, causal_graph=None, domain_knowledge={})`
- `ModelStory.analyze_importance(method="auto", top_n=10)`
- `ModelStory.analyze_relationships()`
- `ModelStory.distinguish_causal_predictive()`
- `ModelStory.analyze_interactions()`
- `ModelStory.generate_executive_summary()`
- `ModelStory.generate_feature_stories()`
- `ModelStory.get_analysis_summary()`
- `ModelStory.plot_importance()`, `plot_relationships()`
- `ModelStory.create_dashboard()`, `export_report()`
- `StorySet.__init__(results, data, target_col)`
- `StorySet.generate_all_stories()`
- `StorySet.compare_importance()`, `identify_stable_features()`
- `StorySet.generate_consensus_story()`, `compare_relationships()`

**Source Files:**
- `py_story/story.py` (ModelStory: 18-890, StorySet: 893-1354)
- `py_story/analysis/` (importance, relationships, causal_attribution)
- `py_story/export/html_report.py`, `pdf_report.py`, `pptx_report.py`
- `py_story/visualizations/`

---

## Chapter 28: Vintage Backtesting

**Learning Objectives:**
- Understand point-in-time analysis and data vintages
- Implement vintage cross-validation
- Detect data revisions and drift
- Compare forecast accuracy over time
- Assess model stability in production conditions

**Sections:**
1. Vintage Data and Point-in-Time Analysis
   - Data revision tracking (as_of_date)
   - Observation date vs vintage date
   - Why vintages matter: Real production scenarios
   - Example: Economic forecasts vs actual revisions

2. VintageCV Class
   - Point-in-time backtesting splits
   - Constructor:
     ```python
     VintageCV(
         data, as_of_col, date_col,
         initial, assess, skip, lag,
         vintage_selection="latest"
     )
     ```
   - Time parameters: Strings ("2 years"), ints, Timedeltas
   - Vintage selection: "latest" vs "exact"
   - Iteration: training() and testing() splits

3. VintageSplit and VintageRSplit
   - Individual fold structure
   - Row-level data access
   - Train/test data with vintages

4. Backtest Results Analysis
   - BacktestResults class
   - Metrics: accuracy_over_time, rmse_by_horizon
   - Drift detection
   - Revision impact analysis

5. Backtesting Visualizations
   - `plot_accuracy_over_time()`: Model performance evolution
   - `plot_horizon_comparison()`: Error by forecast horizon
   - `plot_horizon_error_timeline()`: Forecast accuracy timeline
   - `plot_horizon_model_comparison()`: Multi-model horizons
   - `plot_vintage_drift()`: Data drift detection
   - `plot_revision_impact()`: Effect of revisions
   - `plot_residual_diagnostics()`: Residual analysis
   - `plot_forecast_vs_actual()`: Predictions vs reality
   - `plot_model_comparison_matrix()`: All models × metrics
   - `plot_confidence_intervals()`: Prediction intervals
   - `plot_vintage_cv_folds()`: Fold visualization

6. Integration with WorkflowSet
   - `fit_backtests()`: Parallel vintage backtesting
   - Multi-model vintage comparison
   - Best model by horizon

7. Practical Example: Economic Indicators
   - GDP/unemployment forecast with revisions
   - Vintage-aware evaluation
   - Drift detection over years

**Key Classes/Functions:**
- `VintageCV(data, as_of_col, date_col, initial, assess, skip, lag)`
- `VintageRSplit.training()`, `.testing()`
- `BacktestResults.collect_metrics()`, `.accuracy_over_time()`
- `plot_accuracy_over_time()`, `plot_horizon_comparison()`, `plot_horizon_error_timeline()`
- `plot_horizon_model_comparison()`, `plot_vintage_drift()`, `plot_revision_impact()`
- `plot_residual_diagnostics()`, `plot_forecast_vs_actual()`, `plot_model_comparison_matrix()`
- `plot_confidence_intervals()`, `plot_vintage_cv_folds()`

**Source Files:**
- `py_backtest/vintage_cv.py` (VintageCV: 16-214)
- `py_backtest/vintage_split.py` (VintageSplit, VintageRSplit)
- `py_backtest/backtest_results.py`
- `py_backtest/visualizations/backtest_plots.py` (all plot functions)

---

## Chapter 29: Experiment Tracking with MLflow

**Learning Objectives:**
- Track models and experiments systematically
- Register and version models
- Manage model lifecycle (dev → staging → production)
- Compare model versions and performance
- Deploy models with proper metadata

**Sections:**
1. MLflow Basics and Integration
   - Tracking experiments and runs
   - Parameters, metrics, artifacts
   - py-tidymodels custom flavor
   - Why systematic tracking matters

2. Custom Flavor for py-tidymodels
   - `save_model()`: Serialize ModelFit/WorkflowFit
   - Pickle serialization with blueprints
   - Conda environment specification
   - Input/output schema inference
   - Example:
     ```python
     from py_mlflow import save_model
     save_model(
         fit, 
         "models/my_model",
         conda_env="auto",
         signature="auto",
         input_example=X_train.iloc[:5]
     )
     ```

3. Model Registry and Versioning
   - `register_model()`: Register to model registry
   - `get_latest_model()`: Fetch current production
   - `transition_model_stage()`: dev → staging → prod
   - `compare_model_versions()`: Version comparison
   - `list_registered_models()`: Model inventory
   - Aliasing and version management

4. Auto-logging for Tuning
   - `tune_grid()` auto-logging
   - `fit_resamples()` auto-logging
   - Per-fold metrics tracking
   - Hyperparameter logging

5. Model Card Generation
   - Documentation standards
   - Performance summary
   - Training details
   - Limitations and recommendations

6. Monitoring and Deployment
   - Production monitoring: `predict()` logging
   - Drift detection
   - Retraining triggers
   - Model artifacts: blueprints, recipes, coefficients

7. Practical Example: Model Lifecycle
   - Experiment tracking through hyperparameter tuning
   - Best model registration
   - Staging and promotion
   - Performance comparison across versions

**Key Classes/Functions:**
- `save_model(model, path, conda_env, signature, input_example)`
- `register_model(model_uri, name, description)`
- `get_latest_model(name, stage="Production")`
- `transition_model_stage(name, version, stage)`
- `compare_model_versions(name, version1, version2)`
- `list_registered_models()`
- `delete_model_version()`, `delete_registered_model()`
- Auto-logging integration with tune_grid/fit_resamples

**Source Files:**
- `py_mlflow/flavor.py` (save_model)
- `py_mlflow/save_load.py`
- `py_mlflow/registry.py` (register, get_latest, transition, compare)
- `py_mlflow/model_card.py`
- `py_mlflow/monitoring.py`
- `py_mlflow/deployment.py`

---

## Chapter 30: Interactive Visualizations and Dashboards

**Learning Objectives:**
- Create publication-quality interactive plots
- Build interactive dashboards for exploration
- Customize themes and styling
- Integrate multiple visualization types
- Deploy dashboards for stakeholder access

**Sections:**
1. Interactive Plotting Philosophy
   - Plotly for interactivity: hover, zoom, select
   - Publication-quality by default
   - Responsive design
   - Theme consistency (Emerald dark/light)

2. Forecast Plots
   - `plot_forecast()`: Single series forecasts
   - `plot_forecast_multi()`: Multi-series comparison
   - Confidence intervals (conformal prediction)
   - Point estimates vs intervals
   - Interactive legend and hover info
   - Examples: ARIMA, Prophet, STL

3. Residual Diagnostics
   - `plot_residuals()`: 4-panel diagnostics
     - Histogram (normality)
     - Q-Q plot (normality)
     - Fitted vs residuals (heteroscedasticity)
     - Time series (autocorrelation)
   - `plot_acf()`: Autocorrelation with 95% CI bands
   - `plot_pacf()`: Partial autocorrelation
   - Significance bands for ARIMA diagnostics

4. Decomposition Plots
   - `plot_decomposition()`: STL components
     - Trend, seasonal, remainder
     - Interactive component selection
   - `plot_forecast_components()`: Model-specific components
     - ARIMA fitted/residuals
     - Prophet trend/seasonal

5. Model Comparison Plots
   - `plot_model_comparison()`: Multiple models × metrics
     - Bar charts (categorical metrics)
     - Heatmaps (rich comparisons)
     - Radar charts (multi-metric profiles)
   - Performance ranking and highlight

6. Correlation Analysis
   - `plot_correlation()`: Heatmap with dendrograms
   - `plot_correlation_pairs()`: Scatter pairs with trend
   - Clustering and reordering
   - Significance annotations

7. Hyperparameter Tuning Plots
   - `plot_tune_results()`: Multiple visualization types
     - Line plot: Parameter path
     - Scatter: 2D parameter space
     - Heatmap: Parameter grid
     - Parallel coordinates: Many parameters
   - Interactive parameter selection

8. Dashboard Creation
   - `create_dashboard()` and `run_dashboard()`
   - Components: EDA, model details, comparison, traffic lights
   - Dash callbacks for interactivity
   - Theme switching (light/dark)
   - Real-time metric updates

9. Theming and Customization
   - Emerald color palette
   - CSS variables for light/dark modes
   - Custom color schemes
   - Matplotlib/Plotly integration

10. Practical Example: Financial Dashboard
    - Multi-instrument forecasts
    - Risk metrics heatmaps
    - Model comparison table
    - Interactive drill-down

**Key Classes/Functions:**
- `plot_forecast(fit, data, conf_int=True, style="line")`
- `plot_forecast_multi(fits_dict, data, normalize=False)`
- `plot_residuals(fit, data, type="all")`
- `plot_acf(series, nlags=40)`, `plot_pacf(series, nlags=40)`
- `plot_decomposition(fit, data, type="stl")`
- `plot_forecast_components(fit, data)`
- `plot_model_comparison(results, type="bar")`
- `plot_correlation(data, method="pearson")`
- `plot_correlation_pairs(data, columns=None)`
- `plot_tune_results(tune_results, type="line")`
- `create_dashboard(fit, data, title="Dashboard")`, `run_dashboard()`

**Source Files:**
- `py_visualize/forecast.py`
- `py_visualize/residuals.py`
- `py_visualize/decomposition.py`
- `py_visualize/comparison.py`
- `py_visualize/correlation.py`
- `py_visualize/tuning.py`
- `py_visualize/dash/` (dashboards, themes, callbacks)
- `py_visualize/themes.py`

---

## Chapter 31: Financial Time Series Analysis

**Learning Objectives:**
- Engineer financial indicators (oscillators, volatility, trend)
- Apply technical analysis for feature engineering
- Build financial forecasting workflows
- Handle panel financial data (multi-asset)
- Optimize for financial-specific metrics

**Sections:**
1. Financial Data Characteristics
   - Non-stationarity and drift
   - Volume, volatility, regime changes
   - OHLCV format (Open, High, Low, Close, Volume)
   - Multi-asset panel data

2. Technical Indicators via Recipe Steps
   - Price-based features engineering
   - Integration with py-recipes pipeline

3. Oscillator Indicators
   - `step_oscillators()`: RSI, MACD, Stochastic
   - RSI (Relative Strength Index)
     - Momentum indicator: 0-100 scale
     - Overbought (>70) / oversold (<30)
     - Parameters: periods=[14]
   - MACD (Moving Average Convergence Divergence)
     - Trend-following momentum
     - Fast/slow/signal periods
     - Histogram: MACD - signal line
   - Stochastic Oscillator
     - Price position within recent range
     - %K and %D (smoothed) lines
     - Divergence trading setup
   - Panel data: Grouping by ticker/symbol

4. Volatility Indicators
   - `step_volatility()`: ATR, Bollinger Bands
   - ATR (Average True Range)
     - True range calculation
     - Volatility measure: Not directional
     - Risk management: Stop placement
   - Bollinger Bands
     - Upper/lower bands: ±2σ from SMA
     - %B indicator: Position within bands
     - Squeeze (low volatility) detection

5. Trend Indicators
   - `step_trend()`: SMA, EMA, ADX
   - Simple/Exponential Moving Averages
   - ADX (Average Directional Index)
     - Trend strength (0-100)
     - Directional indicators: DI+ and DI-

6. Risk and Position Sizing
   - Risk-Adjusted Returns (Sharpe, Sortino)
   - Maximum Drawdown
   - Position sizing algorithms
   - Portfolio construction integration

7. Predictive Modeling
   - Feature engineering workflow
   - Multi-timeframe analysis (daily, weekly, monthly)
   - Regime-aware feature selection
   - Out-of-sample validation (walk-forward)

8. Practical Example: Multi-Asset Trading System
   - 5-stock portfolio forecast
   - Technical indicators for 3 assets
   - Regime detection and adaptation
   - Risk-adjusted portfolio allocation

**Key Classes/Functions:**
- `step_oscillators(date_col, close_col, rsi_periods=[14], macd=True, stochastic=False)`
- `step_volatility(date_col, close_col, atr=False, bbands=True)`
- `step_trend(date_col, close_col, sma=True, ema=False, adx=False)`
- Returns, drawdown, volatility metrics
- Multi-asset grouping with group_col parameter

**Source Files:**
- `py_recipes/steps/financial_oscillators.py`
- `py_recipes/steps/financial_volatility.py`
- `py_recipes/steps/financial_trend.py`
- `py_recipes/steps/financial_ml.py`
- `py_recipes/steps/financial_risk.py`

---

## Chapter 32: Production Workflows and Automation

**Learning Objectives:**
- Design production-ready ML pipelines
- Implement automated retraining and monitoring
- Handle data drift and performance degradation
- Scale workflows with parallel processing
- Deploy end-to-end solutions

**Sections:**
1. Production Readiness Checklist
   - Data validation and schema
   - Model monitoring and alerts
   - A/B testing framework
   - Rollback procedures
   - Documentation and versioning

2. Formula and Recipe Generation
   - `generate_formula_combinations()`: Automated formula creation
     - Combination mode: All predictor subsets
     - Positional mode: Cartesian product
     - `leave_out_formula_vars()`: Alias
   - `generate_recipe_grid()`: Systematic preprocessing exploration
   - `all_combinations()`: Power set of steps

3. WorkflowSet for Production
   - Comparing 100+ workflows systematically
   - `fit_nested()` with parallel processing
   - `fit_nested_resamples()` for grouped CV
   - Formula × recipe × model combinations
   - Hyperparameter grids

4. Parallel Processing
   - `n_jobs` parameter on all fit functions
   - `n_jobs=-1`: All cores
   - `n_jobs=4`: Specific count
   - Loky backend for true multiprocessing
   - Progress bars with `verbose=1`
   - Example:
     ```python
     results = wf_set.fit_nested(data, group_col="store", n_jobs=-1, verbose=1)
     ```

5. NaN Handling in Production
   - `target` and `drop_na_target` parameters
   - rsample functions: initial_time_split, time_series_cv, vfold_cv
   - NaN target rows: Drop vs keep strategies
   - Trailing future rows in forecasting
   - Scattered historical gaps handling
   - Example:
     ```python
     split = initial_time_split(
         data, 
         target="sales",
         drop_na_target=True
     )
     ```

6. Conformal Prediction for Uncertainty
   - Distribution-free prediction intervals
   - 5 methods: split, cv+, jackknife+, enbpi, auto
   - `conformal_predict()` method
   - Coverage guarantees at production scale
   - Integration with monitoring

7. Experiment Tracking and Comparison
   - MLflow integration for production runs
   - Auto-logging during tuning
   - Model registry and promotion
   - Performance comparison across versions

8. Hierarchical Reconciliation
   - Bottom-up, TopDown, MinTrace, OptimalCombination
   - `NestedWorkflowFit.reconcile()`
   - Coherent hierarchical forecasts
   - Multi-level aggregation

9. Practical Example: End-to-End Pipeline
   - Data ingestion and validation
   - Automated retraining schedule
   - Multi-model ensemble with reconciliation
   - Performance monitoring dashboard
   - Alert triggers and escalation

**Key Classes/Functions:**
- `generate_formula_combinations(predictors=[...], target="y", outcome_only=True)`
- `leave_out_formula_vars(predictors=...)` (alias)
- `generate_recipe_grid(formula, step_options, recipe_list=None)`
- `all_combinations(steps, include_none=True, min_steps=0, max_steps=None)`
- `WorkflowSet.fit_nested(data, group_col, n_jobs=-1, verbose=1)`
- `WorkflowSet.fit_nested_resamples(data, group_col, cv, n_jobs=-1)`
- All fit functions: `n_jobs`, `target`, `drop_na_target` parameters
- `fit.conformal_predict(data, alpha=0.05, method="auto")`
- `NestedWorkflowFit.reconcile(method="bottom_up")`

**Source Files:**
- `py_workflowsets/formula_generator.py` (generate_formula_combinations, leave_out_formula_vars)
- `py_workflowsets/recipe_generator.py` (generate_recipe_grid, all_combinations)
- `py_workflowsets/parallel_utils.py` (parallel processing utilities)
- `py_workflows/workflow.py` (fit_nested, conformal_predict)
- `py_rsample/` (NaN handling in split functions)
- `py_reconcile/` (reconciliation methods)
- `py_mlflow/` (experiment tracking integration)

---

## Cross-Chapter Dependencies and Reading Order

**Recommended Reading Order:**
1. Ch 24 (Panel Data) - Foundation for grouped modeling
2. Ch 25 (Feature Selection) - Applies to all modeling
3. Ch 26 (Causal Inference) - Builds on feature understanding
4. Ch 27 (Storytelling) - Applies to all models
5. Ch 28 (Backtesting) - Time series specific
6. Ch 29 (MLflow) - Complements Ch 27
7. Ch 30 (Visualization) - Cross-chapter utility
8. Ch 31 (Financial) - Specialized application
9. Ch 32 (Production) - Integrates all concepts

**Optional Deep Dives:**
- Ch 25 + 32: Feature selection in production pipelines
- Ch 24 + 31: Panel financial data modeling
- Ch 26 + 27: Causal storytelling
- Ch 28 + 29: Vintage backtesting with MLflow tracking

---

## Implementation Notes for Writers

### Code Verification Checklist
For each chapter, verify:
1. ✅ All function signatures match source code exactly
2. ✅ Parameter names and defaults are current
3. ✅ Return types are correctly documented
4. ✅ Examples run without errors
5. ✅ Source file paths are correct (use Serena tools)
6. ✅ Class attributes and methods are complete

### Example Code Structure
Each section should include:
```python
# Setup: Data loading/preparation
# Implementation: Actual code with explanations
# Verification: Running and checking results
# Interpretation: What does the output mean?
# Customization: How to adapt for your use case
```

### Testing Examples
- Use real or realistic mock data
- Verify all outputs match expected structure
- Include error handling and edge cases
- Show both simple and advanced usage

### Documentation Standards
- Docstrings with Parameters and Returns
- Type hints throughout
- Examples with expected output
- Links to related functions
- Performance notes where relevant

---

## Summary Statistics

**Total Chapters:** 9 (Ch 24-32)
**Total Classes:** 30+ major classes
**Total Functions:** 60+ public functions
**Source Files:** 25+ files across 8 packages
**Code Examples:** 40+ complete examples
**Estimated Length:** 200-250 pages

**Packages Covered:**
- py_workflows (nested modeling)
- py_recipes (feature selection, financial)
- py_parsnip (panel_reg, causal_forest)
- py_causal (meta-learners, diagnostics)
- py_story (storytelling, reporting)
- py_backtest (vintage CV, visualizations)
- py_mlflow (tracking, registry)
- py_visualize (interactive plots, dashboards)
- py_workflowsets (formula/recipe generation, parallel)
- py_rsample (NaN handling)
- py_reconcile (hierarchical reconciliation)

