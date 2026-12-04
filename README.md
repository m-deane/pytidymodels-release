# py-tidymodels

**A Python implementation of R's tidymodels ecosystem for time series forecasting and machine learning.**

[![Version](https://img.shields.io/badge/version-1.1.0-brightgreen)]()
[![Tests](https://img.shields.io/badge/tests-881%20files-brightgreen)]()
[![Models](https://img.shields.io/badge/models-72%2F81%20engines-blue)]()
[![Packages](https://img.shields.io/badge/packages-22-blue)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-blue)]()

## Overview

py-tidymodels brings the power and elegance of R's tidymodels to Python, with a focus on time series forecasting and machine learning workflows. Built on familiar libraries (scikit-learn, statsmodels, statsforecast, Prophet, XGBoost, LightGBM, CatBoost, PyMC), it provides a unified, composable API for the entire modeling workflow.

### Key Features

- **72 Model Specs** (71 active + 1 deprecated) with 81 registered engines on the default import — from baselines to Bayesian hierarchical
- **22 Integrated Packages** — complete ecosystem for end-to-end ML workflows
- **Unified Model Interface** — single API across sklearn, statsmodels, statsforecast, Prophet, XGBoost, PyMC, and more
- **Composable Workflows** — build reproducible pipelines with formulas or recipes
- **Time Series Focus** — ARIMA, Prophet, ETS, TBATS, Theta, Croston, VARMAX, hybrid, and recursive forecasting
- **180 Recipe Steps** across 87 step files for comprehensive feature engineering
- **Outcome-Safe Recipe Defaults** — steps default to predictor-only column selection (the target is never accidentally scaled/transformed); univariate series auto-detect and use the outcome for autoregressive features
- **Hierarchical Reconciliation** — coherent forecasts across hierarchical structures (4 reconciliation methods)
- **Comprehensive Testing** — 881 test files across all packages
- **Advanced Analytics** — Bayesian inference, SHAP interpretability, vintage backtesting, MLflow tracking, model cards
- **Interactive Dashboard** — React + FastAPI Tidymodels Studio with Workflow Builder
- **Panel/Grouped Modeling** — fit separate models per group or globally with WorkflowSet support
- **Causal Inference** — causal forests plus T/S/X/R-Learner meta-learners, usable through workflows and the dashboard
- **Model Ensembling** — stack models with elastic net meta-learning
- **Conformal Prediction** — distribution-free uncertainty quantification with finite-sample guarantees
- **Quantile Regression** — native support in XGBoost and LightGBM gradient boosting engines
- **Production Ready** — Three-DataFrame output structure, train/test evaluation, hyperparameter tuning

## Installation

### Quick Install

```bash
# Clone repository
git clone https://github.com/m-deane/py-tidymodels2.git
cd py-tidymodels2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install package with core dependencies
pip install -e .

# Or install with all optional features (includes prophet / neuralprophet)
pip install -e ".[all]"

# Verify installation
python -c "from py_parsnip import linear_reg; print('✓ Installation successful!')"
```

### Installation Options

**Core Package** (basic functionality):
```bash
pip install -e .
```

**With Generalized Additive Models** (`gen_additive_mod`, `lm_gam`, `gam_boost`):
```bash
pip install -e ".[gam]"  # pygam; 0.12 requires scipy<1.17, so it is not in core or [mcp]
```

**With Time Series Models** (Prophet, NeuralProphet):
```bash
pip install -e ".[timeseries]"  # Adds Prophet and NeuralProphet
```

**With Bayesian Modeling**:
```bash
pip install -e ".[bayes]"  # Adds PyMC and ArviZ
```

**With Model Interpretability**:
```bash
pip install -e ".[interpret]"  # Adds SHAP
```

**With MLflow Tracking**:
```bash
pip install -e ".[mlflow]"  # Adds MLflow
```

**With Sensitivity Analysis**:
```bash
pip install -e ".[sensitivity]"  # Adds SALib and PyALE
```

**With All Optional Features**:
```bash
pip install -e ".[all]"  # Includes bayes, interpret, mlflow, sensitivity
```

**For Development**:
```bash
pip install -e ".[dev]"  # Adds pytest, coverage, jupyter
```

**📖 [Complete Installation Guide](INSTALLATION.md)** - Detailed instructions, troubleshooting, Jupyter setup

## Quick Start

### Basic Time Series Forecasting

```python
import pandas as pd
from py_parsnip import linear_reg, prophet_reg
from py_workflows import workflow
from py_rsample import initial_time_split
from py_recipes import recipe

# Load your data
data = pd.read_csv("your_data.csv")

# Split into train/test
split = initial_time_split(data, prop=0.8)
train = split.training()
test = split.testing()

# Create feature engineering recipe
rec = (
    recipe()
    .step_date('date', features=['month', 'week', 'doy'])
    .step_lag('sales', lags=[1, 7, 30])
)

# Build workflow
wf = (
    workflow()
    .add_recipe(rec)
    .add_model(linear_reg())
)

# Fit and evaluate
fit = wf.fit(train)
fit = fit.evaluate(test)

# Extract comprehensive outputs
outputs, coefficients, stats = fit.extract_outputs()

# View results
print(stats[stats['split'] == 'test'])
```

### Multi-Model Comparison

```python
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, prophet_reg, boost_tree
from py_rsample import time_series_cv
from py_yardstick import metric_set, rmse, mae, r_squared

# Create CV splits
cv = time_series_cv(train, initial='200 days', assess='50 days', skip='25 days')

# Define models - 72 model specs available!
models = [
    linear_reg(),
    rand_forest(trees=100).set_mode('regression'),
    boost_tree(trees=100).set_engine("xgboost").set_mode('regression'),
    prophet_reg()
]

# Create workflow set
wf_set = WorkflowSet.from_cross(
    preproc=["sales ~ ."],
    models=models
)

# Evaluate all models
results = wf_set.fit_resamples(cv, metrics=metric_set(rmse, mae))

# Compare performance
comparison = results.rank_results(metric='rmse')
print(comparison)
```

### Conformal Prediction Intervals

```python
# Get 95% conformal prediction intervals (distribution-free)
conformal_preds = fit.conformal_predict(test, alpha=0.05)
print(conformal_preds[['.pred', '.pred_lower', '.pred_upper']])

# Or integrate with extract_outputs()
outputs, coefs, stats = fit.extract_outputs(conformal_alpha=0.05)

# Multiple confidence levels
outputs, _, _ = fit.extract_outputs(conformal_alpha=[0.05, 0.1, 0.2])
# Returns 95%, 90%, 80% intervals
```

### Bayesian Modeling with PyMC

```python
from py_parsnip import linear_reg, poisson_bayes, logistic_bayes
from py_bayes.priors import normal, student_t, half_cauchy

# Bayesian linear regression with custom priors
spec = linear_reg().set_engine("pymc", priors={
    'intercept': normal(mu=0, sigma=10),
    'coefficients': student_t(nu=3, mu=0, sigma=2.5),
    'sigma': half_cauchy(beta=5)
})

fit = spec.fit(data, 'y ~ x1 + x2')

# Get posterior samples
preds = fit.predict(test, type='posterior')  # Full posterior distribution

# Credible intervals
preds = fit.predict(test, type='conf_int')  # 95% credible intervals

# Hierarchical models with partial pooling
hier_spec = linear_reg().set_engine("pymc_hierarchical", group_col='store_id')
hier_fit = hier_spec.fit(data, 'sales ~ price + promotion')

# Bayesian GLMs
poisson_fit = poisson_bayes().fit(count_data, 'count ~ x1 + x2')
logistic_fit = logistic_bayes().fit(binary_data, 'outcome ~ x1 + x2')
```

### Model Interpretability with SHAP

```python
from py_interpret import explain, explain_plot

# Explain model predictions
shap_values = explain(fit, data)

# Visualize feature importance
fig = explain_plot(fit, data, plot_type='summary')  # Beeswarm plot
fig.show()

# Waterfall plot for single prediction
fig = explain_plot(fit, data.iloc[[0]], plot_type='waterfall')
fig.show()

# Force plot for local explanations
fig = explain_plot(fit, data, plot_type='force', observation=10)
fig.show()

# Dependence plot (feature interactions)
fig = explain_plot(fit, data, plot_type='dependence', feature='temperature')
fig.show()

# Temporal SHAP for time series
fig = explain_plot(fit, data, plot_type='temporal', date_column='date')
fig.show()

# SHAP interaction values
interactions = explain(fit, data, interactions=True)
```

### Vintage Data Backtesting

```python
from py_backtest import VintageCV, BacktestResults
from py_backtest.visualizations import (
    plot_accuracy_over_time,
    plot_horizon_comparison,
    plot_vintage_drift,
    plot_revision_impact
)

# Define vintage dates (point-in-time cross-validation)
vintage_dates = ['2020-06-01', '2020-09-01', '2020-12-01', '2021-03-01']

# Create vintage CV
vintage_cv = VintageCV(
    data=data,
    vintage_dates=vintage_dates,
    forecast_horizon=90
)

# Fit workflow on each vintage
from py_workflowsets import WorkflowSet
wf_set = WorkflowSet.from_cross(
    preproc=["sales ~ ."],
    models=[linear_reg(), prophet_reg()]
)

backtest_results = wf_set.fit_backtests(vintage_cv, metrics=metric_set(rmse, mae))

# Visualize accuracy over time
fig = plot_accuracy_over_time(backtest_results, metric='rmse')
fig.show()

# Compare forecast horizons
fig = plot_horizon_comparison(backtest_results, metric='rmse')
fig.show()

# Analyze vintage drift
fig = plot_vintage_drift(backtest_results, workflows=['prep_1_linear_reg_1'])
fig.show()
```

### MLflow Experiment Tracking

```python
from py_mlflow import save_mlflow, load_model, start_run
from py_tune import tune_grid, grid_regular

# Auto-logging with tune_grid
with start_run(experiment_name='sales_forecasting'):
    results = tune_grid(
        wf_tune,
        resamples=cv,
        grid=grid,
        metrics=metric_set(rmse, mae),
        control={'save_pred': True}
    )
    # Automatically logs: parameters, metrics, artifacts

# Save model with MLflow
save_mlflow(fit, path='mlruns/0/abc123/artifacts/model')

# Load model
loaded_fit = load_model('mlruns/0/abc123/artifacts/model')
predictions = loaded_fit.predict(test)

# Model registry
from py_mlflow.registry import register_model, transition_stage

# Register best model
register_model(
    model_uri='runs:/abc123/model',
    name='sales_forecaster',
    description='Best performing model from grid search'
)

# Promote to production
transition_stage(
    name='sales_forecaster',
    version=1,
    stage='Production'
)
```

## Available Models (71 Active + 1 Deprecated, 81 Engines)

### Baseline Models (2)
- **null_model()** - Mean/median baseline for benchmarking
- **naive_reg()** - Time series baselines (naive, seasonal_naive, drift, window)

### Linear & Generalized Models (6)
- **linear_reg()** - Linear regression with regularization (sklearn, statsmodels, pymc, pymc_hierarchical)
- **poisson_reg()** - Poisson regression for count data (statsmodels)
- **zero_inflated_reg()** - Zero-inflated Poisson or negative binomial (statsmodels)
- **hurdle_reg()** - Hurdle count model with a separate zero process (statsmodels)
- **gen_additive_mod()** - Generalized Additive Models (pygam)
- **glm()** - Generalized Linear Models — gaussian, binomial, poisson, gamma, tweedie (statsmodels)

### Robust & Quantile Regression (4)
- **bayesian_ridge()** - Bayesian Ridge regression with automatic regularization (sklearn)
- **huber_reg()** - Huber regression robust to outliers (sklearn)
- **quantile_reg()** - Quantile / median regression (sklearn)
- **robust_reg()** - Robust regression via IRLS (statsmodels)

### Bayesian Models (2 dedicated + pymc engines on linear_reg)
- **poisson_bayes()** - Bayesian Poisson GLM (pymc)
- **logistic_bayes()** - Bayesian logistic regression (pymc)
- linear_reg().set_engine("pymc") — Bayesian linear regression with custom priors
- linear_reg().set_engine("pymc_hierarchical") — Hierarchical models with partial pooling

### Tree-Based Models (4)
- **decision_tree()** - Single decision trees (sklearn)
- **rand_forest()** - Random forests (sklearn)
- **bag_tree()** - Bagged decision trees (sklearn)
- **extra_trees()** - Extremely Randomized Trees, regression + classification (sklearn)

### Classification-Specific Models (2)
- **logistic_reg()** - Logistic regression (sklearn); predict types: `"class"`, `"prob"`
- **naive_bayes()** - Naive Bayes classifier (sklearn); predict types: `"class"`, `"prob"`

### Discriminant Analysis (2)
- **discrim_linear()** - Linear discriminant analysis (shared covariance)
- **discrim_quad()** - Quadratic discriminant analysis (per-class covariance)

### Survival (1)
- **survival_reg()** - Censored regression (lifelines AFT and Cox PH). `proportional_hazards()` is `survival_reg(dist="cox")`

### Gradient Boosting (1 model, 4 engines)
- **boost_tree()** - XGBoost, LightGBM, CatBoost (quantile regression supported), HistGradientBoosting

### Support Vector Machines (3)
- **svm_rbf()** - RBF kernel SVM (sklearn)
- **svm_linear()** - Linear kernel SVM (sklearn)
- **svm_poly()** - Polynomial kernel SVM (sklearn)

### Instance-Based & Adaptive (5)
- **nearest_neighbor()** - k-NN regression (sklearn)
- **mars()** - Multivariate Adaptive Regression Splines (py-earth)
- **mlp()** - Multi-layer perceptron neural network (sklearn)
- **rule_fit()** - RuleFit (sklearn)
- **pls()** - Partial Least Squares (sklearn)

### Time Series Models (22)
- **arima_reg()** - ARIMA/SARIMAX models (statsmodels, auto_arima)
- **dynamic_reg()** - Dynamic linear model with time-varying coefficients (PyMC)
- **adam_reg()** - ADAM state-space model: ETS + ARIMA + regression (smooth)
- **prophet_reg()** - Facebook Prophet (prophet)
- **neural_prophet_reg()** - NeuralProphet AR-Net deep learning
- **neural_forecast_reg()** - N-HiTS window-to-window forecaster (neuralforecast)
- **exp_smoothing()** - Exponential smoothing / ETS (statsmodels) with confidence intervals
- **seasonal_reg()** - STL decomposition models (statsmodels)
- **stl_reg()** - STL decomposition forecasting via STLForecast + ARIMA(1,1,0) (statsmodels)
- **varmax_reg()** - Multivariate VARMAX (statsmodels) — requires 2+ outcome variables
- **vecm_reg()** - Vector error-correction model for cointegrated series (statsmodels)
- **dynamic_factor_reg()** - Dynamic factor model for a small panel (statsmodels)
- **nnetar_reg()** - Neural network autoregression on lags (sklearn MLP)
- **temporal_hierarchy()** - Two-level temporal hierarchy from seasonal naive
- **tbats_reg()** - TBATS (statsforecast)
- **theta_reg()** - Theta method (statsforecast)
- **croston_reg()** - Croston's method for intermittent demand (statsforecast)
- **garch_reg()** - GARCH conditional-variance forecasting (arch)
- **markov_switch_reg()** - Markov-switching regression / autoregression (statsmodels)
- **unobs_comp_reg()** - Unobserved-components model (statsmodels)
- **auto_ces()** - Automatic Complex Exponential Smoothing (statsforecast)
- **auto_theta()** - Automatic Theta method with model selection (statsforecast)

### Hybrid Time Series (8)
- **arima_boost()** - ARIMA + XGBoost (statsmodels + xgboost)
- **prophet_boost()** - Prophet + XGBoost (prophet + xgboost)
- **lm_boost()** - Linear Model + Gradient Boosting (XGBoost, LightGBM, or CatBoost)
- **stl_boost()** - STL Decomposition + XGBoost
- **ets_boost()** - ETS + XGBoost
- **gam_boost()** - GAM + XGBoost
- **lm_gam()** - Linear model plus a GAM on the residuals
- **hybrid_model()** - Combines any two models (residual / sequential / weighted / custom_data strategies)

### Recursive & Window Forecasting (2)
- **recursive_reg()** - ML models for multi-step forecasting (skforecast)
- **window_reg()** - Window-based regression

### Panel / Grouped Models (1)
- **panel_reg()** - Fixed/random effects, random slopes (statsmodels)

### Causal Inference (5)
- **causal_forest()** - Heterogeneous treatment effect estimation (econml CausalForestDML)
- **tlearner_reg()** - T-Learner meta-learner (py_causal)
- **slearner_reg()** - S-Learner meta-learner (py_causal)
- **xlearner_reg()** - X-Learner meta-learner (py_causal)
- **rlearner_reg()** - R-Learner meta-learner (py_causal)

### Special Models (1)
- **manual_reg()** - User-specified coefficients (no fitting)

---

## Package Overview

py-tidymodels consists of 22 integrated packages:

### Core Foundation

| Package | Purpose | Status |
|---------|---------|--------|
| **py-core** | Layer 0 foundation — dependency-free immutable-collection primitives (Blueprint/ModelSpec immutability) | ✅ Complete |
| **py-hardhat** | Low-level data preprocessing (mold/forge) | ✅ Complete |
| **py-rsample** | Time series CV, resampling | ✅ Complete |
| **py-parsnip** | Unified model interface — 72 model specs, 81 engines | ✅ Complete |
| **py-workflows** | Pipeline composition + forecast() + conformal | ✅ Complete |
| **py-recipes** | Feature engineering — 180 steps across 87 step files (incl. RL-guided GA, HSIC LASSO, knockoff, fold-aware, TS-stability) | ✅ Complete |
| **py-yardstick** | 25 predictive metrics + 4 diagnostic tests incl. CRPS, pinball, AIC/BIC/HQIC | ✅ Complete |
| **py-tune** | Grid, random, racing (ANOVA/Win-Loss), simulated annealing, Bayesian tuning | ✅ Complete |
| **py-workflowsets** | Multi-model comparison, formula/recipe generation | ✅ Complete |

### Advanced Analytics

| Package | Purpose | Status |
|---------|---------|--------|
| **py-visualize** | Plotly forecasts, diagnostics (incl. ACF/PACF), comparisons + Dash dashboards | ✅ Complete |
| **py-stacks** | Model ensembling via elastic net meta-learning | ✅ Complete |
| **py-bayes** | Bayesian modeling with PyMC — linear, hierarchical, Poisson, logistic | ✅ Complete |
| **py-interpret** | SHAP interpretability — 5 plot types, per-group SHAP | ✅ Complete |
| **py-backtest** | Vintage/point-in-time backtesting with drift analysis | ✅ Complete |
| **py-mlflow** | Experiment tracking, model registry, deployment | ✅ Complete |
| **py-story** | Stakeholder-friendly model explanations and reports | ✅ Complete |
| **py-reconcile** | Hierarchical time series reconciliation — 4 methods | ✅ Complete |
| **py-causal** | Causal inference — CausalForest via econml | ✅ Complete |
| **py-sensitivity** | Model sensitivity analysis — PFI, PDP, ICE, ALE, OAT, tornado, elasticity, scenario, Morris | ✅ Complete |
| **py-optimize** | Prescriptive optimisation over a fitted model (`optimize_inputs`, `optimize_desirability`) | ✅ Complete |
| **py-signals** | Fair value vs forward curve: divergence, cohorts, convergence, signal assessment | ✅ Complete |
| **py-mcp** | MCP server for AI assistant integration | ✅ Complete |

**Total: 22 packages, 881 test files**

## Documentation

### Demo Notebooks

Comprehensive tutorials in the `examples/` directory:

**Core Functionality** (01-15):
1. **01_hardhat_demo.ipynb** - Data preprocessing foundations
2. **02_parsnip_demo.ipynb** - Model specifications
3. **03_time_series_models.ipynb** - ARIMA and Prophet
4. **04_rand_forest_demo.ipynb** - Random forest modeling
5. **05_recipes_comprehensive_demo.ipynb** - Feature engineering
6. **07_rsample_demo.ipynb** - Resampling and CV
7. **08_workflows_demo.ipynb** - Workflow composition
8. **09_yardstick_demo.ipynb** - Performance metrics
9. **10_tune_demo.ipynb** - Hyperparameter tuning
10. **11_workflowsets_demo.ipynb** - Multi-model comparison
11. **12_recursive_forecasting_demo.ipynb** - Recursive forecasting
12. **13_panel_models_demo.ipynb** - Grouped models
13. **14_visualization_demo.ipynb** - Interactive plotting
14. **15_stacks_demo.ipynb** - Model ensembling

**Phase 4A: Model Expansion** (16-21):
15. **16_baseline_models_demo.ipynb** - Null and naive baselines
16. **17_gradient_boosting_demo.ipynb** - XGBoost, LightGBM, CatBoost
17. **18_sklearn_regression_demo.ipynb** - Decision trees, k-NN, SVM, MLP
18. **19_time_series_ets_stl_demo.ipynb** - ETS and STL decomposition
19. **20_hybrid_models_demo.ipynb** - ARIMA+XGBoost, Prophet+XGBoost; py-tidymodels `lm_boost`, `gam_boost`, `stl_boost`, `ets_boost`
20. **21_advanced_regression_demo.ipynb** - MARS, Poisson, GAMs

**Phase 5+: Advanced Features** (22-28):
21. **22_conformal_prediction_demo.ipynb** - Distribution-free prediction intervals
22. **23-28_genetic_algorithm_demos.ipynb** - GA feature selection

**Phase 6: Advanced Analytics** (29-36):
23. **29_bayesian_modeling_demo.ipynb** - Bayesian inference with PyMC
24. **30_shap_interpretability_demo.ipynb** - Model explanations with SHAP
25. **31_backtest_vintages_demo.ipynb** - Vintage data backtesting
26. **32_mlflow_integration_demo.ipynb** - Model persistence and versioning
27. **33_bayesian_hierarchical_demo.ipynb** - Hierarchical models, Poisson/Logistic GLM
28. **34_shap_visualizations_demo.ipynb** - All 5 SHAP plot types
29. **35_backtest_visualizations_demo.ipynb** - All 4 backtest visualizations
30. **36_mlflow_experiment_tracking_demo.ipynb** - Auto-logging, registry, deployment
31. **37_causal_feature_selection_demo.ipynb** - Causal feature selection (PCMCI, Granger)
32. **37_formula_generation_demo.ipynb** - Formula combinatorics and recipe grids
33. **37_model_story_demo.ipynb** - ModelStory narratives for stakeholders
34. **38_phase2_working_demo.ipynb** - Phase 2 integration demo
35. **39_narrative_engine_demo.ipynb** - FeatureNarrator and ModelNarrator
36. **40_lm_gam_demo.ipynb** - `lm_gam` two-stage Linear + GAM residual model

### Architecture Documentation

See `.claude_plans/` for detailed architectural documentation:
- `projectplan.md` - Complete project roadmap
- `FINAL_IMPLEMENTATION_SUMMARY.md` - Phase 6 implementation details

## Core Concepts

### Three-DataFrame Output Structure

All models return three standardized DataFrames via `extract_outputs()`:

1. **Outputs** (Observation-level):
   - `date`, `actuals`, `fitted`, `forecast`, `residuals`, `split`
   - Optional: conformal intervals (`.pred_lower`, `.pred_upper`)

2. **Coefficients** (Variable-level):
   - `variable`, `coefficient`, `std_error`, `p_value`, `ci_0.025`, `ci_0.975`, `vif`
   - Tree models: feature importances
   - Bayesian models: posterior statistics

3. **Stats** (Model-level):
   - Performance: `rmse`, `mae`, `mape`, `r_squared`
   - Diagnostics: `durbin_watson`, `shapiro_wilk`, `ljung_box`

### Model Engines

Flexible engine system supporting:
- **sklearn**: Linear models, trees, forests, SVM, k-NN, neural networks
- **statsmodels**: ARIMA, SARIMAX, VARMAX, ETS, STL, Poisson, OLS with full inference
- **statsforecast**: TBATS, Theta, Croston
- **prophet / neuralprophet**: Time series forecasting
- **xgboost, lightgbm**: Gradient boosting with quantile regression support
- **catboost**: Gradient boosting
- **pygam**: Generalized Additive Models (`pip install -e ".[gam]"`)
- **skforecast**: Recursive forecasting
- **pymc**: Bayesian inference with MCMC — linear, hierarchical, Poisson, logistic

### Performance Metrics

25 predictive metrics + 4 diagnostic tests:
- **Regression**: RMSE, MAE, MAPE, SMAPE, MASE, R², adjusted R², RSE, MDA
- **Probabilistic**: CRPS, Pinball Loss (for quantile regression)
- **Information Criteria**: AIC, BIC, HQIC (compatible with `metric_set()`)
- **Classification**: Accuracy, Precision, Recall, F1, AUC-ROC, MCC, Brier Score, Log Loss
- **Diagnostic tests**: Durbin-Watson, Ljung-Box, Shapiro-Wilk, ADF

### Recipe Steps

180 feature engineering steps across 87 step files:
- **Time series** (lag, diff, pct_change, rolling `closed='left'`, expanding `exclude_current=True`, date, holiday, fourier, lead, ewm, stationary, cointegration, seasonal)
- **Financial** (MACD, RSI oscillators; ATR, Bollinger volatility; SMA, EMA, ADX trend)
- **Feature selection** (SHAP, permutation with TS-CV, ANOVA, RF importance, mutual info, Boruta, RFE)
- **SAGE selection** (`step_select_sage` — model-agnostic marginal-imputer Shapley values; handles correlated features without spurious importance; optional `pip install sage-importance`)
- **Causal selection** (PCMCI, VARLiNGAM, Granger)
- **Genetic selection** (NSGA-II single/multi-objective genetic algorithm)
- **RL-guided GA selection** (`StepSelectGeneticRL` — learned mutation policy via CQL/IQL/BC offline RL)
- **Advanced TS selection** (autocorr filter, block permutation with BY-FDR + auto-clustering + stability index, corr-cluster, fold-aware, HSIC LASSO, knockoff, TS-CV, TS-stability, domain constraints, model-coupled, grouped)
- **Ensemble selection** (voting, Borda, rank aggregation, ConsensusBoruta)
- **Advanced selection** (monotonic, screening, regime-aware, aggregator)
- **Regime detection** (StepDetectRegime via ruptures changepoint detection)
- **Scaling** (normalize, range, center, scale)
- **Encoding** (dummy, integer, other, novel, unknown, indicate_na)
- **Imputation** (median, mean, mode, KNN, bag, linear, roll)
- **Dimensionality reduction** (PCA, ICA, kernel PCA, PLS)
- **Filtering** (correlation, variance, missing, outliers, zero-variance, nzv)
- **Row operations** (naomit, rm)

## React Dashboard

A full-stack Tidymodels Studio is included in `react-dashboard/`:

```bash
# Backend (FastAPI, port 8000)
cd react-dashboard/backend && uvicorn main:app --reload --port 8000

# Frontend (React + Vite, port 5173)
cd react-dashboard/frontend && npm run dev
```

**Features**: Data upload → Recipe + Model builder → WorkflowSet execution → Model Details, Model Comparison, Data Exploration, and Reconciliation dashboards. All backed by 16 FastAPI route modules that call py-tidymodels directly.

- **Accessibility**: WCAG AA compliant (4 main pages)
- **Intelligent CV metrics**: only run when needed (with tunables or explicit opt-in via `cv.include_cv_metrics=True`)
- **Fourier step** auto-detects data frequency as the period default
- **Log-scale / Facet-by-group toggles** in the Data Exploration tab — Lin Y / Log Y and per-group faceted mini-plots prevent dominant groups from compressing all others
- **Hierarchical Reconciliation Panel** — dedicated tab exposing `/api/v1/reconcile/` routes for coherence check, per-series reconciliation (BottomUp, TopDown, MinTrace, OptimalCombination), and method comparison

## Testing

Run the full test suite:

```bash
# Activate environment
source py-tidymodels2/bin/activate

# Run all tests (881 test files)
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=py_hardhat --cov=py_parsnip --cov=py_recipes \
  --cov=py_yardstick --cov=py_tune --cov-report=html

# Run specific package
pytest tests/test_parsnip/ -v

# Skip slow or optional tests
pytest tests/ -v -m "not slow"
pytest tests/ --ignore=tests/test_mlflow/ -v
```

## Project Status

### ✅ Completed (Phases 1-12)

**Phases 1-3: Foundation**
- ✅ Core infrastructure (hardhat, rsample, parsnip, workflows, recipes, yardstick, tune, workflowsets)
- ✅ Feature engineering (180 steps across 87 step files)
- ✅ 25 predictive metrics + 4 diagnostic tests
- ✅ Grid search, recursive forecasting, panel/grouped models, interactive visualization, model stacking

**Phases 4-5: Model & Feature Expansion**
- ✅ 72 model specs / 81 registered engines
- ✅ Gradient boosting with quantile regression (XGBoost, LightGBM, CatBoost)
- ✅ Full time series suite: ARIMA, Prophet, ETS, STL, VARMAX, TBATS, Theta, Croston, NeuralProphet, hybrids
- ✅ Conformal prediction (5 methods: split, cv+, jackknife+, enbpi, auto)
- ✅ `fit_nested()` and `fit_global()` on both ModelSpec and WorkflowSet

**Phases 6-7: Advanced Analytics & Tuning**
- ✅ **py-bayes**: Bayesian linear, hierarchical, Poisson, logistic with PyMC
- ✅ **py-interpret**: SHAP (5 plot types, interaction values, per-group)
- ✅ **py-backtest**: Vintage/point-in-time CV with drift analysis
- ✅ **py-mlflow**: Auto-logging, model registry, deployment, Blueprint serialization
- ✅ **py-story**: Stakeholder-friendly model explanations (HTML/PDF/PPTX reports)
- ✅ 7 tuning methods: `tune_grid()`, `tune_random()`, `tune_race_anova()`, `tune_race_win_loss()`, `tune_sim_anneal()`, `tune_bayes()`, `fit_resamples()`
- ✅ True multiprocessing via loky/joblib (`n_jobs` on all fit methods)

**Phases 8-11: Polish & New Capabilities**
- ✅ formulaic migration (picklable ModelSpec enables parallel processing)
- ✅ Genetic algorithm feature selection (NSGA-II single/multi-objective)
- ✅ `forecast()` method — h-step ahead with auto date generation
- ✅ **py-reconcile**: Hierarchical reconciliation (BottomUp, TopDown, MinTrace, OptimalCombination)
- ✅ CRPS and pinball_loss probabilistic metrics
- ✅ StepDetectRegime changepoint/regime detection (ruptures)
- ✅ Data leakage prevention (step_rolling `closed='left'`, step_expanding `exclude_current=True`)
- ✅ React + FastAPI Tidymodels Studio with Workflow Builder
- ✅ sarimax_reg deprecated (use arima_reg with migration warnings)

**Phase 12: Dataiku Parity & Causal Inference**
- ✅ **py-causal**: CausalForest model via econml CausalForestDML
- ✅ NaN target handling in py-rsample, py-hardhat, py-parsnip
- ✅ React Dashboard v2: data-aware smart presets, NaN handling UI, workflow error surfacing
- ✅ Live Code Preview, AutoML Tab, What-If Analysis, Model Save/Load
- ✅ **py-mcp**: MCP server for AI assistant integration
- ✅ 22 integrated packages, 72 model specs, 81 engines
- ✅ **py-sensitivity**: 9 sensitivity engines (PFI, PDP, ICE, ALE, OAT, tornado, elasticity, scenario, Morris); `WorkflowFit.sensitivity()`, `WorkflowSet.sensitivity()`, `compare_sensitivity()`; MCP tools; optional `[sensitivity]` extra (SALib + PyALE)
- ✅ **React Dashboard post-release review**: Phase 3 & 4 fixes — CV-metrics opt-in gating, per_group_prep FE/BE alignment, step-ordering hints, Fourier auto-period, polling backoff, WCAG AA accessibility (4 pages), formula/selector fixes

**v1.0.2: 7 new models, py_story visualizations, hardhat datetime fix

**v1.0.0: Feature Selection Overhaul (2026-05-11)**
- ✅ **Phase 1–3 Feature Selection** — 11 new recipe steps: `step_select_autocorr_filter`, `step_select_block_permutation`, `step_select_corr_cluster`, `step_select_domain_constraints`, `step_select_fold_aware_importance`, `step_select_for_model`, `step_select_grouped`, `step_select_hsic_lasso`, `step_select_knockoff`, `step_select_ts_cv`, `step_select_ts_stability`
- ✅ **RL-guided GA** (`StepSelectGeneticRL`) — learned PyTorch MLP mutation policy with CQL/IQL/BC offline trainers; action masking for hard constraints; full RL infrastructure in `py_recipes/rl/`
- ✅ **FoldContext / VintageContext** — fold-aware preprocessing infrastructure; steps can read `X.attrs['_fold_context']` to adapt to CV split position or as-of date
- ✅ **step_select_sage** — SAGE marginal-imputer global Shapley values; BY-FDR for `step_pvalue` (default); block-permutation auto-clustering + stability index; LOFO embargo + feature groups
- ✅ **React Dashboard M3** — ReconcilePanel tab (hierarchical reconciliation); log-scale + facet-by-group toggles in Data Exploration
- ✅ 22 packages, 72 model specs, 81 engines, 180 recipe steps, 881 test files

### 🔄 Future

- ⏳ Neural network time series (LSTM, Transformers)
- ⏳ py-stacks: predict() on stacked models (base model storage planned)
- ⏳ Additional Bayesian models (GAMs, mixture models)

## Contributing

Contributions are welcome! Areas for contribution:
- Additional model engines
- New recipe steps
- Additional metrics
- Documentation improvements
- Bug reports and fixes

## Design Principles

1. **R tidymodels compatibility** - Familiar API for R users
2. **Pythonic** - Leverages Python strengths (type hints, dataclasses)
3. **Composable** - Method chaining and immutable specifications
4. **Comprehensive** - Three-DataFrame outputs with full diagnostics
5. **Time series first** - Native support for forecasting workflows
6. **Well-tested** - 881 test files across all packages
7. **Extensible** - Pluggable engines and modular architecture

## License

MIT License - See LICENSE file for details

## Acknowledgments

- **R tidymodels** - Inspiration and API design
- **scikit-learn** - Model implementations
- **statsmodels** - Statistical inference and time series models
- **Prophet** - Time series forecasting
- **skforecast** - Recursive forecasting framework
- **PyMC** - Bayesian inference framework
- **SHAP** - Model interpretability
- **MLflow** - Experiment tracking and deployment
- **Plotly** - Interactive visualizations

## Support

- **Documentation**: See `CLAUDE.md` for comprehensive developer guide
- **Examples**: See `examples/` for 79 demonstration notebooks (plus 25 in `_md/`)
- **Issues**: [GitHub Issues](https://github.com/m-deane/py-tidymodels2/issues)
- **Discussions**: [GitHub Discussions](https://github.com/m-deane/py-tidymodels2/discussions)

---

**Built with ❤️ for data scientists who love both Python and R's tidymodels**
