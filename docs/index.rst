py-tidymodels Documentation
============================

**py-tidymodels** is a Python port of R's tidymodels ecosystem focused on time series regression and forecasting. The project implements a unified, composable interface for machine learning models with emphasis on clean architecture patterns and extensibility.

.. image:: https://img.shields.io/badge/python-3.10+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python 3.10+

.. image:: https://img.shields.io/badge/version-1.0.2-blue.svg
   :alt: Version 1.0.2

.. note::
   Last updated: June 1, 2026

Features
--------

* **55 Active Models** (+ 1 deprecated): Linear regression, gradient boosting, time series models (Prophet, ARIMA, NeuralProphet, TBATS, Theta, Croston, auto_ces, auto_theta), Bayesian models, robust/quantile regression (bayesian_ridge, huber_reg, quantile_reg, robust_reg), GLM (statsmodels multi-family), panel models, causal forest, and more
* **20 Integrated Packages**: Complete ecosystem for ML workflows including hierarchical reconciliation, causal inference, sensitivity analysis, and MCP server
* **66 Engine Implementations**: sklearn, statsmodels, Prophet, XGBoost, LightGBM, CatBoost, PyMC, skforecast, pygam, statsforecast, econml, and more
* **164 Preprocessing Steps**: Comprehensive recipe system across 78 step files for feature engineering — including 11 new advanced feature-selection methods (autocorr filter, block permutation, corr-cluster, domain constraints, fold-aware, HSIC LASSO, knockoff, model-coupled, grouped, TS-CV, TS-stability)
* **520 Test Files**: Extensive test coverage across all packages
* **104 Example Notebooks**: 79 in examples/, 25 in _md/ for learning and reference
* **Time Series Support**: First-class support for forecasting and time series analysis
* **forecast() Method**: Generate h-step ahead forecasts with automatic date generation
* **8 Tuning Methods**: Grid search, random search, fit_resamples, racing (ANOVA/Bradley-Terry), simulated annealing, Bayesian optimization, genetic algorithm (tune_genetic)
* **Model Evaluation**: 25 predictive metrics plus 4 diagnostic tests for regression, classification, and probabilistic forecasting
* **Probabilistic Metrics**: CRPS and pinball loss for quantile regression and probabilistic forecasts
* **Quantile Regression**: Native support in XGBoost and LightGBM engines
* **Workflow Pipelines**: Compose preprocessing + model + postprocessing
* **Panel Modeling**: Fit separate models per group or global models with fixed/random effects
* **Model Ensembling**: Stack models with elastic net meta-learning
* **Conformal Prediction**: Distribution-free uncertainty quantification (5 methods)
* **Hierarchical Reconciliation**: Coherent hierarchical forecasts via py-reconcile (4 methods)
* **Bayesian Modeling**: PyMC integration with custom priors and hierarchical models
* **Model Interpretability**: SHAP-based explanations with 5 visualization types
* **Vintage Backtesting**: Point-in-time cross-validation for as-of-date analysis
* **MLflow Integration**: Experiment tracking, model registry, and deployment
* **Model Storytelling**: Stakeholder-friendly reports with py-story
* **Interactive Visualizations**: Plotly-based plots for forecasting, diagnostics, and model comparison
* **React Dashboard**: Interactive health monitoring dashboard (react-dashboard/ folder)
* **Parallel Processing**: joblib/loky integration with n_jobs parameter for 3-6x speedup
* **Formula Generation**: Automatic formula combinations via generate_formula_combinations()
* **Genetic Algorithm Feature Selection**: Single and multi-objective NSGA-II with advanced constraints
* **RL-guided GA Feature Selection**: `StepSelectGeneticRL` — learned MLP mutation policy (CQL/IQL/BC) on top of the genetic algorithm; action masking for hard constraints
* **FoldContext**: Fold-aware preprocessing infrastructure for leak-free cross-validation steps
* **Regime Detection**: Changepoint detection via StepDetectRegime (ruptures)

Quick Start
-----------

Installation
~~~~~~~~~~~~

.. code-block:: bash

   # Clone the repository
   git clone https://github.com/your-repo/py-tidymodels.git
   cd py-tidymodels

   # Create virtual environment
   python -m venv py-tidymodels2
   source py-tidymodels2/bin/activate

   # Install in editable mode
   pip install -e .

Basic Example
~~~~~~~~~~~~~

.. code-block:: python

   import pandas as pd
   from py_workflows import workflow
   from py_parsnip import linear_reg
   from py_recipes import recipe
   from py_yardstick import rmse, r_squared

   # Create workflow
   wf = (
       workflow()
       .add_formula("sales ~ price + advertising")
       .add_model(linear_reg())
   )

   # Fit model
   fit = wf.fit(train_data)

   # Predict and evaluate
   fit = fit.evaluate(test_data)
   outputs, coefs, stats = fit.extract_outputs()

Package Structure
-----------------

The project follows a layered architecture:

Layer 1: py-hardhat
~~~~~~~~~~~~~~~~~~~
Data preprocessing with mold/forge for consistent train/predict transformations.

Layer 2: py-parsnip
~~~~~~~~~~~~~~~~~~~
Unified model specification interface with 56 model spec files (55 active + 1 deprecated ``sarimax_reg``) and 66 engine implementations. v1.0.2 added: ``bayesian_ridge``, ``huber_reg``, ``quantile_reg``, ``robust_reg``, ``glm``, ``auto_ces``, ``auto_theta``.

Layer 3: py-rsample
~~~~~~~~~~~~~~~~~~~
Train/test splitting and cross-validation for time series and general data.

Layer 4: py-workflows
~~~~~~~~~~~~~~~~~~~~~
Compose preprocessing + model + postprocessing into unified workflows.

Layer 5: py-recipes
~~~~~~~~~~~~~~~~~~~~
164 preprocessing steps across 78 step files for advanced feature engineering.

Layer 6: py-yardstick
~~~~~~~~~~~~~~~~~~~~~
25 predictive metrics plus 4 diagnostic tests for comprehensive model evaluation.

Layer 7: py-tune
~~~~~~~~~~~~~~~~
8 hyperparameter tuning methods: grid search, random search, fit_resamples, racing (ANOVA, Bradley-Terry), simulated annealing, Bayesian optimization, and genetic algorithm (tune_genetic).

Layer 8: py-workflowsets
~~~~~~~~~~~~~~~~~~~~~~~~
Multi-model comparison across different preprocessing strategies.

Additional Packages
~~~~~~~~~~~~~~~~~~~
* **py-visualize**: Interactive Plotly visualizations and Dash dashboards
* **py-stacks**: Model ensembling via stacking
* **py-bayes**: Bayesian modeling with PyMC (linear, hierarchical, Poisson, logistic)
* **py-interpret**: SHAP-based model interpretability
* **py-backtest**: Vintage data backtesting and point-in-time CV
* **py-mlflow**: MLflow experiment tracking, model registry, and deployment
* **py-story**: Model storytelling and stakeholder-friendly reporting
* **py-reconcile**: Hierarchical time series reconciliation (4 methods)
* **py-causal**: Causal inference with causal forest (econml)
* **py-mcp**: Model Context Protocol server for AI tool integration (86 tools)
* **react-dashboard**: Interactive React-based health monitoring dashboard

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   user_guide/installation
   user_guide/quickstart
   user_guide/concepts
   user_guide/recipes
   user_guide/supervised_feature_selection
   user_guide/causal_feature_selection
   user_guide/genetic_algorithm_selection
   user_guide/rl_feature_selection
   user_guide/resampling
   user_guide/time_series
   user_guide/tuning
   user_guide/workflows
   user_guide/visualization
   user_guide/conformal
   user_guide/bayesian
   user_guide/interpretability
   user_guide/sensitivity
   user_guide/optimisation
   user_guide/backtesting
   user_guide/reconciliation
   user_guide/storytelling
   user_guide/mlflow_tracking
   user_guide/claude_code_skills
   user_guide/troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   complete_api_reference
   api/hardhat
   api/parsnip
   api/rsample
   api/workflows
   api/recipes
   api/yardstick
   api/tune
   api/workflowsets
   api/visualize
   api/stacks
   api/bayes
   api/interpret
   api/backtest
   api/mlflow
   api/story
   api/reconcile
   api/causal
   api/mcp
   api/sensitivity
   api/optimisation

.. toctree::
   :maxdepth: 2
   :caption: Model Reference

   models/linear_models
   models/tree_models
   models/time_series
   models/ensemble_models
   models/baseline_models
   models/bayesian_models
   models/causal_models

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/basic_regression
   examples/time_series_forecasting
   examples/hyperparameter_tuning
   examples/panel_models
   examples/model_stacking
   examples/bayesian_modeling
   examples/shap_interpretability
   examples/conformal_prediction
   examples/likelihood_encodings_and_embeddings
   examples/opt_spec_verb_api
   examples/simulating_trades_from_signals
   examples/calibrators_and_forecast_comparison
   examples/nested_tuning_with_every_tuner
   examples/multi_series_recursion_and_causal_volatility
   examples/model_cards_monitoring_and_overlap

.. toctree::
   :maxdepth: 1
   :caption: Development

   development/contributing
   development/architecture
   development/testing
   development/changelog

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
