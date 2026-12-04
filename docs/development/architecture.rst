Architecture Documentation
==========================

py-tidymodels follows a layered architecture inspired by R's tidymodels ecosystem.

Package Layers
--------------

**Layer 1: py-hardhat** - Data Preprocessing

* Blueprint: Immutable preprocessing metadata
* MoldedData: Preprocessed data ready for modeling
* mold(): Formula → model matrix conversion
* forge(): Apply blueprint to new data

**Layer 2: py-parsnip** - Model Interface

* 56 model spec files (55 active + 1 deprecated ``sarimax_reg``)
* 66 engine implementations
* Unified fit/predict interface
* Three-DataFrame output pattern

**Layer 3: py-rsample** - Resampling

* Time series splits
* K-fold cross-validation
* Rolling/expanding windows
* Per-group CV

**Layer 4: py-workflows** - Pipelines

* Compose preprocessing + model
* Nested and global modeling
* Conformal prediction integration
* Method chaining

**Layer 5: py-recipes** - Feature Engineering

* 164 preprocessing steps across 78 step files
* Imputation, normalization, encoding
* Feature selection (SHAP, genetic, causal)
* Time series features

**Layer 6: py-yardstick** - Metrics

* 25 predictive metrics plus 4 diagnostic tests
* Regression and classification
* metric_set() for multiple metrics

**Layer 7: py-tune** - Hyperparameter Tuning

* tune_grid(): Grid search
* tune_race_anova(): ANOVA racing
* tune_race_win_loss(): Bradley-Terry racing
* tune_sim_anneal(): Simulated annealing
* tune_bayes(): Bayesian optimization

**Layer 8: py-workflowsets** - Multi-Model Comparison

* WorkflowSet for model comparison
* Conformal comparison
* Nested/global resampling

Additional Packages
-------------------

* **py-visualize**: Plotly visualizations
* **py-stacks**: Model ensembling
* **py-bayes**: Bayesian modeling (PyMC)
* **py-interpret**: SHAP interpretability
* **py-backtest**: Vintage backtesting
* **py-mlflow**: MLflow integration
* **py-story**: Model storytelling
* **py-reconcile**: Hierarchical reconciliation
* **py-causal**: Causal inference
* **py-mcp**: MCP server for AI integration

Key Design Patterns
-------------------

Immutable Specifications
~~~~~~~~~~~~~~~~~~~~~~~~

Model specifications are frozen dataclasses:

.. code-block:: python

   spec = linear_reg(penalty=0.1)
   new_spec = spec.set_args(penalty=0.2)  # Returns new spec
   # Original spec unchanged

Registry Pattern
~~~~~~~~~~~~~~~~

Engines registered via decorators:

.. code-block:: python

   @register_engine("linear_reg", "sklearn")
   class LinearRegSklearn(Engine):
       def fit(self, ...): ...
       def predict(self, ...): ...

Dual-Path Processing
~~~~~~~~~~~~~~~~~~~~

* **Standard path**: mold() → fit() → forge() → predict()
* **Raw path**: fit_raw() → predict_raw() (time series)

Three-DataFrame Output
~~~~~~~~~~~~~~~~~~~~~~

All models return consistent outputs:

1. **outputs**: Observation-level (actuals, fitted, residuals)
2. **coefficients**: Model parameters with inference
3. **stats**: Model-level metrics

File Organization
-----------------

.. code-block:: text

   py-tidymodels/
   ├── py_hardhat/          # Data preprocessing
   ├── py_parsnip/          # Model interface
   │   ├── models/          # 56 model specs (55 active + 1 deprecated)
   │   └── engines/         # 66 engines
   ├── py_hardhat/
   │   └── formula_safety.py  # Formula validation (added v1.0.2)
   ├── py_rsample/          # Resampling
   ├── py_workflows/        # Pipelines
   ├── py_recipes/          # Feature engineering
   │   └── steps/           # 78 step files (164 steps)
   ├── py_yardstick/        # Metrics
   ├── py_tune/             # Tuning
   ├── py_workflowsets/     # Multi-model
   ├── py_bayes/            # Bayesian
   ├── py_interpret/        # SHAP
   ├── py_backtest/         # Backtesting
   ├── py_mlflow/           # MLflow
   ├── py_visualize/        # Visualizations
   ├── py_stacks/           # Ensembling
   ├── py_story/            # Storytelling
   ├── py_reconcile/        # Reconciliation
   ├── py_causal/           # Causal inference
   ├── py_mcp/              # MCP server
   └── tests/               # 520 test files

See Also
--------

* :doc:`../user_guide/concepts` - Detailed architecture guide
* CLAUDE.md - Implementation details
