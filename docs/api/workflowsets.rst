py-workflowsets: Multi-Model Comparison
=========================================

The ``py_workflowsets`` package provides tools for efficiently comparing multiple workflows across different preprocessing strategies and models.

Core Classes
------------

.. autoclass:: py_workflowsets.WorkflowSet
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_workflowsets.WorkflowSetResults
   :members:
   :undoc-members:
   :show-inheritance:

Examples
--------

Basic Workflow Set
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest
   from py_rsample import vfold_cv
   from py_yardstick import metric_set, rmse, mae

   # Define preprocessing strategies (formulas)
   formulas = [
       "y ~ x1 + x2",
       "y ~ x1 + x2 + x3",
       "y ~ x1 + x2 + I(x1*x2)",  # Interaction
   ]

   # Define models
   models = [
       linear_reg(),
       linear_reg(penalty=0.1, mixture=1.0),  # Lasso
       rand_forest(trees=100, mtry=3),
   ]

   # Create all combinations (3 formulas × 3 models = 9 workflows)
   wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

Evaluate Workflows
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Create resamples
   folds = vfold_cv(train_data, v=5)

   # Evaluate all workflows
   results = wf_set.fit_resamples(
       resamples=folds,
       metrics=metric_set(rmse, mae)
   )

   # Aggregate metrics
   metrics_summary = results.collect_metrics()

   # Rank by performance
   top_models = results.rank_results("rmse", n=5)

   # Visualize results
   results.autoplot("rmse")

.. image:: ../_static/images/examples/workflowset_comparison.png
   :alt: Dot plot comparing RMSE with confidence intervals across six workflows (linear, random forest, and XGBoost variants)
   :width: 100%
   :align: center

Select Best Workflow
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Get best workflow ID
   best_wf_id = top_models.iloc[0]["wflow_id"]

   # Extract and fit best workflow
   best_wf = wf_set[best_wf_id]
   best_fit = best_wf.fit(train_data)

   # Evaluate on test data
   best_fit = best_fit.evaluate(test_data)
   outputs, coefs, stats = best_fit.extract_outputs()

From Explicit Workflows
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow

   # Create explicit workflows
   wf1 = workflow().add_formula("y ~ x1").add_model(linear_reg())
   wf2 = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
   wf3 = workflow().add_formula("y ~ .").add_model(rand_forest())

   # Create workflow set
   wf_set = WorkflowSet.from_workflows([
       ("minimal", wf1),
       ("medium", wf2),
       ("full_rf", wf3),
   ])

   # Evaluate
   results = wf_set.fit_resamples(resamples=folds, metrics=metrics)

Access Individual Workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Access by ID
   wf = wf_set["minimal_linear_reg_1"]

   # Iterate over workflows
   for wf_id, wf in wf_set.items():
       print(f"{wf_id}: {wf.spec.model_type}")

   # Get all workflow IDs
   ids = list(wf_set.keys())

Nested (Per-Group) Modeling
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit separate models per group using ``fit_nested()``:

.. code-block:: python

   from py_workflowsets import WorkflowSet
   from py_parsnip import linear_reg, rand_forest

   wf_set = WorkflowSet.from_cross(
       preproc=["y ~ x1 + x2"],
       models=[linear_reg(), rand_forest(trees=100)]
   )

   # Fit separate model per group (per_group_prep=True by default; leak-safe)
   nested_results = wf_set.fit_nested(
       data=panel_data,
       group_col='country',
       per_group_prep=True,   # Prep each group's recipe independently (leak-safe; default)
       n_jobs=-1,             # Use all CPU cores
       verbose=True
   )

   # Collect metrics across groups
   metrics = nested_results.collect_metrics()
   ranking = nested_results.rank_results('rmse', n=5)

   # Note: per_group_prep defaults to True for both:
   #   - WorkflowSet.fit_nested():  per_group_prep=True (leak-safe)
   #   - Workflow.fit_nested():     per_group_prep=True (leak-safe)
   # Pass per_group_prep=False for the faster prep-once path on many groups.

Global Modeling
~~~~~~~~~~~~~~~

Fit a single model using all groups with ``fit_global()``:

.. code-block:: python

   # Group column becomes a predictor feature
   global_results = wf_set.fit_global(
       data=panel_data,
       group_col='country',
       n_jobs=-1,
       verbose=True
   )

   # Collect and rank results
   metrics = global_results.collect_metrics()
   ranking = global_results.rank_results('rmse')

Nested Resamples (Group-Aware CV)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluate workflows with cross-validation per group using ``fit_nested_resamples()``:

.. code-block:: python

   from py_rsample import time_series_cv

   # Create CV splits per group
   group_cv = {}
   for country, group_df in panel_data.groupby('country'):
       group_cv[country] = time_series_cv(
           group_df, initial='2 years', assess='3 months', skip='1 month'
       )

   # Evaluate all workflows across all group CV folds
   nested_cv_results = wf_set.fit_nested_resamples(
       resamples=group_cv,
       group_col='country',
       metrics=metric_set(rmse, mae),
       n_jobs=-1,
       pre_prep_recipes=False  # Default: don't pre-prep (safe for small folds)
   )

   # Collect and compare
   metrics = nested_cv_results.collect_metrics()
   ranking = nested_cv_results.rank_results('rmse')

Global Resamples (CV)
~~~~~~~~~~~~~~~~~~~~~

Evaluate workflows globally with cross-validation using ``fit_global_resamples()``:

.. code-block:: python

   from py_rsample import vfold_cv

   folds = vfold_cv(panel_data, v=5)

   global_cv_results = wf_set.fit_global_resamples(
       resamples=folds,
       group_col='country',
       metrics=metric_set(rmse, mae),
       n_jobs=-1
   )

   metrics = global_cv_results.collect_metrics()
   ranking = global_cv_results.rank_results('rmse')

Conformal Prediction Comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare conformal prediction intervals across all workflows using ``compare_conformal()``:

.. code-block:: python

   # Compare prediction interval width and coverage
   conformal_comparison = wf_set.compare_conformal(
       data=train_data,
       alpha=0.05,             # 95% prediction intervals
       method='auto',          # Auto-select conformal method per model
       n_jobs=-1
   )

   print(conformal_comparison)
   #          wflow_id            model preprocessor conf_method  avg_interval_width  coverage
   # 0  linear_reg_1       linear_reg     formula       split             12.34      0.953
   # 1  rand_forest_1     rand_forest     formula         cv+              8.76      0.962

   # Compare with multiple alpha levels
   multi_alpha = wf_set.compare_conformal(
       data=train_data,
       alpha=[0.05, 0.10, 0.20]
   )

Backtesting Integration
~~~~~~~~~~~~~~~~~~~~~~~~

Evaluate workflows with vintage cross-validation using ``fit_backtests()``:

.. code-block:: python

   from py_backtest import VintageCV
   from py_yardstick import metric_set, rmse, mae

   # Create vintage CV splits
   vintage_cv = VintageCV(
       data=vintage_data,
       as_of_col='as_of_date',
       date_column='date',
       initial='2 years',
       assess='3 months'
   )

   # Backtest all workflows
   backtest_results = wf_set.fit_backtests(
       resamples=vintage_cv,
       metrics=metric_set(rmse, mae),
       n_jobs=-1,
       verbose=True
   )

   # Analyze vintage-specific performance
   top_models = backtest_results.rank_results('rmse', n=5)
   drift = backtest_results.analyze_vintage_drift('rmse')

   # Visualize
   from py_backtest import plot_accuracy_over_time, plot_vintage_drift
   fig = plot_accuracy_over_time(backtest_results, metric='rmse')
   fig.show()

Important Notes
---------------

**rank_results() columns:**
``rank_results(metric='rmse')`` pivots metrics wide. The resulting DataFrame has ``rmse_mean`` and ``rmse_n`` columns (not ``rmse_std`` — use ``collect_metrics()`` for per-fold standard deviations):

.. code-block:: python

   ranking = results.rank_results(metric='rmse')
   # Columns: ['rank', 'wflow_id', 'preprocessor', 'model', 'rmse_mean', 'rmse_n', ...]
   print(ranking[['rank', 'wflow_id', 'rmse_mean']])

**collect_metrics() for per-fold stats:**
To get the standard deviation of metrics across folds, use ``collect_metrics()`` and aggregate:

.. code-block:: python

   metrics = results.collect_metrics()
   # Columns: ['wflow_id', 'metric', 'mean', 'std', 'n', 'preprocessor', 'model']
   rmse_summary = metrics[metrics['metric'] == 'rmse'][['wflow_id', 'mean', 'std']]

**per_group_prep defaults to True for both Workflow and WorkflowSet:**
``Workflow.fit_nested()`` defaults to ``per_group_prep=True`` (leak-safe).
``WorkflowSet.fit_nested()`` defaults to ``per_group_prep=True`` (leak-safe).
Both prep each group's recipe independently so per-group statistics never leak
across series. Pass ``per_group_prep=False`` explicitly for the faster
prep-once path on many-group runs.

**Formula alias:**
``WorkflowSet.from_cross()`` accepts both ``preproc=`` and ``formulas=`` as aliases for the preprocessor list.

Curated templates
-----------------

``core_tabular_workflowset(formula)`` and ``hybrid_ts_workflowset(formula, date_column)``
return a :class:`WorkflowSet` built in memory (no recipe JSON). ``list_templates()``
lists both ids. An engine whose optional dependency does not import is skipped
with a ``UserWarning``.

.. code-block:: python

   from py_workflowsets import core_tabular_workflowset, hybrid_ts_workflowset

   tabular = core_tabular_workflowset("y ~ .")
   hybrid = hybrid_ts_workflowset("y ~ .", date_column="date")

The same two setups are one-click entries in the dashboard template gallery
(``core-tabular``, ``hybrid-ts``) and MCP tools ``list_workflow_templates`` /
``create_workflow_from_template``.

See Also
--------

* :doc:`../user_guide/workflows` - User guide for workflows and workflowsets
* `Chapter 31 Notebook <../../_md/31-workflowsets-multi-model.ipynb>`_ - Textbook chapter with worked example

Read next
---------

..
   api-read-next:start

``WorkflowSet.from_cross`` crosses preprocessors with models.

* :doc:`Workflows <../user_guide/workflows>`
* Textbook chapter ``15-screening-many-models`` (Screening many models)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   WorkflowSet(workflows: Dict[str, Any], info: pandas.core.frame.DataFrame) -> None
       Collection of workflows for multi-model comparison. A WorkflowSet allows you to compare multiple workflows, either by providing them directly or by creating all combinations of preprocessors and models (cross-product)...
   WorkflowSetResults(results: List[Dict[str, Any]], workflow_set: 'WorkflowSet', metrics: Any, errors: Dict[str, str] = <factory>) -> None
       Results from fitting a WorkflowSet. Attributes: results: List of dictionaries containing results for each workflow workflow_set: The original WorkflowSet metrics: The metric set used for evaluation errors: Dictionary...
   WorkflowSetNestedResults(results: List[Dict[str, Any]], workflow_set: 'WorkflowSet', group_col: str) -> None
       Results from fitting WorkflowSet with fit_nested(). Provides group-aware metrics and results analysis across all workflows and all groups. Attributes: results: List of nested fit results per workflow workflow_set: The...
   WorkflowSetNestedResamples(results: List[Dict[str, Any]], workflow_set: 'WorkflowSet', group_col: str, metrics: Any) -> None
       Results from fit_nested_resamples() or fit_global_resamples(). Contains CV evaluation results for each workflow across each group. Attributes: results: List of dictionaries with CV results per (workflow, group) workfl...
   generate_formula_combinations(outcome: str, predictors: Optional[List[str]] = None, predictor_positions: Optional[Dict[int, List[str]]] = None, max_predictors: Optional[int] = None, min_predictors: int = 1, max_positions: Optional[int] = None, position_mode: str = 'sequential', include_interactions: bool = False, include_polynomials: bool = False, polynomial_degree: int = 2, interaction_depth: int = 2, deduplicate: bool = True) -> List[str]
       Generate all possible formula combinations. Supports TWO modes: 1. COMBINATION MODE: Uses 'predictors' parameter - generates all combinations 2. POSITIONAL MODE: Uses 'predictor_positions' parameter - generates positi...
   leave_out_formula_vars(outcome: str, predictors: List[str], max_predictors: Optional[int] = None, min_predictors: int = 1, include_interactions: bool = False, include_polynomials: bool = False, polynomial_degree: int = 2) -> List[str]
       Generate formulas by systematically leaving out predictor variables. This is an alias for 'generate_formula_combinations' in combination mode, named to match R's tidymodels workflowsets functionality. Parameters -----...
   generate_recipe_combinations(formula: Union[str, List[str], Dict[str, str]], step_groups: List[List[Union[Any, List[Any], NoneType]]], group_names: Optional[List[str]] = None, recipe_prefix: str = 'recipe', include_none_options: bool = False, template_data: Optional[pandas.core.frame.DataFrame] = None, validate: bool = True) -> Dict[str, Any]
       Generate all recipe combinations from grouped step options. Creates a cross-product of step options across groups, where each group represents a stage in the preprocessing pipeline (e.g., normalization, feature select...
   generate_recipe_grid(formula: Union[str, List[str], Dict[str, str]], step_options: Dict[str, List[Union[Any, List[Any], NoneType]]], recipe_prefix: str = 'recipe') -> Dict[str, Any]
       Generate recipes from a named dictionary of step options. Alternative interface to generate_recipe_combinations that uses a dictionary with named groups instead of positional lists. Args: formula: Recipe formula(s). C...
   count_recipe_combinations(step_groups: List[List[Union[Any, List[Any], NoneType]]], include_none_options: bool = False) -> int
       Calculate the number of recipe combinations without generating them. Useful for checking the size of the grid before generating. Args: step_groups: List of step option groups include_none_options: If True, count an ex...
   all_combinations(steps: List[Any], include_none: bool = True, min_steps: int = 0, max_steps: Optional[int] = None) -> List[Union[Any, List[Any], NoneType]]
       Generate all possible combinations (power set) of steps. Instead of OR (pick one) or AND (use all), this generates every possible subset of the provided steps, enabling systematic exploration of which step combination...
   auto_ml(data: pandas.core.frame.DataFrame, outcome: str, *, preset: str = 'quick', date_column: Optional[str] = None, group_column: Optional[str] = None, cv: Any = None, metrics: Any = None, n_jobs: int = -1, verbose: bool = True, mode: str = 'regression', formula: Optional[str] = None, suppress_warnings: bool = False, model_type: Optional[str] = None, seed: Optional[int] = 42) -> 'AutoMLResults'
       Create, evaluate, and rank a set of workflows automatically. Analyzes the input data, selects appropriate models and recipes for the chosen *preset*, builds a :class:'WorkflowSet', runs cross-validated evaluation, and...
   AutoMLResults(workflow_set: py_workflowsets.workflow_set.WorkflowSet, ws_results: py_workflowsets.workflow_set_results.WorkflowSetResults, preset: str, data_info: Dict[str, Any], training_data: pandas.core.frame.DataFrame, outcome: str, formula: str, metric: str, suggested_model_type: Optional[Dict[str, Any]] = None)
       Results from :func:'auto_ml'. Wraps a :class:'WorkflowSet' together with the fitted :class:'WorkflowSetResults' and data characteristics detected during analysis. Provides convenience methods for inspecting the leader...
   core_tabular_workflowset(formula: 'str', trees: 'int' = 100, tree_depth: 'int' = 4, learn_rate: 'float' = 0.1, include_rule_fit: 'bool' = True) -> 'WorkflowSet'
       Build the Core tabular template. Models: ''linear_reg'' (always), plus ''boost_tree'' engines xgboost, lightgbm, and catboost, plus ''rule_fit'', when their packages import. The recipe normalises numeric predictors on...
   hybrid_ts_workflowset(formula: 'str', date_column: 'Optional[str]' = None, trees: 'int' = 100, tree_depth: 'int' = 3, learn_rate: 'float' = 0.1, lags: 'Optional[List[int]]' = None, *, date_col: 'Optional[str]' = None) -> 'WorkflowSet'
       Build the Hybrid TS template. Models: ''lm_boost'', ''arima_boost'', ''lm_gam'', ''gam_boost'', each skipped when its optional dependency is missing. Lags use ''all_numeric()'' so the outcome is lagged on multivariate...
   list_templates() -> 'List[Dict[str, str]]'
       Return the public template catalogue. Each entry has ''id'', ''name'', and ''description''.
   workflowset_from_template(template_id: 'str', formula: 'str', date_column: 'Optional[str]' = None, *, date_col: 'Optional[str]' = None, **kwargs: 'Any') -> 'WorkflowSet'
       Dispatch ''template_id'' to the matching builder. ''date_col'' is a deprecated alias for ''date_column''.
   iterative_search(data: 'pd.DataFrame', formulas: 'Sequence[str]', models: 'Sequence[Any]', resamples: 'Any', *, metrics: 'Any' = None, primary_metric: 'str' = 'rmse', minimize: 'bool' = True, max_rounds: 'int' = 5, top_n: 'int' = 5, convergence_threshold: 'float' = 0.0001, patience: 'int' = 2, state_path: 'Optional[str]' = None, on_fingerprint_mismatch: 'str' = 'warn', candidate_policy: 'str' = 'shortlist_expand', candidate_fn: 'Optional[CandidateFn]' = None, max_new_formulas: 'int' = 8, n_jobs: 'Optional[int]' = 1, verbose: 'bool' = False, on_progress: 'Optional[Callable[[float, str], None]]' = None, cancel_check: 'Optional[Callable[[], bool]]' = None) -> 'IterativeSearchResults'
       Run a multi-round WorkflowSet search with :class:'~py_workflows.IterationState'. Parameters ---------- data : DataFrame Training frame (full resamples object will split internally). formulas : sequence of str Initial...
   IterativeSearchResults(state: 'IterationState', last_results: 'Optional[WorkflowSetResults]', round_metrics: 'List[pd.DataFrame]' = <factory>, convergence_reason: 'str' = 'max_rounds', formulas_by_round: 'List[List[str]]' = <factory>) -> None
       Outcome of :func:'iterative_search'.
   nested_tune_per_group(workflow, data: 'pd.DataFrame', group_col: 'str', *, outside: 'Callable', outside_args: 'Optional[dict]' = None, inside: 'Callable', inside_args: 'Optional[dict]' = None, tuner: 'str' = 'grid', tuner_args: 'Optional[dict]' = None, metrics=None, select: 'Optional[SelectionRule]' = None, seed: 'Optional[int]' = None, per_group_prep: 'bool' = True, min_group_size: 'int' = 30, n_jobs: 'Optional[int]' = None, on_group_error: "Literal['record', 'raise']" = 'record', date_column: 'Optional[str]' = None, compute_warn_threshold: 'int' = 50000) -> 'NestedTuneGroupResults'
       Nested-tune one workflow separately on every series of a stacked panel. Args: workflow: Unfitted workflow with at least one ''tune()'' placeholder. data: Stacked panel with one row per (group, time) observation. group...
   NestedTuneGroupResults(by_group: 'Mapping[Hashable, NestedTuneResults]', skipped: 'Mapping[Hashable, str]') -> None
       One :class:'py_tune.NestedTuneResults' per tuned group. Attributes: by_group: ''{group: NestedTuneResults}'' in sorted group order. skipped: ''{group: reason}'' for groups that were not tuned (too few rows, a design t...
   WorkflowSetNestedTuneResults(by_workflow: 'Mapping[str, NestedTuneGroupResults]') -> None
       Per-group nested tuning results for every workflow of a ''WorkflowSet''. Attributes: by_workflow: ''{wflow_id: NestedTuneGroupResults}'' in set order. Readers prepend a ''wflow_id'' column to the per-group readers. Wo...
   nested_workflow_map(object: 'Any', resamples: 'NestedResamples', fn: 'str' = 'nested_tune_grid', *, tuner_args: 'Optional[dict]' = None, metrics=None, select: 'Optional[SelectionRule]' = None, seed: 'Optional[int]' = None, n_jobs: 'Optional[int]' = None, inner_n_jobs: 'Optional[int]' = None, on_fold_error: "Literal['record', 'raise']" = 'record', verbose: 'bool' = False) -> 'NestedResultsSet'
       Run every workflow of a set through one nested design. Args: object: A :class:'WorkflowSet', or a ''{wflow_id: workflow}'' mapping. resamples: One :class:'py_rsample.NestedResamples' design shared by every workflow. f...
   NestedResultsSet(results: 'Dict[str, NestedTuneResults]', workflows: 'Dict[str, Any]', routes: 'Dict[str, str]', fn: 'str') -> None
       One :class:'py_tune.NestedTuneResults' per workflow of a set. Attributes: results: ''{wflow_id: NestedTuneResults}'' in set order. workflows: ''{wflow_id: workflow}'' (the workflows as given). routes: ''{wflow_id: orc...
   MAP_ORCHESTRATORS <tuple>
       Built-in immutable sequence. If no argument is given, the constructor returns an empty tuple. If iterable is specified the tuple is initialized from iterable's items. If the argument is a tuple, the return value is th...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_workflowsets.WorkflowSetNestedResults
   :no-members:
   :no-inherited-members:

.. autoclass:: py_workflowsets.WorkflowSetNestedResamples
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflowsets.generate_formula_combinations

.. autofunction:: py_workflowsets.leave_out_formula_vars

.. autofunction:: py_workflowsets.generate_recipe_combinations

.. autofunction:: py_workflowsets.generate_recipe_grid

.. autofunction:: py_workflowsets.count_recipe_combinations

.. autofunction:: py_workflowsets.all_combinations

.. autofunction:: py_workflowsets.auto_ml

.. autoclass:: py_workflowsets.AutoMLResults
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflowsets.core_tabular_workflowset

.. autofunction:: py_workflowsets.hybrid_ts_workflowset

.. autofunction:: py_workflowsets.list_templates

.. autofunction:: py_workflowsets.workflowset_from_template

.. autofunction:: py_workflowsets.iterative_search

.. autoclass:: py_workflowsets.IterativeSearchResults
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflowsets.nested_tune_per_group

.. autoclass:: py_workflowsets.NestedTuneGroupResults
   :no-members:
   :no-inherited-members:

.. autoclass:: py_workflowsets.WorkflowSetNestedTuneResults
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflowsets.nested_workflow_map

.. autoclass:: py_workflowsets.NestedResultsSet
   :no-members:
   :no-inherited-members:

..
   api-autodoc-missing:end
