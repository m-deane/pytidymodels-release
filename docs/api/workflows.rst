py-workflows: Pipeline Composition
====================================

The ``py_workflows`` package provides tools for composing preprocessing + model + postprocessing into unified workflows.

Core Classes
------------

.. autoclass:: py_workflows.Workflow
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_workflows.WorkflowFit
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: py_workflows.NestedWorkflowFit
   :members:
   :undoc-members:
   :show-inheritance:

Main Functions
--------------

.. autofunction:: py_workflows.workflow

Examples
--------

Basic Workflow
~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import linear_reg

   # Create workflow
   wf = (
       workflow()
       .add_formula("sales ~ price + advertising")
       .add_model(linear_reg())
   )

   # Fit and evaluate
   wf_fit = wf.fit(train_data)
   wf_fit = wf_fit.evaluate(test_data)

   # Extract outputs
   outputs, coefs, stats = wf_fit.extract_outputs()

Method Chaining
~~~~~~~~~~~~~~~

.. code-block:: python

   # Full pipeline in one chain
   outputs, coefs, stats = (
       workflow()
       .add_formula("y ~ x1 + x2 + x3")
       .add_model(linear_reg().set_engine("sklearn"))
       .fit(train_data)
       .evaluate(test_data)
       .extract_outputs()
   )

Panel/Grouped Models
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import recursive_reg, rand_forest

   # Nested approach: separate model per group
   wf = (
       workflow()
       .add_formula("sales ~ lag1 + lag2 + lag3")
       .add_model(recursive_reg(base_model=rand_forest(), lags=7))
   )

   nested_fit = wf.fit_nested(data, group_col="store_id")
   predictions = nested_fit.predict(test_data)
   outputs, coefs, stats = nested_fit.extract_outputs()

   # Global approach: single model with group as feature
   global_fit = wf.fit_global(data, group_col="store_id")
   predictions = global_fit.predict(test_data)

Extracting Components
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Fit workflow
   wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train_data)

   # Extract components
   model_fit = wf_fit.extract_fit_parsnip()
   preprocessor = wf_fit.extract_preprocessor()
   model_spec = wf_fit.extract_spec_parsnip()

   # Access underlying engine model
   sklearn_model = model_fit.extract_fit_engine()

Expected signs
~~~~~~~~~~~~~~

``Workflow.add_expected_signs`` records one map of variable name to ``-1``
(decreasing), ``0`` (no constraint), or ``1`` (increasing). A fitted workflow
exposes the same map as ``fit.expected_signs`` (an empty dict when unset).
XGBoost, LightGBM, and CatBoost receive the map as ``monotone_constraints``
in post-recipe column order. Linear coefficients are checked, not constrained:
``check_sign_consistency(fit)`` returns ``variable``, ``expected_sign``,
``estimate``, and ``consistent``.

.. code-block:: python

   from py_workflows import workflow
   from py_workflows.economic_constraints import check_sign_consistency
   from py_parsnip import boost_tree

   fit = (
       workflow()
       .add_formula("y ~ price + income")
       .add_model(boost_tree(trees=200).set_engine("xgboost"))
       .add_expected_signs({"price": -1, "income": 1})
       .fit(train)
   )
   fit.expected_signs  # {"price": -1, "income": 1}
   check_sign_consistency(fit)

Forecasting
~~~~~~~~~~~

.. code-block:: python

   from py_workflows import workflow
   from py_parsnip import prophet_reg

   # Fit workflow
   wf = workflow().add_formula("sales ~ date").add_model(prophet_reg())
   wf_fit = wf.fit(train_data)

   # Generate h-step ahead forecasts with automatic date generation
   forecast_df = wf_fit.forecast(horizon=30)  # 30 steps ahead

   # Future exogenous rows, a coverage alias, and reference rows for plotting.
   # ``h`` aliases ``horizon``. ``conf_interval`` aliases ``conf_level``.
   # ``alpha`` is the tail (coverage = 1 - alpha). ``actual_data`` adds a
   # ``.key`` column (``actual`` / ``prediction``).
   forecast_df = wf_fit.forecast(
       new_data=future_exog, conf_interval=0.95, actual_data=history
   )

   # forecast() also works with NestedWorkflowFit
   nested_fit = wf.fit_nested(data, group_col="store_id")
   nested_forecast = nested_fit.forecast(horizon=30)

Conformal Prediction
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Get 95% conformal prediction intervals
   preds = wf_fit.conformal_predict(test_data, alpha=0.05)
   print(preds[['.pred', '.pred_lower', '.pred_upper']])

Read next
---------

..
   api-read-next:start

``fit_nested`` takes ``group_col``. Undersized groups are skipped unless you opt into the pooled fallback.

* :doc:`Workflows <../user_guide/workflows>`
* Textbook chapter ``07-a-model-workflow`` (A model workflow)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   workflow() -> py_workflows.workflow_spec.Workflow
       Create a new empty workflow. Returns: Empty Workflow ready for composition Examples: >>> wf = ( ... workflow() ... .add_formula("sales ~ price + advertising") ... .add_model(linear_reg(penalty=0.1).set_engine("sklearn...
   Workflow(preprocessor: Optional[Any] = None, spec: Optional[py_parsnip.model_spec.ModelSpec] = None, post: Optional[Any] = None, case_weights: Optional[str] = None, model_name: Optional[str] = None, model_group_name: Optional[str] = None, expected_signs: Dict[str, int] = <factory>) -> None
       Immutable workflow composition. Workflows combine preprocessing (formula or recipe) with a model specification into a single pipeline that can be fitted and used for prediction. Attributes: preprocessor: Formula strin...
   WorkflowFit(workflow: 'Workflow', pre: Any, fit: py_parsnip.model_spec.ModelFit, post: Optional[Any] = None, calibrator: Optional[Any] = None, formula: Optional[str] = None, recipe_prepped_without_outcome: bool = False, is_global_fit: bool = False, group_col: Optional[str] = None, _train_group_values: Optional[pandas.core.frame.DataFrame] = None, _test_group_values: Optional[pandas.core.frame.DataFrame] = None, _raw_training_data: Optional[pandas.core.frame.DataFrame] = None) -> None
       Fitted workflow containing preprocessing and model fit. Attributes: workflow: Original Workflow specification pre: Fitted preprocessor (formula or recipe) fit: ModelFit object from parsnip post: Optional Postprocessor...
   NestedWorkflowFit(workflow: py_workflows.workflow_spec.Workflow, group_col: str, group_fits: dict, group_recipes: Optional[dict], group_train_data: dict) -> None
       Fitted workflow with separate models for each group (panel/grouped modeling). This class holds multiple fitted models, one per group, enabling independent forecasting for each group while maintaining a unified interfa...
   Postprocessor(clip: 'Optional[Clip]' = None, round_digits: 'Optional[int]' = None, threshold: 'Optional[float]' = None, positive_class: 'Any' = 1, negative_class: 'Any' = 0, calibrate: 'Optional[str]' = None, calibration_prop: 'Optional[float]' = None, buffer: 'Optional[float]' = None, equivocal_class: 'str' = 'equivocal', bound_prediction: 'Optional[Clip]' = None) -> None
       Bound, clip, round, threshold, or calibrate prediction columns. ''bound_prediction'' truncates ''.pred'' only (R ''probably::bound_prediction''). ''clip'' is the legacy range adjustment and may be set as well. ''round...
   bound_prediction(x: 'pd.DataFrame', lower_limit: 'Any' = -inf, upper_limit: 'Any' = inf) -> 'pd.DataFrame'
       Truncate numeric ''.pred'' to ''[lower_limit, upper_limit]''. R ''probably::bound_prediction'' (and ''tailor::adjust_numeric_range'', which calls it). ''None'', ''NA'', and ''NaN'' leave that side open, the same as om...
   Calibrator(method: 'str', model: 'Any', source_column: 'str', calibration_rows: 'int', training_inputs: 'np.ndarray', calibration_index: 'Any' = None) -> None
       Fitted map from a model score to a calibrated prediction. ''training_inputs'' are the out-of-sample scores the calibrator was fit on (the positive-class probability, or ''.pred'' for linear calibration). ''calibration...
   cal_apply(calibrator: 'Calibrator', frame: 'pd.DataFrame') -> 'pd.DataFrame'
       Return ''frame'' with the calibrator's source column adjusted. Probability methods clip to ''[0, 1]''. A single complementary ''.pred_<class>'' column is set to ''1 - p''.
   IterationState(current_round: 'int' = 0, best_metric_history: 'List[float]' = <factory>, best_wflow_id: 'Optional[str]' = None, shortlist_ids: 'List[str]' = <factory>, formulas_tried: 'List[str]' = <factory>, extra: 'Dict[str, Any]' = <factory>, convergence_threshold: 'float' = 0.0001, patience: 'int' = 2, best_score: 'Optional[float]' = None, best_formula: 'Optional[str]' = None, best_round: 'Optional[int]' = None, rounds_without_improvement: 'int' = 0, stop_reason: 'Optional[str]' = None, minimize: 'Optional[bool]' = None, best_se: 'Optional[float]' = None, n_near_ties: 'Optional[int]' = None, score_table: 'List[Dict[str, Any]]' = <factory>, fingerprint: 'Optional[Dict[str, Any]]' = None) -> None
       Lightweight round-over-round state manager for iterative WorkflowSet searches. Attributes ---------- current_round : int Current (most recently completed) round number. Starts at 0. best_metric_history : list of float...
   MissingOutcomeError <type>
       A supervised recipe step was prepped on a frame that has no outcome. Supervised steps (those with ''is_supervised'' true) fit against the outcome column. Prepping them on predictors only used to be a silent no-op or a...
   recipe_needs_history(recipe: 'Any') -> 'bool'
       Return True when a prepared recipe has history-dependent steps. The step list is the shared registry in ''py_recipes.history_registry'' (also used by ''py_sensitivity''), so the lists cannot drift apart.
   bake_with_history(prepared_recipe: 'Any', new_data: 'pd.DataFrame', history_df: 'Optional[pd.DataFrame]', *, drop_columns: 'Optional[list]' = None, preserve_new_rows: 'bool' = False) -> 'pd.DataFrame'
       Bake ''new_data'' with optional training history prepended. Args: prepared_recipe: Fitted recipe (''PreparedRecipe'') with ''.bake()'' new_data: Rows to bake (prediction / test / calibration window) history_df: Raw tr...
   fit_direct_multi_horizon(data: 'pd.DataFrame', outcome: 'str', horizons: 'Iterable[int]', *, predictors: 'Optional[list]' = None, model_spec: 'Any' = None, date_col: 'str' = 'date') -> 'Dict[int, Any]'
       Fit one workflow per horizon ''h'' with ''step_lead([outcome], leads=[h])''. Returns ''{h: WorkflowFit}''. Rows that cannot form the lead are dropped by ''step_naomit''.
   ForecastTable(entries: 'Tuple[_Entry, ...]') -> None
       One row per fitted model, plus calibration once ''calibrate'' has run. ''forecast'' and ''accuracy'' read that calibration. Both return a new frame. ''calibrate'' returns a new table.
   forecast_table(*models: 'Any', descriptions: 'Optional[Sequence[str]]' = None) -> 'ForecastTable'
       Build a forecast table from fitted models. Each model is a fitted workflow or another object whose ''predict'' returns a ''.pred'' column. ''descriptions'' replaces the default label, which is the uppercase model type...
   to_sql(workflow_fit, table: 'str' = 'input', dialect: 'str' = 'ansi') -> 'str'
       Return one ''SELECT ... AS ".pred" FROM table'' statement. ''dialect'' is ''ansi'', ''sqlite'', ''postgres'', or ''duckdb''. ''linear_reg'' and gaussian-identity ''glm'' score the linear predictor. A binomial logit ''...
   workflow_to_script(workflow_or_fit) -> 'str'
       Return a script whose ''build_workflow()'' rebuilds the workflow. The script is generated from the in-memory spec, engine arguments, recipe steps, and formula. It does not embed the training rows. Calling ''build_work...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_workflows.Postprocessor
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflows.bound_prediction

.. autoclass:: py_workflows.Calibrator
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflows.cal_apply

.. autoclass:: py_workflows.IterationState
   :no-members:
   :no-inherited-members:

.. autoexception:: py_workflows.MissingOutcomeError
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflows.recipe_needs_history

.. autofunction:: py_workflows.bake_with_history

.. autofunction:: py_workflows.fit_direct_multi_horizon

.. autoclass:: py_workflows.ForecastTable
   :no-members:
   :no-inherited-members:

.. autofunction:: py_workflows.forecast_table

.. autofunction:: py_workflows.to_sql

.. autofunction:: py_workflows.workflow_to_script

..
   api-autodoc-missing:end
