MLflow Integration
==================

py-tidymodels integrates with MLflow for experiment tracking, model registry, and deployment, enabling reproducible ML workflows.

Overview
--------

The py-mlflow package provides:

* Custom MLflow flavor for py-tidymodels models
* Auto-logging for tune_grid() and fit_resamples()
* Model registry with lifecycle management
* Deployment utilities and validation
* Production monitoring and drift detection
* Native Blueprint serialization (formulaic's ModelSpec is picklable)

Quick Start
-----------

.. code-block:: python

   import mlflow
   from py_mlflow import log_model, load_model
   from py_workflows import workflow
   from py_parsnip import linear_reg

   # Set tracking URI
   mlflow.set_tracking_uri("sqlite:///mlflow.db")
   mlflow.set_experiment("my-experiment")

   # Train model
   wf = workflow().add_formula('y ~ x1 + x2').add_model(linear_reg())
   fit = wf.fit(train)

   # Log to MLflow
   with mlflow.start_run():
       log_model(fit, "model")
       mlflow.log_metrics({"rmse": 0.5, "mae": 0.3})

   # Load model later
   loaded = load_model("runs:/abc123/model")
   preds = loaded.predict(test)

Auto-Logging
------------

Automatically log tuning results:

.. code-block:: python

   from py_mlflow import autolog
   from py_tune import tune_grid, grid_regular
   from py_rsample import vfold_cv

   # Enable auto-logging
   autolog()

   # Create tunable workflow
   spec = linear_reg(penalty=tune(), mixture=tune())
   wf = workflow().add_formula('y ~ .').add_model(spec)

   # Tune - all runs logged automatically
   results = tune_grid(
       wf,
       resamples=vfold_cv(train, v=5),
       grid=grid_regular({'penalty': {'range': (0.001, 1)}, 'mixture': {'range': (0, 1)}}, levels=5)
   )

   # Each parameter combination logged as nested run
   # Metrics, parameters, and artifacts captured automatically

Custom MLflow Flavor
--------------------

py-tidymodels provides a custom MLflow flavor:

.. code-block:: python

   from py_mlflow import log_model, load_model

   # Log model with signature
   with mlflow.start_run():
       signature = mlflow.models.infer_signature(
           train[['x1', 'x2']],
           fit.predict(train)
       )

       log_model(
           fit,
           artifact_path="model",
           signature=signature,
           input_example=train[['x1', 'x2']].head()
       )

   # Load as py-tidymodels model
   loaded = load_model("runs:/run_id/model")

   # Or load as PyFunc for deployment
   pyfunc_model = mlflow.pyfunc.load_model("runs:/run_id/model")

Model Registry
--------------

Register and manage model versions:

.. code-block:: python

   from py_mlflow import register_model, transition_stage

   # Register model
   model_uri = "runs:/abc123/model"
   mv = register_model(model_uri, "sales-forecast")

   print(f"Registered version: {mv.version}")

   # Transition to staging
   transition_stage("sales-forecast", mv.version, "Staging")

   # After validation, promote to production
   transition_stage("sales-forecast", mv.version, "Production")

   # Load production model
   prod_model = load_model("models:/sales-forecast/Production")

Model Comparison
----------------

Compare models in the registry:

.. code-block:: python

   from py_mlflow import compare_models

   # Compare versions
   comparison = compare_models(
       model_name="sales-forecast",
       versions=[1, 2, 3],
       metrics=['rmse', 'mae', 'r_squared']
   )

   print(comparison)

   # Find best version
   best = comparison.loc[comparison['rmse'].idxmin()]

Deployment
----------

Prepare models for deployment:

.. code-block:: python

   from py_mlflow import prepare_deployment, validate_deployment

   # Prepare deployment artifacts
   deployment = prepare_deployment(
       model_name="sales-forecast",
       version=3,
       include_validation=True
   )

   # Validate before deployment
   validation = validate_deployment(
       deployment,
       test_data=test,
       expected_schema=schema
   )

   if validation.passed:
       # Deploy (example with MLflow serving)
       mlflow.models.serve(
           model_uri="models:/sales-forecast/3",
           port=5000
       )

Production Monitoring
---------------------

Monitor models in production:

.. code-block:: python

   from py_mlflow import ProductionMonitor

   # Create monitor
   monitor = ProductionMonitor(
       model_name="sales-forecast",
       version=3
   )

   # Log predictions
   monitor.log_predictions(
       inputs=new_data,
       predictions=preds,
       actuals=actuals  # When available
   )

   # Check for drift
   drift_report = monitor.check_drift(
       reference_data=train,
       current_data=recent_data
   )

   if drift_report.drift_detected:
       print("Warning: Data drift detected!")
       print(drift_report.details)

Blueprint Serialization
-----------------------

py-tidymodels uses formulaic for formula parsing, which produces picklable ModelSpec objects:

.. code-block:: python

   # Blueprints are automatically serialized
   # No special handling needed (formulaic ModelSpec is natively picklable)

   # The custom flavor handles:
   # - Formula preservation
   # - Factor level encoding
   # - Column order
   # - Preprocessing state

Experiment Organization
-----------------------

Organize experiments effectively:

.. code-block:: python

   import mlflow

   # Create hierarchical experiment structure
   mlflow.set_experiment("project/sales-forecasting/v2")

   # Use tags for organization
   with mlflow.start_run(tags={
       "team": "forecasting",
       "dataset": "sales-2023",
       "model_type": "time_series"
   }):
       log_model(fit, "model")

   # Search experiments
   runs = mlflow.search_runs(
       experiment_names=["project/sales-forecasting/v2"],
       filter_string="tags.model_type = 'time_series'"
   )

Workflow Integration
--------------------

MLflow works seamlessly with py-tidymodels workflows:

.. code-block:: python

   from py_workflows import workflow
   from py_workflowsets import WorkflowSet

   # Log workflow set results
   wf_set = WorkflowSet.from_cross(
       preproc=['y ~ x1 + x2'],
       models=[linear_reg(), rand_forest()]
   )

   with mlflow.start_run(run_name="workflow-comparison"):
       results = wf_set.fit_resamples(folds)

       # Log each workflow as nested run
       for wflow_id in results.workflow_ids:
           with mlflow.start_run(run_name=wflow_id, nested=True):
               metrics = results.collect_metrics(wflow_id)
               mlflow.log_metrics(metrics.to_dict())

Best Practices
--------------

1. **Use consistent experiment naming**: Establish naming conventions early
2. **Log input examples**: Include sample inputs for signature inference
3. **Version data alongside models**: Track which data version was used
4. **Set up lifecycle policies**: Define when models move between stages
5. **Monitor drift continuously**: Set up automated drift detection
6. **Document model cards**: Include model documentation in artifacts

See Also
--------

* :doc:`../api/mlflow` - Complete API reference
* :doc:`../examples/mlflow_tracking` - Detailed examples
* `MLflow Documentation <https://mlflow.org/docs/latest/index.html>`_
