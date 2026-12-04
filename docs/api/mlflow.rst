py-mlflow: Experiment Tracking
==============================

MLflow integration for model tracking, registry, and deployment.

Overview
--------

The py-mlflow package wraps the open-source `MLflow <https://mlflow.org>`_ platform to provide:

* **Custom MLflow flavor**: save/load py-tidymodels ``WorkflowFit`` objects with full Blueprint preservation
* **Auto-logging**: hooks into ``tune_grid()`` and ``fit_resamples()`` to log parameters, metrics, and artifacts automatically
* **Model registry lifecycle**: register models, version them, and transition through Staging → Production → Archived stages
* **Deployment utilities**: artifact management, model validation, and model cards
* **Production monitoring**: log live predictions and detect input drift
* **Native Blueprint serialization**: formulaic's ``ModelSpec`` is picklable — Blueprint saves cleanly alongside JSON

The package is optional. Install with::

   pip install mlflow

All py-mlflow imports are guarded and will raise a clear ``ImportError`` if mlflow is not installed.

Workflow Summary
~~~~~~~~~~~~~~~~

1. Set a local or remote tracking URI with ``mlflow.set_tracking_uri()``
2. Create/set an experiment with ``mlflow.set_experiment()``
3. Wrap tuning or evaluation in ``start_run()`` for auto-logging
4. Save the best model with ``save_mlflow()``
5. Register the saved model with ``register_model()``
6. Promote the registered version with ``transition_stage()``

Flavor
------

.. automodule:: py_mlflow.flavor
   :members:
   :undoc-members:
   :show-inheritance:

Registry
--------

.. automodule:: py_mlflow.registry
   :members:
   :undoc-members:
   :show-inheritance:

Deployment
----------

.. automodule:: py_mlflow.deployment
   :members:
   :undoc-members:
   :show-inheritance:

Monitoring
----------

.. automodule:: py_mlflow.monitoring
   :members:
   :undoc-members:
   :show-inheritance:

Save/Load
---------

.. automodule:: py_mlflow.save_load
   :members:
   :undoc-members:
   :show-inheritance:

Usage Example
-------------

.. code-block:: python

   from py_mlflow import save_mlflow, load_model, start_run
   from py_mlflow.registry import register_model, transition_stage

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

Important Notes
---------------

**tune_grid vs select_best:**
``tune_grid()`` returns a ``TuneResults`` object.  Use ``show_best(metric='rmse', n=3)`` to get a DataFrame of top configurations.  Use ``select_best(metric='rmse')`` to get a **dict** of the single best parameter set (not a DataFrame).

.. code-block:: python

   best_params = tune_results.select_best(metric='rmse')
   # Returns: {'trees': 100, 'mtry': 3, 'min_n': 5}  (a plain dict)
   best_trees = int(best_params['trees'])

**collect_metrics() returns per-fold rows:**
``fit_resamples().collect_metrics()`` returns one row per fold, per metric.  To compute mean and standard deviation, aggregate manually:

.. code-block:: python

   cv_metrics = resample_results.collect_metrics()
   # columns: ['metric', 'value', '.resample', '.config']
   summary = cv_metrics.groupby('metric')['value'].agg(['mean', 'std'])

**Local tracking URI:**
Point MLflow at a local directory to avoid needing a server:

.. code-block:: python

   import mlflow, tempfile
   mlflow_dir = tempfile.mkdtemp(prefix='mlflow_')
   mlflow.set_tracking_uri(f'file://{mlflow_dir}')

See Also
--------

* :doc:`../user_guide/mlflow_tracking` - User guide for experiment tracking
* `Chapter 28 Notebook <../../_md/28-mlflow-experiment-tracking.ipynb>`_ - Textbook chapter with worked example

Read next
---------

..
   api-read-next:start

``save_model`` and ``load_model`` round-trip a ``ModelFit`` or ``WorkflowFit``.

* :doc:`MLflow tracking <../user_guide/mlflow_tracking>`
* Textbook chapter ``29-experiment-tracking-with-mlflow`` (Experiment tracking with MLflow)

..
   api-read-next:end

Public signatures
-----------------

..
   api-signature-catalog:start

.. code-block:: text

   save_model(model: Any, path: str, conda_env: Union[str, Dict, NoneType] = None, signature: Optional[Any] = None, input_example: Optional[pandas.core.frame.DataFrame] = None, registered_model_name: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> None
       Save py-tidymodels model to MLflow format (convenience wrapper). This is a convenience function that wraps flavor.save_model() with additional validation and defaults. Args: model: ModelFit, WorkflowFit, or NestedWork...
   load_model(model_uri: str, validate: bool = True) -> Any
       Load py-tidymodels model from MLflow format (convenience wrapper). This is a convenience function that wraps flavor.load_model() with optional validation. Args: model_uri: URI to model location (path, runs:/, models:/...
   get_model_info(model_uri: str) -> Dict[str, Any]
       Get metadata about saved model without loading full artifacts. Args: model_uri: URI to model location Returns: Dict with model metadata Examples: >>> from py_mlflow import get_model_info >>> info = get_model_info("mod...
   validate_model_exists(path: str) -> bool
       Check if model exists at given path. Args: path: Path to model directory Returns: True if model exists and appears valid Examples: >>> from py_mlflow import validate_model_exists >>> if validate_model_exists("models/m...
   register_model(model_fit: Any, name: str, tags: Optional[Dict[str, Any]] = None, description: Optional[str] = None, await_registration: bool = True) -> mlflow.entities.model_registry.model_version.ModelVersion
       Register model in MLflow Model Registry. This function saves the model and registers it in the Model Registry, making it available for versioning, stage transitions, and deployment. Args: model_fit: ModelFit, Workflow...
   get_latest_model(name: str, stage: Optional[str] = None, load: bool = True) -> Union[Any, mlflow.entities.model_registry.model_version.ModelVersion]
       Get latest model version from registry. Args: name: Name of registered model stage: Optional stage filter ("Production", "Staging", "Archived", None) If None, gets latest version regardless of stage load: If True, loa...
   transition_model_stage(name: str, version: Union[int, str], stage: str, archive_existing: bool = True) -> mlflow.entities.model_registry.model_version.ModelVersion
       Transition model to a different stage. Args: name: Name of registered model version: Version number to transition stage: Target stage ("Production", "Staging", "Archived", "None") archive_existing: If True and transit...
   compare_model_versions(name: str, versions: Optional[List[Union[int, str]]] = None, test_data: Optional[pandas.core.frame.DataFrame] = None, metrics: Optional[Any] = None, stages: Optional[List[str]] = None) -> pandas.core.frame.DataFrame
       Compare performance of multiple model versions. Args: name: Name of registered model versions: List of version numbers to compare. If None, compares all versions. test_data: Test dataset for evaluation (optional) metr...
   list_registered_models(filter_string: Optional[str] = None, max_results: int = 100) -> pandas.core.frame.DataFrame
       List all registered models with metadata. Args: filter_string: Optional filter query (e.g., "name LIKE 'Sales%'") max_results: Maximum number of models to return Returns: DataFrame with model information including: -...
   delete_model_version(name: str, version: Union[int, str]) -> None
       Delete a specific model version. Args: name: Name of registered model version: Version number to delete Raises: MlflowException: If deletion fails Examples: >>> from py_mlflow import delete_model_version >>> delete_mo...
   delete_registered_model(name: str) -> None
       Delete entire registered model and all versions. Args: name: Name of registered model Raises: MlflowException: If deletion fails Examples: >>> from py_mlflow import delete_registered_model >>> delete_registered_model(...
   create_deployment_artifact(model_fit: Any, config: Dict[str, Any], output_path: Optional[str] = None, include_tests: bool = True) -> pathlib.Path
       Create deployment-ready artifact bundle. This function packages the model with configuration, validation tests, and deployment metadata into a complete artifact bundle. Args: model_fit: ModelFit, WorkflowFit, or Neste...
   validate_deployment(model_path: str, test_data: pandas.core.frame.DataFrame, expected_metrics: Optional[Dict[str, float]] = None, tolerance: float = 0.1) -> Dict[str, Any]
       Validate model meets deployment criteria. This function runs a series of validation checks to ensure the model is ready for deployment, including artifact checks, prediction checks, and performance validation. Args: m...
   create_model_card(model_fit: Any, metrics: Optional[Dict[str, float]] = None, data_info: Optional[Dict[str, Any]] = None, output_path: Optional[str] = None) -> str
       Generate model card markdown documentation. Creates comprehensive model documentation following model card best practices, including model details, intended use, performance metrics, and limitations. Args: model_fit:...
   export_for_serving(model_fit: Any, path: str, format: str = 'mlflow', include_example: bool = True, sample_data: Optional[pandas.core.frame.DataFrame] = None) -> pathlib.Path
       Export model for serving in various formats. Args: model_fit: ModelFit, WorkflowFit, or NestedWorkflowFit object path: Output path for exported model format: Export format - "mlflow", "python" (default: "mlflow") incl...
   log_prediction_batch(model_name: str, predictions: pandas.core.frame.DataFrame, actuals: Optional[pandas.core.frame.DataFrame] = None, features: Optional[pandas.core.frame.DataFrame] = None, metadata: Optional[Dict[str, Any]] = None, run_name: Optional[str] = None) -> str
       Log batch predictions for monitoring. This function logs predictions to MLflow for performance tracking, debugging, and audit purposes. Args: model_name: Name of the model predictions: DataFrame with predictions (must...
   detect_data_drift(reference_data: pandas.core.frame.DataFrame, current_data: pandas.core.frame.DataFrame, threshold: float = 0.05, method: str = 'ks') -> Dict[str, Any]
       Detect data drift using statistical tests. Compares distributions of current data against reference (training) data to detect potential drift that might affect model performance. Args: reference_data: Reference datase...
   monitor_model_performance(model_name: str, window: str = '7d', metrics: Optional[List[str]] = None) -> pandas.core.frame.DataFrame
       Get model performance metrics over time window. Retrieves logged performance metrics from MLflow for a specified model and time window, useful for monitoring performance degradation. Args: model_name: Name of the mode...
   create_monitoring_dashboard_data(model_name: str, reference_data: pandas.core.frame.DataFrame, current_data: pandas.core.frame.DataFrame, predictions: pandas.core.frame.DataFrame, actuals: Optional[pandas.core.frame.DataFrame] = None) -> Dict[str, Any]
       Create comprehensive monitoring dashboard data. Aggregates drift detection, performance metrics, and prediction statistics into a single data structure suitable for dashboard visualization. Args: model_name: Name of t...
   ModelCard(title: str = 'Model Card')
       Structured model documentation following Google's Model Cards standard. Auto-populates model details, training data info, evaluation metrics, and limitations from fitted model or workflow objects. Parameters ---------...
   log_workflowset_results(wf_set: Any, results: Any, train_data: pandas.core.frame.DataFrame, experiment_name: Optional[str] = None, register: bool = False, model_name_prefix: Optional[str] = None) -> pandas.core.frame.DataFrame
       Log every workflow in a fitted WorkflowSetResults to MLflow in one call. ''WorkflowSet.fit_resamples()'' only evaluates each workflow across CV folds -- it keeps no final fitted model (''TuneResults.workflow'' is the...
   load_bundle(model_uri_or_run_id: str) -> Dict[str, Any]
       Load a py-tidymodels model together with its run's metrics and whatever actualization/prediction-logging data exists for that run, in one call. Args: model_uri_or_run_id: Any of: - a bare MLflow run id (e.g. ''"a1b2c3...

..
   api-signature-catalog:end

..
   api-autodoc-missing:start

.. autoclass:: py_mlflow.ModelCard
   :no-members:
   :no-inherited-members:

.. autofunction:: py_mlflow.log_workflowset_results

.. autofunction:: py_mlflow.load_bundle

..
   api-autodoc-missing:end
