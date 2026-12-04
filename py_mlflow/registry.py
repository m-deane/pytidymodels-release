"""
Model Registry utilities for py-tidymodels.

This module provides helper functions for working with MLflow Model Registry,
including model registration, versioning, stage transitions, and comparison.
"""

import hashlib
import threading
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import warnings

try:
    import cloudpickle
    import mlflow
    from mlflow.tracking import MlflowClient
    from mlflow.entities.model_registry import ModelVersion
    from mlflow.exceptions import MlflowException
except ImportError:
    raise ImportError(
        "MLflow is required for registry utilities. " "Install with: pip install mlflow"
    )

# Tag key used to record the content hash of a registered model version so that
# re-registering byte-identical model content is idempotent (returns the
# existing version instead of creating a duplicate). The leading underscore
# signals internal use; user-set tags should avoid this key.
_CONTENT_HASH_TAG = "_py_tidymodels_content_hash"

# Per-model-name locks serializing register_model()'s check-then-act sequence
# (_find_version_by_hash lookup, followed by save_model()+mlflow.register_model()+
# hash-tagging when no match is found). Without this, two threads racing to
# register byte-identical content can both observe "no existing match" before
# either finishes registering, and both create a new version tagged with the
# same content hash -- defeating the idempotency guarantee this module
# documents. Keyed by registered-model name so registrations of unrelated
# models are not serialized against each other; guarded by a separate lock
# so concurrent first-registrations of different names don't race on
# creating their own dict entries.
_REGISTRATION_LOCKS: Dict[str, threading.Lock] = {}
_REGISTRATION_LOCKS_GUARD = threading.Lock()


def _get_registration_lock(name: str) -> threading.Lock:
    """Return the process-wide lock serializing register_model() calls for ``name``."""
    with _REGISTRATION_LOCKS_GUARD:
        lock = _REGISTRATION_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _REGISTRATION_LOCKS[name] = lock
        return lock


class OutcomeResolutionError(ValueError):
    """Raised when the outcome column cannot be resolved from a model blueprint.

    Used by ``compare_model_versions`` to fail loudly instead of silently
    falling back to the first test_data column (which for time-series data is
    usually the date, yielding garbage prediction-vs-date metrics).
    """


def _outcome_from_blueprint(blueprint: Any) -> Optional[str]:
    """Read the outcome column name from a blueprint, or None if unavailable.

    Mirrors the resolution logic in ``py_parsnip.model_spec`` (the canonical
    pattern): the standard hardhat Blueprint stores the outcome role under
    ``blueprint.roles["outcome"]`` (a list/tuple) -- it has NO ``outcome_name``
    attribute. Raw-path models (Prophet/ARIMA) use dict blueprints carrying an
    ``"outcome_name"`` key, and a few legacy blueprints expose an
    ``outcome_name`` attribute. Returns the first outcome name found, else None.
    """
    if blueprint is None:
        return None
    # Standard hardhat Blueprint: roles is a Mapping role -> tuple of columns.
    roles = getattr(blueprint, "roles", None)
    if roles is not None:
        outcome_cols = roles.get("outcome", [None]) if hasattr(roles, "get") else [None]
        if outcome_cols:
            first = outcome_cols[0]
            if first is not None:
                return first
    # Raw-path dict blueprint (Prophet/ARIMA).
    if isinstance(blueprint, dict) and blueprint.get("outcome_name"):
        return blueprint["outcome_name"]
    # Legacy attribute-style blueprint.
    if getattr(blueprint, "outcome_name", None):
        return blueprint.outcome_name
    return None


def _resolve_outcome_name(model: Any) -> Optional[str]:
    """Resolve the outcome column name from a loaded model's blueprint.

    Probes ``model.blueprint`` first, then ``model.fit.blueprint`` (pyfunc
    wrappers / nested fits), returning the first resolvable outcome name. Returns
    None when no outcome can be determined -- callers must fail loudly rather
    than silently defaulting to the first column (which is the date for
    time-series data, producing garbage metrics).
    """
    outcome = _outcome_from_blueprint(getattr(model, "blueprint", None))
    if outcome is not None:
        return outcome
    fit = getattr(model, "fit", None)
    if fit is not None:
        return _outcome_from_blueprint(getattr(fit, "blueprint", None))
    return None


def _compute_model_hash(model_fit: Any) -> Optional[str]:
    """Compute a stable SHA256 content hash of a fitted model object.

    Uses ``cloudpickle.dumps`` (the same serializer used to persist the model)
    so the hash reflects the exact serialized content. Returns ``None`` if the
    model cannot be pickled, in which case the caller falls back to non-
    idempotent registration rather than failing — an unhashable model is simply
    treated as always-new content (the safe default).
    """
    try:
        return hashlib.sha256(cloudpickle.dumps(model_fit)).hexdigest()
    except Exception as e:  # pragma: no cover - defensive; pickling rarely fails
        warnings.warn(
            f"Could not compute content hash for idempotent registration "
            f"({e}); proceeding with non-idempotent registration."
        )
        return None


def _find_version_by_hash(
    client: "MlflowClient", name: str, content_hash: str
) -> Optional[ModelVersion]:
    """Return an existing model version whose content hash matches, else None.

    Scans ALL versions of the named model (not just the latest) so a match is
    found regardless of how many newer versions exist. Versions registered
    before this feature existed lack the hash tag and are correctly treated as
    non-matching.
    """
    try:
        existing = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return None
    for version in existing:
        tags = getattr(version, "tags", None) or {}
        if tags.get(_CONTENT_HASH_TAG) == content_hash:
            return version
    return None


def _call_metric_set(metrics, truth, estimate, train=None):
    """Call ``metrics(truth, estimate)`` threading ``train`` when supported.

    metric_set results and individual scale-free metrics (mase/rmsse) accept a
    ``train`` keyword carrying the training-outcome series; plain metrics
    (rmse, mae, ...) do not. We only pass ``train`` when the callable can accept
    it so a mixed metric set never raises ``TypeError``.
    """
    if train is not None and len(train) > 0:
        import inspect

        try:
            sig = inspect.signature(metrics)
            accepts_train = "train" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_train = False
        if accepts_train:
            return metrics(truth, estimate, train=train)
    return metrics(truth, estimate)


def register_model(
    model_fit: Any,
    name: str,
    tags: Optional[Dict[str, Any]] = None,
    description: Optional[str] = None,
    await_registration: bool = True,
) -> ModelVersion:
    """
    Register model in MLflow Model Registry.

    This function saves the model and registers it in the Model Registry,
    making it available for versioning, stage transitions, and deployment.

    Args:
        model_fit: ModelFit, WorkflowFit, or NestedWorkflowFit object
        name: Name for the registered model
        tags: Optional dict of tags to apply to the model version
        description: Optional description for the model version
        await_registration: If True, wait for registration to complete

    Returns:
        ModelVersion object with version information

    Raises:
        MlflowException: If registration fails

    Examples:
        >>> from py_mlflow import register_model
        >>> from py_parsnip import linear_reg
        >>>
        >>> spec = linear_reg()
        >>> fit = spec.fit(train_data, "y ~ x1 + x2")
        >>>
        >>> # Register model
        >>> version = register_model(
        ...     fit,
        ...     name="SalesForecast",
        ...     tags={"team": "data-science", "version": "v1"},
        ...     description="Linear regression model for sales forecasting"
        ... )
        >>> print(f"Registered version: {version.version}")
    """
    from py_mlflow import save_model

    # Get client
    client = MlflowClient()

    # Serialize the whole check-then-act sequence (hash lookup through
    # version creation + hash-tagging) per model name so two concurrent
    # callers registering byte-identical content cannot both observe "no
    # existing match" and each create their own duplicate version -- see
    # _get_registration_lock for why this is necessary.
    with _get_registration_lock(name):
        # Idempotency: if a version with byte-identical content is already
        # registered under this name, return it instead of saving + registering a
        # duplicate. The hash is computed from the in-memory model object BEFORE
        # save_model runs, so no run is logged and no new version is created when a
        # match is found. A None hash (unpicklable model) disables dedup and falls
        # back to the normal non-idempotent path.
        content_hash = _compute_model_hash(model_fit)
        if content_hash is not None:
            existing_version = _find_version_by_hash(client, name, content_hash)
            if existing_version is not None:
                # Re-apply any newly supplied tags/description to the existing
                # version so callers can still annotate it, but do not create a new
                # version.
                if tags:
                    for key, value in tags.items():
                        client.set_model_version_tag(
                            name, existing_version.version, key, str(value)
                        )
                if description:
                    client.update_model_version(
                        name, existing_version.version, description=description
                    )
                return client.get_model_version(name, existing_version.version)

        # Get or create active run
        active_run = mlflow.active_run()
        if active_run is None:
            # Ensure an experiment exists
            try:
                experiment = mlflow.get_experiment_by_name("model_registry")
                if experiment is None:
                    experiment_id = mlflow.create_experiment("model_registry")
                else:
                    experiment_id = experiment.experiment_id
            except Exception as e:
                warnings.warn(f"Failed to get/create model_registry experiment, using default: {e}")
                experiment_id = "0"

            # Create a temporary run for registration
            mlflow.set_experiment(experiment_id=experiment_id)
            with mlflow.start_run(run_name=f"register_{name}") as run:
                # Save locally (no registered_model_name here -- that would
                # register a spurious version sourced from the bare local
                # path, with no run_id) then log the saved directory as this
                # run's artifacts, so runs:/{run_id}/model below resolves to
                # something real instead of a URI pointing at nothing.
                save_model(model_fit, path="model")
                mlflow.log_artifacts("model", artifact_path="model")
                run_id = run.info.run_id
        else:
            # Use existing run. Same reasoning as above.
            save_model(model_fit, path="model")
            mlflow.log_artifacts("model", artifact_path="model")
            run_id = active_run.info.run_id

        # Get the registered model version
        model_uri = f"runs:/{run_id}/model"

        # Register model. mlflow.register_model() already catches
        # RESOURCE_ALREADY_EXISTS/ALREADY_EXISTS internally when creating the
        # registered-model name (see mlflow.tracking._model_registry.fluent.
        # _register_model) and proceeds to create a new version regardless -- so
        # that case never raises here. Any MlflowException that DOES reach this
        # point is therefore a genuine failure of the version-creation call
        # itself, meaning NO version was created for model_fit. Recovering by
        # assuming "latest existing version == the one we just registered" would
        # silently mistag an unrelated model version (wrong content hash, wrong
        # tags/description) and corrupt the idempotency index for future
        # register_model() calls, so we must not swallow this -- propagate it.
        result = mlflow.register_model(model_uri, name)
        version_number = result.version

        # Tag the new version with its content hash so a future register_model()
        # call with byte-identical content is deduplicated to this version. Done
        # immediately after registration and before user tags so the dedup marker
        # is in place as early as possible. A None hash means dedup was disabled.
        if content_hash is not None:
            client.set_model_version_tag(name, version_number, _CONTENT_HASH_TAG, content_hash)

        # Add tags if provided
        if tags:
            for key, value in tags.items():
                client.set_model_version_tag(name, version_number, key, str(value))

        # Add description if provided
        if description:
            client.update_model_version(name, version_number, description=description)

        # Get model version object
        model_version = client.get_model_version(name, version_number)

        return model_version


def get_latest_model(
    name: str, stage: Optional[str] = None, load: bool = True
) -> Union[Any, ModelVersion]:
    """
    Get latest model version from registry.

    Args:
        name: Name of registered model
        stage: Optional stage filter ("Production", "Staging", "Archived", None)
               If None, gets latest version regardless of stage
        load: If True, load and return the model object
              If False, return ModelVersion metadata only

    Returns:
        If load=True: Loaded model object (ModelFit, WorkflowFit, or NestedWorkflowFit)
        If load=False: ModelVersion object

    Raises:
        MlflowException: If model not found or no versions exist

    Examples:
        >>> from py_mlflow import get_latest_model
        >>>
        >>> # Get latest production model
        >>> model = get_latest_model("SalesForecast", stage="Production")
        >>> predictions = model.predict(test_data)
        >>>
        >>> # Get metadata only (fast)
        >>> version_info = get_latest_model("SalesForecast", load=False)
        >>> print(f"Version: {version_info.version}")
    """
    from py_mlflow import load_model

    client = MlflowClient()

    # Build filter query
    if stage:
        filter_string = f"name='{name}'"
        versions = client.search_model_versions(filter_string)
        # Filter by stage
        versions = [v for v in versions if v.current_stage == stage]
    else:
        filter_string = f"name='{name}'"
        versions = client.search_model_versions(filter_string)

    if not versions:
        stage_msg = f" in stage '{stage}'" if stage else ""
        raise MlflowException(f"No versions found for model '{name}'{stage_msg}")

    # Get latest version (highest version number)
    latest = max(versions, key=lambda v: int(v.version))

    if load:
        # Load and return model
        model_uri = f"models:/{name}/{latest.version}"
        return load_model(model_uri)
    else:
        # Return version metadata
        return latest


def transition_model_stage(
    name: str, version: Union[int, str], stage: str, archive_existing: bool = True
) -> ModelVersion:
    """
    Transition model to a different stage.

    Args:
        name: Name of registered model
        version: Version number to transition
        stage: Target stage ("Production", "Staging", "Archived", "None")
        archive_existing: If True and transitioning to Production/Staging,
                         archive existing models in that stage

    Returns:
        Updated ModelVersion object

    Raises:
        ValueError: If stage is invalid
        MlflowException: If transition fails

    Examples:
        >>> from py_mlflow import transition_model_stage
        >>>
        >>> # Promote to production
        >>> version = transition_model_stage(
        ...     "SalesForecast",
        ...     version=3,
        ...     stage="Production",
        ...     archive_existing=True
        ... )
        >>>
        >>> # Archive old version
        >>> transition_model_stage("SalesForecast", version=2, stage="Archived")
    """
    valid_stages = ["Production", "Staging", "Archived", "None"]
    if stage not in valid_stages:
        raise ValueError(f"Invalid stage '{stage}'. Must be one of {valid_stages}")

    client = MlflowClient()

    # Archive existing models in target stage if requested
    if archive_existing and stage in ["Production", "Staging"]:
        existing_versions = client.search_model_versions(f"name='{name}'")
        for v in existing_versions:
            if v.current_stage == stage:
                client.transition_model_version_stage(
                    name=name, version=v.version, stage="Archived"
                )

    # Transition target version
    updated_version = client.transition_model_version_stage(
        name=name, version=str(version), stage=stage
    )

    return updated_version


def compare_model_versions(
    name: str,
    versions: Optional[List[Union[int, str]]] = None,
    test_data: Optional[pd.DataFrame] = None,
    metrics: Optional[Any] = None,
    stages: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compare performance of multiple model versions.

    Args:
        name: Name of registered model
        versions: List of version numbers to compare. If None, compares all versions.
        test_data: Test dataset for evaluation (optional)
        metrics: Metric set from py_yardstick (optional, defaults to RMSE/MAE/R²)
        stages: List of stages to filter by (optional)

    Returns:
        DataFrame with version comparison including:
        - version: Version number
        - stage: Current stage
        - created: Creation timestamp
        - tags: Model tags
        - metrics: Performance metrics (if test_data provided)

    Examples:
        >>> from py_mlflow import compare_model_versions
        >>> from py_yardstick import metric_set, rmse, mae, r_squared
        >>>
        >>> # Compare all production versions
        >>> comparison = compare_model_versions(
        ...     "SalesForecast",
        ...     test_data=test_df,
        ...     metrics=metric_set(rmse, mae, r_squared),
        ...     stages=["Production", "Staging"]
        ... )
        >>> print(comparison.sort_values("rmse"))
    """
    from py_mlflow import load_model

    client = MlflowClient()

    # Get all versions
    all_versions = client.search_model_versions(f"name='{name}'")

    # Filter by specified versions. ModelVersion.version is a str in MLflow 2.x
    # but an int in MLflow 3.x, so normalise both sides to str before comparing
    # (otherwise the membership test silently matches nothing and the comparison
    # comes back empty).
    if versions:
        versions_str = {str(v) for v in versions}
        all_versions = [v for v in all_versions if str(v.version) in versions_str]

    # Filter by stages
    if stages:
        all_versions = [v for v in all_versions if v.current_stage in stages]

    if not all_versions:
        warnings.warn(f"No versions found for model '{name}' with given filters")
        return pd.DataFrame()

    # Build comparison data
    comparison_data = []

    for version in all_versions:
        version_data = {
            "version": int(version.version),
            "stage": version.current_stage,
            "created": pd.to_datetime(version.creation_timestamp, unit="ms"),
            "run_id": version.run_id,
        }

        # Add tags
        if version.tags:
            for key, value in version.tags.items():
                version_data[f"tag_{key}"] = value

        # Evaluate on test data if provided
        if test_data is not None:
            try:
                # Load model
                model_uri = f"models:/{name}/{version.version}"
                model = load_model(model_uri)

                # Get predictions
                predictions = model.predict(test_data)

                # Compute metrics
                if metrics is None:
                    from py_yardstick import metric_set, rmse, mae, r_squared

                    metrics = metric_set(rmse, mae, r_squared)

                # Extract outcome variable from the model's blueprint. The
                # standard hardhat Blueprint stores the outcome role under
                # blueprint.roles["outcome"] (a list/tuple) -- there is no
                # `outcome_name` attribute. Raw-path models (Prophet/ARIMA) use
                # dict blueprints with an "outcome_name" key. Mirror the
                # resolution logic in py_parsnip.model_spec.evaluate().
                outcome = _resolve_outcome_name(model)

                # FAIL LOUDLY: never silently fall back to column 0. For
                # time-series data column 0 is usually the date, so guessing it
                # silently computes RMSE of predictions vs. dates (garbage).
                # OutcomeResolutionError is raised OUTSIDE the per-version
                # warning handler below so it surfaces as a hard error rather
                # than being swallowed into a warning with garbage metrics.
                if outcome is None:
                    raise OutcomeResolutionError(
                        f"Could not resolve the outcome column from model "
                        f"version {version.version}'s blueprint. Refusing to "
                        f"guess the first column (which is often the date for "
                        f"time-series data). Ensure the model carries a "
                        f"blueprint with an 'outcome' role."
                    )
                if outcome not in test_data.columns:
                    raise OutcomeResolutionError(
                        f"Resolved outcome column '{outcome}' for model version "
                        f"{version.version} is not present in test_data "
                        f"(columns: {list(test_data.columns)})."
                    )

                # Compute metrics
                truth = test_data[outcome]
                estimate = predictions[".pred"]

                # Resolve the training-outcome series so scale-free TS metrics
                # (mase/rmsse) can compute their naive scaling factor. The loaded
                # workflow may carry its raw training data; pull the outcome column
                # from it when available. When the training series is genuinely
                # unavailable (e.g. a registry entry without stored training data),
                # leave train=None so the metric set skips-with-warning rather than
                # crashing this version's evaluation.
                train_outcome = None
                raw_train = getattr(model, "_raw_training_data", None)
                if raw_train is None and hasattr(model, "fit"):
                    raw_train = getattr(model.fit, "_raw_training_data", None)
                if raw_train is not None and outcome in getattr(raw_train, "columns", []):
                    train_outcome = raw_train[outcome].dropna().reset_index(drop=True)

                metric_results = _call_metric_set(metrics, truth, estimate, train=train_outcome)

                # Add metrics to version data
                # Handle both long format (with '.metric' column) and wide format
                if ".metric" in metric_results.columns:
                    for _, row in metric_results.iterrows():
                        metric_name = row[".metric"]
                        metric_value = row["value"]
                        version_data[metric_name] = metric_value
                elif "metric" in metric_results.columns:
                    for _, row in metric_results.iterrows():
                        metric_name = row["metric"]
                        metric_value = row["value"]
                        version_data[metric_name] = metric_value
                else:
                    # Wide format - metrics are columns
                    for col in metric_results.columns:
                        if col not in ["metric", ".metric", "value"]:
                            version_data[col] = metric_results[col].iloc[0]

            except OutcomeResolutionError:
                # The outcome column could not be resolved (or is absent from
                # test_data). This is a hard configuration error, not a
                # per-version flake -- re-raise so the caller cannot receive a
                # comparison table built on garbage (date-vs-prediction) metrics.
                raise
            except Exception as e:
                warnings.warn(f"Failed to evaluate version {version.version}: {str(e)}")

        comparison_data.append(version_data)

    # Convert to DataFrame
    comparison_df = pd.DataFrame(comparison_data)

    # Sort by version descending
    comparison_df = comparison_df.sort_values("version", ascending=False)

    return comparison_df


def list_registered_models(
    filter_string: Optional[str] = None, max_results: int = 100
) -> pd.DataFrame:
    """
    List all registered models with metadata.

    Args:
        filter_string: Optional filter query (e.g., "name LIKE 'Sales%'")
        max_results: Maximum number of models to return

    Returns:
        DataFrame with model information including:
        - name: Model name
        - latest_version: Latest version number
        - latest_stage: Stage of latest version
        - created: Creation timestamp
        - updated: Last update timestamp
        - tags: Model-level tags

    Examples:
        >>> from py_mlflow import list_registered_models
        >>>
        >>> # List all models
        >>> models = list_registered_models()
        >>> print(models[['name', 'latest_version', 'latest_stage']])
        >>>
        >>> # Filter by name pattern
        >>> sales_models = list_registered_models(filter_string="name LIKE 'Sales%'")
    """
    client = MlflowClient()

    # Search for registered models
    if filter_string:
        try:
            models = client.search_registered_models(
                filter_string=filter_string, max_results=max_results
            )
        except Exception as e:
            warnings.warn(f"Filter-based model search failed, falling back to manual filter: {e}")
            models = client.search_registered_models(max_results=max_results)
            # Simple name-based filtering
            if "LIKE" in filter_string.upper():
                pattern = filter_string.split("'")[1].replace("%", "")
                models = [m for m in models if pattern in m.name]
    else:
        models = client.search_registered_models(max_results=max_results)

    if not models:
        return pd.DataFrame()

    # Build model data
    model_data = []

    for model in models:
        # Get latest version
        latest_versions = model.latest_versions
        if latest_versions:
            latest = max(latest_versions, key=lambda v: int(v.version))
            latest_version = int(latest.version)
            latest_stage = latest.current_stage
            updated = pd.to_datetime(latest.last_updated_timestamp, unit="ms")
        else:
            latest_version = None
            latest_stage = None
            updated = None

        model_info = {
            "name": model.name,
            "latest_version": latest_version,
            "latest_stage": latest_stage,
            "created": (
                pd.to_datetime(model.creation_timestamp, unit="ms")
                if hasattr(model, "creation_timestamp")
                else None
            ),
            "updated": updated,
            "description": model.description if hasattr(model, "description") else None,
        }

        # Add tags if present
        if hasattr(model, "tags") and model.tags:
            for key, value in model.tags.items():
                model_info[f"tag_{key}"] = value

        model_data.append(model_info)

    # Convert to DataFrame
    models_df = pd.DataFrame(model_data)

    # Sort by updated timestamp
    if "updated" in models_df.columns and not models_df["updated"].isna().all():
        models_df = models_df.sort_values("updated", ascending=False)

    return models_df


def delete_model_version(name: str, version: Union[int, str]) -> None:
    """
    Delete a specific model version.

    Args:
        name: Name of registered model
        version: Version number to delete

    Raises:
        MlflowException: If deletion fails

    Examples:
        >>> from py_mlflow import delete_model_version
        >>> delete_model_version("SalesForecast", version=1)
    """
    client = MlflowClient()
    client.delete_model_version(name, str(version))


def delete_registered_model(name: str) -> None:
    """
    Delete entire registered model and all versions.

    Args:
        name: Name of registered model

    Raises:
        MlflowException: If deletion fails

    Examples:
        >>> from py_mlflow import delete_registered_model
        >>> delete_registered_model("OldModel")
    """
    client = MlflowClient()
    client.delete_registered_model(name)
