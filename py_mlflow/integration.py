"""
Bridges between py-tidymodels multi-model workflows and MLflow.

This module provides convenience functions that sit on top of the existing
``py_mlflow`` primitives (``save_model``/``register_model``) and are meant to
be called AFTER a ``py_workflowsets``/``py_tune`` run completes -- they do not
change any signature in those packages. A user who does not want MLflow never
has it forced into their fit call; they simply skip calling these functions.

Functions:
    log_workflowset_results: Log every workflow in a fitted
        ``WorkflowSetResults`` (e.g. from ``WorkflowSet.fit_resamples()``) to
        MLflow in one call -- final model + CV metrics per workflow.
    load_bundle: Load a py-tidymodels model together with its run's
        actualization/prediction-logging data (if any) and metrics, from a
        single MLflow reference (run id, ``runs:/...``, or ``models:/...``).
"""

import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

try:
    import mlflow
    import mlflow.artifacts
    from mlflow.tracking import MlflowClient
except ImportError:
    raise ImportError(
        "MLflow is required for py_mlflow.integration. Install with: pip install mlflow"
    )

# Artifact-path -> filename contract logged by monitoring.log_prediction_batch:
# each of these subdirectories, when present under a run, holds exactly one
# CSV with this name (mlflow.log_artifact(local_csv_path, "<key>")).
_ACTUALIZATION_ARTIFACT_FILES = {
    "predictions": "predictions.csv",
    "actuals": "actuals.csv",
    "features": "features.csv",
}

_RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def log_workflowset_results(
    wf_set: Any,
    results: Any,
    train_data: pd.DataFrame,
    experiment_name: Optional[str] = None,
    register: bool = False,
    model_name_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """
    Log every workflow in a fitted WorkflowSetResults to MLflow in one call.

    ``WorkflowSet.fit_resamples()`` only evaluates each workflow across CV
    folds -- it keeps no final fitted model (``TuneResults.workflow`` is the
    original, UNFITTED ``Workflow``). To log a deployable model per workflow,
    this function fits each workflow's FINAL model on ``train_data`` and logs
    it (via :func:`py_mlflow.save_model`) together with its
    ``results.collect_metrics()`` row(s) to a dedicated MLflow run. This turns
    "fit all models, then log everything" into ``fit_resamples()`` + one more
    call, instead of a manual per-model loop calling ``py_mlflow`` functions.

    Only workflows present in ``results.results`` are logged (a workflow that
    raised during ``fit_resamples()`` and was dropped is skipped).

    Args:
        wf_set: The WorkflowSet used to produce ``results`` -- its
            ``.workflows`` dict supplies each unfitted Workflow to refit on
            ``train_data``.
        results: A ``WorkflowSetResults`` as returned by
            ``wf_set.fit_resamples(...)`` (or any ``workflow_map``/``tune_*``
            call that yields the same ``.results`` / ``.collect_metrics()``
            shape).
        train_data: Full training DataFrame used to fit each workflow's final
            model for logging/deployment.
        experiment_name: MLflow experiment to log runs under. Defaults to
            ``"workflowset_results"``.
        register: If True, also register each fitted model in the MLflow
            Model Registry, sourced from ``runs:/<run_id>/model`` (the run's
            own artifact copy made by this function -- a stable location
            inside the MLflow tracking store, unlike a raw local path).
        model_name_prefix: Registry name prefix used when ``register=True``;
            each workflow is registered as ``f"{model_name_prefix}_{wflow_id}"``.
            Defaults to ``experiment_name``.

    Returns:
        DataFrame with one row per logged workflow:
        ``[wflow_id, run_id, model_uri, registered_name, registered_version]``.

    Examples:
        >>> results = wf_set.fit_resamples(folds, metrics=metric_set(rmse, mae))
        >>> log_summary = log_workflowset_results(wf_set, results, train_data)
        >>> log_summary[["wflow_id", "run_id", "model_uri"]]
    """
    from py_mlflow import save_model

    experiment_name = experiment_name or "workflowset_results"
    mlflow.set_experiment(experiment_name)

    summary_metrics = results.collect_metrics(summarize=True)

    log_rows = []
    for result in results.results:
        wflow_id = result["wflow_id"]
        wf = wf_set.workflows[wflow_id]
        fit = wf.fit(train_data)

        wf_metrics = summary_metrics[summary_metrics["wflow_id"] == wflow_id]

        with mlflow.start_run(run_name=wflow_id) as run:
            mlflow.log_param("wflow_id", wflow_id)
            mlflow.log_param("model_type", wf.spec.model_type)
            mlflow.log_param("engine", wf.spec.engine)
            mlflow.log_param("mode", wf.spec.mode)

            for _, row in wf_metrics.iterrows():
                metric_name = str(row["metric"])
                mean_value = row.get("mean")
                if pd.notna(mean_value):
                    mlflow.log_metric(metric_name, float(mean_value))
                std_value = row.get("std")
                if std_value is not None and pd.notna(std_value):
                    mlflow.log_metric(f"{metric_name}_std", float(std_value))

            model_dir = tempfile.mkdtemp(prefix="py_mlflow_wfset_")
            try:
                save_model(fit, model_dir)
                mlflow.log_artifacts(model_dir, artifact_path="model")
            finally:
                shutil.rmtree(model_dir, ignore_errors=True)

            run_id = run.info.run_id

        # Registration happens AFTER the run closes, sourced from
        # "runs:/<run_id>/model" -- the run's own artifact copy already
        # persisted in the MLflow tracking store above, so the resulting
        # ModelVersion carries a real run_id link (unlike registering
        # straight from a local path/tempdir).
        registered_name = None
        registered_version = None
        if register:
            prefix = model_name_prefix or experiment_name
            registered_name = f"{prefix}_{wflow_id}"
            version = mlflow.register_model(f"runs:/{run_id}/model", registered_name)
            registered_version = int(version.version)

        log_rows.append(
            {
                "wflow_id": wflow_id,
                "run_id": run_id,
                "model_uri": f"runs:/{run_id}/model",
                "registered_name": registered_name,
                "registered_version": registered_version,
            }
        )

    return pd.DataFrame(log_rows)


def _resolve_run_id(model_uri_or_run_id: str, client: "MlflowClient") -> Optional[str]:
    """Resolve a run id from a ``runs:/``, ``models:/``, or bare run-id string.

    Returns None when ``model_uri_or_run_id`` is a plain local filesystem path
    (or any other reference with no associated MLflow run) -- callers must
    handle that gracefully rather than assume a run always exists.
    """
    if model_uri_or_run_id.startswith("runs:/"):
        return model_uri_or_run_id[len("runs:/") :].split("/", 1)[0]

    if model_uri_or_run_id.startswith("models:/"):
        remainder = model_uri_or_run_id[len("models:/") :]
        parts = remainder.split("/", 1)
        if len(parts) != 2:
            return None
        name, version_or_stage = parts
        if version_or_stage.isdigit():
            return client.get_model_version(name, version_or_stage).run_id
        versions = client.search_model_versions(f"name='{name}'")
        if version_or_stage.lower() != "latest":
            # MLflow's own `models:/<name>/<stage>` resolution (see
            # `_parse_model_uri`/`_get_latest_model_version` in
            # mlflow.store.artifact.utils.models) treats "None" as a real,
            # case-insensitive stage filter -- the canonical stage assigned
            # to every un-promoted version -- distinct from "latest", which
            # is the only value that skips stage filtering entirely.
            versions = [v for v in versions if v.current_stage.lower() == version_or_stage.lower()]
        if not versions:
            return None
        latest = max(versions, key=lambda v: int(v.version))
        return latest.run_id

    if _RUN_ID_RE.match(model_uri_or_run_id):
        return model_uri_or_run_id

    return None


def _normalize_model_uri(model_uri_or_run_id: str) -> str:
    """Expand a bare run id into the ``runs:/<id>/model`` URI convention used
    by :func:`log_workflowset_results` (and by ``register_model``'s
    ``runs:/<run_id>/model``). URIs are passed through unchanged."""
    if _RUN_ID_RE.match(model_uri_or_run_id):
        return f"runs:/{model_uri_or_run_id}/model"
    return model_uri_or_run_id


def _load_actualization_data(
    client: "MlflowClient", run_id: str
) -> Optional[Dict[str, Optional[pd.DataFrame]]]:
    """Read back whatever ``monitoring.log_prediction_batch``-shaped artifacts
    (``predictions/predictions.csv``, ``actuals/actuals.csv``,
    ``features/features.csv``) are attached to ``run_id``.

    Returns None when none of the three are present (the common case for a
    run that only ever had a model logged via ``log_workflowset_results`` /
    ``register_model``, never a monitoring batch).
    """
    top_level_paths = {artifact.path for artifact in client.list_artifacts(run_id)}
    present = [name for name in _ACTUALIZATION_ARTIFACT_FILES if name in top_level_paths]
    if not present:
        return None

    actualization: Dict[str, Optional[pd.DataFrame]] = {
        "predictions": None,
        "actuals": None,
        "features": None,
    }
    for name in present:
        local_dir = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name)
        csv_path = Path(local_dir) / _ACTUALIZATION_ARTIFACT_FILES[name]
        actualization[name] = pd.read_csv(csv_path)

    return actualization


def load_bundle(model_uri_or_run_id: str) -> Dict[str, Any]:
    """
    Load a py-tidymodels model together with its run's metrics and whatever
    actualization/prediction-logging data exists for that run, in one call.

    Args:
        model_uri_or_run_id: Any of:
            - a bare MLflow run id (e.g. ``"a1b2c3...".``), resolved to
              ``runs:/<id>/model``;
            - a ``runs:/<run_id>/<artifact_path>`` URI;
            - a ``models:/<name>/<version_or_stage>`` registry URI;
            - a local filesystem path to a saved model (no associated run --
              ``run_id``/``metrics``/``actualization`` come back empty/None).

    Returns:
        Dict with:
            - ``model``: the loaded ModelFit/WorkflowFit/NestedWorkflowFit
              (via :func:`py_mlflow.load_model`).
            - ``run_id``: the resolved MLflow run id, or None.
            - ``metrics``: dict of the run's logged metrics (``{}`` when
              ``run_id`` is None).
            - ``actualization``: dict with ``"predictions"``/``"actuals"``/
              ``"features"`` DataFrames (whichever were logged, e.g. by
              :func:`py_mlflow.log_prediction_batch` or
              :func:`log_workflowset_results`'s caller), or None when the run
              has no such data logged -- the common case. Never raises for a
              missing actualization; that is expected, not an error.

    Examples:
        >>> bundle = load_bundle("a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4")
        >>> bundle["model"].predict(new_data)
        >>> bundle["metrics"]["rmse"]
        >>> bundle["actualization"]  # None unless prediction batches were logged
    """
    from py_mlflow import load_model

    client = MlflowClient()
    run_id = _resolve_run_id(model_uri_or_run_id, client)
    model_uri = _normalize_model_uri(model_uri_or_run_id)

    model = load_model(model_uri)

    metrics: Dict[str, float] = {}
    actualization: Optional[Dict[str, Optional[pd.DataFrame]]] = None

    if run_id is not None:
        run = client.get_run(run_id)
        metrics = dict(run.data.metrics)
        actualization = _load_actualization_data(client, run_id)
    else:
        warnings.warn(
            f"Could not resolve an MLflow run id from '{model_uri_or_run_id}'; "
            "the loaded model is returned with empty metrics and no "
            "actualization data."
        )

    return {
        "model": model,
        "run_id": run_id,
        "metrics": metrics,
        "actualization": actualization,
    }
