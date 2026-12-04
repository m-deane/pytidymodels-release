"""
Tests for py_mlflow.integration: the WorkflowSet -> MLflow bridge and the
"load everything" convenience function.

Both are exercised against a real local MLflow tracking/registry directory
(temp `mlruns/`-style store) and real fitted py-tidymodels models -- no
mocked MLflow calls.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

try:
    import mlflow
    from mlflow.tracking import MlflowClient

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from py_parsnip import decision_tree, linear_reg, rand_forest
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, r_squared, rmse

from py_mlflow import load_bundle, log_prediction_batch, log_workflowset_results


@pytest.fixture
def sample_data():
    """Small real regression dataset."""
    np.random.seed(42)
    n = 60
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 2.0 * x1 - 1.5 * x2 + np.random.randn(n) * 0.3
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def temp_mlflow_dir():
    """Point MLflow tracking + registry at a fresh temp directory."""
    temp_dir = tempfile.mkdtemp()
    if MLFLOW_AVAILABLE:
        tracking_uri = Path(temp_dir).as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def small_workflow_set():
    """2-3 tiny, real models -- fast to fit, no extra deps beyond sklearn."""
    workflows = [
        workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()),
        workflow().add_formula("y ~ x1 + x2").add_model(decision_tree(tree_depth=3)),
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(rand_forest(trees=5).set_mode("regression")),
    ]
    return WorkflowSet.from_workflows(workflows, ids=["linear", "tree", "forest"])


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestLogWorkflowsetResults:
    """§2.1 -- log_workflowset_results()."""

    def test_logs_real_runs_with_metrics_and_models(
        self, sample_data, small_workflow_set, temp_mlflow_dir
    ):
        folds = vfold_cv(sample_data, v=3, seed=42)
        metrics = metric_set(rmse, mae, r_squared)
        results = small_workflow_set.fit_resamples(folds, metrics=metrics)

        summary = log_workflowset_results(
            small_workflow_set, results, sample_data, experiment_name="wfset_e2e"
        )

        # One row per workflow that produced results.
        assert isinstance(summary, pd.DataFrame)
        assert set(summary["wflow_id"]) == {"linear", "tree", "forest"}
        assert summary["run_id"].notna().all()
        assert (summary["model_uri"] == "runs:/" + summary["run_id"] + "/model").all()

        # Real runs exist in the tracking store: verify via mlflow.search_runs()
        # (not just that the function didn't crash) and via the local mlruns
        # directory this test's own tracking URI produced.
        experiment = mlflow.get_experiment_by_name("wfset_e2e")
        assert experiment is not None

        runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs_df) == 3
        assert set(runs_df["run_id"]) == set(summary["run_id"])

        # Metrics were really logged onto each run, matching collect_metrics().
        client = MlflowClient()
        cv_metrics = results.collect_metrics(summarize=True)
        for _, row in summary.iterrows():
            run = client.get_run(row["run_id"])
            expected = cv_metrics[cv_metrics["wflow_id"] == row["wflow_id"]]
            for _, metric_row in expected.iterrows():
                logged_value = run.data.metrics[metric_row["metric"]]
                assert logged_value == pytest.approx(metric_row["mean"], rel=1e-6)

        # Each run's model artifact is a real, loadable py-tidymodels model
        # that predicts correctly -- not a stub.
        for _, row in summary.iterrows():
            from py_mlflow import load_model

            loaded = load_model(row["model_uri"])
            preds = loaded.predict(sample_data.head(5))
            assert len(preds) == 5
            assert ".pred" in preds.columns
            assert preds[".pred"].notna().all()

        # The local mlruns-style store on disk actually holds these runs.
        experiment_dir = temp_mlflow_dir / experiment.experiment_id
        assert experiment_dir.exists()
        on_disk_run_dirs = {
            p.name for p in experiment_dir.iterdir() if p.is_dir() and p.name != "models"
        }
        assert set(summary["run_id"]).issubset(on_disk_run_dirs)

    def test_default_experiment_name(self, sample_data, small_workflow_set, temp_mlflow_dir):
        folds = vfold_cv(sample_data, v=3, seed=1)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse, mae))

        log_workflowset_results(small_workflow_set, results, sample_data)

        experiment = mlflow.get_experiment_by_name("workflowset_results")
        assert experiment is not None
        runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs_df) == 3

    def test_skips_workflows_absent_from_results(
        self, sample_data, small_workflow_set, temp_mlflow_dir
    ):
        """Only workflows present in results.results get logged."""
        folds = vfold_cv(sample_data, v=3, seed=7)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse))

        # Drop one workflow's result to simulate a partial run.
        results.results = [r for r in results.results if r["wflow_id"] != "forest"]

        summary = log_workflowset_results(
            small_workflow_set, results, sample_data, experiment_name="wfset_partial"
        )

        assert set(summary["wflow_id"]) == {"linear", "tree"}

    def test_register_creates_real_model_versions(
        self, sample_data, small_workflow_set, temp_mlflow_dir
    ):
        folds = vfold_cv(sample_data, v=3, seed=3)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse))

        summary = log_workflowset_results(
            small_workflow_set,
            results,
            sample_data,
            experiment_name="wfset_registered",
            register=True,
            model_name_prefix="WfsetE2E",
        )

        assert (summary["registered_name"] == "WfsetE2E_" + summary["wflow_id"]).all()
        assert summary["registered_version"].notna().all()

        client = MlflowClient()
        for _, row in summary.iterrows():
            mv = client.get_model_version(row["registered_name"], int(row["registered_version"]))
            assert mv is not None

            from py_mlflow import load_model

            loaded = load_model(
                f"models:/{row['registered_name']}/{int(row['registered_version'])}"
            )
            preds = loaded.predict(sample_data.head(3))
            assert len(preds) == 3


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestLoadBundle:
    """§2.2 -- load_bundle()."""

    def test_bundle_from_run_id_no_actualization(
        self, sample_data, small_workflow_set, temp_mlflow_dir
    ):
        """The common case: a model run with no prediction-logging data."""
        folds = vfold_cv(sample_data, v=3, seed=11)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse, mae))
        summary = log_workflowset_results(
            small_workflow_set, results, sample_data, experiment_name="bundle_no_actuals"
        )

        run_id = summary.iloc[0]["run_id"]

        bundle = load_bundle(run_id)

        assert bundle["run_id"] == run_id
        assert hasattr(bundle["model"], "predict")
        preds = bundle["model"].predict(sample_data.head(4))
        assert len(preds) == 4

        assert "rmse" in bundle["metrics"]
        assert isinstance(bundle["metrics"]["rmse"], float)

        # No actualization data was ever logged for this run -- graceful None,
        # not an error.
        assert bundle["actualization"] is None

    def test_bundle_from_runs_uri(self, sample_data, small_workflow_set, temp_mlflow_dir):
        folds = vfold_cv(sample_data, v=3, seed=13)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse))
        summary = log_workflowset_results(
            small_workflow_set, results, sample_data, experiment_name="bundle_runs_uri"
        )

        model_uri = summary.iloc[0]["model_uri"]
        bundle = load_bundle(model_uri)

        assert bundle["run_id"] == summary.iloc[0]["run_id"]
        assert hasattr(bundle["model"], "predict")

    def test_bundle_with_actualization_data(self, sample_data, small_workflow_set, temp_mlflow_dir):
        """A run that has BOTH a model and real log_prediction_batch()-shaped
        actualization data attached -- load_bundle must surface both,
        pulled back in exactly the shape monitoring.log_prediction_batch logs."""
        from py_mlflow import save_model

        fit = linear_reg().fit(sample_data, "y ~ x1 + x2")

        # Log real prediction-batch data via the actual monitoring function
        # (its own experiment/run), then attach the model artifacts to that
        # SAME run via the MLflow client -- a genuine MlflowClient API call,
        # not a mock, and exactly the artifact/metric shape load_bundle reads.
        predictions = fit.predict(sample_data)
        actuals = sample_data[["y"]]
        monitoring_run_id = log_prediction_batch(
            model_name="BundleActualsModel",
            predictions=predictions,
            actuals=actuals,
        )

        model_dir = tempfile.mkdtemp(prefix="bundle_actualization_model_")
        try:
            save_model(fit, model_dir)
            client = MlflowClient()
            client.log_artifacts(monitoring_run_id, model_dir, artifact_path="model")
        finally:
            shutil.rmtree(model_dir, ignore_errors=True)

        bundle = load_bundle(monitoring_run_id)

        assert bundle["run_id"] == monitoring_run_id
        assert hasattr(bundle["model"], "predict")
        assert bundle["model"].predict(sample_data.head(2)).shape[0] == 2

        assert "pred_mean" in bundle["metrics"]
        assert "rmse" in bundle["metrics"]

        assert bundle["actualization"] is not None
        assert bundle["actualization"]["predictions"] is not None
        assert bundle["actualization"]["actuals"] is not None
        assert len(bundle["actualization"]["predictions"]) == len(predictions)
        assert list(bundle["actualization"]["predictions"].columns) == [".pred"]
        assert bundle["actualization"]["features"] is None

    def test_bundle_from_models_uri(self, sample_data, small_workflow_set, temp_mlflow_dir):
        folds = vfold_cv(sample_data, v=3, seed=17)
        results = small_workflow_set.fit_resamples(folds, metrics=metric_set(rmse))
        summary = log_workflowset_results(
            small_workflow_set,
            results,
            sample_data,
            experiment_name="bundle_models_uri",
            register=True,
            model_name_prefix="BundleModelsUri",
        )
        row = summary.iloc[0]

        bundle = load_bundle(f"models:/{row['registered_name']}/{int(row['registered_version'])}")

        assert bundle["run_id"] == row["run_id"]
        assert hasattr(bundle["model"], "predict")
        assert bundle["actualization"] is None

    def test_bundle_from_models_none_stage_matches_none_stage_run_not_highest_version(
        self, sample_data, temp_mlflow_dir
    ):
        """Regression test: ``models:/<name>/None`` must resolve run_id/metrics
        to the version whose ``current_stage`` is literally "None" (MLflow's
        canonical stage for an un-promoted version), NOT to whatever version
        number happens to be highest overall.

        Registers v1 (left at the default "None" stage) then v2 of a
        DIFFERENT run (promoted to "Production", so it outranks v1 both by
        version number AND would previously satisfy the buggy
        ``version_or_stage.lower() not in ("latest", "none")`` skip). Per
        MLflow's own `models:/` URI semantics (`_parse_model_uri` /
        `_get_latest_model_version`), "None" is a real stage filter distinct
        from "latest" -- ``models:/<name>/None`` must resolve to v1, not v2.
        """
        from py_mlflow import save_model

        name = "RaceTestModel"
        mlflow.set_experiment("race_test_model")
        client = MlflowClient()

        fit_v1 = linear_reg().fit(sample_data, "y ~ x1 + x2")
        model_dir_v1 = tempfile.mkdtemp(prefix="race_test_model_v1_")
        try:
            with mlflow.start_run() as run_v1:
                run_id_v1 = run_v1.info.run_id
                client.log_metric(run_id_v1, "marker", 1.0)
                save_model(fit_v1, model_dir_v1)
                client.log_artifacts(run_id_v1, model_dir_v1, artifact_path="model")
        finally:
            shutil.rmtree(model_dir_v1, ignore_errors=True)
        version_v1 = mlflow.register_model(f"runs:/{run_id_v1}/model", name)
        # Freshly registered versions default to stage "None" -- no promotion.
        assert client.get_model_version(name, version_v1.version).current_stage == "None"

        other_data = sample_data.copy()
        other_data["y"] = -5.0 * sample_data["x1"] + np.random.randn(len(sample_data)) * 0.1
        fit_v2 = linear_reg().fit(other_data, "y ~ x1 + x2")
        model_dir_v2 = tempfile.mkdtemp(prefix="race_test_model_v2_")
        try:
            with mlflow.start_run() as run_v2:
                run_id_v2 = run_v2.info.run_id
                client.log_metric(run_id_v2, "marker", 2.0)
                save_model(fit_v2, model_dir_v2)
                client.log_artifacts(run_id_v2, model_dir_v2, artifact_path="model")
        finally:
            shutil.rmtree(model_dir_v2, ignore_errors=True)
        version_v2 = mlflow.register_model(f"runs:/{run_id_v2}/model", name)
        client.transition_model_version_stage(name, version_v2.version, "Production")
        # v2 must be the numerically-higher version -- otherwise this test
        # doesn't actually exercise the "highest version wins" bug.
        assert int(version_v2.version) > int(version_v1.version)

        bundle = load_bundle(f"models:/{name}/None")

        assert bundle["run_id"] == run_id_v1
        assert bundle["run_id"] != run_id_v2
        assert bundle["metrics"]["marker"] == 1.0
        assert hasattr(bundle["model"], "predict")

    def test_bundle_from_local_path_no_run(self, sample_data, temp_mlflow_dir, tmp_path):
        """A plain local save (no MLflow run behind it) degrades gracefully:
        the model still loads, but run_id/metrics/actualization come back
        empty instead of raising."""
        from py_mlflow import save_model

        fit = linear_reg().fit(sample_data, "y ~ x1 + x2")
        model_path = tmp_path / "plain_local_model"
        save_model(fit, str(model_path))

        with pytest.warns(UserWarning, match="Could not resolve"):
            bundle = load_bundle(str(model_path))

        assert bundle["run_id"] is None
        assert bundle["metrics"] == {}
        assert bundle["actualization"] is None
        assert hasattr(bundle["model"], "predict")
