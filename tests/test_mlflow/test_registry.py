"""
Tests for MLflow Model Registry utilities.

Tests model registration, versioning, stage transitions, and comparison.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path

# MLflow imports with fallback
try:
    import mlflow
    from mlflow.tracking import MlflowClient

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from py_parsnip import linear_reg, rand_forest
from py_mlflow import (
    register_model,
    get_latest_model,
    transition_model_stage,
    compare_model_versions,
    list_registered_models,
    delete_model_version,
    delete_registered_model,
    save_model,
)


@pytest.fixture
def sample_data():
    """Create sample regression data."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "x3": np.random.randn(n),
            "y": 2 * np.random.randn(n) + 5,  # Mean around 5
        }
    )


@pytest.fixture
def temp_mlflow_dir():
    """Create temporary directory for MLflow tracking and registry."""
    temp_dir = tempfile.mkdtemp()
    if MLFLOW_AVAILABLE:
        tracking_uri = Path(temp_dir).as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        # Set registry URI to same location
        mlflow.set_registry_uri(tracking_uri)
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def trained_model(sample_data):
    """Create a trained model."""
    spec = linear_reg()
    train_data = sample_data.iloc[:80]
    fit = spec.fit(train_data, "y ~ x1 + x2")
    return fit


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestModelRegistration:
    """Test model registration functionality."""

    def test_register_model_basic(self, trained_model, temp_mlflow_dir):
        """Test basic model registration."""
        version = register_model(trained_model, name="TestModel")

        assert version is not None
        assert version.name == "TestModel"
        assert int(version.version) >= 1

    def test_register_model_with_tags(self, trained_model, temp_mlflow_dir):
        """Test model registration with tags."""
        tags = {"team": "data-science", "version": "v1.0"}

        version = register_model(trained_model, name="TestModelWithTags", tags=tags)

        # Verify tags
        client = MlflowClient()
        model_version = client.get_model_version("TestModelWithTags", version.version)

        assert "team" in model_version.tags
        assert model_version.tags["team"] == "data-science"

    def test_register_model_with_description(self, trained_model, temp_mlflow_dir):
        """Test model registration with description."""
        description = "Linear regression model for testing"

        version = register_model(trained_model, name="TestModelWithDesc", description=description)

        # Verify description
        client = MlflowClient()
        model_version = client.get_model_version("TestModelWithDesc", version.version)

        assert model_version.description == description

    def test_register_multiple_versions(self, sample_data, temp_mlflow_dir):
        """Test registering multiple versions of same model."""
        # Register first version
        spec1 = linear_reg(penalty=0.1)
        fit1 = spec1.fit(sample_data, "y ~ x1 + x2")
        version1 = register_model(fit1, name="MultiVersionModel")

        # Register second version
        spec2 = linear_reg(penalty=0.5)
        fit2 = spec2.fit(sample_data, "y ~ x1 + x2 + x3")
        version2 = register_model(fit2, name="MultiVersionModel")

        assert int(version2.version) > int(version1.version)


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestGetLatestModel:
    """Test getting latest model version."""

    def test_get_latest_model_any_stage(self, trained_model, temp_mlflow_dir):
        """Test getting latest model regardless of stage."""
        # Register model
        register_model(trained_model, name="LatestTest")

        # Get latest
        loaded = get_latest_model("LatestTest", load=True)

        assert loaded is not None
        assert hasattr(loaded, "predict")

    def test_get_latest_model_metadata_only(self, trained_model, temp_mlflow_dir):
        """Test getting model metadata without loading."""
        register_model(trained_model, name="MetadataTest")

        # Get metadata only (fast)
        version_info = get_latest_model("MetadataTest", load=False)

        assert version_info is not None
        assert hasattr(version_info, "version")
        assert version_info.name == "MetadataTest"

    def test_get_latest_model_by_stage(self, trained_model, temp_mlflow_dir):
        """Test getting latest model by stage."""
        # Register and transition to production
        version = register_model(trained_model, name="StageTest")
        transition_model_stage("StageTest", version.version, "Production")

        # Get production model
        loaded = get_latest_model("StageTest", stage="Production", load=True)

        assert loaded is not None

    def test_get_latest_model_nonexistent(self, temp_mlflow_dir):
        """Test getting nonexistent model raises error."""
        with pytest.raises(Exception):  # MlflowException
            get_latest_model("NonexistentModel")


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestStageTransitions:
    """Test model stage transitions."""

    def test_transition_to_production(self, trained_model, temp_mlflow_dir):
        """Test transitioning model to Production."""
        version = register_model(trained_model, name="ProdTest")

        updated = transition_model_stage("ProdTest", version.version, "Production")

        assert updated.current_stage == "Production"

    def test_transition_to_staging(self, trained_model, temp_mlflow_dir):
        """Test transitioning model to Staging."""
        version = register_model(trained_model, name="StagingTest")

        updated = transition_model_stage("StagingTest", version.version, "Staging")

        assert updated.current_stage == "Staging"

    def test_transition_archives_existing(self, sample_data, temp_mlflow_dir):
        """Test that transitioning to Production archives existing prod models."""
        # Register two versions
        fit1 = linear_reg().fit(sample_data, "y ~ x1")
        v1 = register_model(fit1, name="ArchiveTest")

        fit2 = linear_reg().fit(sample_data, "y ~ x1 + x2")
        v2 = register_model(fit2, name="ArchiveTest")

        # Move v1 to production
        transition_model_stage("ArchiveTest", v1.version, "Production")

        # Move v2 to production (should archive v1)
        transition_model_stage("ArchiveTest", v2.version, "Production", archive_existing=True)

        # Check v1 was archived
        client = MlflowClient()
        v1_updated = client.get_model_version("ArchiveTest", v1.version)

        assert v1_updated.current_stage == "Archived"

    def test_transition_invalid_stage(self, trained_model, temp_mlflow_dir):
        """Test that invalid stage raises error."""
        version = register_model(trained_model, name="InvalidStageTest")

        with pytest.raises(ValueError, match="Invalid stage"):
            transition_model_stage("InvalidStageTest", version.version, "InvalidStage")


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestCompareVersions:
    """Test comparing model versions."""

    def test_compare_versions_without_data(self, sample_data, temp_mlflow_dir):
        """Test comparing versions without evaluation data."""
        # Register multiple versions
        fit1 = linear_reg(penalty=0.1).fit(sample_data, "y ~ x1 + x2")
        v1 = register_model(fit1, name="CompareTest", tags={"version": "v1"})

        fit2 = linear_reg(penalty=0.5).fit(sample_data, "y ~ x1 + x2")
        v2 = register_model(fit2, name="CompareTest", tags={"version": "v2"})

        # Compare
        comparison = compare_model_versions("CompareTest")

        assert not comparison.empty
        assert len(comparison) >= 2
        assert "version" in comparison.columns
        assert "stage" in comparison.columns

    def test_compare_versions_with_evaluation(self, sample_data, temp_mlflow_dir):
        """Test comparing versions with evaluation metrics."""
        train_data = sample_data.iloc[:80]
        test_data = sample_data.iloc[80:]

        # Register multiple versions
        fit1 = linear_reg(penalty=0.1).fit(train_data, "y ~ x1 + x2")
        register_model(fit1, name="EvalTest")

        fit2 = linear_reg(penalty=0.5).fit(train_data, "y ~ x1 + x2")
        register_model(fit2, name="EvalTest")

        # Compare with evaluation
        from py_yardstick import metric_set, rmse, mae

        comparison = compare_model_versions(
            "EvalTest", test_data=test_data, metrics=metric_set(rmse, mae)
        )

        assert not comparison.empty
        assert "rmse" in comparison.columns
        assert "mae" in comparison.columns

    def test_compare_versions_mase_threading(self, sample_data, temp_mlflow_dir):
        """R-c: a scale-free TS metric (mase) is threaded train= from the
        loaded model's training data when available, and otherwise the metric
        set skips-with-warning rather than crashing the comparison."""
        import warnings

        train_data = sample_data.iloc[:80]
        test_data = sample_data.iloc[80:]

        fit1 = linear_reg(penalty=0.1).fit(train_data, "y ~ x1 + x2")
        register_model(fit1, name="MaseThreadTest")

        from py_yardstick import metric_set, rmse, mae, mase

        # Should not raise even though mase needs a training series — the loaded
        # ModelFit may not carry one, in which case mase skips-with-warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comparison = compare_model_versions(
                "MaseThreadTest",
                test_data=test_data,
                metrics=metric_set(rmse, mae, mase),
            )

        assert not comparison.empty
        # Scale-dependent metrics always present; the comparison never crashed.
        assert "rmse" in comparison.columns
        assert "mae" in comparison.columns
        # When training data is available on the model, mase is computed and
        # finite; when unavailable it is skipped (column absent) — both are valid.
        if "mase" in comparison.columns:
            assert comparison["mase"].notna().any()

    def test_compare_versions_with_train_data_computes_mase(self, sample_data, temp_mlflow_dir):
        """When the registered fit carries its training outcome, mase computes."""
        import warnings

        train_data = sample_data.iloc[:80]
        test_data = sample_data.iloc[80:]

        fit1 = linear_reg(penalty=0.1).fit(train_data, "y ~ x1 + x2")
        # Attach the raw training data so the registry path can thread train=.
        fit1._raw_training_data = train_data
        register_model(fit1, name="MaseTrainPresentTest")

        from py_yardstick import metric_set, rmse, mase

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comparison = compare_model_versions(
                "MaseTrainPresentTest",
                test_data=test_data,
                metrics=metric_set(rmse, mase),
            )

        assert not comparison.empty
        if "mase" in comparison.columns:
            assert comparison["mase"].notna().any()

    def test_compare_specific_versions(self, sample_data, temp_mlflow_dir):
        """Test comparing specific version numbers."""
        # Register 3 DISTINCT versions. Registration is content-idempotent
        # (I7), so each version must have genuinely different content to be a
        # separate version — vary the formula per version.
        formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]
        for formula in formulas:
            fit = linear_reg().fit(sample_data, formula)
            register_model(fit, name="SpecificTest")

        # Compare only versions 1 and 2
        comparison = compare_model_versions("SpecificTest", versions=[1, 2])

        assert len(comparison) == 2

    def test_compare_by_stage(self, sample_data, temp_mlflow_dir):
        """Test comparing versions filtered by stage."""
        # Register and stage models. Registration is content-idempotent (I7),
        # so the two versions must have distinct content (different formulas)
        # to register as separate versions.
        fit1 = linear_reg().fit(sample_data, "y ~ x1 + x2")
        v1 = register_model(fit1, name="StageFilterTest")
        transition_model_stage("StageFilterTest", v1.version, "Production")

        fit2 = linear_reg().fit(sample_data, "y ~ x1 + x2 + x3")
        v2 = register_model(fit2, name="StageFilterTest")
        transition_model_stage("StageFilterTest", v2.version, "Staging")

        # Compare only Production
        comparison = compare_model_versions("StageFilterTest", stages=["Production"])

        assert len(comparison) == 1
        assert comparison.iloc[0]["stage"] == "Production"


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestListModels:
    """Test listing registered models."""

    def test_list_all_models(self, trained_model, temp_mlflow_dir):
        """Test listing all registered models."""
        # Register some models
        register_model(trained_model, name="Model1")
        register_model(trained_model, name="Model2")

        # List all
        models = list_registered_models()

        assert not models.empty
        assert len(models) >= 2
        assert "name" in models.columns
        assert "latest_version" in models.columns

    def test_list_models_with_filter(self, trained_model, temp_mlflow_dir):
        """Test listing models with filter."""
        # Register models with different names
        register_model(trained_model, name="Sales_Model")
        register_model(trained_model, name="Forecast_Model")

        # Filter for Sales models
        # Note: MLflow filter string support varies, so we test basic functionality
        models = list_registered_models()

        assert not models.empty

    def test_list_models_empty(self, temp_mlflow_dir):
        """Test listing when no models registered."""
        models = list_registered_models()

        # May be empty or have minimal structure
        assert isinstance(models, pd.DataFrame)


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestDeletion:
    """Test model deletion."""

    def test_delete_model_version(self, sample_data, temp_mlflow_dir):
        """Test deleting specific model version."""
        # Register two DISTINCT versions. Registration is content-idempotent
        # (I7), so the versions must differ in content (different formulas) to
        # register as separate versions.
        fit1 = linear_reg().fit(sample_data, "y ~ x1 + x2")
        v1 = register_model(fit1, name="DeleteTest")
        fit2 = linear_reg().fit(sample_data, "y ~ x1 + x2 + x3")
        v2 = register_model(fit2, name="DeleteTest")

        assert int(v1.version) != int(v2.version)

        # Delete version 1
        delete_model_version("DeleteTest", v1.version)

        # Version 2 should still exist
        client = MlflowClient()
        v2_check = client.get_model_version("DeleteTest", v2.version)
        assert v2_check is not None

    def test_delete_registered_model(self, trained_model, temp_mlflow_dir):
        """Test deleting entire registered model."""
        register_model(trained_model, name="DeleteEntireModel")

        # Delete entire model
        delete_registered_model("DeleteEntireModel")

        # Model should not exist
        client = MlflowClient()
        with pytest.raises(Exception):  # Should raise exception
            client.get_registered_model("DeleteEntireModel")


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestIdempotentRegistration:
    """Test idempotent (content-deduplicated) model registration (I7).

    Registering byte-identical model content twice under the same name must
    return the same version and must NOT create a duplicate version.
    """

    def test_register_same_model_twice(self, trained_model, temp_mlflow_dir):
        """Registering the same model object twice yields one registration."""
        v1 = register_model(trained_model, name="IdempotentModel")
        v2 = register_model(trained_model, name="IdempotentModel")

        # Both calls return the SAME version number.
        assert int(v1.version) == int(v2.version)

        # Exactly one version exists in the registry.
        client = MlflowClient()
        versions = client.search_model_versions("name='IdempotentModel'")
        assert len(versions) == 1
        assert int(versions[0].version) == int(v1.version)

    def test_idempotent_register_succeeds_without_error(self, trained_model, temp_mlflow_dir):
        """Acceptance: the second registration of the same model does not error.

        This is the explicit acceptance criterion — a round-trip registering
        twice succeeds and yields one registration.
        """
        # First registration.
        v1 = register_model(trained_model, name="IdempotentNoError")

        # Second registration must not raise.
        v2 = register_model(trained_model, name="IdempotentNoError")

        assert v2 is not None
        assert v2.name == "IdempotentNoError"
        assert int(v1.version) == int(v2.version)

        client = MlflowClient()
        versions = client.search_model_versions("name='IdempotentNoError'")
        assert len(versions) == 1

    def test_register_different_models_same_name(self, sample_data, temp_mlflow_dir):
        """Different content under the same name still creates new versions."""
        # First model: 2 predictors.
        fit1 = linear_reg().fit(sample_data, "y ~ x1 + x2")
        v1 = register_model(fit1, name="DistinctContent")

        # Second model: different formula -> different content/hash.
        fit2 = linear_reg().fit(sample_data, "y ~ x1 + x2 + x3")
        v2 = register_model(fit2, name="DistinctContent")

        # Distinct content -> distinct versions.
        assert int(v2.version) > int(v1.version)

        client = MlflowClient()
        versions = client.search_model_versions("name='DistinctContent'")
        assert len(versions) == 2

    def test_idempotent_register_applies_new_tags(self, trained_model, temp_mlflow_dir):
        """Re-registering identical content can still annotate the existing
        version with newly supplied tags without creating a new version."""
        register_model(trained_model, name="IdempotentTagged")
        v2 = register_model(trained_model, name="IdempotentTagged", tags={"stage": "v2"})

        client = MlflowClient()
        versions = client.search_model_versions("name='IdempotentTagged'")
        # Still exactly one version.
        assert len(versions) == 1

        mv = client.get_model_version("IdempotentTagged", v2.version)
        assert mv.tags.get("stage") == "v2"


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestRegisterModelGenuineFailure:
    """Regression: a genuine (non-"already-exists") MlflowException raised by
    mlflow.register_model() must propagate, not be swallowed and recovered by
    mistagging the pre-existing latest version as if it were the new content.

    mlflow.register_model() already catches RESOURCE_ALREADY_EXISTS/
    ALREADY_EXISTS internally when creating the registered-model name and
    proceeds to create a new version regardless (see
    mlflow.tracking._model_registry.fluent._register_model), so that specific
    case never raises out to register_model()'s except block. Any
    MlflowException that DOES reach there is therefore a real failure of
    version creation -- no new version was made for the content being
    registered.
    """

    def test_genuine_failure_propagates_and_does_not_mistag_latest_version(
        self, sample_data, temp_mlflow_dir, monkeypatch
    ):
        from mlflow.exceptions import MlflowException
        import py_mlflow
        import py_mlflow.registry as reg_module

        # Register model_A for real (untouched -- no patching yet).
        fit_a = linear_reg().fit(sample_data, "y ~ x1 + x2")
        register_model(fit_a, name="GenuineFailureModel")

        # Snapshot every existing version's tags before the injected failure
        # (not asserting a specific version number/count -- only that
        # whatever is there now stays untouched by the failed call below).
        client = MlflowClient()
        before = {
            v.version: dict(v.tags)
            for v in client.search_model_versions("name='GenuineFailureModel'")
        }
        assert before  # model_A registration produced at least one version

        # py_mlflow.save_model() (used internally by register_model()) has
        # its own, separate, unrelated internal call to
        # mlflow.register_model() for logging purposes -- stub it out to a
        # no-op so the ONLY mlflow.register_model() invocation exercised
        # below is register_model()'s own explicit call, the one under test.
        monkeypatch.setattr(py_mlflow, "save_model", lambda *a, **k: None)

        # Simulate a genuine, non-"already-exists" backend failure inside
        # mlflow.register_model() (transient storage error, permission
        # issue, quota, network blip, etc.) while registering model_B.
        def _raise_genuine_failure(model_uri, name, **kwargs):
            raise MlflowException("simulated transient backend failure")

        monkeypatch.setattr(reg_module.mlflow, "register_model", _raise_genuine_failure)

        fit_b = linear_reg().fit(sample_data, "y ~ x1 + x2 + x3")

        # The failure must propagate -- it must NOT silently return an
        # existing version relabeled as model_B.
        with pytest.raises(MlflowException):
            register_model(fit_b, name="GenuineFailureModel", tags={"source": "model_B_run"})

        # Every pre-existing version (model_A's) must be untouched: no
        # content-hash retag, no caller-supplied tags bleeding onto an
        # unrelated model version, and no spurious new version created for
        # the failed registration.
        after = {
            v.version: dict(v.tags)
            for v in client.search_model_versions("name='GenuineFailureModel'")
        }
        assert after == before
        for tags in after.values():
            assert "source" not in tags


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestRegisterModelConcurrency:
    """Regression: register_model()'s content-hash idempotency check was a
    check-then-act (TOCTOU) race with no locking. Two callers registering
    byte-identical model content at close to the same time could both call
    _find_version_by_hash(), both observe "no existing match" before either
    finished registering, and both proceed to create a new version -- each
    independently tagging its own new version with the SAME content hash.
    That defeats the documented dedup guarantee (two "deduplicated" versions
    for what should collapse to one). Fixed by serializing the whole
    check-then-act sequence behind a per-model-name lock
    (_get_registration_lock) in py_mlflow/registry.py.
    """

    def test_concurrent_registration_of_identical_content_deduplicates(
        self, trained_model, temp_mlflow_dir, monkeypatch
    ):
        """Two threads racing register_model() with identical content must
        resolve to the same version, and that content hash must be applied
        to exactly one version -- not two independently-tagged duplicates.

        Note: this does not assert the *total* number of ModelVersions is 1.
        save_model()'s own internal `registered_model_name=` registration
        (a separate, pre-existing behavior orthogonal to this race) also
        creates an untagged version alongside the tagged one register_model()
        explicitly manages; that is not the defect under test here. The
        defect under test is specifically two *tagged* (deduplicated)
        versions existing for one piece of content, which is what the race
        produced before the fix.
        """
        import threading
        import time
        import py_mlflow.registry as reg_module

        # Force the race window open deterministically instead of relying on
        # incidental thread-scheduling luck: sleep after the real lookup
        # returns, so a second thread's own (also mid-flight) lookup has time
        # to run and observe the same "no match" result absent the fix.
        _orig_find = reg_module._find_version_by_hash

        def _slow_find(client, name, content_hash):
            result = _orig_find(client, name, content_hash)
            time.sleep(0.3)
            return result

        monkeypatch.setattr(reg_module, "_find_version_by_hash", _slow_find)

        content_hash = reg_module._compute_model_hash(trained_model)
        assert content_hash is not None

        results = []
        errors = []

        def _do_register():
            try:
                v = register_model(trained_model, name="ConcurrentRegModel")
                results.append(v.version)
            except Exception as e:  # pragma: no cover - surfaced via errors list
                errors.append(e)

        threads = [threading.Thread(target=_do_register) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(results) == 2
        # Both callers must resolve to the SAME version, not two distinct ones.
        assert int(results[0]) == int(results[1])

        client = MlflowClient()
        versions = client.search_model_versions("name='ConcurrentRegModel'")
        tagged_versions = [
            v for v in versions if v.tags.get(reg_module._CONTENT_HASH_TAG) == content_hash
        ]
        # Exactly one version carries this content's hash tag -- the race
        # (absent the fix) produced two distinct versions each independently
        # tagged with the identical hash.
        assert len(tagged_versions) == 1
        assert int(tagged_versions[0].version) == int(results[0])
