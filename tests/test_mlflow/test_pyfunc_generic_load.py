"""
Regression tests: a model registered via py_mlflow.register_model() must be
loadable through the STANDARD, GENERIC ``mlflow.pyfunc.load_model()`` API --
not only via py-tidymodels' own ``py_mlflow.load_model()``/``get_latest_model()``.

Root cause (pre-fix): ``register_model()`` called
``save_model(model_fit, path="model", registered_model_name=name)``, which
writes the model to a plain local directory (never uploaded to the MLflow
run's artifact store) and, via ``registered_model_name``, ALSO registers a
spurious first model version sourced straight from that bare local path.
``register_model()`` then registered a SECOND ("real") version from
``runs:/<run_id>/model`` -- but since nothing was ever logged to the run
(no ``mlflow.log_artifacts`` call), that URI pointed at nothing. Both the
generic ``mlflow.pyfunc.load_model()`` API and py-tidymodels' own loader
failed identically with ``OSError: No such file or directory`` for the
latest (registered-model-URI) version -- this is the exact "not loadable via
the standard, generic API" bug being regression-tested here.
"""

import numpy as np
import pandas as pd
import pytest

try:
    import mlflow
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from py_parsnip import linear_reg
from py_mlflow import register_model


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 60
    return pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def temp_mlflow_dir(tmp_path):
    """Isolated MLflow tracking + registry store for each test."""
    tracking_uri = tmp_path.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    yield tmp_path


@pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not installed")
class TestRegisteredModelGenericPyfuncLoad:
    """save -> register_model() -> mlflow.pyfunc.load_model() -> predict."""

    def test_registration_creates_exactly_one_version_with_run_id(
        self, sample_data, temp_mlflow_dir
    ):
        """No spurious second version, and it must be tied to a real run.

        A version with ``run_id=None`` means it was sourced from a bare local
        path rather than the run's artifact store -- exactly the shape of the
        pre-fix spurious registration.
        """
        spec = linear_reg()
        fit = spec.fit(sample_data, "y ~ x1 + x2")

        register_model(fit, name="GenericLoadTest_VersionCount")

        client = MlflowClient()
        versions = client.search_model_versions("name='GenericLoadTest_VersionCount'")

        assert len(versions) == 1
        assert versions[0].run_id is not None

    def test_generic_pyfunc_load_model_via_models_uri(self, sample_data, temp_mlflow_dir):
        """The standard `mlflow.pyfunc.load_model("models:/name/version")` path."""
        spec = linear_reg()
        fit = spec.fit(sample_data, "y ~ x1 + x2")
        expected = fit.predict(sample_data[["x1", "x2"]])

        version = register_model(fit, name="GenericLoadTest_ModelsUri")

        model_uri = f"models:/GenericLoadTest_ModelsUri/{version.version}"
        loaded = mlflow.pyfunc.load_model(model_uri)
        predictions = loaded.predict(sample_data[["x1", "x2"]])

        assert isinstance(predictions, pd.DataFrame)
        assert ".pred" in predictions.columns
        np.testing.assert_allclose(predictions[".pred"].to_numpy(), expected[".pred"].to_numpy())

    def test_generic_pyfunc_load_model_via_runs_uri(self, sample_data, temp_mlflow_dir):
        """The standard `mlflow.pyfunc.load_model("runs:/<run_id>/model")` path."""
        spec = linear_reg()
        fit = spec.fit(sample_data, "y ~ x1 + x2")
        expected = fit.predict(sample_data[["x1", "x2"]])

        version = register_model(fit, name="GenericLoadTest_RunsUri")

        client = MlflowClient()
        model_version = client.get_model_version("GenericLoadTest_RunsUri", version.version)
        run_uri = f"runs:/{model_version.run_id}/model"

        loaded = mlflow.pyfunc.load_model(run_uri)
        predictions = loaded.predict(sample_data[["x1", "x2"]])

        np.testing.assert_allclose(predictions[".pred"].to_numpy(), expected[".pred"].to_numpy())
