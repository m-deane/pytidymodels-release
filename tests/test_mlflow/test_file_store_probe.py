"""R-X05: probe MLflow file-store under the optional [mlflow] extra.

Notebooks 28/39 self-skip when mlflow is absent; this test does the same
and, when installed, writes a one-metric run to a local file store.
"""

from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")


def test_mlflow_file_store_logs_a_metric(tmp_path: Path, monkeypatch):
    tracking = tmp_path / "mlruns"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking.as_uri())
    mlflow.set_tracking_uri(tracking.as_uri())
    mlflow.set_experiment("py-tidymodels-probe")
    with mlflow.start_run(run_name="file-store-probe") as run:
        mlflow.log_metric("rmse_train", 0.123)
        run_id = run.info.run_id
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking.as_uri())
    metric = client.get_metric_history(run_id, "rmse_train")
    assert metric and metric[0].value == pytest.approx(0.123)
