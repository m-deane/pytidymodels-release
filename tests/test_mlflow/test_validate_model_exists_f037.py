"""F-037: validate_model_exists() must accept BOTH the MLflow-canonical layout
(<path>/model.pkl) and the py-tidymodels nested layout (<path>/model/model.pkl),
mirroring flavor._load_pyfunc, instead of hard-assuming the nested path."""

from pathlib import Path

from mlflow.models.model import MLMODEL_FILE_NAME

from py_mlflow.save_load import validate_model_exists


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_nested_layout_is_valid(tmp_path):
    _touch(tmp_path / MLMODEL_FILE_NAME)
    _touch(tmp_path / "model" / "model.pkl")
    assert validate_model_exists(str(tmp_path)) is True


def test_canonical_layout_is_valid(tmp_path):
    # MLflow-canonical: pkl directly under the model root.
    _touch(tmp_path / MLMODEL_FILE_NAME)
    _touch(tmp_path / "model.pkl")
    assert validate_model_exists(str(tmp_path)) is True


def test_missing_pkl_is_invalid(tmp_path):
    _touch(tmp_path / MLMODEL_FILE_NAME)
    assert validate_model_exists(str(tmp_path)) is False


def test_missing_mlmodel_is_invalid(tmp_path):
    _touch(tmp_path / "model" / "model.pkl")
    assert validate_model_exists(str(tmp_path)) is False
