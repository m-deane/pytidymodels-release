"""``WorkflowFit.training_data``: the public, read-only view of the stored raw frame."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflows.workflow_fit import WorkflowFit


def _fit():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=40)})
    data["y"] = 2.0 * data["x"] + 1.0
    return workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data), data


def test_training_data_is_a_documented_read_only_property():
    prop = WorkflowFit.__dict__["training_data"]
    assert isinstance(prop, property)
    assert prop.fset is None
    assert "training" in prop.__doc__.lower() and "mutated" in prop.__doc__


def test_returns_the_stored_frame_without_copying():
    fit, data = _fit()
    assert fit.training_data is fit._raw_training_data
    assert len(fit.training_data) == len(data)
    assert list(fit.training_data.columns) == ["x", "y"]


def test_assignment_is_refused():
    fit, _ = _fit()
    with pytest.raises(AttributeError):
        fit.training_data = None


def test_none_when_the_workflow_kept_no_frame():
    fit, _ = _fit()
    fit._raw_training_data = None
    assert fit.training_data is None


def test_nested_group_fits_inherit_it():
    frames = []
    for store in ("A", "B"):
        x = np.linspace(0.0, 5.0, 40)
        frames.append(pd.DataFrame({"store": store, "x": x, "y": 3.0 * x}))
    data = pd.concat(frames, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg())
            .fit_nested(data, group_col="store", min_group_size=30)
        )
    assert len(nested.group_fits) == 2
    for sub in nested.group_fits.values():
        assert sub.training_data is sub._raw_training_data
        assert sub.training_data is not None


def test_py_optimize_reads_the_public_property_only():
    import pathlib

    import py_optimize

    files = sorted(pathlib.Path(py_optimize.__file__).parent.glob("*.py"))
    assert len(files) >= 10
    assert not [f.name for f in files if "_raw_training_data" in f.read_text(encoding="utf-8")]
