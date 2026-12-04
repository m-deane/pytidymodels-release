"""_nested.pkl stores per-group fits as references into _fitted.pkl.

``dump_nested_fits`` replaces each group fit that ``_fitted.pkl`` already holds
(the same object under ``"{wf_id}__{group}"``) with a ``FittedRef``;
``load_nested_fits`` puts the fits back. These tests use a real nested fit.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from services.fit_store import (  # noqa: E402
    FittedRef,
    dump_nested_fits,
    fitted_path_for,
    load_nested_fits,
)


@pytest.fixture(scope="module")
def nested_run():
    rng = np.random.default_rng(0)
    frames = []
    for g in ("A", "B", "C"):
        x = rng.normal(size=40)
        frames.append(pd.DataFrame({"g": g, "x": x, "y": 2.0 * x + rng.normal(scale=0.1, size=40)}))
    data = pd.concat(frames, ignore_index=True)
    nested = workflow().add_formula("y ~ x").add_model(linear_reg()).fit_nested(data, group_col="g")
    fitted = {f"wf1__{g}": fit for g, fit in nested.group_fits.items()}
    fitted["wf1"] = next(iter(nested.group_fits.values()))
    return data, {"wf1": nested}, fitted


def _write(tmp_path, nested_fits, fitted):
    fitted_path = tmp_path / "job_fitted.pkl"
    nested_path = tmp_path / "job_nested.pkl"
    joblib.dump(fitted, fitted_path)
    n_refs = dump_nested_fits(nested_fits, fitted, nested_path)
    return nested_path, fitted_path, n_refs


def test_round_trip_predicts_the_same(tmp_path, nested_run):
    data, nested_fits, fitted = nested_run
    nested_path, _, n_refs = _write(tmp_path, nested_fits, fitted)
    assert n_refs == 3

    raw = joblib.load(nested_path)
    assert all(isinstance(v, FittedRef) for v in raw["wf1"].group_fits.values())

    loaded = load_nested_fits(nested_path)
    assert list(loaded["wf1"].group_fits) == list(nested_fits["wf1"].group_fits)
    pd.testing.assert_frame_equal(
        loaded["wf1"].predict(data), nested_fits["wf1"].predict(data), check_exact=True
    )


def test_dump_leaves_the_live_objects_alone(tmp_path, nested_run):
    _, nested_fits, fitted = nested_run
    before = dict(nested_fits["wf1"].group_fits)
    _write(tmp_path, nested_fits, fitted)
    assert nested_fits["wf1"].group_fits == before
    assert not any(isinstance(v, FittedRef) for v in nested_fits["wf1"].group_fits.values())


def test_only_identical_objects_become_references(tmp_path, nested_run):
    _, nested_fits, fitted = nested_run
    other = dict(fitted)
    other["wf1__B"] = fitted["wf1__A"]  # a different object under B's key
    nested_path, _, n_refs = _write(tmp_path, nested_fits, other)
    assert n_refs == 2
    raw = joblib.load(nested_path)
    assert not isinstance(raw["wf1"].group_fits["B"], FittedRef)


def test_files_written_in_full_still_load(tmp_path, nested_run):
    data, nested_fits, _ = nested_run
    nested_path = tmp_path / "old_nested.pkl"
    joblib.dump(nested_fits, nested_path)  # no _fitted.pkl beside it
    loaded = load_nested_fits(nested_path)
    pd.testing.assert_frame_equal(
        loaded["wf1"].predict(data), nested_fits["wf1"].predict(data), check_exact=True
    )


def test_missing_fitted_file_or_key_is_an_error(tmp_path, nested_run):
    _, nested_fits, fitted = nested_run
    nested_path, fitted_path, _ = _write(tmp_path, nested_fits, fitted)
    joblib.dump({k: v for k, v in fitted.items() if k != "wf1__C"}, fitted_path)
    with pytest.raises(KeyError, match="wf1__C"):
        load_nested_fits(nested_path)
    fitted_path.unlink()
    with pytest.raises(FileNotFoundError, match="job_fitted.pkl"):
        load_nested_fits(nested_path)


def test_fitted_path_for():
    assert fitted_path_for(Path("/r/abc_nested.pkl")) == Path("/r/abc_fitted.pkl")
    with pytest.raises(ValueError):
        fitted_path_for(Path("/r/abc.pkl"))
