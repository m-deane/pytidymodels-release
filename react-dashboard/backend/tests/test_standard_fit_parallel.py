"""Standard-path dashboard fits honor execution.n_jobs across workflows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402

from services.workflow_executor import (  # noqa: E402
    prefit_standard_workflows,
    resolve_standard_fit_workers,
)


def _frame(n=24):
    x = np.arange(n, dtype=float)
    return pd.DataFrame({"x": x, "y": 2.0 * x + 1.0})


def _wf():
    return workflow().add_formula("y ~ x").add_model(linear_reg())


def test_resolve_stays_sequential_for_one_workflow():
    assert resolve_standard_fit_workers(-1, 1) == 1
    assert resolve_standard_fit_workers(4, 1) == 1


def test_resolve_caps_at_workflow_count(monkeypatch):
    monkeypatch.setattr("py_workflows.parallel_utils.get_cpu_count", lambda: 8)
    assert resolve_standard_fit_workers(-1, 2) == 2
    assert resolve_standard_fit_workers(1, 3) == 1


def test_prefit_sequential_does_not_fit():
    fits, errors = prefit_standard_workflows({"a": _wf(), "b": _wf()}, _frame(), n_jobs=1)
    assert fits == {}
    assert errors == {}


def test_prefit_parallel_fits_each_workflow():
    data = _frame()
    fits, errors = prefit_standard_workflows(
        {"a": _wf(), "b": _wf()}, data, n_jobs=2, effective_workers=2
    )
    assert errors == {}
    assert set(fits) == {"a", "b"}
    preds = fits["a"].predict(data)
    assert ".pred" in preds.columns
    assert len(preds) == len(data)


def test_prefit_records_a_worker_exception():
    data = _frame()
    bad = workflow().add_formula("y ~ missing").add_model(linear_reg())
    fits, errors = prefit_standard_workflows(
        {"ok": _wf(), "bad": bad}, data, n_jobs=2, effective_workers=2
    )
    assert "ok" in fits
    assert "bad" in errors
    assert isinstance(errors["bad"], BaseException)
