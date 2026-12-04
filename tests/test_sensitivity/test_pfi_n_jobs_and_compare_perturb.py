"""PFI n_jobs is ignored (and says so); compare_sensitivity records per-fit perturb."""

import warnings

import numpy as np
import pandas as pd
import pytest

import py_sensitivity.compare as cmp
from py_parsnip import linear_reg
from py_sensitivity.result import SensitivityResult


@pytest.fixture(scope="module")
def lin():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x1": rng.normal(size=80), "x2": rng.normal(size=80)})
    d["y"] = 2 * d.x1 + d.x2 + rng.normal(size=80) * 0.1
    return linear_reg().fit(d, "y ~ x1 + x2"), d


def test_pfi_n_jobs_warns_and_records_effective_value(lin):
    fit, d = lin
    with pytest.warns(UserWarning, match="n_jobs"):
        res = fit.sensitivity(d, method="pfi", target="y", n_repeats=3, n_jobs=2)
    assert res.metadata["n_jobs"] == 1


def test_pfi_n_jobs_default_is_silent(lin):
    fit, d = lin
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit.sensitivity(d, method="pfi", target="y", n_repeats=3)
    assert not any("n_jobs" in str(x.message) for x in w)


def _stub(monkeypatch):
    def stub(fit, data, method="pfi", **kw):
        sc = pd.DataFrame({"feature": ["x"], "importance": [1.0]})
        return SensitivityResult(method="pfi", perturb=fit, scores=sc, metadata={"n_repeats": 3})

    monkeypatch.setattr(cmp, "_sensitivity", stub)


def test_compare_mixed_perturb_recorded_and_warned(monkeypatch):
    _stub(monkeypatch)
    with pytest.warns(UserWarning, match="perturb"):
        r = cmp.compare_sensitivity(
            {"a": "baked", "b": "raw"}, pd.DataFrame({"z": [1]}), include_aggregate=False
        )
    assert r.metadata["perturb_by_fit"] == {"a": "baked", "b": "raw"}
    assert r.perturb == "mixed"


def test_compare_uniform_perturb_unchanged(monkeypatch):
    _stub(monkeypatch)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = cmp.compare_sensitivity(
            {"a": "raw", "b": "raw"}, pd.DataFrame({"z": [1]}), include_aggregate=False
        )
    assert r.perturb == "raw"
    assert not any("perturb" in str(x.message) for x in w)
