"""core.sensitivity attaches suitability caveats by default; caveats=False opts out."""

import logging

import numpy as np
import pandas as pd
import pytest

import py_sensitivity
from py_parsnip import linear_reg
from py_sensitivity import SUPPORTED_METHODS, SensitivityError, sensitivity
from py_sensitivity.core import allowed_method_kwargs
from py_workflows import workflow

LEGACY_KEYS = {"duration_ms", "excluded_features", "exclude_deterministic", "target"}


def _fit(n=200, noise_x2=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(scale=noise_x2, size=n)
    x3 = rng.normal(size=n)
    df = pd.DataFrame(dict(x1=x1, x2=x2, x3=x3, y=x1 + x3 + rng.normal(size=n)))
    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg().set_engine("sklearn"))
    return wf.fit(df[:150]), df[150:].reset_index(drop=True)


@pytest.fixture(scope="module")
def correlated():
    return _fit()


@pytest.fixture(scope="module")
def clean():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({c: rng.normal(size=300) for c in ("a", "b")})
    df["y"] = df["a"] + 0.5 * df["b"] + rng.normal(scale=0.2, size=300)
    wf = workflow().add_formula("y ~ a + b").add_model(linear_reg().set_engine("sklearn"))
    return wf.fit(df[:200]), df[200:].reset_index(drop=True)


@pytest.mark.parametrize("method", ["pfi", "pdp", "oat"])
def test_default_attaches_correlated_and_small_sample(correlated, method):
    fit, test = correlated
    md = fit.sensitivity(test, method=method).metadata
    codes = [c["code"] for c in md["caveats"]]
    assert md["caveats_scanned"] is True
    assert "correlated_features" in codes
    assert "small_sample" in codes
    assert LEGACY_KEYS <= set(md)


def test_clean_frame_is_scanned_and_empty(clean):
    fit, test = clean
    md = sensitivity(fit, test, method="pfi").metadata
    assert md["caveats"] == []
    assert md["caveats_scanned"] is True


@pytest.mark.parametrize("method", ["pfi", "pdp", "oat", "ale"])
def test_opt_out_leaves_metadata_as_before(correlated, method):
    fit, test = correlated
    md = sensitivity(fit, test, method=method, caveats=False).metadata
    assert "caveats" not in md and "caveats_scanned" not in md
    assert LEGACY_KEYS <= set(md)


def test_workflow_fit_passes_caveats_through(correlated):
    fit, test = correlated
    assert "caveats" not in fit.sensitivity(test, method="pfi", caveats=False).metadata
    assert "caveats" in fit.sensitivity(test, method="pfi", caveats=True).metadata


def test_caveats_is_core_option_not_engine_option():
    for method in SUPPORTED_METHODS:
        assert "caveats" not in allowed_method_kwargs(method)


def test_misspelt_keyword_still_refused(correlated):
    fit, test = correlated
    with pytest.raises(SensitivityError, match="caveat"):
        sensitivity(fit, test, method="pfi", caveat=False)


def test_ale_n_bins_forwarded_to_bin_check(correlated):
    fit, test = correlated
    md = sensitivity(fit, test, method="ale", n_bins=40).metadata
    assert "sparse_ale_bins" in [c["code"] for c in md["caveats"]]


def test_caveats_use_user_facing_variables_only(correlated):
    fit, test = correlated
    md = sensitivity(fit, test, method="pfi", variables=["x1", "x3"]).metadata
    assert "correlated_features" not in [c["code"] for c in md["caveats"]]


def test_scan_failure_never_breaks_result(correlated, monkeypatch, caplog):
    import py_sensitivity.core as core

    def boom(*a, **k):
        raise RuntimeError("scan broke")

    monkeypatch.setattr(core, "sensitivity_caveats", boom)
    fit, test = correlated
    with caplog.at_level(logging.DEBUG, logger="py_sensitivity.core"):
        result = sensitivity(fit, test, method="pfi")
    assert len(result.scores) == 3
    assert "caveats_scanned" not in result.metadata
    assert "scan broke" in caplog.text


def test_engine_caveats_stay_first():
    from py_sensitivity.core import _attach_caveats

    class _B:
        name = "x1"

    class _R:
        metadata = {"caveats": [{"code": "morris_off_support", "message": "m"}]}

    df = pd.DataFrame({"y": range(10), "x1": range(10)})
    r = _R()
    _attach_caveats(r, "morris", df, [_B()], "y", {})
    codes = [c["code"] for c in r.metadata["caveats"]]
    assert codes[0] == "morris_off_support"
    assert "small_sample" in codes


def test_mcp_does_not_duplicate_scanned_caveats(correlated):
    pytest.importorskip("fastmcp")  # optional [mcp] extra
    from py_mcp.tools.sensitivity import _attach_caveats, _run_sensitivity

    fit, test = correlated
    result = sensitivity(fit, test, method="pfi")
    before = list(result.metadata["caveats"])
    _attach_caveats(result, "pfi", test, None, "y", {})
    assert result.metadata["caveats"] == before
    wrapped = _run_sensitivity(fit, test, "pfi", None, None, "y", {})
    codes = [c["code"] for c in wrapped.metadata["caveats"]]
    assert codes.count("correlated_features") == 1
    assert codes.count("small_sample") == 1


def test_mcp_still_scans_an_opted_out_result(correlated):
    pytest.importorskip("fastmcp")  # optional [mcp] extra
    from py_mcp.tools.sensitivity import _attach_caveats

    fit, test = correlated
    result = sensitivity(fit, test, method="pfi", caveats=False)
    _attach_caveats(result, "pfi", test, None, "y", {})
    assert "correlated_features" in [c["code"] for c in result.metadata["caveats"]]


def test_oat_flags_correlated_features():
    from py_sensitivity import sensitivity_caveats

    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    df = pd.DataFrame({"y": rng.normal(size=300), "a": a, "b": a + 0.05 * rng.normal(size=300)})
    out = sensitivity_caveats("oat", df, target="y")
    assert [c["code"] for c in out] == ["correlated_features"]
    assert "OAT" in out[0]["message"]


def test_module_exports_unchanged():
    assert py_sensitivity.sensitivity is sensitivity
