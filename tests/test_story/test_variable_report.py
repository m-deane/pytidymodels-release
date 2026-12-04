"""One-page variable reports include the EDA sections the dashboard downloads."""

import numpy as np
import pandas as pd
import pytest

from py_story import variable_report, variable_reports


def _frame(n=80, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(size=n))
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": x,
            "y": 2.0 * x + rng.normal(scale=0.1, size=n),
            "group": np.where(np.arange(n) < n // 2, "a", "b"),
        }
    )


def test_html_contains_the_eda_section_ids():
    data = _frame()
    votes = pd.DataFrame(
        {"variable": ["x", "other"], "selected": [True, False], "method": ["vif", "vif"]}
    )
    html = variable_report(
        data,
        "x",
        target="y",
        date_col="date",
        group_col="group",
        selection_results=votes,
    )
    for section in (
        "distribution",
        "stationarity",
        "acf",
        "target-relationship",
        "selection-votes",
    ):
        assert 'id="%s"' % section in html
    assert "Pearson correlation" in html
    assert "selection row" in html
    assert "<script" not in html

    pack = variable_reports(data, ["x", "y"], target="y", date_col="date")
    assert set(pack) == {"x", "y"}
    assert 'id="distribution"' in pack["y"]
    assert 'id="target-relationship"' in pack["y"]


def test_missing_column_and_unknown_output_raise():
    data = _frame(n=30)
    with pytest.raises(ValueError, match="missing"):
        variable_report(data, "not_a_column")
    with pytest.raises(ValueError, match="output"):
        variable_report(data, "x", output="pptx")


def test_pdf_bytes_when_weasyprint_is_installed():
    pytest.importorskip("weasyprint")
    pdf = variable_report(_frame(n=40), "x", target="y", output="pdf")
    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF")


def test_pdf_without_weasyprint_falls_back_to_html_with_a_warning(monkeypatch):
    """G17: a missing WeasyPrint now returns the HTML document, like generate_pdf_report."""
    real_import = __import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "weasyprint":
            raise ImportError("no weasyprint")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", guarded)
    with pytest.warns(UserWarning, match="report extra"):
        out = variable_report(_frame(n=20), "x", output="pdf")
    assert isinstance(out, str)
    assert out.lstrip().lower().startswith(("<!doctype html", "<html"))
