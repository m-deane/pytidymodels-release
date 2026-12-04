"""The Data Explorer download returns the variable-report HTML."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


def test_variable_report_route_returns_the_section_ids():
    from api.routes import data as data_routes

    rng = np.random.default_rng(0)
    n = 40
    x = np.cumsum(rng.normal(size=n))
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": x,
            "y": 2.0 * x + rng.normal(scale=0.05, size=n),
        }
    )
    with patch.object(data_routes, "_get_data", return_value=frame):
        response = data_routes.get_variable_report(
            "file1", var="x", target="y", date_col="date", group_col=None
        )

    body = response.body.decode()
    for section in ("distribution", "stationarity", "acf", "target-relationship"):
        assert 'id="%s"' % section in body
    assert "variable-report.html" in response.headers["content-disposition"]


def test_variable_report_route_uses_the_as_of_snapshot():
    """A vintage published after the as-of date stays out of the pack."""
    from api.routes import data as data_routes

    dates = pd.date_range("2020-01-01", periods=24, freq="D")
    early = pd.DataFrame(
        {
            "date": dates,
            "vintage": pd.Timestamp("2020-01-01"),
            "x": np.linspace(0, 1, len(dates)),
            "y": np.linspace(0, 2, len(dates)),
        }
    )
    late = early.copy()
    late["vintage"] = pd.Timestamp("2020-06-01")
    late["x"] = 99999.0
    frame = pd.concat([early, late], ignore_index=True)
    with patch.object(data_routes, "_get_data", return_value=frame):
        response = data_routes.get_variable_report(
            "file1",
            var="x",
            target="y",
            date_col="date",
            group_col=None,
            vintage_column="vintage",
            as_of_date="2020-03-01",
            date_column="date",
        )

    body = response.body.decode()
    assert response.status_code == 200
    assert "99999" not in body
    assert "max 1<" in body or "max 1.0" in body or ">max 1<" in body


def test_variable_report_pdf_starts_with_pdf_bytes():
    pytest.importorskip("weasyprint")
    from api.routes import data as data_routes

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=30, freq="D"),
            "x": np.linspace(0, 1, 30),
            "y": np.linspace(0, 2, 30),
        }
    )
    with patch.object(data_routes, "_get_data", return_value=frame):
        response = data_routes.get_variable_report(
            "file1", var="x", target="y", date_col="date", group_col=None, format="pdf"
        )
    assert response.media_type == "application/pdf"
    assert response.body.startswith(b"%PDF")
    assert "variable-report.pdf" in response.headers["content-disposition"]


def test_variable_report_pdf_without_weasyprint_is_501():
    from api.routes import data as data_routes

    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    with patch.object(data_routes, "_get_data", return_value=frame):
        with patch.object(
            data_routes,
            "variable_report",
            side_effect=ImportError(
                "PDF variable reports need weasyprint. Install the report extra"
            ),
        ):
            with pytest.raises(HTTPException) as caught:
                data_routes.get_variable_report(
                    "file1", var="x", target=None, date_col=None, group_col=None, format="pdf"
                )
    assert caught.value.status_code == 501
    assert "report extra" in caught.value.detail


def test_variable_report_capabilities_report_the_install_hint(monkeypatch):
    from api.routes import data as data_routes

    monkeypatch.setattr(
        data_routes, "_pdf_capability", lambda: (False, data_routes._PDF_INSTALL_HINT)
    )
    body = data_routes.variable_report_capabilities()
    assert body["pdf"] is False
    assert "report extra" in body["detail"]
