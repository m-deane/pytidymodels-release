"""On-demand SHAP for a nested group the run did not explain.

Dashboard wave 1 added services.shap_on_demand: selecting a 4th country of a
nested fit explains it from the persisted ``<wflow_id>__<group>`` fit. Without
tests, a missing workflow id, a missing group column, or a cache keyed only by
job would mix another country's rows into Model Details.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from py_interpret.shap_engine import ShapEngine  # noqa: E402
from services import shap_on_demand  # noqa: E402
from services.shap_on_demand import (
    OnDemandShapError,
    is_nested_run,
    nested_group_rows,
)  # noqa: E402

MODEL = "formula_1_linear_reg"
JOB = "job-nested"


@pytest.fixture(autouse=True)
def _clear_cache():
    shap_on_demand._cache.clear()
    yield
    shap_on_demand._cache.clear()


def _nested_rows(group: str = "Algeria") -> list[dict]:
    return [{"wflow_id": MODEL, "model_id": MODEL, "group": group, "observation_id": 0}]


def _test_frame(groups=("Algeria", "Denmark", "Norway", "Italy")) -> pd.DataFrame:
    rows = []
    for i, group in enumerate(groups):
        rows.append(
            {
                "country": group,
                "x": float(i),
                "date": pd.Timestamp("2020-01-01") + pd.offsets.MonthBegin(i),
            }
        )
    return pd.DataFrame(rows)


def test_is_nested_run_requires_a_named_group():
    assert is_nested_run([]) is False
    assert is_nested_run([{"wflow_id": MODEL, "observation_id": 0}]) is False
    assert is_nested_run([{"wflow_id": MODEL, "group": "global"}]) is False
    assert is_nested_run(_nested_rows()) is True


def test_missing_workflow_id_raises_before_loading_fits():
    with pytest.raises(OnDemandShapError, match="do not name their workflow"):
        nested_group_rows(JOB, {}, [{"group": "Italy", "observation_id": 0}], "Italy")


def test_unavailable_shap_is_the_reason(monkeypatch):
    monkeypatch.setattr(
        "services.shap_availability.shap_unavailable_reason",
        lambda: "the shap package is not installed on this server",
    )
    with pytest.raises(OnDemandShapError, match="shap package is not installed"):
        nested_group_rows(JOB, {}, _nested_rows(), "Italy")


def test_missing_fitted_group_names_the_group(monkeypatch):
    monkeypatch.setattr("services.shap_availability.shap_unavailable_reason", lambda: None)
    monkeypatch.setattr(shap_on_demand, "_load_fitted", lambda _job: {})
    monkeypatch.setattr(shap_on_demand, "_load_test_data", lambda _job: _test_frame())
    with pytest.raises(OnDemandShapError, match="no fitted model for group 'Italy'"):
        nested_group_rows(JOB, {}, _nested_rows(), "Italy")


def test_missing_test_data_raises(monkeypatch):
    monkeypatch.setattr("services.shap_availability.shap_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        shap_on_demand,
        "_load_fitted",
        lambda _job: {f"{MODEL}__Italy": SimpleNamespace(fit=object())},
    )
    monkeypatch.setattr(shap_on_demand, "_load_test_data", lambda _job: None)
    with pytest.raises(OnDemandShapError, match="no test data"):
        nested_group_rows(JOB, {}, _nested_rows(), "Italy")


def test_two_matching_object_columns_fail_closed(monkeypatch):
    monkeypatch.setattr("services.shap_availability.shap_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        shap_on_demand,
        "_load_fitted",
        lambda _job: {f"{MODEL}__Italy": SimpleNamespace(fit=object())},
    )
    frame = _test_frame()
    frame["alias"] = frame["country"]
    monkeypatch.setattr(shap_on_demand, "_load_test_data", lambda _job: frame)
    with pytest.raises(OnDemandShapError, match="group column is not in its test data"):
        nested_group_rows(JOB, {"metadata": {}}, _nested_rows(), "Italy")


def test_group_absent_from_the_shap_sample_raises(monkeypatch):
    monkeypatch.setattr("services.shap_availability.shap_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        shap_on_demand,
        "_load_fitted",
        lambda _job: {f"{MODEL}__Italy": SimpleNamespace(fit=object())},
    )
    others = _test_frame(groups=("Algeria", "Denmark", "Norway"))
    monkeypatch.setattr(shap_on_demand, "_load_test_data", lambda _job: others)
    with pytest.raises(OnDemandShapError, match="has no rows of 'Italy'"):
        nested_group_rows(
            JOB,
            {"metadata": {"group_column": "country"}},
            _nested_rows(),
            "Italy",
        )


def test_explains_the_selected_group_and_caches_the_rows(monkeypatch):
    monkeypatch.setattr("services.shap_availability.shap_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        shap_on_demand,
        "_load_fitted",
        lambda _job: {f"{MODEL}__Italy": SimpleNamespace(fit=object())},
    )
    monkeypatch.setattr(shap_on_demand, "_load_test_data", lambda _job: _test_frame())
    calls = []

    def fake_explain(fit, data, method="auto", background_size=30):
        calls.append({"n": len(data), "method": method, "background_size": background_size})
        return pd.DataFrame(
            {
                "observation_id": [0],
                "variable": ["x"],
                "shap_value": [0.4],
            }
        )

    monkeypatch.setattr(ShapEngine, "explain", fake_explain)
    results = {"metadata": {"group_column": "country", "date_column": "date"}}
    first = nested_group_rows(JOB, results, _nested_rows(), "Italy")
    second = nested_group_rows(JOB, results, _nested_rows(), "Italy")
    assert calls == [{"n": 1, "method": "auto", "background_size": 1}]
    assert first == second
    assert first[0]["group"] == "Italy"
    assert first[0]["wflow_id"] == MODEL
    assert first[0]["variable"] == "x"
    other_key = (JOB, MODEL, "Norway")
    assert other_key not in shap_on_demand._cache
