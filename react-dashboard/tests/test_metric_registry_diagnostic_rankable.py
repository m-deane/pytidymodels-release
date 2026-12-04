"""Diagnostic tests (statistic + p-value) are computed but never rank models."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.metric_registry import (  # noqa: E402
    create_metric_set_from_names,
    get_all_metrics,
    get_metric_info,
    is_rankable_metric,
)
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DIAGNOSTICS = ["ljung_box", "runs_test", "shapiro_wilk", "adf_test"]


@pytest.mark.parametrize("name", DIAGNOSTICS)
def test_diagnostic_metric_is_not_rankable(name):
    info = get_metric_info(name)
    assert info.rankable is False
    assert info.to_dict()["rankable"] is False
    assert not is_rankable_metric(name)


def test_scores_stay_rankable_and_listed_with_flag():
    assert get_metric_info("rmse").rankable is True
    listed = {m["name"]: m for m in get_all_metrics()}
    assert listed["rmse"]["rankable"] is True
    assert listed["ljung_box"]["rankable"] is False


def test_diagnostics_are_still_computable():
    ms = create_metric_set_from_names(["rmse", "ljung_box"])
    assert ms is not None


def test_primary_fallback_skips_diagnostics():
    chosen = WorkflowExecutor._resolve_primary_metric({"all": ["ljung_box", "runs_test", "mae"]})
    assert chosen == "mae"


def test_explicit_diagnostic_primary_is_refused():
    with pytest.raises(ValueError, match="diagnostic test"):
        WorkflowExecutor._resolve_primary_metric({"primary": "shapiro_wilk", "all": ["rmse"]})
