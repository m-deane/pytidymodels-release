"""interval_coverage / winkler_score are resolvable tuning metrics."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.metric_registry import (  # noqa: E402
    create_metric_set_from_names,
    get_metric_info,
    normalize_metric_name,
)


@pytest.mark.parametrize(
    "name,minimize", [("interval_coverage", False), ("winkler_score", True)]
)
def test_registered_with_direction(name, minimize):
    assert normalize_metric_name(name) == name
    assert get_metric_info(name).minimize is minimize


def test_metric_set_computes_with_bounds():
    ms = create_metric_set_from_names(["rmse", "interval_coverage", "winkler_score"])
    assert ms is not None and ms.requires_interval
    truth = pd.Series([1.0, 2.0, 3.0])
    est = pd.Series([1.1, 1.9, 3.2])
    out = ms(truth, est, lower=est - 0.5, upper=est + 0.5)
    vals = dict(zip(out["metric"], out["value"]))
    assert vals["interval_coverage"] == 1.0
    assert vals["winkler_score"] == pytest.approx(1.0)
