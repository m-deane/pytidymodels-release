"""Per-group sort check for grouped windowed steps.

``_warn_if_unsorted`` used to ignore ``group_by``: a stacked panel sorted by
series and then date (correct input for grouped lags) still raised
"Datetime column 'date' is not monotonically increasing" because the pooled
date column restarts at each series.  With ``group_by`` set the check now runs
within each group, warns only when a group's own dates go backwards, and names
that group.  Without ``group_by`` the check is unchanged.

Uses the real European gas demand panel (24 countries, sorted by country then
date in the CSV).
"""

import warnings
from pathlib import Path

import pandas as pd
import pytest

from py_recipes.steps.cumcount_sign import StepCumcountSign
from py_recipes.steps.hampel import StepHampel
from py_recipes.steps.timeseries import StepDiff, StepLag, StepPctChange, StepRolling
from py_recipes.steps.timeseries_extended import StepEwm, StepExpanding, StepLead

DATA = (
    Path(__file__).resolve().parents[2] / "_md" / "__data" / "european_gas_demand_weather_data.csv"
)

GROUPED_STEPS = {
    "step_lag": lambda: StepLag(columns=["temperature"], lags=[1], group_by="country"),
    "step_diff": lambda: StepDiff(columns=["temperature"], group_by="country"),
    "step_pct_change": lambda: StepPctChange(columns=["wind_speed"], group_by="country"),
    "step_rolling": lambda: StepRolling(
        columns=["temperature"], window=3, stats=["mean"], group_by="country"
    ),
    "step_lead": lambda: StepLead(columns=["temperature"], leads=[1], group_by="country"),
    "step_ewm": lambda: StepEwm(
        columns=["temperature"], span=3, statistics=["mean"], group_by="country"
    ),
    "step_expanding": lambda: StepExpanding(
        columns=["temperature"], statistics=["mean"], group_by="country"
    ),
    "step_cumcount_sign": lambda: StepCumcountSign(columns=["temperature"], group_by="country"),
    "step_hampel": lambda: StepHampel(columns=["temperature"], window=5, group_by="country"),
}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    d = pd.read_csv(DATA, parse_dates=["date"])
    # Precondition: sorted by series then date, so the pooled date column is
    # NOT monotonic but every series is.
    assert not d["date"].is_monotonic_increasing
    assert d.groupby("country", sort=False)["date"].apply(lambda s: s.is_monotonic_increasing).all()
    return d


def _sort_warnings(step, data):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        step.prep(data)
    return [str(w.message) for w in rec if "monotonically increasing" in str(w.message)]


@pytest.mark.parametrize("name", sorted(GROUPED_STEPS))
def test_grouped_step_no_warning_on_series_then_date_panel(panel, name):
    assert _sort_warnings(GROUPED_STEPS[name](), panel) == []


@pytest.mark.parametrize("name", sorted(GROUPED_STEPS))
def test_grouped_step_warns_and_names_out_of_order_group(panel, name):
    # Reverse Belgium's rows only: every other series stays sorted.
    is_be = panel["country"] == "Belgium"
    broken = pd.concat([panel[~is_be], panel[is_be].iloc[::-1]], ignore_index=True)
    msgs = _sort_warnings(GROUPED_STEPS[name](), broken)
    assert len(msgs) == 1
    assert "country='Belgium'" in msgs[0]
    assert "1 of 24 groups" in msgs[0]
    assert f"[{name}]" in msgs[0]


def test_ungrouped_lag_warning_unchanged(panel):
    msgs = _sort_warnings(StepLag(columns=["temperature"], lags=[1]), panel)
    assert msgs == [
        "[step_lag] Datetime column 'date' is not monotonically increasing.  "
        "Windowed time-series steps assume sorted input; results may be "
        "incorrect.  Consider sorting by this column before prepping the recipe."
    ]


def test_ungrouped_lag_sorted_single_series_no_warning(panel):
    one = panel[panel["country"] == "Austria"].reset_index(drop=True)
    assert _sort_warnings(StepLag(columns=["temperature"], lags=[1]), one) == []


def test_multi_column_group_by_names_both_keys(panel):
    d = panel.assign(region=panel["country"].str[0])
    is_be = d["country"] == "Belgium"
    broken = pd.concat([d[~is_be], d[is_be].iloc[::-1]], ignore_index=True)
    step = StepLag(columns=["temperature"], lags=[1], group_by=["region", "country"])
    assert _sort_warnings(step, d) == []
    msgs = _sort_warnings(step, broken)
    assert len(msgs) == 1
    assert "region='B', country='Belgium'" in msgs[0]
