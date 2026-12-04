"""assess_signal / DivergencePanel.assess_signal on stacked (multi-group) panels."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel, assess_signal
from py_signals.analysis import detect_convergence_failures
from py_signals.exceptions import ConfigurationError

N_COHORTS = 24
TARGET = "2025-11"  # last cohort: latest divergence is the horizon-0 row, non-zero


def _frame(group, scale, seed):
    """24 monthly cohorts, horizons 3..0, non-zero divergence at every horizon."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N_COHORTS):
        start = pd.Timestamp("2024-01-01") + pd.offsets.MonthBegin(i)
        tp = start.strftime("%Y-%m")
        fair = 100 + rng.normal()
        d = scale * rng.normal() + scale
        for h in (3, 2, 1, 0):
            obs = start - pd.offsets.MonthBegin(h)
            div = d * (0.3 + 0.2 * (3 - h)) + 0.1 * scale * rng.normal()
            fwd = fair - div
            rows.append(
                dict(
                    observation_date=obs,
                    target_period=tp,
                    relative_horizon=h,
                    fundamental_value=fair,
                    forward_value=fwd,
                    divergence=div,
                    data_vintage=obs,
                    settlement_value=fair - 0.1 * div if h == 0 else np.nan,
                    group=group,
                )
            )
    return pd.DataFrame(rows)


A = _frame("A", 1.0, 0)
B = _frame("B", -3.0, 1)


@pytest.fixture(scope="module")
def stacked():
    return DivergencePanel(pd.concat([A, B], ignore_index=True))


@pytest.fixture(scope="module")
def panel_a():
    return DivergencePanel(A)


@pytest.fixture(scope="module")
def panel_b():
    return DivergencePanel(B)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_multi_group_without_group_raises(stacked):
    with pytest.raises(ConfigurationError, match="group") as exc:
        assess_signal(stacked, TARGET)
    assert "'A'" in str(exc.value) and "'B'" in str(exc.value)


def test_unknown_group_raises(stacked):
    with pytest.raises(ConfigurationError, match="group") as exc:
        assess_signal(stacked, TARGET, group="Z")
    assert "'A'" in str(exc.value)


def test_group_equals_single_group_panel_all_fields(stacked, panel_a, panel_b):
    got_a = assess_signal(stacked, TARGET, group="A")
    got_b = assess_signal(stacked, TARGET, group="B")
    want_a = assess_signal(panel_a, TARGET)
    want_b = assess_signal(panel_b, TARGET)
    assert dataclasses.asdict(got_a) == dataclasses.asdict(want_a)
    assert dataclasses.asdict(got_b) == dataclasses.asdict(want_b)
    # discriminating: the two groups must not give the same answer
    assert got_a.current_divergence != 0 and got_b.current_divergence != 0
    assert got_a.current_divergence != got_b.current_divergence


def test_explicit_as_of_respects_group(stacked, panel_a):
    as_of = "2025-09-01"
    got = assess_signal(stacked, TARGET, as_of=as_of, group="A")
    want = assess_signal(panel_a, TARGET, as_of=as_of)
    assert dataclasses.asdict(got) == dataclasses.asdict(want)


def test_method_entry_point_forwards_group(stacked, panel_a, panel_b):
    with pytest.raises(ConfigurationError, match="group"):
        stacked.assess_signal(TARGET)
    with pytest.raises(ConfigurationError, match="group"):
        stacked.assess_signal(TARGET, group="Z")
    got_a = stacked.assess_signal(TARGET, group="A")
    got_b = stacked.assess_signal(TARGET, group="B")
    assert dataclasses.asdict(got_a) == dataclasses.asdict(panel_a.assess_signal(TARGET))
    assert dataclasses.asdict(got_b) == dataclasses.asdict(panel_b.assess_signal(TARGET))
    assert got_a.current_divergence != got_b.current_divergence


def test_as_cohorts_refuses_stacked_groups(stacked, panel_a):
    with pytest.raises(ConfigurationError, match="as_cohorts") as exc:
        stacked.as_cohorts()
    assert "'A'" in str(exc.value) and "'B'" in str(exc.value)
    cohorts = panel_a.as_cohorts()
    assert cohorts.n_cohorts == N_COHORTS
    path = cohorts["2025-01"].convergence_path
    assert len(path) == 4
    assert "group" in panel_a.to_dataframe().columns


def test_analyze_convergence_refuses_stacked_groups(stacked, panel_a):
    with pytest.raises(ConfigurationError, match="as_cohorts"):
        stacked.analyze_convergence()
    result = panel_a.analyze_convergence(horizons=[3, 0], min_cohorts=1)
    assert result is not None


def test_detect_convergence_failures_refuses_stacked_groups(stacked, panel_a):
    with pytest.raises(ConfigurationError, match="detect_convergence_failures"):
        detect_convergence_failures(stacked)
    failures = detect_convergence_failures(panel_a)
    assert len(failures) == N_COHORTS


def test_single_group_and_no_group_column_unchanged(panel_a):
    base = dataclasses.asdict(assess_signal(panel_a, TARGET))
    assert dataclasses.asdict(assess_signal(panel_a, TARGET, group="A")) == base
    nogroup = DivergencePanel(A.drop(columns="group"))
    base_ng = dataclasses.asdict(assess_signal(nogroup, TARGET))
    assert dataclasses.asdict(assess_signal(nogroup, TARGET, group="all")) == base_ng
    assert base_ng == base
    with pytest.raises(ConfigurationError, match="group"):
        assess_signal(nogroup, TARGET, group="A")
