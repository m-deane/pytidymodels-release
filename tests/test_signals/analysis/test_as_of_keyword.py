"""Every panel-first analysis function takes a keyword-only as_of= equal to panel.as_of(d)."""

import inspect
import warnings

import pandas as pd
import pytest

import py_signals
import py_signals.analysis as an
from py_signals import align
from test_signals._dimensions_support import build_inputs, monthly_frames, monthly_panel

PANEL_FIRST = [
    "posterior_convergence_probability",
    "carry_adjusted_divergence",
    "half_life_by_target",
    "convergence_by_quantile",
    "optimal_timing",
    "expected_convergence",
    "validate_signal",
    "test_cointegration",
    "test_hac_slope",
    "test_predictive_power",
    "test_stability",
    "walk_forward_test",
    "rolling_predictive_power",
    "predictive_power_by_horizon",
    "signal_rank_autocorrelation",
    "signal_divergence_autocorrelation",
    "detect_convergence_failures",
    "detect_regime_breaks",
]


def _live_panel_first():
    return sorted(
        n
        for n in an.__all__
        if callable(getattr(an, n))
        and not inspect.isclass(getattr(an, n))
        and list(inspect.signature(getattr(an, n)).parameters)[:1] == ["panel"]
    )


def test_the_listed_functions_are_exactly_the_panel_first_ones():
    assert _live_panel_first() == sorted(PANEL_FIRST)


@pytest.mark.parametrize("name", PANEL_FIRST)
def test_signature_and_docs(name):
    fn = getattr(an, name)
    p = inspect.signature(fn).parameters["as_of"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None
    assert "as_of" in inspect.getdoc(fn)


@pytest.fixture(scope="module")
def panel_and_date():
    panel = monthly_panel()
    return panel, sorted(panel.to_dataframe().observation_date.unique())[20]


def _same(a, b):
    if isinstance(a, pd.DataFrame):
        return a.reset_index(drop=True).equals(b.reset_index(drop=True))
    return repr(a) == repr(b)


CASES = {
    "posterior_convergence_probability": dict(horizon=1),
    "convergence_by_quantile": {},
    "detect_convergence_failures": {},
    "signal_rank_autocorrelation": {},
    "expected_convergence": dict(entry_horizon=2),
    "carry_adjusted_divergence": dict(carry_rate=0.05),
}
# Functions whose result on this fixture does not change with the cutoff: equality only.
EQUALITY_ONLY = {"optimal_timing": {}, "half_life_by_target": dict(rng=0)}


@pytest.mark.parametrize("name", sorted(CASES))
def test_as_of_equals_filtering_first(panel_and_date, name):
    panel, d = panel_and_date
    fn, kw = getattr(an, name), CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = fn(panel.as_of(d), **kw)
        assert _same(pre, fn(panel, as_of=d, **kw))
        assert _same(fn(panel, as_of=None, **kw), fn(panel, **kw))
        assert not _same(fn(panel, **kw), pre)  # the cutoff actually changed the answer


def test_validate_signal_applies_the_cutoff_once(panel_and_date):
    panel, d = panel_and_date
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = an.validate_signal(panel.as_of(d))
        via = an.validate_signal(panel, as_of=d)
    assert pre.overall_verdict == via.overall_verdict
    assert [t.p_value for t in pre.test_results] == [t.p_value for t in via.test_results]


def test_pit_docstring_names_every_convention_and_not_only():
    doc = py_signals.__doc__
    for needle in (
        "panel.as_of(",
        "as_of=",
        "assess_signal",
        "SignalAssessor",
        "split_as_of_dates",
    ):
        assert needle in doc
    assert "only point-in-time" not in doc and "the only PIT" not in doc


@pytest.mark.parametrize("name", sorted(EQUALITY_ONLY))
def test_as_of_equals_filtering_first_equality_only(panel_and_date, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # deep horizons give each target enough observations
        panel = align(*build_inputs(*monthly_frames(max_h=8)))
    d = panel.to_dataframe().observation_date.max() - pd.Timedelta(days=45)
    fn, kw = getattr(an, name), EQUALITY_ONLY[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _same(fn(panel.as_of(d), **kw), fn(panel, as_of=d, **kw))
        assert _same(fn(panel, as_of=None, **kw), fn(panel, **kw))
