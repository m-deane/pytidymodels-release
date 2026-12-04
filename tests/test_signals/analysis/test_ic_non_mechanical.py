"""N6/N14: non-mechanical IC, mechanical_ic alias, opt-in permutation null,
and the predictive_power_by_horizon docstring example."""

import re

import numpy as np
import pytest

from py_signals.analysis.validation import predictive_power_by_horizon

BASE_COLS = ["horizon", "ic", "ic_pvalue", "significant", "n_obs", "conclusion"]


class _Cohort:
    def __init__(self, entry: float, exit_: float):
        self._d = {1: exit_, 2: entry}

    def divergence_at_horizon(self, h):
        return self._d.get(h)


class _Panel:
    def __init__(self, entries, exits):
        self._c = [_Cohort(e, x) for e, x in zip(entries, exits)]

    def as_cohorts(self):
        return self._c


def _panel(kind: str, n: int = 200, seed: int = 0) -> _Panel:
    rng = np.random.default_rng(seed)
    entry = rng.normal(0, 1, n)
    if kind == "independent":
        exit_ = rng.normal(0, 1, n)
    elif kind == "persistent":
        exit_ = entry.copy()
    elif kind == "shrink":
        exit_ = 0.3 * entry
    else:
        raise ValueError(kind)
    return _Panel(entry, exit_)


def test_default_columns_unchanged_and_mechanical_ic_alias():
    res = predictive_power_by_horizon(_panel("independent"), horizons=[1, 2])
    assert list(res.columns[: len(BASE_COLS)]) == BASE_COLS
    np.testing.assert_allclose(res["mechanical_ic"], res["ic"], equal_nan=True)
    assert "perm_pvalue" not in res.columns
    assert "perm_significant" not in res.columns


def test_exit_ic_is_not_mechanical():
    """Independent exits: the mechanical IC looks 'significant'; exit_ic ~ 0."""
    res = predictive_power_by_horizon(_panel("independent"), horizons=[2]).iloc[0]
    assert res["ic"] > 0.4 and bool(res["significant"])
    assert abs(res["exit_ic"]) < 0.2
    assert abs(res["exit_slope"]) < 0.2


def test_exit_ic_and_slope_detect_persistence_and_shrinkage():
    pers = predictive_power_by_horizon(_panel("persistent"), horizons=[2]).iloc[0]
    assert pers["exit_ic"] == pytest.approx(1.0)
    assert pers["exit_slope"] == pytest.approx(1.0)
    shr = predictive_power_by_horizon(_panel("shrink"), horizons=[2]).iloc[0]
    assert shr["exit_ic"] == pytest.approx(1.0)
    assert shr["exit_slope"] == pytest.approx(0.3)


def test_permutation_null_rejects_mechanical_ic_under_independence():
    res = predictive_power_by_horizon(
        _panel("independent"),
        horizons=[1, 2],
        permutation_null=True,
        n_permutations=300,
        random_state=1,
    )
    h2 = res[res["horizon"] == 2].iloc[0]
    assert bool(h2["significant"])  # parametric verdict unchanged (biased)
    assert h2["perm_pvalue"] > 0.05
    assert not bool(h2["perm_significant"])
    h1 = res[res["horizon"] == 1].iloc[0]
    assert np.isnan(h1["perm_pvalue"]) and not bool(h1["perm_significant"])


def test_permutation_null_detects_genuine_convergence():
    """Larger entries end with smaller exits: beats the mechanical baseline."""
    rng = np.random.default_rng(3)
    entry = rng.normal(0, 1, 200)
    exit_ = rng.normal(0, 1, 200) * np.exp(-2.0 * np.abs(entry))
    res = predictive_power_by_horizon(
        _Panel(entry, exit_),
        horizons=[2],
        permutation_null=True,
        n_permutations=300,
        random_state=1,
    ).iloc[0]
    assert res["exit_ic"] < -0.2
    assert res["perm_pvalue"] < 0.05 and bool(res["perm_significant"])


def test_permutation_null_is_reproducible_and_validated():
    kw = dict(horizons=[2], permutation_null=True, n_permutations=100)
    a = predictive_power_by_horizon(_panel("independent"), random_state=5, **kw)
    b = predictive_power_by_horizon(_panel("independent"), random_state=5, **kw)
    assert a["perm_pvalue"].iloc[0] == b["perm_pvalue"].iloc[0]
    with pytest.raises(ValueError):
        predictive_power_by_horizon(
            _panel("independent"),
            horizons=[2],
            permutation_null=True,
            n_permutations=0,
        )


def test_docstring_example_has_no_predictive_horizon_one():
    """N14: horizon 1 IC is undefined (entry == exit), never PREDICTIVE."""
    doc = predictive_power_by_horizon.__doc__
    assert not re.search(r"^\s*\d+\s+1\s+[-\d.]+\s.*PREDICTIVE\s*$", doc, re.M)
    assert re.search(r"^\s*0\s+1\s+NaN\s.*INCONCLUSIVE\s*$", doc, re.M)
