"""check_causal_assumptions on data with known structure."""

import numpy as np
import pandas as pd
import pytest

from py_causal import check_causal_assumptions


def _data(n=600, seed=0, confound=1.0, effect=2.0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-confound * x1))
    t = rng.binomial(1, p)
    y = effect * t + 1.5 * x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})


def _codes(res):
    return {f["code"] for f in res["findings"]}


def test_clean_randomised_data_only_has_the_untestable_note():
    # Large n so chance imbalance (SMD sd ~ 2/sqrt(n)) stays well below 0.1.
    df = _data(n=6000, confound=0.0)
    res = check_causal_assumptions(df, "y", "t", ["x1", "x2"])
    assert res["ok"]
    assert _codes(res) == {"untestable"}
    assert res["n_treated"] + res["n_control"] == len(df)
    assert {r["covariate"] for r in res["balance"]} == {"x1", "x2"}


def test_confounded_assignment_flags_imbalance():
    res = check_causal_assumptions(_data(confound=2.0), "y", "t", ["x1", "x2"])
    assert res["ok"]  # warnings, not errors
    imb = [f for f in res["findings"] if f["code"] == "imbalanced_covariate"]
    assert [f["column"] for f in imb] == ["x1"]


def test_strong_confounding_reports_poor_overlap():
    res = check_causal_assumptions(_data(confound=6.0), "y", "t", ["x1", "x2"])
    assert "poor_overlap" in _codes(res)


def test_outcome_and_treatment_in_covariates_are_errors():
    res = check_causal_assumptions(_data(), "y", "t", ["x1", "y", "t"])
    assert not res["ok"]
    assert {"outcome_in_covariates", "treatment_in_covariates"} <= _codes(res)


def test_non_binary_treatment_blocks_further_checks():
    df = _data()
    df["t"] = df["t"] * 3
    res = check_causal_assumptions(df, "y", "t", ["x1"])
    assert not res["ok"] and "treatment_not_binary" in _codes(res)
    assert res["balance"] == []


def test_missing_and_non_numeric_covariates():
    df = _data()
    df.loc[3, "x1"] = np.nan
    df["cat"] = "a"
    res = check_causal_assumptions(df, "y", "t", ["x1", "cat"])
    assert not res["ok"]
    assert {"missing_values", "non_numeric_covariate"} <= _codes(res)


def test_small_arm_warns():
    df = _data(n=200)
    df.loc[df.index[:190], "t"] = 0
    res = check_causal_assumptions(df, "y", "t", ["x1"])
    assert "small_arm" in _codes(res)


def test_unknown_column_raises():
    with pytest.raises(ValueError, match="not found"):
        check_causal_assumptions(_data(), "y", "t", ["nope"])
