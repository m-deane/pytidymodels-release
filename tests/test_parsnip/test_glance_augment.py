"""glance() / augment() against broom's mtcars lm example, plus evaluate() aliasing.

Golden fixture is ``mpg ~ wt + qsec`` on the R ``datasets::mtcars`` rows (the
example in ``broom::glance.lm`` / ``augment.lm``). Glance columns are the 12
``glance.lm`` fields. Their values are the R summaries (overall F numerator
``df``, Gaussian log-likelihood, AIC/BIC with edf = rank + 1). Augment uses
parsnip names ``.pred`` and ``.resid``; the numbers are broom's ``.fitted``
and ``.resid``.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import augment, decision_tree, glance, linear_reg
from py_workflows import workflow

# Published broom printing of this fit (rounded): r.squared 0.826, adj 0.814,
# sigma 2.60, statistic 69.0, p.value 9.39e-12, df 2, logLik -74.4, AIC 157,
# nobs 32, df.residual 29. Exact values below are the R/broom formulas on
# these rows (numpy least squares; statsmodels OLS agrees).
_MTCARS_ROWS = """
Mazda RX4,21,2.62,16.46
Mazda RX4 Wag,21,2.875,17.02
Datsun 710,22.8,2.32,18.61
Hornet 4 Drive,21.4,3.215,19.44
Hornet Sportabout,18.7,3.44,17.02
Valiant,18.1,3.46,20.22
Duster 360,14.3,3.57,15.84
Merc 240D,24.4,3.19,20
Merc 230,22.8,3.15,22.9
Merc 280,19.2,3.44,18.3
Merc 280C,17.8,3.44,18.9
Merc 450SE,16.4,4.07,17.4
Merc 450SL,17.3,3.73,17.6
Merc 450SLC,15.2,3.78,18
Cadillac Fleetwood,10.4,5.25,17.98
Lincoln Continental,10.4,5.424,17.82
Chrysler Imperial,14.7,5.345,17.42
Fiat 128,32.4,2.2,19.47
Honda Civic,30.4,1.615,18.52
Toyota Corolla,33.9,1.835,19.9
Toyota Corona,21.5,2.465,20.01
Dodge Challenger,15.5,3.52,16.87
AMC Javelin,15.2,3.435,17.3
Camaro Z28,13.3,3.84,15.41
Pontiac Firebird,19.2,3.845,17.05
Fiat X1-9,27.3,1.935,18.9
Porsche 914-2,26,2.14,16.7
Lotus Europa,30.4,1.513,16.9
Ford Pantera L,15.8,3.17,14.5
Ferrari Dino,19.7,2.77,15.5
Maserati Bora,15,3.57,14.6
Volvo 142E,21.4,2.78,18.6
"""

BROOM_GLANCE_LM = {
    "r.squared": 0.8264161273395514,
    "adj.r.squared": 0.8144448257767618,
    "sigma": 2.5961751150002894,
    "statistic": 69.03310579931461,
    "p.value": 9.394764807754636e-12,
    "df": 2,
    "logLik": -74.36024797011348,
    "AIC": 156.72049594022695,
    "BIC": 162.58343955142587,
    "deviance": 195.4636316046562,
    "df.residual": 29,
    "nobs": 32,
}

# broom .fitted / .resid for augment(lm(mpg ~ wt + qsec)).
BROOM_FITTED = np.array(
    [
        21.8151085451,
        21.0482240081,
        25.3272787961,
        21.5805692444,
        18.1961141878,
        21.0685880827,
        16.4434229141,
        22.2271196626,
        25.1237130826,
        19.3854876016,
        19.9430063893,
        15.3689807708,
        17.2711342409,
        17.3904143336,
        9.9512968592,
        8.9242763174,
        8.9513877023,
        26.7321468964,
        28.8024782758,
        28.9742154514,
        25.8961985799,
        17.6528959322,
        18.4815295319,
        14.6809126475,
        16.1795574241,
        27.5402192735,
        24.4611474120,
        27.8120717111,
        17.2174904146,
        20.1658811873,
        15.2912174194,
        22.9959151041,
    ]
)
BROOM_RESID = np.array(
    [
        -0.8151085451,
        -0.0482240081,
        -2.5272787961,
        -0.1805692444,
        0.5038858122,
        -2.9685880827,
        -2.1434229141,
        2.1728803374,
        -2.3237130826,
        -0.1854876016,
        -2.1430063893,
        1.0310192292,
        0.0288657591,
        -2.1904143336,
        0.4487031408,
        1.4757236826,
        5.7486122977,
        5.6678531036,
        1.5975217242,
        4.9257845486,
        -4.3961985799,
        -2.1528959322,
        -3.2815295319,
        -1.3809126475,
        3.0204425759,
        -0.2402192735,
        1.5388525880,
        2.5879282889,
        -1.4174904146,
        -0.4658811873,
        -0.2912174194,
        -1.5959151041,
    ]
)


def mtcars_wt_qsec() -> pd.DataFrame:
    """Named golden fixture: mtcars columns mpg, wt, qsec, indexed by car."""
    names = []
    rows = []
    for line in _MTCARS_ROWS.strip().splitlines():
        name, mpg, wt, qsec = line.split(",")
        names.append(name)
        rows.append((float(mpg), float(wt), float(qsec)))
    return pd.DataFrame(rows, columns=["mpg", "wt", "qsec"], index=names)


def _assert_glance_lm(table: pd.DataFrame) -> None:
    assert list(table.columns) == list(BROOM_GLANCE_LM)
    assert len(table) == 1
    row = table.iloc[0]
    for column, expected in BROOM_GLANCE_LM.items():
        if column in ("df", "df.residual", "nobs"):
            assert int(row[column]) == expected
        else:
            assert float(row[column]) == pytest.approx(expected, rel=1e-8, abs=1e-8)


def _assert_augment_lm(table: pd.DataFrame, data: pd.DataFrame, intervals: bool = False) -> None:
    expected = ["mpg", "wt", "qsec", ".pred", ".resid"]
    if intervals:
        expected = ["mpg", "wt", "qsec", ".pred", ".pred_lower", ".pred_upper", ".resid"]
    assert list(table.columns) == expected
    assert table.index.equals(data.index)
    pd.testing.assert_frame_equal(table[["mpg", "wt", "qsec"]], data)
    assert table[".pred"].to_numpy() == pytest.approx(BROOM_FITTED, rel=1e-8, abs=1e-6)
    assert table[".resid"].to_numpy() == pytest.approx(BROOM_RESID, rel=1e-8, abs=1e-6)
    # First broom example row: Mazda RX4, .fitted 21.8, .resid -0.815.
    assert table.loc["Mazda RX4", ".pred"] == pytest.approx(21.8151085451, abs=1e-6)
    assert table.loc["Mazda RX4", ".resid"] == pytest.approx(-0.8151085451, abs=1e-6)


@pytest.mark.parametrize("engine", ["sklearn", "statsmodels"])
def test_linear_reg_glance_matches_broom_lm(engine):
    data = mtcars_wt_qsec()
    fit = linear_reg(engine=engine).fit(data, "mpg ~ wt + qsec")
    _assert_glance_lm(fit.glance())
    _assert_glance_lm(glance(fit))


@pytest.mark.parametrize("engine", ["sklearn", "statsmodels"])
def test_linear_reg_augment_matches_broom_fitted_resid(engine):
    data = mtcars_wt_qsec()
    before = data.copy()
    fit = linear_reg(engine=engine).fit(data, "mpg ~ wt + qsec")
    table = fit.augment()
    _assert_augment_lm(table, data, intervals=engine == "statsmodels")
    assert augment(fit).equals(table)
    pd.testing.assert_frame_equal(data, before)
    # Scoring a copy of the rows must not alias the caller's frame.
    scored = data.copy()
    fit.augment(scored)
    pd.testing.assert_frame_equal(scored, data)


def test_augment_omits_resid_without_outcome_and_keeps_new_rows():
    data = mtcars_wt_qsec()
    fit = linear_reg().fit(data, "mpg ~ wt + qsec")
    new_data = data.drop(columns=["mpg"]).iloc[:6].copy()
    new_data["wt"] = new_data["wt"] + 1.0
    table = fit.augment(new_data)
    assert ".resid" not in table.columns
    assert ".pred" in table.columns
    assert len(table) == 6
    assert list(table.columns)[:2] == ["wt", "qsec"]
    pd.testing.assert_series_equal(table["wt"], new_data["wt"])


def test_statsmodels_augment_includes_intervals_sklearn_does_not():
    data = mtcars_wt_qsec()
    sklearn_fit = linear_reg(engine="sklearn").fit(data, "mpg ~ wt + qsec")
    sklearn_aug = sklearn_fit.augment()
    assert ".pred_lower" not in sklearn_aug.columns
    assert ".pred_upper" not in sklearn_aug.columns

    sm_fit = linear_reg(engine="statsmodels").fit(data, "mpg ~ wt + qsec")
    sm_aug = sm_fit.augment()
    assert list(sm_aug.columns) == [
        "mpg",
        "wt",
        "qsec",
        ".pred",
        ".pred_lower",
        ".pred_upper",
        ".resid",
    ]
    assert (sm_aug[".pred_lower"] <= sm_aug[".pred"]).all()
    assert (sm_aug[".pred"] <= sm_aug[".pred_upper"]).all()


def test_workflow_glance_and_augment_match_model_fit():
    data = mtcars_wt_qsec()
    before = data.copy()
    wf_fit = workflow().add_formula("mpg ~ wt + qsec").add_model(linear_reg()).fit(data)
    _assert_glance_lm(wf_fit.glance())
    _assert_augment_lm(wf_fit.augment(), data)
    held = data.iloc[:4].copy()
    scored = wf_fit.augment(held)
    assert len(scored) == 4
    assert ".pred" in scored.columns
    assert ".resid" in scored.columns
    pd.testing.assert_frame_equal(data, before)
    pd.testing.assert_frame_equal(held, data.iloc[:4])


def test_decision_tree_glance_is_one_row():
    data = mtcars_wt_qsec()
    fit = decision_tree(tree_depth=3).fit(data, "mpg ~ wt + qsec")
    table = fit.glance()
    assert len(table) == 1
    assert "r.squared" in table.columns
    assert np.isfinite(float(table.loc[0, "r.squared"]))


def test_nested_linear_reg_glance_is_one_row_per_group():
    data = pd.concat(
        [
            mtcars_wt_qsec().assign(g="a"),
            mtcars_wt_qsec().assign(mpg=lambda frame: frame["mpg"] + 1.0, g="b"),
        ],
        ignore_index=True,
    )
    before = data.copy()
    fit = linear_reg().fit_nested(data, "mpg ~ wt + qsec", "g")
    table = fit.glance()
    assert len(table) == 2
    assert set(table["g"]) == {"a", "b"}
    assert table["r.squared"].notna().all()
    scored = fit.augment(data)
    assert len(scored) == len(data)
    assert ".pred" in scored.columns
    assert ".resid" in scored.columns
    pd.testing.assert_frame_equal(data, before)


def test_glance_and_augment_reject_non_fit():
    with pytest.raises(TypeError, match="extract_outputs"):
        glance(object())
    with pytest.raises(TypeError, match="predict"):
        augment(object())


def test_evaluate_does_not_mutate_or_alias_input():
    data = mtcars_wt_qsec()
    train = data.iloc[:24].copy()
    test = data.iloc[24:].copy()
    before = test.copy()
    fit = linear_reg().fit(train, "mpg ~ wt + qsec")
    returned = fit.evaluate(test)
    assert returned is fit
    pd.testing.assert_frame_equal(test, before)
    stored = fit.evaluation_data["test_data"]
    assert stored is not test
    stored.iloc[0, 0] = -999.0
    pd.testing.assert_frame_equal(test, before)
    original = fit.evaluation_data["original_test_data"]
    original.iloc[0, 1] = -999.0
    pd.testing.assert_frame_equal(test, before)


def test_workflow_evaluate_does_not_mutate_input():
    data = mtcars_wt_qsec()
    train = data.iloc[:24].copy()
    test = data.iloc[24:].copy()
    before = test.copy()
    wf_fit = workflow().add_formula("mpg ~ wt + qsec").add_model(linear_reg()).fit(train)
    wf_fit.evaluate(test)
    pd.testing.assert_frame_equal(test, before)
    wf_fit.fit.evaluation_data["test_data"].iloc[0, 0] = -999.0
    pd.testing.assert_frame_equal(test, before)
