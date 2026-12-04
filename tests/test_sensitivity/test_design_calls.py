"""
Design-call tests for py_sensitivity.

One test (or a small group) per gap ID. Each reproduces the behaviour the
maintainer decision changes, on small seeded synthetic data.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_recipes import recipe
from py_workflows import workflow

import py_sensitivity
from py_sensitivity import SensitivityError, compare_sensitivity, sensitivity
from py_sensitivity.engines._common import quantile_grid

# ---------------------------------------------------------------------- #
# Fixtures                                                               #
# ---------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def lin_data():
    rng = np.random.default_rng(11)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    y = 4.0 * x1 + 2.0 * x2 + 1.0 * x3 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture(scope="module")
def lin_fit(lin_data):
    return workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(lin_data)


@pytest.fixture(scope="module")
def interaction_data():
    rng = np.random.default_rng(5)
    n = 150
    a = rng.uniform(0, 4, n)
    b = rng.uniform(0, 4, n)
    c = rng.uniform(0, 4, n)
    y = 2.0 * a + 1.0 * c + 1.5 * a * b + rng.normal(0, 0.2, n)
    return pd.DataFrame({"y": y, "a": a, "b": b, "c": c})


@pytest.fixture(scope="module")
def gbm_interaction_fit(interaction_data):
    spec = boost_tree(trees=80, tree_depth=3, learn_rate=0.1, seed=1).set_mode("regression")
    return workflow().add_formula("y ~ a + b + c").add_model(spec).fit(interaction_data)


@pytest.fixture(scope="module")
def lin_interaction_free_fit(interaction_data):
    return workflow().add_formula("y ~ a + b + c").add_model(linear_reg()).fit(interaction_data)


@pytest.fixture(scope="module")
def correlated_data():
    rng = np.random.default_rng(21)
    n = 200
    x1 = rng.normal(0, 1, n)
    x2 = x1 + rng.normal(0, 0.15, n)
    x3 = rng.normal(0, 1, n)
    y = 2.0 * x1 + 1.0 * x2 + 0.5 * x3 + rng.normal(0, 0.2, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture(scope="module")
def correlated_gbm_fit(correlated_data):
    spec = boost_tree(trees=60, tree_depth=3, learn_rate=0.1, seed=2).set_mode("regression")
    return workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec).fit(correlated_data)


# ---------------------------------------------------------------------- #
# P3: shock_type                                                         #
# ---------------------------------------------------------------------- #


def test_P3_default_shock_type_is_proportional(lin_fit, lin_data):
    res = sensitivity(lin_fit, lin_data, method="tornado", shock_pct=0.1)
    assert res.metadata["shock_type"] == "proportional"


@pytest.mark.parametrize("method", ["oat", "tornado", "elasticity"])
def test_P3_invalid_shock_type_raises(lin_fit, lin_data, method):
    with pytest.raises(SensitivityError, match="shock_type"):
        sensitivity(lin_fit, lin_data, method=method, shock_type="percent")


def test_P3_additive_shock_moves_by_units(lin_fit, lin_data):
    res = sensitivity(
        lin_fit, lin_data, method="tornado", variables=["x1"], shock_type="additive", shock_pct=0.5
    )
    low = lin_data.assign(x1=lin_data["x1"] - 0.5)
    high = lin_data.assign(x1=lin_data["x1"] + 0.5)
    expected_gap = lin_fit.predict(high)[".pred"].mean() - lin_fit.predict(low)[".pred"].mean()
    assert res.scores.loc[0, "importance"] == pytest.approx(abs(expected_gap), rel=1e-9)
    assert res.metadata["shock_type"] == "additive"


def test_P3_sd_shock_moves_by_standard_deviations(lin_fit, lin_data):
    res = sensitivity(
        lin_fit, lin_data, method="tornado", variables=["x2"], shock_type="sd", shock_pct=0.5
    )
    sd = lin_data["x2"].std(ddof=0)
    high = lin_data.assign(x2=lin_data["x2"] + 0.5 * sd)
    low = lin_data.assign(x2=lin_data["x2"] - 0.5 * sd)
    expected_gap = lin_fit.predict(high)[".pred"].mean() - lin_fit.predict(low)[".pred"].mean()
    assert res.scores.loc[0, "importance"] == pytest.approx(abs(expected_gap), rel=1e-9)


def test_P3_oat_additive_curve_axis_is_shock(lin_fit, lin_data):
    res = sensitivity(
        lin_fit,
        lin_data,
        method="oat",
        variables=["x1"],
        shock_type="additive",
        shock_grid=[-1.0, 0.0, 1.0],
    )
    curve = res.curves.sort_values("feature_value")
    coef = (
        lin_fit.predict(lin_data.assign(x1=lin_data["x1"] + 1.0))[".pred"].mean()
        - lin_fit.predict(lin_data)[".pred"].mean()
    )
    assert curve["effect"].tolist()[2] == pytest.approx(coef, rel=1e-9)
    assert curve["effect"].tolist()[1] == pytest.approx(0.0, abs=1e-12)


def test_P3_sd_ranking_does_not_depend_on_where_the_zero_sits():
    """Same feature in Celsius and Kelvin: 'sd' agrees, 'proportional' does not."""
    rng = np.random.default_rng(8)
    n = 100
    tc = rng.normal(10, 3, n)
    y = 5.0 + 0.8 * tc + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"y": y, "tc": tc, "tk": tc + 273.15})
    fit_c = workflow().add_formula("y ~ tc").add_model(linear_reg()).fit(df)
    fit_k = workflow().add_formula("y ~ tk").add_model(linear_reg()).fit(df)

    sd_c = sensitivity(fit_c, df, method="tornado", shock_type="sd", shock_pct=0.5)
    sd_k = sensitivity(fit_k, df, method="tornado", shock_type="sd", shock_pct=0.5)
    assert sd_c.scores.loc[0, "importance"] == pytest.approx(
        sd_k.scores.loc[0, "importance"], rel=1e-6
    )

    pr_c = sensitivity(fit_c, df, method="tornado", shock_pct=0.1)
    pr_k = sensitivity(fit_k, df, method="tornado", shock_pct=0.1)
    assert pr_k.scores.loc[0, "importance"] > 5 * pr_c.scores.loc[0, "importance"]


def test_P3_elasticity_accepts_shock_type(lin_fit, lin_data):
    shifted = lin_data.assign(y=lin_data["y"] + 50.0)
    fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(shifted)
    res = sensitivity(fit, shifted, method="elasticity", shock_type="sd", shock_pct=0.1)
    assert res.metadata["shock_type"] == "sd"
    assert res.scores["importance"].notna().all()


# ---------------------------------------------------------------------- #
# P4 / C64c: baseline= is deprecated and shocks the baseline rows        #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["oat", "tornado", "elasticity"])
def test_P4_baseline_kwarg_warns_deprecation(lin_fit, lin_data, method):
    rows = lin_data.iloc[:30]
    with pytest.warns(DeprecationWarning, match="pass .*rows as `data`"):
        sensitivity(lin_fit, lin_data, method=method, baseline=rows)


def test_P4_no_warning_without_baseline(lin_fit, lin_data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        sensitivity(lin_fit, lin_data, method="tornado")


def test_C64c_tornado_baseline_rows_are_the_shocked_rows(lin_fit, lin_data):
    rows = lin_data.iloc[:30].reset_index(drop=True)
    with pytest.warns(DeprecationWarning):
        via_baseline = sensitivity(
            lin_fit, lin_data, method="tornado", baseline=rows, shock_type="additive", shock_pct=1.0
        )
    direct = sensitivity(lin_fit, rows, method="tornado", shock_type="additive", shock_pct=1.0)
    pd.testing.assert_frame_equal(
        via_baseline.curves.sort_values(["feature", "feature_value"]).reset_index(drop=True),
        direct.curves.sort_values(["feature", "feature_value"]).reset_index(drop=True),
    )


def test_C64c_tornado_bars_have_no_constant_offset(lin_fit, lin_data):
    """A linear model with a symmetric additive shock gives mirror-image bars."""
    rows = lin_data.iloc[:30].reset_index(drop=True)
    with pytest.warns(DeprecationWarning):
        res = sensitivity(
            lin_fit, lin_data, method="tornado", baseline=rows, shock_type="additive", shock_pct=1.0
        )
    for _, grp in res.curves.groupby("feature"):
        lo = grp.loc[grp["feature_value"] < 0, "effect"].iloc[0]
        hi = grp.loc[grp["feature_value"] > 0, "effect"].iloc[0]
        assert lo == pytest.approx(-hi, abs=1e-9)


def test_C64c_elasticity_baseline_rescales_nothing(lin_data):
    shifted = lin_data.assign(y=lin_data["y"] + 50.0)
    fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(shifted)
    rows = shifted.iloc[:40].reset_index(drop=True)
    with pytest.warns(DeprecationWarning):
        via_baseline = sensitivity(fit, shifted, method="elasticity", baseline=rows)
    direct = sensitivity(fit, rows, method="elasticity", shock_pct=0.01)
    a = via_baseline.scores.sort_values("feature").reset_index(drop=True)
    b = direct.scores.sort_values("feature").reset_index(drop=True)
    np.testing.assert_allclose(a["sign_elasticity"], b["sign_elasticity"], rtol=1e-9)


# ---------------------------------------------------------------------- #
# P6: h_statistic export, inferred target, method=                       #
# ---------------------------------------------------------------------- #


def test_P6_h_statistic_is_exported():
    assert "h_statistic" in py_sensitivity.__all__
    assert callable(py_sensitivity.h_statistic)


def test_P6_h_statistic_infers_target(gbm_interaction_fit, interaction_data):
    out = py_sensitivity.h_statistic(
        gbm_interaction_fit, interaction_data, pairs=[("a", "b")], grid_resolution=8
    )
    assert len(out) == 1
    assert out.loc[0, "h_squared"] > 0.0


def test_P6_h_statistic_is_a_method(gbm_interaction_fit, interaction_data):
    assert "h_statistic" in py_sensitivity.SUPPORTED_METHODS
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="h_statistic",
        pairs=[("a", "b"), ("a", "c")],
        grid_resolution=8,
    )
    assert res.method == "h_statistic"
    scores = res.scores.set_index("feature")
    assert {"a:b", "a:c"} <= set(scores.index)
    assert {"h_squared", "h_stat", "interaction_variance"} <= set(res.scores.columns)
    assert scores.loc["a:b", "importance"] > scores.loc["a:c", "importance"]


def test_P6_h_statistic_counts_the_rows_it_used(gbm_interaction_fit, interaction_data):
    """n_samples_used reported len(data) even when sample_size subsampled the rows."""
    assert len(interaction_data) > 40
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="h_statistic",
        pairs=[("a", "b")],
        grid_resolution=6,
        sample_size=40,
    )
    assert int(res.scores.loc[0, "n_samples_used"]) == 40


def test_P6_h_statistic_method_via_fit_attachment(gbm_interaction_fit, interaction_data):
    res = gbm_interaction_fit.sensitivity(
        interaction_data, method="h_statistic", pairs=[("a", "b")], grid_resolution=6
    )
    assert res.method == "h_statistic"


def test_P6_h_statistic_all_pairs_by_default(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit, interaction_data, method="h_statistic", grid_resolution=5
    )
    assert len(res.scores) == 3


# ---------------------------------------------------------------------- #
# P7: unnormalised interaction variance                                  #
# ---------------------------------------------------------------------- #


def test_P7_interaction_variance_column(
    gbm_interaction_fit, lin_interaction_free_fit, interaction_data
):
    gbm = py_sensitivity.h_statistic(
        gbm_interaction_fit, interaction_data, pairs=[("a", "b")], grid_resolution=8
    )
    lin = py_sensitivity.h_statistic(
        lin_interaction_free_fit, interaction_data, pairs=[("a", "b")], grid_resolution=8
    )
    assert "interaction_variance" in gbm.columns
    assert gbm.loc[0, "interaction_variance"] > 0.1
    # No interaction in the additive model: variance is numerically zero,
    # even though H^2 is a ratio that can look sizeable on a tiny denominator.
    assert lin.loc[0, "interaction_variance"] < 1e-9


def test_P7_zero_variance_pair_reports_zero_h2_and_zero_variance(interaction_data):
    const_fit = (
        workflow().add_formula("y ~ c").add_model(linear_reg()).fit(interaction_data.assign(y=3.0))
    )
    out = py_sensitivity.h_statistic(
        const_fit, interaction_data.assign(y=3.0), pairs=[("c", "c")], grid_resolution=5
    )
    assert out.loc[0, "interaction_variance"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------- #
# P11: Morris bounds= and off-support caveat                             #
# ---------------------------------------------------------------------- #


def test_P11_morris_bounds_override(lin_fit, lin_data):
    pytest.importorskip("SALib")
    res = sensitivity(
        lin_fit,
        lin_data,
        method="morris",
        variables=["x1", "x2"],
        n_trajectories=8,
        bounds={"x1": (-0.5, 0.5)},
    )
    scores = res.scores.set_index("feature")
    # Linear model: mu_star = |coef| * (hi - lo).
    coef_x1 = (
        lin_fit.predict(lin_data.assign(x1=lin_data["x1"] + 1.0))[".pred"].mean()
        - lin_fit.predict(lin_data)[".pred"].mean()
    )
    assert scores.loc["x1", "mu_star"] == pytest.approx(abs(coef_x1) * 1.0, rel=1e-6)
    assert res.metadata["bounds"]["x1"] == (-0.5, 0.5)
    lo2, hi2 = res.metadata["bounds"]["x2"]
    assert lo2 == pytest.approx(lin_data["x2"].min())
    assert hi2 == pytest.approx(lin_data["x2"].max())


def test_P11_morris_bounds_validation(lin_fit, lin_data):
    pytest.importorskip("SALib")
    with pytest.raises(SensitivityError, match="bounds"):
        sensitivity(lin_fit, lin_data, method="morris", bounds={"nope": (0, 1)})
    with pytest.raises(SensitivityError, match="bounds"):
        sensitivity(lin_fit, lin_data, method="morris", bounds={"x1": (1.0, 1.0)})


def test_P11_morris_reports_share_of_design_points_without_nearby_data(
    correlated_gbm_fit, correlated_data
):
    pytest.importorskip("SALib")
    corr = sensitivity(
        correlated_gbm_fit,
        correlated_data,
        method="morris",
        variables=["x1", "x2"],
        n_trajectories=20,
    )
    share = corr.metadata["unsupported_share"]
    assert 0.0 <= share <= 1.0
    codes = [c["code"] for c in corr.metadata["caveats"]]
    assert "morris_off_support" in codes
    msg = next(c["message"] for c in corr.metadata["caveats"] if c["code"] == "morris_off_support")
    assert "%" in msg and "design points" in msg

    rng = np.random.default_rng(1)
    indep = pd.DataFrame(
        {
            "y": rng.normal(size=200),
            "x1": rng.normal(size=200),
            "x2": rng.normal(size=200),
            "x3": rng.normal(size=200),
        }
    )
    indep["y"] = indep["x1"] + indep["x2"]
    fit = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(indep)
    ind = sensitivity(fit, indep, method="morris", variables=["x1", "x2"], n_trajectories=20)
    assert share > ind.metadata["unsupported_share"]


def test_P11_bounds_inside_support_cut_the_unsupported_share(correlated_gbm_fit, correlated_data):
    pytest.importorskip("SALib")
    wide = sensitivity(
        correlated_gbm_fit,
        correlated_data,
        method="morris",
        variables=["x1", "x2"],
        n_trajectories=20,
    )
    q = correlated_data[["x1", "x2"]].quantile([0.3, 0.7])
    narrow = sensitivity(
        correlated_gbm_fit,
        correlated_data,
        method="morris",
        variables=["x1", "x2"],
        n_trajectories=20,
        bounds={
            "x1": (q.loc[0.3, "x1"], q.loc[0.7, "x1"]),
            "x2": (q.loc[0.3, "x2"], q.loc[0.7, "x2"]),
        },
    )
    assert narrow.metadata["unsupported_share"] <= wide.metadata["unsupported_share"]


# ---------------------------------------------------------------------- #
# C63a: one PDP grid on every path                                       #
# ---------------------------------------------------------------------- #


def test_C63a_sklearn_pdp_uses_the_shared_quantile_grid(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="pdp",
        variables=["a"],
        grid_resolution=12,
    )
    got = np.sort(res.curves["feature_value"].to_numpy())
    want = quantile_grid(interaction_data["a"].to_numpy(), 12)
    np.testing.assert_allclose(got, want)
    # sklearn's own default would stop at the 95th percentile.
    assert got.max() == pytest.approx(interaction_data["a"].max())
    assert got.min() == pytest.approx(interaction_data["a"].min())


def test_C63a_sklearn_and_statsmodels_paths_share_a_grid(interaction_data):
    sk = workflow().add_formula("y ~ a + b + c").add_model(linear_reg()).fit(interaction_data)
    sm = (
        workflow()
        .add_formula("y ~ a + b + c")
        .add_model(linear_reg().set_engine("statsmodels"))
        .fit(interaction_data)
    )
    g_sk = sensitivity(sk, interaction_data, method="pdp", variables=["a"], grid_resolution=9)
    g_sm = sensitivity(sm, interaction_data, method="pdp", variables=["a"], grid_resolution=9)
    np.testing.assert_allclose(
        np.sort(g_sk.curves["feature_value"]), np.sort(g_sm.curves["feature_value"])
    )


def test_C63a_ice_baked_grid_is_the_same_quantile_grid(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="ice",
        variables=["a"],
        grid_resolution=10,
        sample_size=20,
    )
    got = np.unique(res.curves["feature_value"].to_numpy())
    np.testing.assert_allclose(got, quantile_grid(interaction_data["a"].to_numpy(), 10))


# ---------------------------------------------------------------------- #
# C63b: ICE ids and grid                                                 #
# ---------------------------------------------------------------------- #


def test_C63b_ice_sampling_keeps_original_observation_ids(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="ice",
        variables=["a"],
        grid_resolution=6,
        sample_size=15,
    )
    ids = sorted(res.curves["observation_id"].unique())
    assert len(ids) == 15
    assert set(ids) <= set(range(len(interaction_data)))
    assert ids != list(range(15))
    assert max(ids) > 15


def test_C63b_ice_grid_comes_from_all_rows(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="ice",
        variables=["a"],
        grid_resolution=8,
        sample_size=5,
        random_state=3,
    )
    grid = np.unique(res.curves["feature_value"].to_numpy())
    np.testing.assert_allclose(grid, quantile_grid(interaction_data["a"].to_numpy(), 8))


def test_C63b_ice_ids_match_the_curves_of_those_rows(gbm_interaction_fit, interaction_data):
    """The curve filed under id i must be row i's own curve."""
    full = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="ice",
        variables=["a"],
        grid_resolution=6,
        sample_size=len(interaction_data),
    ).curves
    part = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="ice",
        variables=["a"],
        grid_resolution=6,
        sample_size=10,
    ).curves
    for oid, sub in part.groupby("observation_id"):
        ref = full[full["observation_id"] == oid].sort_values("feature_value")
        np.testing.assert_allclose(
            sub.sort_values("feature_value")["effect"].to_numpy(), ref["effect"].to_numpy()
        )


def test_C63b_ice_default_sample_size_metadata(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit, interaction_data, method="ice", variables=["a"], grid_resolution=5
    )
    assert res.metadata["n_observations"] == 50
    assert res.metadata["n_observations_total"] == len(interaction_data)


# ---------------------------------------------------------------------- #
# C63c: ALE at the mean of the edge values                               #
# ---------------------------------------------------------------------- #


def test_C63c_ale_value_at_bin_centre_is_mean_of_edge_values():
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(0, 1, n)
    z = rng.normal(0, 1, n)
    df = pd.DataFrame({"y": 3.0 * x + 0.5 * z, "x": x, "z": z})
    fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(df)
    res = sensitivity(fit, df, method="ale", variables=["x"], n_bins=10)
    curve = res.curves.sort_values("feature_value")
    slope = np.diff(curve["effect"].to_numpy()) / np.diff(curve["feature_value"].to_numpy())
    # Linear in x: the ALE is a straight line in the plotting position only
    # when each value sits at the mean of its two edge values.
    np.testing.assert_allclose(slope, 3.0, rtol=1e-6)


def test_C63c_ale_curve_is_count_weighted_centred():
    rng = np.random.default_rng(4)
    x = rng.exponential(1.0, 300)
    df = pd.DataFrame({"y": 2.0 * x + rng.normal(0, 0.1, 300), "x": x})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(df)
    curve = sensitivity(fit, df, method="ale", n_bins=8).curves
    assert np.average(curve["effect"], weights=curve["n_samples"]) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------- #
# C64b: curve_line default feature                                       #
# ---------------------------------------------------------------------- #


def test_C64b_curve_line_defaults_to_top_ranked_feature(lin_data):
    fit = workflow().add_formula("y ~ x3 + x2 + x1").add_model(linear_reg()).fit(lin_data)
    res = sensitivity(fit, lin_data, method="pdp", grid_resolution=8)
    top = res.scores.sort_values("rank").iloc[0]["feature"]
    assert top == "x1"
    assert res.curves["feature"].iloc[0] != top
    fig = py_sensitivity.curve_line(res)
    assert fig.layout.xaxis.title.text == "x1"
    assert "x1" in fig.layout.title.text


def test_C64b_curve_line_explicit_feature_still_wins(lin_data):
    fit = workflow().add_formula("y ~ x3 + x2 + x1").add_model(linear_reg()).fit(lin_data)
    res = sensitivity(fit, lin_data, method="pdp", grid_resolution=8)
    fig = py_sensitivity.curve_line(res, feature="x3")
    assert fig.layout.xaxis.title.text == "x3"


# ---------------------------------------------------------------------- #
# C66b / C66c: 2-D surfaces                                              #
# ---------------------------------------------------------------------- #


def test_C66c_pdp_2d_removes_main_effects(lin_fit, lin_data):
    """An additive model has no interaction, so the 2-D surface is flat zero."""
    res = sensitivity(lin_fit, lin_data, method="pdp_2d", pairs=[("x1", "x2")], grid_resolution=6)
    assert res.curves["effect"].abs().max() < 1e-9
    assert res.scores.loc[0, "importance"] < 1e-9


def test_C66c_pdp_2d_surface_is_the_interaction(gbm_interaction_fit, interaction_data):
    res = sensitivity(
        gbm_interaction_fit,
        interaction_data,
        method="pdp_2d",
        pairs=[("a", "b")],
        grid_resolution=6,
    )
    surface = res.curves
    assert surface["effect"].abs().max() > 0.5
    # The surface is centred, and its non-additive part is most of it.
    assert surface["effect"].mean() == pytest.approx(0.0, abs=1e-9)
    piv = surface.pivot_table(index="feature_value", columns="feature_value_2", values="effect")
    z = piv.to_numpy()
    additive = z.mean(axis=1, keepdims=True) + z.mean(axis=0, keepdims=True) - z.mean()
    assert np.std(z - additive) > 0.8 * np.std(z)


def test_C66c_pdp_2d_reports_empty_cell_share(correlated_gbm_fit, correlated_data):
    res = sensitivity(
        correlated_gbm_fit,
        correlated_data,
        method="pdp_2d",
        pairs=[("x1", "x2")],
        grid_resolution=8,
    )
    share = res.scores.loc[0, "empty_cell_share"]
    assert 0.3 < share < 1.0
    assert res.metadata["empty_cell_share"]["x1:x2"] == pytest.approx(share)
    assert (res.curves["n_samples"] == 0).mean() == pytest.approx(share)


def test_C66b_ale_2d_counts_only_non_empty_cells(correlated_gbm_fit, correlated_data):
    res = sensitivity(
        correlated_gbm_fit, correlated_data, method="ale_2d", pairs=[("x1", "x2")], n_bins=8
    )
    cells = res.curves
    empty = cells["n_samples"] == 0
    assert empty.any()
    assert cells.loc[empty, "effect"].isna().all()
    assert cells.loc[~empty, "effect"].notna().all()
    full = cells.loc[~empty]
    want = np.average(full["effect"].abs(), weights=full["n_samples"])
    assert res.scores.loc[0, "importance"] == pytest.approx(want)
    assert res.scores.loc[0, "empty_cell_share"] == pytest.approx(empty.mean())


def test_C66b_ale_2d_importance_std_is_count_weighted(correlated_gbm_fit, correlated_data):
    res = sensitivity(
        correlated_gbm_fit, correlated_data, method="ale_2d", pairs=[("x1", "x2")], n_bins=8
    )
    cells = res.curves[res.curves["n_samples"] > 0]
    mean = np.average(cells["effect"], weights=cells["n_samples"])
    var = np.average((cells["effect"] - mean) ** 2, weights=cells["n_samples"])
    assert res.scores.loc[0, "importance_std"] == pytest.approx(np.sqrt(var))


# ---------------------------------------------------------------------- #
# C66d: heatmap plot type                                                #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["pdp_2d", "ale_2d"])
def test_C66d_heatmap_plot_type(correlated_gbm_fit, correlated_data, method):
    res = sensitivity(
        correlated_gbm_fit,
        correlated_data,
        method=method,
        pairs=[("x1", "x3")],
        **({"grid_resolution": 6} if method == "pdp_2d" else {"n_bins": 6}),
    )
    fig = res.plot(plot_type="heatmap")
    assert fig.data[0].type == "heatmap"
    z = np.asarray(fig.data[0].z, dtype=float)
    assert z.ndim == 2
    assert fig.layout.xaxis.title.text == "x1"
    assert fig.layout.yaxis.title.text == "x3"


def test_C66d_two_d_methods_default_to_heatmap(lin_fit, lin_data):
    res = sensitivity(lin_fit, lin_data, method="pdp_2d", pairs=[("x1", "x2")], grid_resolution=5)
    assert res.plot().data[0].type == "heatmap"


def test_C66d_heatmap_leaves_empty_cells_blank(correlated_gbm_fit, correlated_data):
    res = sensitivity(
        correlated_gbm_fit, correlated_data, method="ale_2d", pairs=[("x1", "x2")], n_bins=8
    )
    z = np.asarray(res.plot(plot_type="heatmap").data[0].z, dtype=float)
    assert np.isnan(z).any()


def test_C66d_heatmap_exported_and_rejects_one_d(lin_fit, lin_data):
    res = sensitivity(lin_fit, lin_data, method="pdp", grid_resolution=5)
    assert callable(py_sensitivity.heatmap_2d)
    with pytest.raises(ValueError, match="pdp_2d|ale_2d|feature_value_2"):
        res.plot(plot_type="heatmap")


# ---------------------------------------------------------------------- #
# C67b: per-target RNG streams in PFI                                    #
# ---------------------------------------------------------------------- #


def test_C67b_pfi_target_is_independent_of_other_targets(lin_fit, lin_data):
    alone = sensitivity(lin_fit, lin_data, method="pfi", variables=["x3"], n_repeats=6)
    among = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=6)
    a = alone.scores.set_index("feature").loc["x3"]
    b = among.scores.set_index("feature").loc["x3"]
    assert a["importance"] == pytest.approx(b["importance"], rel=1e-12)
    assert a["importance_std"] == pytest.approx(b["importance_std"], rel=1e-12)


def test_C67b_pfi_groups_do_not_change_unrelated_permutations(lin_fit, lin_data):
    plain = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=6)
    grouped = sensitivity(
        lin_fit, lin_data, method="pfi", n_repeats=6, groups={"pair": ["x1", "x2"]}
    )
    p = plain.scores.set_index("feature").loc["x3"]
    g = grouped.scores.set_index("feature").loc["x3"]
    assert g["importance"] == pytest.approx(p["importance"], rel=1e-12)


def test_C67b_pfi_targets_get_distinct_streams(lin_data):
    """Two identical columns must not receive the same permutation."""
    df = lin_data.assign(x4=lin_data["x3"])
    fit = workflow().add_formula("y ~ x1 + x3 + x4").add_model(linear_reg()).fit(df)
    res = sensitivity(fit, df, method="pfi", n_repeats=4).scores.set_index("feature")
    assert res.loc["x3", "importance"] != pytest.approx(res.loc["x4", "importance"], rel=1e-9)


def test_C67b_pfi_is_reproducible(lin_fit, lin_data):
    a = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=5, random_state=9).scores
    b = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=5, random_state=9).scores
    pd.testing.assert_frame_equal(a, b)


def test_C67b_derived_level_target_is_independent(lin_fit, lin_data):
    alone = sensitivity(
        lin_fit, lin_data, method="pfi", variables=["x3"], n_repeats=5, feature_level="derived"
    )
    among = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=5, feature_level="derived")
    a = alone.scores.set_index("feature").loc["x3", "importance"]
    b = among.scores.set_index("feature").loc["x3", "importance"]
    assert a == pytest.approx(b, rel=1e-12)


# ---------------------------------------------------------------------- #
# C68b: importance_bar on a comparison                                   #
# ---------------------------------------------------------------------- #


def test_C68b_importance_bar_one_trace_per_model(lin_data):
    fits = {
        "m_a": workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg()).fit(lin_data),
        "m_b": workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(lin_data),
    }
    res = compare_sensitivity(
        fits, lin_data, method="pfi", n_repeats=3, allow_partial_aggregate=True
    )
    fig = py_sensitivity.importance_bar(res)
    assert [t.name for t in fig.data] == ["m_a", "m_b"]
    for trace in fig.data:
        assert trace.type == "bar"
    assert fig.layout.barmode == "group"
    m_b = next(t for t in fig.data if t.name == "m_b")
    assert "x3" not in list(m_b.y)


def test_C68b_single_model_keeps_one_unnamed_trace(lin_fit, lin_data):
    res = sensitivity(lin_fit, lin_data, method="pfi", n_repeats=3)
    fig = py_sensitivity.importance_bar(res)
    assert len(fig.data) == 1


# ---------------------------------------------------------------------- #
# C68e: WorkflowSet refit mode without eval_data                         #
# ---------------------------------------------------------------------- #


@pytest.fixture
def small_set():
    from py_parsnip import linear_reg as lr
    from py_workflowsets import WorkflowSet

    return WorkflowSet.from_cross(
        preproc={"f1": "y ~ x1 + x2 + x3"},
        models={"lr": lr().set_engine("sklearn").set_mode("regression")},
    )


def test_C68e_refit_mode_without_eval_data_warns(small_set, lin_data):
    with pytest.warns(FutureWarning, match="eval_data will be required"):
        small_set.sensitivity(lin_data, method="pfi", n_repeats=2)


def test_C68e_refit_mode_with_eval_data_is_silent(small_set, lin_data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        small_set.sensitivity(lin_data.iloc[:80], lin_data.iloc[80:], method="pfi", n_repeats=2)


# ---------------------------------------------------------------------- #
# C69c: multi-column baked PDP is documented                             #
# ---------------------------------------------------------------------- #


def test_C69c_pdp_documents_multicolumn_baked_behaviour():
    from py_sensitivity.engines import pdp

    text = (pdp.__doc__ or "") + (pdp.run.__doc__ or "")
    assert "multi-column" in text
    assert "separate one-column" in text
    assert "not a joint" in text


def test_C69c_multicolumn_binding_reports_the_primary_column_curve():
    rng = np.random.default_rng(6)
    n = 120
    g = rng.choice(["u", "v", "w"], n)
    x = rng.normal(size=n)
    y = x + (g == "v") * 2.0 + (g == "w") * -1.0 + rng.normal(0, 0.1, n)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    rec = recipe("y ~ x + g", df).step_dummy(["g"])
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    res = sensitivity(fit, df, method="pdp", variables=["g"], perturb="baked", grid_resolution=4)
    row = res.scores.iloc[0]
    assert "," in row["baked_feature"]
    assert res.curves["baked_feature"].nunique() == 1
