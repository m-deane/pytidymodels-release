"""Tests for py_yardstick.curves (REC, RROC, half-normal, PR, gain/lift, trend, ECDF)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from py_yardstick.curves import (
    auprc,
    ecdf_residuals,
    gain_curve,
    halfnormal,
    lift_curve,
    pr_curve,
    rec_aoc,
    rec_curve,
    rroc_aoc,
    rroc_curve,
    trend_score,
)


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=300)
    y = 3.0 + 2.0 * x + rng.normal(size=300)
    return x, y


@pytest.fixture
def clf_data():
    rng = np.random.default_rng(7)
    n = 1000
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(2.0 * x - 1.0)))
    y = rng.binomial(1, p)
    return y, p


class TestREC:
    def test_perfect_model(self):
        y = np.array([1.0, 2.0, 3.5, -1.0])
        d = rec_curve(y, y)
        assert d["tolerance"].iloc[0] == 0.0
        assert d["accuracy"].iloc[0] == 1.0
        assert d.attrs["aoc"] == 0.0
        assert rec_aoc(y, y)["value"].iloc[0] == 0.0

    def test_monotone_and_ends_at_one(self, reg_data):
        x, y = reg_data
        d = rec_curve(y, 3.0 + 2.0 * x)
        assert np.all(np.diff(d["accuracy"]) >= 0)
        assert d["accuracy"].iloc[-1] == 1.0
        assert list(d.columns) == ["tolerance", "accuracy"]

    def test_hand_example(self):
        # errors 0, 1, 1, 3 -> F(0)=.25, F(1)=.75, F(3)=1; AOC=.75*1+.25*2=1.25
        d = rec_curve([0, 0, 0, 0], [0, 1, -1, 3])
        assert d["tolerance"].tolist() == [0, 1, 3]
        assert d["accuracy"].tolist() == [0.25, 0.75, 1.0]
        assert d.attrs["aoc"] == pytest.approx(1.25)

    def test_better_model_lower_aoc(self, reg_data):
        x, y = reg_data
        good = rec_aoc(y, 3.0 + 2.0 * x)["value"].iloc[0]
        bad = rec_aoc(y, np.full_like(y, y.mean()))["value"].iloc[0]
        assert good < bad

    def test_squared_and_bad_error(self):
        d = rec_curve([0, 0], [1, 2], error="squared")
        assert d["tolerance"].tolist() == [0, 1, 4]
        with pytest.raises(ValueError):
            rec_curve([0], [1], error="bogus")

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            rec_curve([1, 2], [1])


class TestRROC:
    def test_hand_example(self):
        # errors e = est - truth = [-1, 0, 1]: points (0,-3), (1,-1), (3,0); area = 2 + 1 = 3
        d = rroc_curve([0, 0, 0], [-1, 0, 1])
        assert d["over"].tolist() == [0, 1, 3]
        assert d["under"].tolist() == [-3, -1, 0]
        assert d.attrs["aoc"] == pytest.approx(3.0)
        assert d.attrs["over"] == 1.0 and d.attrs["under"] == -1.0
        assert rroc_aoc([0, 0, 0], [-1, 0, 1])["value"].iloc[0] == pytest.approx(3.0)

    def test_area_equals_n2_var_over_2(self, reg_data):
        x, y = reg_data
        est = 3.0 + 2.0 * x
        n = y.size
        expected = n**2 * np.var(est - y) / 2
        assert rroc_curve(y, est).attrs["aoc"] == pytest.approx(expected, rel=1e-9)

    def test_perfect_model_zero_area(self):
        assert rroc_curve([1, 2, 3], [1, 2, 3]).attrs["aoc"] == 0.0


class TestHalfNormal:
    def test_envelope_coverage_correct_model(self):
        rng = np.random.default_rng(123)
        r = rng.normal(size=400)
        d = halfnormal(r, n_sim=199, seed=1)
        assert 0.88 <= d.attrs["coverage"] <= 1.0
        assert np.all(d["lower"] <= d["median"]) and np.all(d["median"] <= d["upper"])
        assert np.all(np.diff(d["residual"]) >= 0)
        assert d.attrs["residual_type"] == "standardized"

    def test_heavy_tails_flagged(self):
        rng = np.random.default_rng(5)
        r = rng.standard_t(df=1.5, size=400)
        normal = halfnormal(rng.normal(size=400), n_sim=199, seed=1)
        heavy = halfnormal(r, n_sim=199, seed=1)
        assert heavy.attrs["coverage"] < normal.attrs["coverage"]
        assert heavy.attrs["score"] > normal.attrs["score"]

    def test_seed_reproducible(self):
        r = np.random.default_rng(0).normal(size=50)
        a = halfnormal(r, seed=9)
        b = halfnormal(r, seed=9)
        pd.testing.assert_frame_equal(a, b)

    def test_from_linear_fit_studentized(self):
        from py_parsnip import linear_reg

        rng = np.random.default_rng(3)
        df = pd.DataFrame({"x": rng.normal(size=200)})
        df["y"] = 1 + 2 * df["x"] + rng.normal(size=200)
        fit = linear_reg().fit(df, "y ~ x")
        d = halfnormal(fit, n_sim=199, seed=2)
        assert d.attrs["residual_type"] == "studentized"
        assert len(d) == 200
        assert d.attrs["coverage"] >= 0.85
        # studentized residuals vs hand computation via statsmodels OLS
        import statsmodels.api as sm

        ols = sm.OLS(df["y"], sm.add_constant(df[["x"]])).fit()
        ref = np.sort(np.abs(ols.get_influence().resid_studentized_internal))
        np.testing.assert_allclose(d["residual"].to_numpy(), ref, rtol=1e-6)

    def test_from_workflow_fit_nonlinear(self):
        from py_parsnip import rand_forest
        from py_workflows import workflow

        rng = np.random.default_rng(4)
        df = pd.DataFrame({"x": rng.normal(size=120)})
        df["y"] = np.sin(df["x"]) + rng.normal(scale=0.3, size=120)
        wf = workflow().add_formula("y ~ x").add_model(rand_forest(trees=20).set_mode("regression"))
        d = halfnormal(wf.fit(df), n_sim=50, seed=0)
        assert d.attrs["residual_type"] == "standardized"
        assert len(d) == 120

    def test_bad_args(self):
        with pytest.raises(ValueError):
            halfnormal([1, 2, 3], level=1.5)
        with pytest.raises(ValueError):
            halfnormal([1, 1, 1])


class TestPR:
    def test_matches_sklearn_average_precision(self, clf_data):
        y, p = clf_data
        d = pr_curve(y, p)
        assert d.attrs["auprc"] == pytest.approx(average_precision_score(y, p), abs=1e-12)
        assert auprc(y, p)["value"].iloc[0] == pytest.approx(average_precision_score(y, p))

    def test_ties_match_sklearn(self):
        rng = np.random.default_rng(11)
        y = rng.binomial(1, 0.4, size=200)
        p = np.round(rng.uniform(size=200) * 0.5 + 0.4 * y, 1)  # heavy ties
        assert auprc(y, p)["value"].iloc[0] == pytest.approx(average_precision_score(y, p))

    def test_curve_shape_and_string_labels(self):
        y = np.array(["a", "b", "b", "a", "b"])
        p = np.array([0.1, 0.9, 0.8, 0.3, 0.2])
        d = pr_curve(y, p, positive_class="b")
        assert list(d.columns) == ["threshold", "recall", "precision"]
        assert d["recall"].iloc[0] == 0 and d["recall"].iloc[-1] == 1
        assert d["precision"].iloc[1] == 1.0  # top score is a positive
        exp = average_precision_score((y == "b").astype(int), p)
        assert d.attrs["auprc"] == pytest.approx(exp)

    def test_no_positives(self):
        with pytest.raises(ValueError):
            pr_curve([0, 0, 0], [0.1, 0.2, 0.3])


class TestGainLift:
    def test_top_decile_lift_informative(self, clf_data):
        y, p = clf_data
        lc = lift_curve(y, p, n_bins=10)
        assert lc.attrs["mode"] == "classification"
        assert lc["lift"].iloc[0] >= 1.0
        assert lc["lift"].iloc[-1] == pytest.approx(1.0)  # whole population
        assert len(lc) == 10

    def test_gain_hand_example(self):
        y = [1, 0, 1, 0]
        s = [0.9, 0.8, 0.7, 0.1]
        g = gain_curve(y, s)
        assert g["n"].tolist() == [0, 1, 2, 3, 4]
        assert g["percent_found"].tolist() == [0, 50, 50, 100, 100]
        assert g["percent_tested"].tolist() == [0, 25, 50, 75, 100]
        lc = lift_curve(y, s)
        assert lc["lift"].tolist() == pytest.approx([2.0, 1.0, 4 / 3, 1.0])

    def test_random_scores_lift_near_one(self):
        rng = np.random.default_rng(0)
        y = rng.binomial(1, 0.3, size=20000)
        lc = lift_curve(y, rng.uniform(size=20000), n_bins=10)
        assert lc["lift"].iloc[0] == pytest.approx(1.0, abs=0.15)

    def test_regression_variant(self, reg_data):
        x, y = reg_data
        y = y - y.min() + 1  # positive totals
        g = gain_curve(y, x)
        assert g.attrs["mode"] == "regression"
        assert g["percent_found"].iloc[-1] == pytest.approx(100.0)
        lc = lift_curve(y, x, n_bins=10)
        assert lc["lift"].iloc[0] > 1.0

    def test_regression_nonpositive_total(self):
        with pytest.raises(ValueError):
            gain_curve([-1.0, -2.0, -3.0, 0.5], [1, 2, 3, 4], mode="regression")

    def test_bad_mode(self):
        with pytest.raises(ValueError):
            gain_curve([0, 1], [0.1, 0.9], mode="other")


class TestTrendScore:
    def test_trend_detected(self):
        rng = np.random.default_rng(1)
        r = np.linspace(-1, 1, 200) + rng.normal(scale=0.3, size=200)
        out = trend_score(r)
        assert out["metric"].tolist() == ["trend_score", "trend_score_p"]
        assert out["value"].iloc[0] > 0.7 and out["value"].iloc[1] < 1e-6

    def test_no_trend(self):
        r = np.random.default_rng(2).normal(size=300)
        assert abs(trend_score(r)["value"].iloc[0]) < 0.15

    def test_by_variable_and_metric_style(self):
        rng = np.random.default_rng(3)
        z = rng.uniform(size=100)
        truth = z**2 + rng.normal(scale=0.01, size=100)
        out = trend_score(truth, estimate=np.zeros(100), by=z, method="pearson")
        assert out["value"].iloc[0] > 0.9
        with pytest.raises(ValueError):
            trend_score([1, 2, 3], method="bad")


class TestECDF:
    def test_two_sided(self):
        d = ecdf_residuals([-2.0, -1.0, 0.5, 1.0, 3.0])
        neg = d[d["sign"] == "negative"]
        pos = d[d["sign"] == "positive"]
        assert neg["residual"].tolist() == [-1.0, -2.0]
        assert neg["ecdf"].tolist() == [0.5, 1.0]
        assert pos["residual"].tolist() == [0.5, 1.0, 3.0]
        assert pos["ecdf"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])

    def test_estimate_form(self):
        d = ecdf_residuals([1.0, 2.0], estimate=[2.0, 1.0])
        assert sorted(d["residual"].tolist()) == [-1.0, 1.0]
