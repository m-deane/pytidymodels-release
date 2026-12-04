"""Residual statistics: LOWESS trend score, lag-1 pairs, cross-model correlation/PCA.

References: statsmodels lowess, scipy.stats (pearsonr, spearmanr), numpy corrcoef,
sklearn PCA, and hand-computed values. The rank-based trend_score stays in curves.py.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.nonparametric.smoothers_lowess import lowess

from py_yardstick import (
    cross_model_residual_correlation,
    cross_model_residual_pca,
    get_metric_direction,
    residual_lag1,
    residual_trend_score,
)


class TestTrendScore:
    def test_linear_trend_scores_one(self):
        x = np.arange(50, dtype=float)
        r = pd.Series(2.0 + 0.5 * x)
        assert residual_trend_score(r)["value"].iloc[0] == pytest.approx(1.0, abs=1e-9)
        assert residual_trend_score(r)["metric"].iloc[0] == "residual_trend_score"

    def test_matches_statsmodels_lowess(self):
        rng = np.random.default_rng(0)
        r = np.sin(np.linspace(0, 6, 120)) + rng.normal(scale=0.5, size=120)
        fit = lowess(r, np.arange(120.0), frac=2 / 3, return_sorted=False)
        expected = np.sqrt(np.mean(fit**2)) / np.sqrt(np.mean(r**2))
        got = residual_trend_score(pd.Series(r))["value"].iloc[0]
        assert got == pytest.approx(expected)

    def test_noise_scores_below_trend(self):
        rng = np.random.default_rng(1)
        noise = pd.Series(rng.normal(size=300))
        trend = noise + np.linspace(-3, 3, 300)
        assert (
            residual_trend_score(noise)["value"].iloc[0]
            < residual_trend_score(trend)["value"].iloc[0]
        )

    def test_x_ordering_used(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(0, 10, size=100)
        r = pd.Series(0.8 * x + rng.normal(scale=0.1, size=100))
        by_x = residual_trend_score(r, x=x)["value"].iloc[0]
        by_pos = residual_trend_score(r)["value"].iloc[0]
        assert by_x > 0.95 and by_pos < by_x

    def test_truth_estimate_form_and_direction(self):
        t = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        e = pd.Series([0.0] * 8)
        a = residual_trend_score(t, estimate=e)["value"].iloc[0]
        b = residual_trend_score(t - e)["value"].iloc[0]
        assert a == pytest.approx(b)
        assert get_metric_direction("residual_trend_score") == "minimize"

    def test_too_short_is_nan(self):
        with pytest.warns(RuntimeWarning):
            assert np.isnan(residual_trend_score(pd.Series([1.0, 2.0]))["value"].iloc[0])


class TestLag1:
    def test_pairs_hand_computed(self):
        out = residual_lag1(pd.Series([1.0, 2.0, 4.0, 7.0]))
        assert list(out.columns) == ["t", "resid", "resid_lag1"]
        np.testing.assert_allclose(out["resid"], [2, 4, 7])
        np.testing.assert_allclose(out["resid_lag1"], [1, 2, 4])
        np.testing.assert_allclose(out["t"], [1, 2, 3])

    def test_correlation_matches_scipy(self):
        rng = np.random.default_rng(4)
        r = rng.normal(size=80)
        r = np.convolve(r, [1, 0.7], mode="valid")
        out = residual_lag1(pd.Series(r))
        ref = stats.pearsonr(r[1:], r[:-1])[0]
        assert np.corrcoef(out["resid"], out["resid_lag1"])[0, 1] == pytest.approx(ref)

    def test_nan_breaks_pairs(self):
        out = residual_lag1(pd.Series([1.0, np.nan, 3.0, 4.0]))
        np.testing.assert_allclose(out["resid"], [4])
        np.testing.assert_allclose(out["resid_lag1"], [3])


class TestCrossModel:
    def _res(self):
        rng = np.random.default_rng(5)
        base = rng.normal(size=100)
        return {
            "a": pd.Series(base + 0.2 * rng.normal(size=100)),
            "b": pd.Series(base + 0.5 * rng.normal(size=100)),
            "c": pd.Series(rng.normal(size=100)),
        }

    def test_pearson_matches_numpy(self):
        res = self._res()
        out = cross_model_residual_correlation(res)
        assert list(out.columns) == ["model_a", "model_b", "correlation"]
        assert len(out) == 9
        ref = np.corrcoef(np.column_stack([res[k] for k in "abc"]), rowvar=False)
        for i, a in enumerate("abc"):
            for j, b in enumerate("abc"):
                v = out[(out.model_a == a) & (out.model_b == b)]["correlation"].iloc[0]
                assert v == pytest.approx(ref[i, j])

    def test_spearman(self):
        res = self._res()
        out = cross_model_residual_correlation(res, method="spearman")
        v = out[(out.model_a == "a") & (out.model_b == "b")]["correlation"].iloc[0]
        assert v == pytest.approx(stats.spearmanr(res["a"], res["b"])[0])

    def test_rows_align_by_index_and_drop_nan(self):
        a = pd.Series([1.0, 2.0, 3.0, 4.0, 9.0], index=[0, 1, 2, 3, 4])
        b = pd.Series([2.0, 1.0, 4.0, 3.0, np.nan], index=[0, 1, 2, 3, 4])
        out = cross_model_residual_correlation({"a": a, "b": b})
        v = out[(out.model_a == "a") & (out.model_b == "b")]["correlation"].iloc[0]
        assert v == pytest.approx(np.corrcoef(a[:4], b[:4])[0, 1])

    def test_dataframe_input_and_validation(self):
        df = pd.DataFrame(self._res())
        assert len(cross_model_residual_correlation(df)) == 9
        with pytest.raises(ValueError):
            cross_model_residual_correlation({"a": pd.Series([1.0, 2.0, 3.0])})
        with pytest.raises(ValueError):
            cross_model_residual_correlation(self._res(), method="kendall-x")

    def test_pca_matches_sklearn(self):
        res = self._res()
        out = cross_model_residual_pca(res)
        X = np.column_stack([res[k] for k in "abc"])
        Xs = (X - X.mean(0)) / X.std(0, ddof=1)
        ref = PCA().fit(Xs)
        np.testing.assert_allclose(out["explained_variance_ratio"], ref.explained_variance_ratio_)
        np.testing.assert_allclose(out["eigenvalue"], ref.explained_variance_)
        assert list(out["component"]) == ["PC1", "PC2", "PC3"]
        for k, name in enumerate("abc"):
            got = out[name].to_numpy()
            np.testing.assert_allclose(np.abs(got), np.abs(ref.components_[:, k]))

    def test_pca_unstandardised_matches_sklearn(self):
        res = self._res()
        out = cross_model_residual_pca(res, standardize=False)
        X = np.column_stack([res[k] for k in "abc"])
        ref = PCA().fit(X)
        np.testing.assert_allclose(out["explained_variance_ratio"], ref.explained_variance_ratio_)
