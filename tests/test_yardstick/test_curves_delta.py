"""roc_curve, pr_auc (version-independent trapezoid), directions, gain_curve tie handling."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import auc, precision_recall_curve
from sklearn.metrics import roc_curve as sk_roc_curve

from py_yardstick import get_metric_direction, metric_set, pr_auc, roc_curve
from py_yardstick.curves import auprc, gain_curve, lift_curve, rec_aoc, rroc_aoc


def _binary(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.3, size=n), 0, 1)
    return pd.Series(y), pd.Series(p)


class TestRocCurve:
    def test_matches_sklearn(self):
        y, p = _binary()
        out = roc_curve(y, p)
        fpr, tpr, thr = sk_roc_curve(y, p, drop_intermediate=False)
        assert list(out.columns) == ["threshold", "fpr", "tpr"]
        np.testing.assert_allclose(out["fpr"], fpr)
        np.testing.assert_allclose(out["tpr"], tpr)
        np.testing.assert_allclose(out["threshold"].iloc[1:], thr[1:])
        assert np.isinf(out["threshold"].iloc[0])

    def test_ties_collapse(self):
        y = pd.Series([1, 0, 1, 0, 1, 0])
        p = pd.Series([0.5, 0.5, 0.5, 0.2, 0.2, 0.2])
        out = roc_curve(y, p)
        fpr, tpr, _ = sk_roc_curve(y, p, drop_intermediate=False)
        assert len(out) == 3
        np.testing.assert_allclose(out["fpr"], fpr)
        np.testing.assert_allclose(out["tpr"], tpr)

    def test_positive_class_label(self):
        y, p = _binary()
        out = roc_curve(y.map({0: "a", 1: "b"}), p, positive_class="b")
        np.testing.assert_allclose(out["tpr"], roc_curve(y, p)["tpr"])

    def test_single_class_raises(self):
        with pytest.raises(ValueError):
            roc_curve(pd.Series([1, 1, 1]), pd.Series([0.1, 0.2, 0.3]))
        with pytest.raises(ValueError):
            roc_curve(pd.Series([0, 0, 0]), pd.Series([0.1, 0.2, 0.3]))


class TestPrAuc:
    def test_matches_sklearn_trapezoid(self):
        y, p = _binary()
        prec, rec, _ = precision_recall_curve(y, p)
        got = pr_auc(y, p)
        assert got["metric"].iloc[0] == "pr_auc"
        assert got["value"].iloc[0] == pytest.approx(auc(rec, prec))

    def test_differs_from_step_wise_auprc(self):
        y, p = _binary(seed=3)
        assert pr_auc(y, p)["value"].iloc[0] != pytest.approx(auprc(y, p)["value"].iloc[0])

    def test_no_positives_is_nan(self):
        assert np.isnan(pr_auc([0, 0, 0], [0.1, 0.2, 0.3])["value"].iloc[0])

    def test_metric_set(self):
        y, p = _binary()
        assert metric_set(pr_auc)(y, p)["metric"].tolist() == ["pr_auc"]

    def test_without_numpy_trapezoid(self, monkeypatch):
        monkeypatch.delattr(np, "trapezoid", raising=False)
        monkeypatch.delattr(np, "trapz", raising=False)
        assert not hasattr(np, "trapezoid") and not hasattr(np, "trapz")
        y, p = _binary()
        prec, rec, _ = precision_recall_curve(y, p)
        assert pr_auc(y, p)["value"].iloc[0] == pytest.approx(auc(rec, prec))

    def test_negative_control_np_trapezoid_missing_raises(self, monkeypatch):
        monkeypatch.delattr(np, "trapezoid", raising=False)
        x = np.array([0.0, 1.0, 2.0])
        with pytest.raises(AttributeError):
            float(np.trapezoid(x, x))


class TestDirections:
    @pytest.mark.parametrize(
        "name,direction",
        [
            ("auprc", "maximize"),
            ("pr_auc", "maximize"),
            ("rec_aoc", "minimize"),
            ("rroc_aoc", "minimize"),
            ("residual_trend_score", "minimize"),
        ],
    )
    def test_registered(self, name, direction):
        assert get_metric_direction(name) == direction

    def test_scalar_metrics_run(self):
        rng = np.random.default_rng(1)
        t = rng.normal(size=50)
        e = t + rng.normal(size=50)
        assert rec_aoc(t, e)["metric"].iloc[0] == "rec_aoc"
        assert rroc_aoc(t, e)["metric"].iloc[0] == "rroc_aoc"


class TestGainTies:
    def test_ties_collapse_to_one_point(self):
        g = gain_curve([1, 0, 1, 0], [0.5, 0.5, 0.2, 0.2])
        assert list(g.columns) == ["n", "n_events", "percent_tested", "percent_found"]
        assert g["n"].tolist() == [0, 2, 4]
        assert g["percent_tested"].tolist() == [0, 50, 100]
        assert g["percent_found"].tolist() == [0, 50, 100]

    def test_order_of_tied_rows_does_not_matter(self):
        a = gain_curve([1, 0, 0, 1], [0.5, 0.5, 0.1, 0.9])
        b = gain_curve([0, 1, 0, 1], [0.5, 0.5, 0.1, 0.9])
        pd.testing.assert_frame_equal(a, b)

    def test_distinct_scores_unchanged(self):
        g = gain_curve([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
        assert g["n"].tolist() == [0, 1, 2, 3, 4]
        assert g["percent_found"].tolist() == [0, 50, 50, 100, 100]

    def test_n_bins_edge_inside_tie_snaps_to_group_end(self):
        # 10 rows; scores tie in blocks of 5 -> deciles inside a block snap to 5 or 10
        s = np.r_[np.full(5, 0.9), np.full(5, 0.1)]
        y = np.r_[[1, 0, 1, 0, 0], [0, 1, 0, 0, 0]]
        g = gain_curve(y, s, n_bins=10)
        assert g["n"].tolist() == [0, 5, 10]
        assert g["percent_found"].iloc[-1] == pytest.approx(100.0)
        lc = lift_curve(y, s, n_bins=10)
        assert len(lc) == 2

    def test_regression_ties(self):
        g = gain_curve([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], mode="regression")
        assert g["n"].tolist() == [0, 2, 4]
