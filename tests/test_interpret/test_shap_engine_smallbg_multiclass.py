"""
Tests for two SHAP engine robustness fixes:

- F-026: kmeans background must not crash when the requested number of clusters
  exceeds the number of available training rows (small training sets).
- F-091: multi-class SHAP output (list-of-arrays or a 3D ndarray) must not be
  silently reduced to class 0, and the newer 3D ndarray shape must be handled
  without an indexing/shape error.

Mirrors fixtures/imports in tests/test_interpret/test_shap_engine.py.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, rand_forest
from py_interpret import ShapEngine


# ---------------------------------------------------------------------------
# Fixtures (mirror the style of test_shap_engine.py)
# ---------------------------------------------------------------------------
@pytest.fixture
def tiny_regression_data():
    """Very small regression dataset (fewer rows than the default kmeans size).

    The default ``background_size`` for the kernel explainer is 100, so a
    20-row training set exercises the n_clusters > n_rows clamp in F-026.
    """
    np.random.seed(42)
    n = 20
    X1 = np.random.randn(n)
    X2 = np.random.randn(n)
    X3 = np.random.randn(n)
    y = 2 * X1 + 3 * X2 - 1.5 * X3 + np.random.randn(n) * 0.1
    return pd.DataFrame({"y": y, "X1": X1, "X2": X2, "X3": X3})


class _FakeExplainer:
    """Minimal stand-in for a SHAP explainer exposing ``expected_value``."""

    def __init__(self, expected_value):
        self.expected_value = expected_value


# ---------------------------------------------------------------------------
# F-026: kmeans background on a tiny training set
# ---------------------------------------------------------------------------
class TestKmeansBackgroundSmallData:
    """kmeans background must clamp n_clusters and not raise on small data."""

    def test_kmeans_background_smaller_than_clusters_does_not_raise(self, tiny_regression_data):
        """20-row training set with default background_size=100 must not raise.

        Previously sklearn KMeans raised a raw ValueError
        ("n_samples=20 should be >= n_clusters=100").
        """
        spec = linear_reg()
        fit = spec.fit(tiny_regression_data, "y ~ X1 + X2 + X3")

        with warnings.catch_warnings():
            # Expect a clamp warning, but it must not raise.
            warnings.simplefilter("always")
            bg = ShapEngine._get_background_data(
                fit, "kmeans", background_size=100, background_data=None
            )

        # Background returned, clamped to at most the number of training rows.
        assert bg is not None
        assert len(bg) <= len(tiny_regression_data)
        # Same feature columns as the training predictors (no Intercept).
        assert "X1" in bg.columns and "X2" in bg.columns and "X3" in bg.columns

    def test_kmeans_background_emits_clamp_warning(self, tiny_regression_data):
        """A clear warning is emitted when clamping n_clusters."""
        spec = linear_reg()
        fit = spec.fit(tiny_regression_data, "y ~ X1 + X2 + X3")

        with pytest.warns(UserWarning, match="clamping to"):
            ShapEngine._get_background_data(
                fit, "kmeans", background_size=100, background_data=None
            )

    def test_kmeans_background_full_kernel_explain_small_data(self, tiny_regression_data):
        """End-to-end: kernel SHAP with kmeans background on tiny data works."""
        pytest.importorskip("shap")
        train = tiny_regression_data.iloc[:15]
        test = tiny_regression_data.iloc[15:]

        spec = rand_forest(trees=5).set_mode("regression")
        fit = spec.fit(train, "y ~ X1 + X2 + X3")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_df = ShapEngine.explain(
                fit,
                test,
                method="kernel",
                background="kmeans",
                background_size=100,
                check_additivity=False,
            )

        assert shap_df is not None
        assert len(shap_df) > 0
        assert "shap_value" in shap_df.columns

    def test_kmeans_background_no_clamp_when_enough_rows(self):
        """When n_rows >= n_clusters, behaviour is unchanged (no warning)."""
        np.random.seed(0)
        n = 60
        df = pd.DataFrame(
            {
                "y": np.random.randn(n),
                "X1": np.random.randn(n),
                "X2": np.random.randn(n),
            }
        )
        spec = linear_reg()
        fit = spec.fit(df, "y ~ X1 + X2")

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # turn warnings into errors
            bg = ShapEngine._get_background_data(
                fit, "kmeans", background_size=10, background_data=None
            )
        # No clamp warning was raised, and we got exactly 10 cluster centers.
        assert len(bg) == 10


# ---------------------------------------------------------------------------
# F-091: multi-class / 3D SHAP-shape safety
# ---------------------------------------------------------------------------
class TestMultiClassShapReduction:
    """_reduce_multiclass_shap must handle 2D, list and 3D shapes safely."""

    def test_2d_regression_passthrough(self):
        """2D SHAP values (regression/binary) are returned unchanged."""
        sv = np.array([[1.0, -2.0, 0.5], [0.1, 0.2, -0.3]])
        expl = _FakeExplainer(expected_value=0.7)
        out, base, kind = ShapEngine._reduce_multiclass_shap(sv, expl)
        assert out.shape == (2, 3)
        np.testing.assert_array_equal(out, sv)
        assert base == 0.7
        assert kind == "raw"

    def test_list_single_class_passthrough(self):
        """A single-class list is used directly (binary TreeExplainer style)."""
        sv = [np.array([[1.0, -1.0], [0.5, 0.5]])]
        expl = _FakeExplainer(expected_value=[0.3])
        out, base, kind = ShapEngine._reduce_multiclass_shap(sv, expl)
        assert out.shape == (2, 2)
        np.testing.assert_array_equal(out, sv[0])
        assert base == 0.3
        assert kind == "raw"

    def test_list_multiclass_aggregates_not_class0(self):
        """Multi-class list aggregates as mean(|shap|) -- not silently class 0."""
        class0 = np.array([[1.0, 0.0], [0.0, 0.0]])
        class1 = np.array([[0.0, 3.0], [0.0, 0.0]])
        class2 = np.array([[0.0, 0.0], [5.0, 0.0]])
        expl = _FakeExplainer(expected_value=[0.1, 0.2, 0.3])

        with pytest.warns(UserWarning, match="Multi-class"):
            out, base, kind = ShapEngine._reduce_multiclass_shap([class0, class1, class2], expl)

        assert out.shape == (2, 2)
        # mean(|shap|) across 3 classes:
        # obs0 feat0 = mean(|1|,|0|,|0|) = 1/3 ; obs0 feat1 = mean(0,3,0) = 1.0
        expected = np.array([[1.0 / 3.0, 1.0], [5.0 / 3.0, 0.0]])
        np.testing.assert_allclose(out, expected)
        # NOT silently equal to class 0 only.
        assert not np.allclose(out, class0)
        # Base value averaged across classes.
        assert base == pytest.approx(0.2)
        assert kind == "abs_importance"

    def test_3d_ndarray_multiclass_handled(self):
        """Newer SHAP 3D ndarray (n_obs, n_features, n_classes) is handled."""
        # shape (2 obs, 2 features, 3 classes)
        arr = np.zeros((2, 2, 3))
        arr[0, 0, 0] = 1.0  # obs0 feat0 class0
        arr[0, 1, 1] = 3.0  # obs0 feat1 class1
        arr[1, 0, 2] = 5.0  # obs1 feat0 class2
        expl = _FakeExplainer(expected_value=np.array([0.1, 0.2, 0.3]))

        with pytest.warns(UserWarning, match="Multi-class"):
            out, base, kind = ShapEngine._reduce_multiclass_shap(arr, expl)

        # Must reduce cleanly to 2D without an indexing error.
        assert out.shape == (2, 2)
        expected = np.mean(np.abs(arr), axis=-1)
        np.testing.assert_allclose(out, expected)
        assert base == pytest.approx(0.2)
        assert kind == "abs_importance"

    def test_3d_ndarray_single_class_squeezed(self):
        """A 3D array with a single class is squeezed to 2D (no aggregation)."""
        arr = np.arange(6, dtype=float).reshape(2, 3, 1)
        expl = _FakeExplainer(expected_value=0.0)
        # Single class -> no multi-class warning expected.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, base, kind = ShapEngine._reduce_multiclass_shap(arr, expl)
        assert out.shape == (2, 3)
        np.testing.assert_array_equal(out, arr[:, :, 0])
        assert base == 0.0
        assert kind == "raw"
