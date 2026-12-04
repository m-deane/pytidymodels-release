"""Tests for reconciliation methods."""

import numpy as np
import pandas as pd
import pytest

from py_reconcile.hierarchy import HierarchySpec
from py_reconcile.methods import BottomUp, MinTrace, OptimalCombination, TopDown, _safe_inv


@pytest.fixture
def simple_hierarchy():
    """Simple 2-level hierarchy: Total -> A, B."""
    S = np.array(
        [
            [1, 1],  # Total = A + B
            [1, 0],  # A
            [0, 1],  # B
        ]
    )
    return HierarchySpec.from_matrix(
        S,
        names=["Total", "A", "B"],
        bottom_names=["A", "B"],
        levels=["total", "item"],
        level_map={"total": ["Total"], "item": ["A", "B"]},
    )


@pytest.fixture
def four_series_hierarchy():
    """Hierarchy: Total -> GroupA(S1,S2), GroupB(S3,S4)."""
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "series": ["S1", "S2", "S3", "S4"],
        }
    )
    return HierarchySpec.from_groups(data, levels=["group", "series"])


@pytest.fixture
def incoherent_forecasts():
    """Incoherent forecasts for Total/A/B: total != A+B."""
    return np.array([100.0, 60.0, 50.0])  # 100 != 60+50=110


@pytest.fixture
def residuals_2d():
    """Residual matrix for 3 series over 10 periods."""
    rng = np.random.RandomState(42)
    n_series, n_periods = 3, 20
    bottom = rng.randn(2, n_periods)
    total = bottom.sum(axis=0, keepdims=True)
    return np.vstack([total, bottom])


class TestBottomUp:
    """Tests for BottomUp reconciliation."""

    def test_produces_coherent_forecasts(self, simple_hierarchy, incoherent_forecasts):
        """Bottom-up always produces coherent forecasts."""
        method = BottomUp()
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)

        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_bottom_unchanged(self, simple_hierarchy, incoherent_forecasts):
        """Bottom-level forecasts are unchanged."""
        method = BottomUp()
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)

        # Bottom-level should be unchanged (last n_bottom entries)
        n_bottom = simple_hierarchy.n_bottom
        np.testing.assert_array_almost_equal(
            reconciled[-n_bottom:],
            incoherent_forecasts[-n_bottom:],
        )

    def test_total_equals_sum(self, simple_hierarchy, incoherent_forecasts):
        """Total equals sum of bottom series."""
        method = BottomUp()
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)

        # Total = A + B
        assert reconciled[0] == pytest.approx(reconciled[1] + reconciled[2])

    def test_2d_forecasts(self, simple_hierarchy):
        """Bottom-up works with multi-step forecasts."""
        method = BottomUp()
        base = np.array(
            [
                [100.0, 110.0],  # Total
                [60.0, 65.0],  # A
                [50.0, 55.0],  # B
            ]
        )
        reconciled = method.reconcile(base, simple_hierarchy.S)
        assert reconciled.shape == (3, 2)
        np.testing.assert_array_almost_equal(reconciled[0], reconciled[1] + reconciled[2])

    def test_four_series(self, four_series_hierarchy):
        """Bottom-up with 4 bottom series."""
        method = BottomUp()
        n_total = four_series_hierarchy.n_total
        base = np.arange(n_total, dtype=float) * 10 + 10
        reconciled = method.reconcile(base, four_series_hierarchy.S)
        assert four_series_hierarchy.coherence_check(reconciled) is True


class TestTopDown:
    """Tests for TopDown reconciliation."""

    def test_produces_coherent_forecasts(self, simple_hierarchy, incoherent_forecasts):
        """Top-down always produces coherent forecasts."""
        method = TopDown(method="average_proportions")
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_total_preserved(self, simple_hierarchy, incoherent_forecasts):
        """Top-level forecast is preserved."""
        method = TopDown()
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)
        assert reconciled[0] == pytest.approx(incoherent_forecasts[0])

    def test_with_residuals(self, simple_hierarchy, residuals_2d):
        """Top-down uses residuals for proportions when provided."""
        method = TopDown(method="proportions_of_averages")
        base = np.array([100.0, 40.0, 60.0])
        reconciled = method.reconcile(base, simple_hierarchy.S, residuals=residuals_2d)
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_pre_computed_proportions(self, simple_hierarchy):
        """Top-down with pre-computed proportions."""
        method = TopDown(proportions=np.array([0.6, 0.4]))
        base = np.array([100.0, 50.0, 50.0])
        reconciled = method.reconcile(base, simple_hierarchy.S)

        assert simple_hierarchy.coherence_check(reconciled) is True
        assert reconciled[1] == pytest.approx(60.0)
        assert reconciled[2] == pytest.approx(40.0)

    def test_invalid_method_raises(self):
        """Invalid method name raises ValueError."""
        with pytest.raises(ValueError, match="must be one of"):
            TopDown(method="invalid")

    def test_2d_forecasts(self, simple_hierarchy):
        """Top-down with multi-step forecasts."""
        method = TopDown()
        base = np.array(
            [
                [100.0, 200.0],  # Total
                [60.0, 120.0],  # A
                [50.0, 90.0],  # B
            ]
        )
        reconciled = method.reconcile(base, simple_hierarchy.S)
        assert reconciled.shape == (3, 2)
        # Total preserved
        np.testing.assert_array_almost_equal(reconciled[0], base[0])

    def test_total_preserved_with_negative_sum_proportions(self):
        """Regression test: top-level forecast must be preserved even when
        genuine model residuals (signed forecast errors, not raw actuals)
        yield averaged proportions that sum to <= 0.

        A node's forecast error is not generally the sum of its children's
        forecast errors when each level is modeled independently, so
        per-period bottom-residual/total-residual ratios need not sum to a
        positive number the way true actuals would. Previously the
        normalization guard (`if props_sum > 0`) skipped renormalizing in
        this case, leaving un-normalized (and possibly negative) proportions
        that silently broke TopDown's core top-level-preservation guarantee
        -- while `coherence_check()` still reported True, since the output
        was trivially self-consistent by construction.
        """
        S = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        hier = HierarchySpec.from_matrix(
            S,
            names=["Total", "A", "B", "C"],
            bottom_names=["A", "B", "C"],
            levels=["total", "item"],
            level_map={"total": ["Total"], "item": ["A", "B", "C"]},
        )
        # Genuine model residuals: node A's residual (-5) is not the sum of
        # its own contribution the way an actual would be, so the averaged
        # A/Total, B/Total, C/Total ratios sum to -3 (<= 0).
        residuals = np.array(
            [
                [1.0, 1.0, 1.0],
                [-5.0, -5.0, -5.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        )
        base_forecasts = np.array([100.0, 40.0, 30.0, 30.0])

        method = TopDown(method="average_proportions")
        reconciled = method.reconcile(base_forecasts, hier.S, residuals=residuals)

        assert reconciled[0] == pytest.approx(100.0), (
            "TopDown must preserve the top-level base forecast even when "
            "computed proportions sum to <= 0"
        )
        assert reconciled[1:].sum() == pytest.approx(reconciled[0])
        assert hier.coherence_check(reconciled) is True


class TestMinTrace:
    """Tests for MinTrace reconciliation."""

    def test_ols_produces_coherent(self, simple_hierarchy, incoherent_forecasts):
        """MinTrace OLS produces coherent forecasts."""
        method = MinTrace(variant="ols")
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_wls_produces_coherent(self, simple_hierarchy, incoherent_forecasts, residuals_2d):
        """MinTrace WLS produces coherent forecasts."""
        method = MinTrace(variant="wls")
        reconciled = method.reconcile(
            incoherent_forecasts, simple_hierarchy.S, residuals=residuals_2d
        )
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_mint_cov_produces_coherent(self, simple_hierarchy, incoherent_forecasts, residuals_2d):
        """MinTrace with full covariance produces coherent forecasts."""
        method = MinTrace(variant="mint_cov")
        reconciled = method.reconcile(
            incoherent_forecasts, simple_hierarchy.S, residuals=residuals_2d
        )
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_mint_shrink_produces_coherent(
        self, simple_hierarchy, incoherent_forecasts, residuals_2d
    ):
        """MinTrace with shrinkage covariance produces coherent forecasts."""
        method = MinTrace(variant="mint_shrink")
        reconciled = method.reconcile(
            incoherent_forecasts, simple_hierarchy.S, residuals=residuals_2d
        )
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_wls_requires_residuals(self, simple_hierarchy, incoherent_forecasts):
        """MinTrace WLS raises without residuals."""
        method = MinTrace(variant="wls")
        with pytest.raises(ValueError, match="Residuals are required"):
            method.reconcile(incoherent_forecasts, simple_hierarchy.S)

    def test_invalid_variant_raises(self):
        """Invalid variant raises ValueError."""
        with pytest.raises(ValueError, match="must be one of"):
            MinTrace(variant="invalid")

    def test_2d_forecasts(self, simple_hierarchy):
        """MinTrace works with multi-step forecasts."""
        method = MinTrace(variant="ols")
        base = np.array(
            [
                [100.0, 200.0],
                [60.0, 120.0],
                [50.0, 90.0],
            ]
        )
        reconciled = method.reconcile(base, simple_hierarchy.S)
        assert reconciled.shape == (3, 2)
        # Check coherence for each time step
        for t in range(2):
            assert simple_hierarchy.coherence_check(reconciled[:, t]) is True

    def test_mint_reduces_variance_vs_base(self, four_series_hierarchy):
        """MinT reconciled forecasts have lower total variance than base.

        This is a key property of the MinTrace estimator: the trace of the
        forecast error covariance should be reduced.
        """
        rng = np.random.RandomState(123)
        n_total = four_series_hierarchy.n_total
        n_bottom = four_series_hierarchy.n_bottom
        S = four_series_hierarchy.S

        # Generate true coherent values
        true_bottom = rng.uniform(10, 100, size=n_bottom)
        true_all = S @ true_bottom

        # Add noise to create incoherent base forecasts
        base = true_all + rng.randn(n_total) * 5

        method = MinTrace(variant="ols")
        reconciled = method.reconcile(base, S)

        # Reconciled forecasts should be coherent
        assert four_series_hierarchy.coherence_check(reconciled) is True

        # Check that reconciled is closer to coherent projection
        base_err = np.sum((base - true_all) ** 2)
        recon_err = np.sum((reconciled - true_all) ** 2)
        # MinT should not increase the total squared error for coherent truth
        assert recon_err <= base_err + 1e-6

    def test_mint_cov_near_singular_residuals_stays_bounded(self):
        """Regression test: near-singular (not exactly singular) residual
        covariance must route through the pseudo-inverse, not a garbage
        LU-based inverse.

        scipy.linalg.inv only raises LinAlgError for EXACTLY singular
        matrices as detected by LAPACK pivoting. Two hierarchy series with
        highly (but not perfectly) correlated residuals produce a
        covariance matrix that is ill-conditioned (cond ~1e17 here) without
        tripping that pivot-based check, so `inv` previously "succeeded"
        with entries blowing up to ~1e32 and propagated into reconciled
        forecasts of magnitude ~1e16 -- every entry individually finite,
        so nothing signaled the result was meaningless.
        """
        S = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        hier = HierarchySpec.from_matrix(
            S,
            names=["Total", "AB", "C", "A", "B", "C2"],
            bottom_names=["A", "B", "C2"],
            levels=["total", "mid", "bottom"],
        )
        rng = np.random.RandomState(0)
        base = rng.randn(6, 10)
        residuals = rng.randn(6, 10)
        residuals[1] = residuals[0] + 1e-12 * rng.randn(10)  # near-duplicate row
        residuals[5] = residuals[2].copy()  # exact-duplicate row

        # Sanity-check the fixture actually reproduces the ill-conditioning
        # this test guards against, so it can't silently stop testing anything.
        W = np.cov(residuals)
        assert np.linalg.cond(W) > 1e15

        reconciled = MinTrace(variant="mint_cov").reconcile(base, hier.S, residuals=residuals)

        assert np.all(np.isfinite(reconciled))
        # Reconciled values should stay on the same order of magnitude as
        # the base forecasts (~O(1-10) here), not blow up to ~1e16.
        assert np.abs(reconciled).max() < 1000, (
            f"reconciled forecasts blew up to {np.abs(reconciled).max():.3e}; "
            "near-singular W was not routed through the pseudo-inverse"
        )
        assert hier.coherence_check(reconciled[:, 0]) is True


class TestSafeInv:
    """Tests for the shared MinTrace._safe_inv near-singularity guard."""

    def test_well_conditioned_matches_plain_inverse(self):
        """A well-conditioned matrix should still invert via plain `inv`
        (not silently detoured through `pinv` for every input)."""
        rng = np.random.RandomState(1)
        A = rng.randn(4, 4)
        A = A @ A.T + 4 * np.eye(4)  # well-conditioned SPD matrix

        result = _safe_inv(A)
        expected = np.linalg.inv(A)
        np.testing.assert_allclose(result, expected, rtol=1e-8)

    def test_exactly_singular_falls_back_to_pinv(self):
        """An exactly singular matrix still falls back correctly (pre-existing
        behavior must not regress)."""
        A = np.array([[1.0, 2.0], [2.0, 4.0]])  # rank-1, exactly singular
        result = _safe_inv(A)
        expected = np.linalg.pinv(A)
        np.testing.assert_allclose(result, expected)

    def test_near_singular_falls_back_to_pinv_not_garbage_inverse(self):
        """A near-singular (but technically non-singular) matrix must not
        return the enormous-magnitude LU-based inverse."""
        from scipy import linalg as scipy_linalg

        # cond ~1e20: pivoting never sees an exact zero, so `inv` "succeeds"
        # (no LinAlgError) while blowing the tiny singular value up to 1e20.
        A = np.diag([1e-20, 1.0])
        garbage = scipy_linalg.inv(A)
        assert np.abs(garbage).max() > 1e10

        result = _safe_inv(A)
        assert np.abs(result).max() < 1e10
        np.testing.assert_allclose(result, np.linalg.pinv(A))


class TestOptimalCombination:
    """Tests for OptimalCombination."""

    def test_produces_coherent(self, simple_hierarchy, incoherent_forecasts):
        """OptimalCombination produces coherent forecasts."""
        method = OptimalCombination()
        reconciled = method.reconcile(incoherent_forecasts, simple_hierarchy.S)
        assert simple_hierarchy.coherence_check(reconciled) is True

    def test_equivalent_to_mint_ols(self, simple_hierarchy, incoherent_forecasts):
        """OptimalCombination gives same result as MinTrace OLS."""
        oc = OptimalCombination()
        mint = MinTrace(variant="ols")

        r1 = oc.reconcile(incoherent_forecasts, simple_hierarchy.S)
        r2 = mint.reconcile(incoherent_forecasts, simple_hierarchy.S)

        np.testing.assert_array_almost_equal(r1, r2)


class TestAllMethodsCoherent:
    """Cross-method tests."""

    def test_all_methods_coherent(self, four_series_hierarchy):
        """All methods produce coherent forecasts for 4-series hierarchy."""
        n_total = four_series_hierarchy.n_total
        n_bottom = four_series_hierarchy.n_bottom

        rng = np.random.RandomState(99)
        base = rng.uniform(10, 100, size=n_total)

        # Generate residuals
        residuals = rng.randn(n_total, 30)

        methods = [
            BottomUp(),
            TopDown(method="average_proportions"),
            MinTrace(variant="ols"),
            MinTrace(variant="wls"),
            MinTrace(variant="mint_cov"),
            MinTrace(variant="mint_shrink"),
            OptimalCombination(),
        ]

        for method in methods:
            if hasattr(method, "variant") and method.variant in ("wls", "mint_cov", "mint_shrink"):
                reconciled = method.reconcile(base, four_series_hierarchy.S, residuals=residuals)
            elif isinstance(method, TopDown):
                reconciled = method.reconcile(base, four_series_hierarchy.S, residuals=residuals)
            else:
                reconciled = method.reconcile(base, four_series_hierarchy.S)

            assert four_series_hierarchy.coherence_check(
                reconciled
            ), f"{method.__class__.__name__} failed coherence check"
