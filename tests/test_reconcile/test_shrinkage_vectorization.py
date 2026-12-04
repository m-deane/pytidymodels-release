"""Tests for the vectorized Ledoit-Wolf shrinkage in MinTrace (F-046).

The vectorized shrinkage covariance must be numerically equivalent to the
original O(n^2 * T) Python loop, and mint_shrink reconciliation must still
work end-to-end.
"""

from __future__ import annotations

import numpy as np
import pytest

from py_reconcile.methods import MinTrace


def _reference_shrinkage_cov(residuals: np.ndarray) -> np.ndarray:
    """Original loop-based Ledoit-Wolf shrinkage (reference implementation).

    Mirrors the pre-vectorization code exactly so the optimized version can be
    checked against it with np.allclose.
    """
    n, T = residuals.shape
    if T < 2:
        return np.diag(np.var(residuals, axis=1))

    S_cov = np.cov(residuals)
    if S_cov.ndim == 0:
        S_cov = np.array([[S_cov]])

    target = np.diag(np.diag(S_cov))

    X_centered = residuals - residuals.mean(axis=1, keepdims=True)
    sum_sq = 0.0
    for t in range(T):
        x = X_centered[:, t : t + 1]
        r = x @ x.T
        sum_sq += np.sum((r - S_cov) ** 2)

    gamma = sum_sq / (T**2)
    delta = np.sum((S_cov - target) ** 2)

    if delta == 0:
        return target

    alpha = min(1.0, gamma / delta)
    return alpha * target + (1 - alpha) * S_cov


class TestShrinkageVectorization:
    """The vectorized _shrinkage_cov matches the reference loop."""

    @pytest.mark.parametrize("seed", list(range(25)))
    def test_matches_reference_loop_random(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(2, 8))
        T = int(rng.integers(2, 30))
        residuals = rng.standard_normal((n, T)) * rng.uniform(0.1, 5.0)

        method = MinTrace(variant="mint_shrink")
        vec = method._shrinkage_cov(residuals)
        ref = _reference_shrinkage_cov(residuals)

        assert vec.shape == ref.shape == (n, n)
        assert np.allclose(vec, ref, rtol=1e-10, atol=1e-12)

    def test_small_fixed_matrix(self):
        residuals = np.array(
            [
                [1.0, -2.0, 3.0, 0.5],
                [0.2, 0.4, -0.6, 1.1],
                [-1.0, 2.0, -0.5, 0.3],
            ]
        )
        method = MinTrace(variant="mint_shrink")
        vec = method._shrinkage_cov(residuals)
        ref = _reference_shrinkage_cov(residuals)
        assert np.allclose(vec, ref, rtol=1e-12, atol=1e-14)

    def test_single_period_fallback(self):
        # T < 2 path: returns diagonal of per-row variance (both impls agree).
        residuals = np.array([[1.0], [2.0], [3.0]])
        method = MinTrace(variant="mint_shrink")
        vec = method._shrinkage_cov(residuals)
        ref = _reference_shrinkage_cov(residuals)
        assert np.allclose(vec, ref)

    def test_zero_offdiag_delta_returns_target(self):
        # Perfectly uncorrelated rows -> delta == 0 -> target returned.
        rng = np.random.default_rng(7)
        # Diagonal-ish residuals: each row active in disjoint columns.
        residuals = np.zeros((3, 6))
        residuals[0, :2] = rng.standard_normal(2)
        residuals[1, 2:4] = rng.standard_normal(2)
        residuals[2, 4:] = rng.standard_normal(2)
        method = MinTrace(variant="mint_shrink")
        vec = method._shrinkage_cov(residuals)
        ref = _reference_shrinkage_cov(residuals)
        assert np.allclose(vec, ref)


class TestMintShrinkEndToEnd:
    """mint_shrink reconciliation still works after vectorization."""

    def test_reconcile_runs_and_is_coherent(self):
        # Simple 2-level hierarchy: total = b1 + b2.
        # S maps [b1, b2] bottom series to [total, b1, b2].
        S = np.array(
            [
                [1.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        rng = np.random.default_rng(0)
        # Base forecasts (incoherent on purpose), shape (n_total,).
        base = np.array([10.0, 4.0, 5.0])
        # Residuals for all 3 series over some periods.
        residuals = rng.standard_normal((3, 20))

        method = MinTrace(variant="mint_shrink")
        reconciled = method.reconcile(base, S, residuals=residuals)

        assert reconciled.shape == base.shape
        assert np.all(np.isfinite(reconciled))
        # Coherence: total == sum of bottom series.
        assert np.isclose(reconciled[0], reconciled[1] + reconciled[2])

    def test_reconcile_matrix_forecasts(self):
        S = np.array(
            [
                [1.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        rng = np.random.default_rng(1)
        base = np.array(
            [
                [10.0, 11.0, 9.0],
                [4.0, 5.0, 4.5],
                [5.0, 5.5, 4.0],
            ]
        )  # shape (n_total, n_time)
        residuals = rng.standard_normal((3, 25))

        method = MinTrace(variant="mint_shrink")
        reconciled = method.reconcile(base, S, residuals=residuals)

        assert reconciled.shape == base.shape
        assert np.all(np.isfinite(reconciled))
        assert np.allclose(reconciled[0], reconciled[1] + reconciled[2])
