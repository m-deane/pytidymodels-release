"""
Reconciliation methods for hierarchical time series.

Implements several approaches to reconcile base forecasts so that
they satisfy the aggregation constraints of the hierarchy:

- BottomUp: Aggregate bottom-level forecasts upward.
- TopDown: Disaggregate top-level forecasts using historical proportions.
- MinTrace: Optimal reconciliation minimizing trace of forecast error
  covariance (Wickramasuriya et al., 2019).
- OptimalCombination: OLS combination reconciliation (equivalent to
  MinTrace with variant="ols").

All methods implement a reconcile() method that takes base forecasts,
the summing matrix S, and optional residuals, and returns the
reconciliation mapping matrix G such that:
    y_tilde = S @ G @ y_hat
"""

from typing import Optional

import numpy as np
from scipy import linalg


def _safe_inv(matrix: np.ndarray) -> np.ndarray:
    """Invert ``matrix``, falling back to the pseudo-inverse when it is
    numerically singular -- not just exactly singular.

    ``scipy.linalg.inv`` (LAPACK LU / ``getrf``+``getri``) raises
    ``LinAlgError`` only when its pivoting detects an EXACTLY singular
    matrix. A matrix that is merely ill-conditioned (e.g. two hierarchy
    series with highly, but not perfectly, correlated residuals) sails
    through that check and returns a "successful" inverse whose entries
    blow up to enormous-but-finite magnitudes (observed up to ~1e32),
    because the smallest singular value is dividing everything without
    ever triggering the pivot-based singularity guard.

    A condition number beyond ``1/eps`` means the matrix is numerically
    singular in double precision -- no digit of an LU-based inverse is
    trustworthy past that point -- so route those cases through the
    SVD-based pseudo-inverse instead, which explicitly truncates
    near-zero singular values rather than dividing by them. This matches
    (and actually delivers) MinTrace's documented intent of falling back
    to the pseudo-inverse for singular matrices, for the near-singular
    regime that a bare ``try/except LinAlgError`` never catches.
    """
    float_dtype = matrix.dtype if np.issubdtype(matrix.dtype, np.floating) else np.float64
    eps = np.finfo(float_dtype).eps
    cond = np.linalg.cond(matrix)
    if np.isfinite(cond) and cond < 1.0 / eps:
        try:
            return linalg.inv(matrix)
        except linalg.LinAlgError:
            pass
    return linalg.pinv(matrix)


class BottomUp:
    """Bottom-up reconciliation: aggregate bottom-level forecasts.

    The simplest approach: keep base forecasts for bottom-level series
    unchanged and aggregate them upward using the summing matrix S.

    The mapping matrix G = [0 | I_m] selects only bottom-level forecasts,
    then S @ G aggregates them.

    Examples:
        >>> method = BottomUp()
        >>> reconciled = method.reconcile(base_forecasts, S)
    """

    name = "bottom_up"

    def reconcile(
        self,
        base_forecasts: np.ndarray,
        S: np.ndarray,
        residuals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reconcile forecasts using bottom-up aggregation.

        Contract (M-F2): ``S`` must be in **bottom-up order**: upper-level rows
        first, bottom-level rows last. Specifically, the last ``n_bottom`` rows
        of ``S`` must form the ``n_bottom x n_bottom`` identity block. This is
        the layout produced by ``HierarchySpec.from_groups`` / ``from_matrix``
        (and validated in ``HierarchySpec.__post_init__``). Passing an S with a
        different ordering will select the wrong rows as "bottom-level" and
        produce silently-incorrect reconciliations.

        Args:
            base_forecasts: Base forecasts for all series, shape (n_total,)
                           or (n_total, n_time).
            S: Summing matrix, shape (n_total, n_bottom). Must satisfy the
               bottom-up ordering contract (see above).
            residuals: Ignored for bottom-up.

        Returns:
            Reconciled forecasts, same shape as base_forecasts.
        """
        n_total, n_bottom = S.shape

        if base_forecasts.ndim == 1:
            y_bottom = base_forecasts[n_total - n_bottom :]
            return S @ y_bottom
        else:
            y_bottom = base_forecasts[n_total - n_bottom :, :]
            return S @ y_bottom


class TopDown:
    """Top-down reconciliation: disaggregate using historical proportions.

    Distributes top-level forecasts to bottom series using proportions
    derived from historical data.

    Two methods for computing proportions:
    - "average_proportions": Average of historical proportions over time.
    - "proportions_of_averages": Proportions of historical averages.

    Args:
        method: Method for computing proportions.
                One of "average_proportions" or "proportions_of_averages".
        proportions: Pre-computed proportions. If None, computed from
                     base_forecasts or residuals.

    Examples:
        >>> method = TopDown(method="average_proportions")
        >>> reconciled = method.reconcile(base_forecasts, S, residuals=hist)
    """

    name = "top_down"

    def __init__(
        self,
        method: str = "average_proportions",
        proportions: Optional[np.ndarray] = None,
    ):
        valid_methods = ("average_proportions", "proportions_of_averages")
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")
        self.method = method
        self.proportions = proportions

    def reconcile(
        self,
        base_forecasts: np.ndarray,
        S: np.ndarray,
        residuals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reconcile forecasts using top-down disaggregation.

        Args:
            base_forecasts: Base forecasts for all series, shape (n_total,)
                           or (n_total, n_time).
            S: Summing matrix, shape (n_total, n_bottom).
            residuals: Historical residuals or actuals for computing
                       proportions, shape (n_total, n_periods).
                       Required if proportions not pre-set.

        Returns:
            Reconciled forecasts, same shape as base_forecasts.
        """
        n_total, n_bottom = S.shape

        # Validate single root node assumption.
        # TopDown disaggregates from the top-level (row 0) forecast.
        # The top row MUST sum all bottom-level series (i.e. be all-ones),
        # otherwise TopDown will produce silently-incorrect results
        # (e.g. all-zero forecasts if the top row is all zeros).
        #
        # M-F3 fix: this check was previously inside `if n_upper > 1`, so
        # degenerate single-root hierarchies (n_upper == 1) skipped it and
        # produced silent numerical issues. Apply the check unconditionally.
        n_upper = n_total - n_bottom
        top_row = S[0, :]
        if not np.allclose(top_row, np.ones(n_bottom)):
            raise ValueError(
                "TopDown reconciliation requires a single root node that "
                "aggregates all bottom-level series, but the first row of S "
                f"does not sum all bottom nodes "
                f"(n_upper={n_upper}, n_bottom={n_bottom}). "
                "Consider using BottomUp or MinTrace for hierarchies with "
                "multiple roots or non-standard top-level aggregation."
            )

        if self.proportions is not None:
            props = self.proportions
        elif residuals is not None:
            props = self._compute_proportions(residuals, n_total, n_bottom)
        else:
            # Fall back to using base forecasts themselves for proportions
            if base_forecasts.ndim == 1:
                bottom = base_forecasts[n_total - n_bottom :]
                total = bottom.sum()
                if total == 0:
                    props = np.ones(n_bottom) / n_bottom
                else:
                    props = bottom / total
            else:
                bottom = base_forecasts[n_total - n_bottom :, :]
                total = bottom.sum(axis=0, keepdims=True)
                total = np.where(total == 0, 1, total)
                props_matrix = bottom / total
                props = props_matrix.mean(axis=1)

        # Ensure proportions sum to 1. This is required for TopDown's core
        # guarantee: the top-level forecast must be exactly reproduced when
        # the disaggregated bottom values are re-aggregated via S (since
        # S @ (props * y_total) == sum(props) * y_total only when
        # sum(props) == 1). When `residuals` holds genuine model residuals
        # (signed forecast errors) rather than raw actuals, the averaged
        # per-period ratios need not sum to a *positive* number the way true
        # actuals would -- so normalize on any nonzero sum, not just a
        # positive one, and only fall back to a uniform split in the exact
        # zero-sum case where normalizing is undefined.
        props_sum = props.sum()
        if props_sum != 0:
            props = props / props_sum
        else:
            props = np.ones(n_bottom) / n_bottom

        if base_forecasts.ndim == 1:
            y_total = base_forecasts[0]
            y_bottom = props * y_total
            return S @ y_bottom
        else:
            y_total = base_forecasts[0:1, :]  # (1, n_time)
            y_bottom = props[:, np.newaxis] * y_total  # (n_bottom, n_time)
            return S @ y_bottom

    def _compute_proportions(
        self,
        residuals: np.ndarray,
        n_total: int,
        n_bottom: int,
    ) -> np.ndarray:
        """Compute disaggregation proportions from historical data.

        Args:
            residuals: Historical values, shape (n_total, n_periods).
            n_total: Total number of series.
            n_bottom: Number of bottom-level series.

        Returns:
            Proportions for each bottom-level series, shape (n_bottom,).
        """
        bottom_hist = residuals[n_total - n_bottom :, :]
        total_hist = residuals[0:1, :]

        if self.method == "average_proportions":
            total_safe = np.where(total_hist == 0, 1, total_hist)
            ratios = bottom_hist / total_safe
            props = ratios.mean(axis=1)
        else:  # proportions_of_averages
            avg_bottom = bottom_hist.mean(axis=1)
            avg_total = total_hist.mean(axis=1)[0]
            if avg_total == 0:
                props = np.ones(n_bottom) / n_bottom
            else:
                props = avg_bottom / avg_total

        return props


class MinTrace:
    """MinT optimal reconciliation (Wickramasuriya et al., 2019).

    Finds the reconciled forecasts that minimize the trace of the
    forecast error covariance matrix, subject to the constraint that
    forecasts are coherent.

    The reconciled forecasts are:
        y_tilde = S @ (S' W^{-1} S)^{-1} @ S' W^{-1} @ y_hat

    where W is the error covariance matrix, approximated differently
    depending on the variant.

    Args:
        variant: Covariance estimation method.
            - "ols": W = I (identity, no scaling).
            - "wls": W = diag(var(residuals)) (diagonal variances).
            - "mint_cov": W = sample covariance of residuals.
            - "mint_shrink": W = shrinkage estimator of covariance.

    Examples:
        >>> method = MinTrace(variant="ols")
        >>> reconciled = method.reconcile(base_forecasts, S)
        >>> method_wls = MinTrace(variant="wls")
        >>> reconciled = method_wls.reconcile(base_forecasts, S, residuals)
    """

    name = "mint"

    def __init__(self, variant: str = "ols"):
        valid_variants = ("ols", "wls", "mint_cov", "mint_shrink")
        if variant not in valid_variants:
            raise ValueError(f"variant must be one of {valid_variants}, got '{variant}'")
        self.variant = variant

    def reconcile(
        self,
        base_forecasts: np.ndarray,
        S: np.ndarray,
        residuals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reconcile forecasts using MinT optimal combination.

        Args:
            base_forecasts: Base forecasts, shape (n_total,) or
                           (n_total, n_time).
            S: Summing matrix, shape (n_total, n_bottom).
            residuals: In-sample residuals, shape (n_total, n_periods).
                       Required for "wls", "mint_cov", "mint_shrink".

        Returns:
            Reconciled forecasts, same shape as base_forecasts.

        Raises:
            ValueError: If residuals required but not provided.
        """
        n_total, n_bottom = S.shape

        W_inv = self._compute_W_inv(n_total, residuals)

        # M = (S' W^{-1} S)^{-1} S' W^{-1}
        # y_tilde = S @ M @ y_hat
        StWinv = S.T @ W_inv  # (n_bottom, n_total)
        StWinvS = StWinv @ S  # (n_bottom, n_bottom)

        StWinvS_inv = _safe_inv(StWinvS)

        M = StWinvS_inv @ StWinv  # (n_bottom, n_total)
        P = S @ M  # (n_total, n_total) projection matrix

        if base_forecasts.ndim == 1:
            return P @ base_forecasts
        else:
            return P @ base_forecasts

    def _compute_W_inv(
        self,
        n_total: int,
        residuals: Optional[np.ndarray],
    ) -> np.ndarray:
        """Compute inverse of covariance matrix W.

        Args:
            n_total: Number of total series.
            residuals: Residual matrix, shape (n_total, n_periods).

        Returns:
            W^{-1} of shape (n_total, n_total).
        """
        if self.variant == "ols":
            return np.eye(n_total)

        if residuals is None:
            raise ValueError(f"Residuals are required for variant='{self.variant}'")

        # MinTrace variance-based variants (wls, mint_cov, mint_shrink) estimate
        # a covariance from residuals and need at least 2 residual observations
        # per series (ddof=1 variance / np.cov are otherwise NaN). 'ols' does not
        # use residuals and is handled above.
        if residuals.ndim != 2 or residuals.shape[1] < 2:
            raise ValueError(
                f"MinTrace variant='{self.variant}' requires at least 2 residual "
                f"observations per series to estimate variances, but got "
                f"{residuals.shape[1] if residuals.ndim == 2 else 1}. "
                "Provide more in-sample residuals or use variant='ols' "
                "(which does not require residuals)."
            )

        if self.variant == "wls":
            variances = np.var(residuals, axis=1, ddof=1)
            variances = np.where(~np.isfinite(variances) | (variances <= 0), 1e-10, variances)
            return np.diag(1.0 / variances)

        elif self.variant == "mint_cov":
            W = np.cov(residuals)
            if W.ndim == 0:
                W = np.array([[W]])
            return _safe_inv(W)

        elif self.variant == "mint_shrink":
            W = self._shrinkage_cov(residuals)
            return _safe_inv(W)

        raise ValueError(f"Unknown variant: {self.variant}")

    def _shrinkage_cov(self, residuals: np.ndarray) -> np.ndarray:
        """Compute Ledoit-Wolf shrinkage covariance estimator.

        Shrinks the sample covariance toward a diagonal target:
            W_shrink = alpha * diag(S) + (1 - alpha) * S

        Uses the Ledoit-Wolf (2004) optimal shrinkage intensity.

        Args:
            residuals: Residual matrix, shape (n_total, n_periods).

        Returns:
            Shrinkage covariance matrix, shape (n_total, n_total).
        """
        n, T = residuals.shape
        if T < 2:
            return np.diag(np.var(residuals, axis=1))

        S_cov = np.cov(residuals)
        if S_cov.ndim == 0:
            S_cov = np.array([[S_cov]])

        target = np.diag(np.diag(S_cov))

        # Ledoit-Wolf shrinkage intensity.
        #
        # The numerator gamma = (1 / T^2) * sum_t || x_t x_t^T - S_cov ||_F^2,
        # where x_t is column t of the centered residuals. Computing this with a
        # Python loop over T is O(n^2 * T) and dominates mint_shrink cost (F-046).
        #
        # Vectorized via the algebraic expansion, for each entry (i, j):
        #   sum_t (X[i,t]*X[j,t] - S[i,j])^2
        #     = sum_t X[i,t]^2 X[j,t]^2
        #       - 2 * S[i,j] * sum_t X[i,t] X[j,t]
        #       + T * S[i,j]^2
        # where
        #   sum_t X[i,t]^2 X[j,t]^2 = (X**2) @ (X**2).T   at [i, j]
        #   sum_t X[i,t]   X[j,t]   =  X     @  X.T        at [i, j]
        # This is numerically equivalent to the original loop (verified by
        # np.allclose in tests) but runs in vectorized numpy.
        X_centered = residuals - residuals.mean(axis=1, keepdims=True)
        X_sq = X_centered**2
        sum_P2 = X_sq @ X_sq.T
        sum_P = X_centered @ X_centered.T
        per_pair = sum_P2 - 2.0 * S_cov * sum_P + T * (S_cov**2)
        sum_sq = float(np.sum(per_pair))

        gamma = sum_sq / (T**2)
        delta = np.sum((S_cov - target) ** 2)

        if delta == 0:
            return target

        alpha = min(1.0, gamma / delta)
        return alpha * target + (1 - alpha) * S_cov


class OptimalCombination:
    """OLS combination reconciliation.

    Equivalent to MinTrace(variant="ols"). Finds the reconciled
    forecasts that are closest (in Euclidean sense) to the base
    forecasts while satisfying the coherence constraint.

    Examples:
        >>> method = OptimalCombination()
        >>> reconciled = method.reconcile(base_forecasts, S)
    """

    name = "optimal_combination"

    def __init__(self):
        self._inner = MinTrace(variant="ols")

    def reconcile(
        self,
        base_forecasts: np.ndarray,
        S: np.ndarray,
        residuals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reconcile forecasts using OLS optimal combination.

        Args:
            base_forecasts: Base forecasts, shape (n_total,) or
                           (n_total, n_time).
            S: Summing matrix, shape (n_total, n_bottom).
            residuals: Ignored (OLS does not use residuals).

        Returns:
            Reconciled forecasts, same shape as base_forecasts.
        """
        return self._inner.reconcile(base_forecasts, S, residuals=None)
