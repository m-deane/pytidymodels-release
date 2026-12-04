"""Residual statistics and diagnostic data: LOWESS trend score, lag-1 pairs, cross-model
residual correlation and PCA.

Frames are tidy and plot-ready; plotting lives in ``py_visualize``. The rank-based
:func:`py_yardstick.curves.trend_score` and ``ecdf_residuals`` live in ``curves.py``
(``residual_trend_score`` here is the LOWESS variant and does not replace them).
"""

import warnings
from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd

from .directions import register_metric_direction
from .metrics import _valid_mask


def residual_trend_score(
    residuals,
    estimate=None,
    x=None,
    frac: float = 2.0 / 3.0,
    **kwargs,
) -> pd.DataFrame:
    """Share of residual size that a smooth trend explains (0 = no trend, ~1 = pure trend).

    A LOWESS curve (statsmodels, ``frac`` of the data per local fit) is fitted to the
    residuals against ``x`` (default: row position). The score is
    ``sqrt(mean(fit**2)) / sqrt(mean(resid**2))``. Structure-free noise scores near 0;
    residuals that are a smooth function of ``x`` score near 1.

    Args:
        residuals: Residuals, or the truth when ``estimate`` is given
            (residuals are then ``residuals - estimate``).
        estimate: Optional predictions, for ``metric_set`` use.
        x: Optional ordering variable (time, fitted values); default is row position.
        frac: LOWESS bandwidth fraction.

    Returns:
        DataFrame with columns metric, value (``residual_trend_score``).
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    resid = np.asarray(residuals, dtype=float)
    if estimate is not None:
        est = np.asarray(estimate, dtype=float)
        resid = resid - est
    xs = np.arange(len(resid), dtype=float) if x is None else np.asarray(x, dtype=float)
    if len(xs) != len(resid):
        raise ValueError("x must have the same length as residuals.")
    mask = _valid_mask(resid, xs)
    resid, xs = resid[mask], xs[mask]

    value = np.nan
    rms = np.sqrt(np.mean(resid**2)) if len(resid) else 0.0
    if len(resid) < 4 or rms == 0.0:
        warnings.warn(
            "residual_trend_score: needs at least 4 residuals and a non-zero residual size; "
            "returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        fit = lowess(resid, xs, frac=frac, return_sorted=False)
        value = float(np.sqrt(np.mean(fit**2)) / rms)
    return pd.DataFrame({"metric": ["residual_trend_score"], "value": [value]})


def residual_lag1(residuals) -> pd.DataFrame:
    """Lag-1 residual scatter data: each residual against its predecessor.

    A pair is kept only when both neighbours are non-NaN.

    Returns:
        DataFrame with ``t`` (row position of the later residual), ``resid`` and
        ``resid_lag1``.
    """
    r = np.asarray(residuals, dtype=float)
    cur, prev = r[1:], r[:-1]
    keep = ~(np.isnan(cur) | np.isnan(prev))
    return pd.DataFrame(
        {
            "t": np.arange(1, len(r))[keep],
            "resid": cur[keep],
            "resid_lag1": prev[keep],
        }
    )


def _residual_matrix(residuals_by_model: Union[Mapping, pd.DataFrame]) -> pd.DataFrame:
    df = pd.DataFrame(residuals_by_model).astype(float)
    if df.shape[1] < 2:
        raise ValueError("need residuals from at least 2 models.")
    n_all = len(df)
    df = df.dropna()
    if n_all - len(df):
        warnings.warn(
            f"Dropped {n_all - len(df)} of {n_all} rows with missing residuals.",
            RuntimeWarning,
            stacklevel=3,
        )
    if len(df) < 3:
        raise ValueError("need at least 3 rows with residuals for every model.")
    return df


def cross_model_residual_correlation(
    residuals_by_model: Union[Mapping, pd.DataFrame], method: str = "pearson"
) -> pd.DataFrame:
    """Pairwise residual correlation across models, in long form.

    Args:
        residuals_by_model: ``{model_name: residuals}`` (Series align on index, arrays on
            position) or a wide DataFrame with one column per model. Rows with a missing
            residual for any model are dropped.
        method: ``"pearson"`` or ``"spearman"``.

    Returns:
        DataFrame with ``model_a``, ``model_b``, ``correlation`` (full matrix, diagonal included).
    """
    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', got {method!r}")
    df = _residual_matrix(residuals_by_model)
    corr = df.corr(method=method)
    names = list(df.columns)
    return pd.DataFrame(
        [(a, b, float(corr.loc[a, b])) for a in names for b in names],
        columns=["model_a", "model_b", "correlation"],
    )


def cross_model_residual_pca(
    residuals_by_model: Union[Mapping, pd.DataFrame], standardize: bool = True
) -> pd.DataFrame:
    """PCA of the residual matrix (rows = observations, columns = models).

    Highly correlated residuals concentrate variance in PC1, which signals models that
    make the same mistakes. ``standardize=True`` decomposes the correlation matrix,
    ``False`` the covariance matrix.

    Returns:
        One row per component: ``component`` ("PC1"...), ``eigenvalue``,
        ``explained_variance_ratio`` and one loading column per model. Loading signs are
        fixed so each component's largest-magnitude loading is positive.
    """
    df = _residual_matrix(residuals_by_model)
    X = df.to_numpy()
    X = X - X.mean(axis=0)
    if standardize:
        sd = X.std(axis=0, ddof=1)
        if (sd == 0).any():
            raise ValueError("a model has constant residuals; cannot standardise.")
        X = X / sd
    cov = (X.T @ X) / (len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    for k in range(vecs.shape[1]):
        if vecs[np.argmax(np.abs(vecs[:, k])), k] < 0:
            vecs[:, k] = -vecs[:, k]
    out = pd.DataFrame(
        {
            "component": [f"PC{k + 1}" for k in range(len(vals))],
            "eigenvalue": vals,
            "explained_variance_ratio": vals / vals.sum(),
        }
    )
    for j, name in enumerate(df.columns):
        out[str(name)] = vecs[j, :]
    return out


register_metric_direction("residual_trend_score", "minimize")
