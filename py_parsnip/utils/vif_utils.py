"""
Shared VIF (Variance Inflation Factor) calculation utility.

Used by statsmodels_linear_reg and statsmodels_panel engines to avoid
duplicating the VIF computation logic.
"""

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Intercept column names to skip during VIF calculation
_INTERCEPT_NAMES = frozenset({"Intercept", "const", "intercept"})


# R-squared at or above this gives NaN (VIF of 10,000 or more).
_R2_CUTOFF = 0.9999
# Above this condition number of the correlation matrix the closed form and
# the per-column regressions can disagree past 1e-9, so the loop decides.
_MAX_CLOSED_FORM_COND = 1e6


def _vif_closed_form(X_df: pd.DataFrame) -> Optional[Dict[str, float]]:
    """VIFs as ``diag(inv(corr(X)))``, or ``None`` when the loop must decide.

    For a predictor regressed with an intercept on the others, ``1 / (1 - R^2)``
    equals the matching diagonal entry of the inverse correlation matrix, so one
    inverse replaces one regression per column. It is used only where it agrees
    with the regressions to about 1e-11: distinct names, finite numeric data, no
    constant predictor, a well-conditioned correlation matrix, and no R-squared
    within 1e-6 of the NaN cutoff. Anything else returns ``None``.
    """
    cols = list(X_df.columns)
    if len(set(cols)) != len(cols):
        return None
    keep = [c for c in cols if c not in _INTERCEPT_NAMES]
    if not keep:
        return {c: np.nan for c in cols}
    sub = X_df[keep]
    if not all(np.issubdtype(t, np.number) or t == np.bool_ for t in sub.dtypes):
        return None
    try:
        X = sub.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None
    if X.shape[0] < 2 or not np.isfinite(X).all():
        return None
    if (X.std(axis=0) <= 1e-12 * (np.abs(X).max(axis=0) + 1.0)).any():
        return None
    if len(keep) == 1:
        vif = np.array([1.0])
    else:
        R = np.corrcoef(X, rowvar=False)
        if not np.isfinite(R).all() or np.linalg.cond(R) > _MAX_CLOSED_FORM_COND:
            return None
        vif = np.diag(np.linalg.inv(R))
    r2 = 1.0 - 1.0 / vif
    if (np.abs(r2 - _R2_CUTOFF) < 1e-6).any() or (vif < 1.0 - 1e-9).any():
        return None
    position = {c: k for k, c in enumerate(keep)}
    out: Dict[str, float] = {}
    for c in cols:
        if c in _INTERCEPT_NAMES:
            out[c] = np.nan
        else:
            k = position[c]
            out[c] = float(vif[k]) if r2[k] < _R2_CUTOFF else np.nan
    return out


def calculate_vif(X_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate Variance Inflation Factor for each predictor column.

    VIF measures multicollinearity. For each predictor X_i, VIF_i is computed
    as 1 / (1 - R^2_i), where R^2_i is the R-squared from regressing X_i
    on all other predictors. Intercept columns are skipped (returned as NaN).
    Well-conditioned numeric inputs take a closed form (``_vif_closed_form``)
    that gives the same values; the rest run one regression per column.

    Args:
        X_df: DataFrame of predictors (may include an intercept column).

    Returns:
        Dict mapping column name to VIF value. Intercept columns and columns
        where calculation fails are mapped to NaN.
    """
    from sklearn.linear_model import LinearRegression as LR

    vifs: Dict[str, float] = {}
    col_names = list(X_df.columns)

    # Need at least 2 columns for VIF to be meaningful
    if len(col_names) < 2:
        return {col: np.nan for col in col_names}

    fast = _vif_closed_form(X_df)
    if fast is not None:
        return fast

    for i, col_name in enumerate(col_names):
        if col_name in _INTERCEPT_NAMES:
            vifs[col_name] = np.nan
            continue

        try:
            X_i = X_df.iloc[:, i : i + 1]
            X_not_i = X_df.drop(X_df.columns[i], axis=1)

            if X_not_i.shape[1] > 0:
                vif_model = LR()
                vif_model.fit(X_not_i, X_i)
                r_squared_i = vif_model.score(X_not_i, X_i)
                if r_squared_i < _R2_CUTOFF:  # Avoid division by near-zero
                    vifs[col_name] = 1.0 / (1.0 - r_squared_i)
                else:
                    vifs[col_name] = np.nan
            else:
                vifs[col_name] = np.nan
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError) as e:
            warnings.warn(
                f"[vif_utils] VIF calculation failed for '{col_name}': {e}",
                UserWarning,
                stacklevel=2,
            )
            vifs[col_name] = np.nan

    return vifs


def calculate_vif_list(X_df: pd.DataFrame, coef_names: List[str]) -> List[float]:
    """
    Calculate VIF values aligned to a list of coefficient names.

    This is a convenience wrapper that returns a list of VIF values in the same
    order as coef_names, suitable for direct insertion into a coefficients DataFrame.

    Args:
        X_df: DataFrame of predictors.
        coef_names: Ordered list of coefficient names (from model.params.index).

    Returns:
        List of VIF values aligned to coef_names. Returns NaN for any name
        not found in the VIF dict (e.g., intercept, or names not in X_df).
    """
    vif_dict = calculate_vif(X_df)
    return [vif_dict.get(name, np.nan) for name in coef_names]
