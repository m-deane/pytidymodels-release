"""
Influence diagnostics for linear least-squares fits.

Per-observation leverage (hat values), Cook's distance, internally and externally
studentized residuals, DFFITS and an outlier / influential-point flag. These are the
quantities R's ``auditor::model_cooksdistance`` / ``check_residuals`` outlier check and
``stats::influence.measures`` report, and they match statsmodels
``OLSResults.get_influence()`` to floating-point precision.

Everything is computed from a thin QR decomposition of the design matrix with numpy only,
so this module sits at the yardstick layer with no dependency on higher layers. Fitted
objects are read by duck typing (``fit_data``), never imported.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["influence_diagnostics"]

_OLS_ENGINES = "statsmodels linear_reg (OLS) and unpenalised sklearn linear_reg (LinearRegression)"


def _design_from_fit(obj: Any) -> Tuple[pd.DataFrame, pd.Series]:
    """Pull (design matrix incl. intercept, outcome) out of a ModelFit / WorkflowFit."""
    fit = obj
    if not hasattr(fit, "fit_data") and hasattr(getattr(fit, "fit", None), "fit_data"):
        fit = fit.fit  # WorkflowFit -> ModelFit
    fit_data = getattr(fit, "fit_data", None)
    if not isinstance(fit_data, dict):
        raise TypeError(
            "influence_diagnostics expects a ModelFit, a WorkflowFit, or raw (X, y) "
            f"arrays; got {type(obj).__name__}."
        )

    model = fit_data.get("model")
    spec = getattr(fit, "spec", None)
    model_type = getattr(spec, "model_type", "?")
    engine = getattr(spec, "engine", "?")
    unsupported = NotImplementedError(
        f"Influence diagnostics need a linear least-squares fit; got model_type="
        f"'{model_type}', engine='{engine}'. Supported: {_OLS_ENGINES}. Penalised "
        "(Ridge/Lasso/ElasticNet), GLM, tree, time-series and Bayesian engines are not "
        "supported because their hat matrix is not X(X'X)^-1 X'."
    )

    X = fit_data.get("X_train")
    y = fit_data.get("y_train")
    if X is None or y is None:
        raise unsupported

    module = type(getattr(model, "model", model)).__module__
    if model_type == "linear_reg" and type(getattr(model, "model", None)).__name__ == "OLS":
        pass  # statsmodels OLS: X_train already carries the intercept column
    elif (
        model_type == "linear_reg"
        and fit_data.get("model_class") == "LinearRegression"
        and module.startswith("sklearn")
    ):
        X = pd.DataFrame(X).copy()
        if getattr(model, "fit_intercept", True):
            X.insert(0, "Intercept", 1.0)
    else:
        raise unsupported

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = pd.Series(np.asarray(y, dtype=float).ravel(), index=getattr(X, "index", None))
    return pd.DataFrame(X), y


def influence_diagnostics(
    x: Any,
    y: Optional[Any] = None,
    *,
    add_intercept: bool = False,
    leverage_threshold: Optional[float] = None,
    cooks_threshold: Optional[float] = None,
    outlier_threshold: float = 2.0,
    dffits_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Per-observation influence diagnostics for an ordinary least-squares fit.

    Parameters
    ----------
    x : ModelFit, WorkflowFit, or array-like / DataFrame of shape (n, p)
        A fitted model, or the design matrix used as-is (include the constant column
        yourself, or pass ``add_intercept=True``).
    y : array-like of shape (n,), optional
        Outcome. Required for raw arrays, ignored for fitted objects.
    add_intercept : bool, default False
        Prepend a column of ones to raw ``x``. Ignored for fitted objects, whose
        intercept handling is read from the engine.
    leverage_threshold : float, optional
        Default ``2 * p / n`` (Hoaglin & Welsch 1978).
    cooks_threshold : float, optional
        Default ``4 / n`` (Bollen & Jackman 1985). ``1.0`` is the stricter textbook cut.
    outlier_threshold : float, default 2.0
        Flag ``|externally studentized residual| > outlier_threshold`` (use 3 for a
        stricter rule). Externally studentized residuals follow a t distribution with
        ``n - p - 1`` degrees of freedom under the model.
    dffits_threshold : float, optional
        Default ``2 * sqrt(p / n)`` (Belsley, Kuh & Welsch 1980). Reported in the
        ``high_dffits`` column but not part of ``flagged``.

    Returns
    -------
    pandas.DataFrame, one row per observation (index taken from the input), with:
    ``leverage``, ``student_resid_internal``, ``student_resid_external``, ``cooks_d``,
    ``dffits``, plus boolean ``high_leverage``, ``outlier``, ``influential``
    (``cooks_d > cooks_threshold``), ``high_dffits`` and ``flagged`` (any of
    high_leverage, outlier, influential). The thresholds used are in
    ``result.attrs["thresholds"]``; ``n`` and ``p`` in ``result.attrs["n"]`` / ``["p"]``.
    An observation with leverage 1 has a zero residual and undefined studentized
    residuals and Cook's distance (NaN); it is still flagged ``high_leverage``.

    Supported fitted engines
    ------------------------
    ``linear_reg`` with the ``statsmodels`` engine (OLS) and with the ``sklearn`` engine
    when unpenalised (``LinearRegression``). Everything else (Ridge/Lasso/ElasticNet,
    GLM, trees, time-series, Bayesian, ...) raises ``NotImplementedError``. Case weights
    are not supported. For a ``WorkflowFit`` the design is the recipe-processed matrix
    the model was trained on, so rows dropped by the recipe are absent here too.

    Raises
    ------
    NotImplementedError
        Unsupported fitted engine.
    ValueError
        Empty design, NaN/inf, mismatched lengths, missing ``y``, rank-deficient
        (singular) design, or ``n <= p + 1`` (no residual degrees of freedom for the
        externally studentized residual).
    """
    if hasattr(x, "fit_data") or hasattr(getattr(x, "fit", None), "fit_data"):
        X_df, y_s = _design_from_fit(x)
    else:
        if y is None:
            raise ValueError("y is required when x is a raw design matrix.")
        X_df = x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x, dtype=float))
        if X_df.ndim != 2:
            raise ValueError("x must be two-dimensional (n observations, p columns).")
        y_arr = np.asarray(y, dtype=float).ravel()
        if len(y_arr) != X_df.shape[0]:
            raise ValueError(f"x has {X_df.shape[0]} rows but y has {len(y_arr)}; they must match.")
        y_s = pd.Series(y_arr, index=X_df.index)  # positional alignment, as statsmodels
        if add_intercept:
            X_df = X_df.copy()
            X_df.insert(0, "const", 1.0)

    X = X_df.to_numpy(dtype=float)
    yv = y_s.to_numpy(dtype=float)
    n, p = X.shape if X.ndim == 2 else (0, 0)
    if n == 0 or p == 0:
        raise ValueError(f"Design matrix is empty (shape {X.shape}); nothing to diagnose.")
    if not (np.isfinite(X).all() and np.isfinite(yv).all()):
        raise ValueError("X and y must be finite: found NaN or inf.")
    if n <= p + 1:
        raise ValueError(
            f"Need more observations than parameters + 1 (n={n}, p={p}); the externally "
            "studentized residual needs n - p - 1 > 0 residual degrees of freedom."
        )

    Q, R = np.linalg.qr(X, mode="reduced")
    diag = np.abs(np.diag(R))
    tol = max(n, p) * np.finfo(float).eps * (diag.max() if diag.size else 0.0)
    rank = int((diag > tol).sum())
    if rank < p:
        raise ValueError(
            f"Design matrix is rank deficient (rank {rank} < {p} columns): the hat matrix "
            "is not defined for collinear columns. Drop the redundant column(s)."
        )

    h = np.clip((Q**2).sum(axis=1), 0.0, 1.0)
    resid = yv - Q @ (Q.T @ yv)
    df_resid = n - p
    sse = float(resid @ resid)
    s2 = sse / df_resid

    one_minus_h = 1.0 - h
    singular_h = one_minus_h <= 1e-12
    safe = np.where(singular_h, np.nan, one_minus_h)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_int = resid / np.sqrt(s2 * safe)
        s2_i = (sse - resid**2 / safe) / (df_resid - 1)
        r_ext = resid / np.sqrt(s2_i * safe)
        cooks = r_int**2 * h / (p * safe)
        dffits = r_ext * np.sqrt(h / safe)
    if s2 == 0.0:  # exact fit: residual-based quantities are 0/0
        r_int[:] = np.nan
        r_ext[:] = np.nan
        cooks[:] = np.nan
        dffits[:] = np.nan

    lev_thr = 2.0 * p / n if leverage_threshold is None else float(leverage_threshold)
    cook_thr = 4.0 / n if cooks_threshold is None else float(cooks_threshold)
    dff_thr = 2.0 * np.sqrt(p / n) if dffits_threshold is None else float(dffits_threshold)

    out = pd.DataFrame(
        {
            "leverage": h,
            "student_resid_internal": r_int,
            "student_resid_external": r_ext,
            "cooks_d": cooks,
            "dffits": dffits,
        },
        index=X_df.index,
    )
    out["high_leverage"] = out["leverage"] > lev_thr
    out["outlier"] = out["student_resid_external"].abs() > outlier_threshold
    out["influential"] = out["cooks_d"] > cook_thr
    out["high_dffits"] = out["dffits"].abs() > dff_thr
    out["flagged"] = out["high_leverage"] | out["outlier"] | out["influential"]
    out.attrs["thresholds"] = {
        "leverage": lev_thr,
        "cooks_d": cook_thr,
        "outlier": float(outlier_threshold),
        "dffits": dff_thr,
    }
    out.attrs["n"] = n
    out.attrs["p"] = p
    return out
