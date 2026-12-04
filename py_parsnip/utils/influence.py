"""Per-observation influence diagnostics for linear models.

Adds three observation-level columns to the ``outputs`` frame returned by
``extract_outputs()`` (train rows only; test rows are NaN):

- ``leverage``      -- diagonal of the hat matrix ``H = X (X'X)^- X'``
- ``cooks_d``       -- Cook's distance
- ``student_resid`` -- externally studentized (deleted) residual

These mirror R's ``hatvalues()`` / ``cooks.distance()`` / ``rstudent()``
(``influence.measures``). For OLS they equal statsmodels ``OLSInfluence``;
for GLMs the leverage and Cook's distance come from statsmodels
``GLMInfluence`` and the studentized residual follows R's ``rstudent.glm``
(Williams, 1987).

``influence_outliers()`` flags rows by Cook's distance, studentized residual
and (optionally) leverage thresholds.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

INFLUENCE_COLUMNS = ["leverage", "cooks_d", "student_resid"]

ThresholdLike = Union[float, int, str, None]


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------


def hat_values_from_design(X: Any, add_intercept: bool = True) -> np.ndarray:
    """Diagonal of the hat matrix ``X (X'X)^+ X'`` for a design matrix.

    Computed from a thin SVD of the design, keeping singular directions above
    the numerical-rank tolerance, so rank-deficient designs (duplicated or
    collinear columns) are handled like a pseudo-inverse projection.

    Args:
        X: (n, k) design matrix WITHOUT an intercept column when
            ``add_intercept=True``.
        add_intercept: Prepend a column of ones (the model has an intercept
            that is not represented in ``X``).

    Returns:
        Array of length n with leverages; ``sum(h)`` equals the design rank.
    """
    A = np.asarray(X, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    if add_intercept:
        A = np.column_stack([np.ones(A.shape[0]), A])
    if A.shape[1] == 0:
        return np.zeros(A.shape[0])
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros(A.shape[0])
    tol = s[0] * max(A.shape) * np.finfo(float).eps
    rank = int(np.sum(s > tol))
    U_r = U[:, :rank]
    return np.asarray(np.einsum("ij,ij->i", U_r, U_r))


def ols_influence(
    leverage: np.ndarray, residuals: np.ndarray, rank: Optional[float] = None
) -> Dict[str, np.ndarray]:
    """Cook's distance and externally studentized residuals for a linear smoother.

    For OLS ``p`` is the number of estimated coefficients. For a linear
    smoother ``y_hat = H y`` (ridge, lasso on its active set, elastic net) pass
    the effective degrees of freedom ``p = trace(H)``, which need not be an
    integer. Uses the closed-form leave-one-out identities (no refitting):

    - ``s^2 = SSE / (n - p)``
    - ``s_(i)^2 = (SSE - e_i^2 / (1 - h_i)) / (n - p - 1)``
    - ``t_i = e_i / (s_(i) sqrt(1 - h_i))``
    - ``D_i = e_i^2 h_i / (p s^2 (1 - h_i)^2)``

    Args:
        leverage: hat values ``h_i``.
        residuals: raw residuals ``e_i`` of the fit.
        rank: number of estimated coefficients ``p``, or the effective
            degrees of freedom ``trace(H)`` of a penalised smoother (a float).
            Defaults to ``round(sum(h))`` (the trace of the hat matrix).
    """
    h = np.asarray(leverage, dtype=float)
    e = np.asarray(residuals, dtype=float)
    n = e.shape[0]
    p = float(round(h.sum())) if rank is None else float(rank)
    nan = np.full(n, np.nan)
    if n - p - 1 <= 0 or p <= 0:
        return {"leverage": h, "cooks_d": nan.copy(), "student_resid": nan.copy()}

    sse = float(np.sum(e**2))
    s2 = sse / (n - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        one_minus_h = 1.0 - h
        s2_i = (sse - e**2 / one_minus_h) / (n - p - 1)
        student = e / np.sqrt(s2_i * one_minus_h)
        cooks = (e**2 / (p * s2)) * h / one_minus_h**2
    student = np.where(np.isfinite(student), student, np.nan)
    cooks = np.where(np.isfinite(cooks), cooks, np.nan)
    return {"leverage": h, "cooks_d": cooks, "student_resid": student}


def penalized_hat_values(
    X: Any,
    model_class: str,
    alpha: float,
    l1_ratio: float = 0.0,
    coef: Optional[np.ndarray] = None,
    fit_intercept: bool = True,
) -> np.ndarray:
    """Diagonal of the smoother matrix of a fitted sklearn penalised linear model.

    With ``fit_intercept`` the intercept is unpenalised, so the columns of
    ``X`` are centred and ``h_ii = 1/n + diag(S_c)`` where ``S_c`` is the
    smoother of the centred design. Objectives (sklearn):

    - ``Ridge``: ``||y - Xw||^2 + alpha ||w||^2`` so
      ``S = Xc (Xc'Xc + alpha I)^-1 Xc'``.
    - ``Lasso``: ``(1/2n)||y - Xw||^2 + alpha ||w||_1``; the fit is the
      projection onto the active set ``A`` (nonzero coefficients), so
      ``S = Xc_A (Xc_A'Xc_A)^+ Xc_A'`` and ``df = |A|`` (Zou, Hastie &
      Tibshirani, 2007).
    - ``ElasticNet``: ``(1/2n)||y - Xw||^2 + alpha l1_ratio ||w||_1
      + 0.5 alpha (1 - l1_ratio) ||w||^2``; multiplying by ``2n`` gives a
      ridge term ``n alpha (1 - l1_ratio)`` on the active set, so
      ``S = Xc_A (Xc_A'Xc_A + n alpha (1 - l1_ratio) I)^-1 Xc_A'``.

    ``sum(h)`` is the effective degrees of freedom ``trace(H)`` (including 1
    for the intercept).

    Raises:
        ValueError: for a model class whose smoother is not expressed here.
    """
    A = np.asarray(X, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    n = A.shape[0]
    Xc = A - A.mean(axis=0) if fit_intercept else A
    base = np.full(n, 1.0 / n) if fit_intercept else np.zeros(n)

    if model_class == "Ridge":
        lam = float(alpha)
        cols: np.ndarray = np.arange(A.shape[1])
    elif model_class in ("Lasso", "ElasticNet"):
        if coef is None:
            raise ValueError(f"{model_class} smoother needs the fitted coefficients")
        cols = np.flatnonzero(np.ravel(np.asarray(coef, dtype=float)) != 0.0)
        ratio = 1.0 if model_class == "Lasso" else float(l1_ratio)
        lam = n * float(alpha) * (1.0 - ratio)
    else:
        raise ValueError(f"no penalised smoother for model class {model_class!r}")

    if cols.size == 0:
        return base
    Z = Xc[:, cols]
    if lam > 0:
        # Thin SVD Z = U diag(d) V': diag(S) = sum_k U_ik^2 d_k^2 / (d_k^2 + lam).
        # Costs O(n min(n, p)^2) and never forms a p x p (or n x n) matrix, so a
        # few-row, very-wide design cannot force an O(p^3) solve.
        U, d, _ = np.linalg.svd(Z, full_matrices=False)
        d2 = d**2
        shrink = d2 / (d2 + lam)
        diag = np.einsum("ik,ik,k->i", U, U, shrink)
    else:
        # Projection onto the active set: rank-revealing thin SVD.
        diag = hat_values_from_design(Z, add_intercept=False)
    return np.asarray(base + diag)


def statsmodels_ols_influence(results: Any) -> Dict[str, np.ndarray]:
    """Influence columns from a statsmodels regression results object."""
    infl = results.get_influence()
    return {
        "leverage": np.asarray(infl.hat_matrix_diag, dtype=float),
        "cooks_d": np.asarray(infl.cooks_distance[0], dtype=float),
        "student_resid": np.asarray(infl.resid_studentized_external, dtype=float),
    }


def statsmodels_glm_influence(results: Any) -> Dict[str, np.ndarray]:
    """Influence columns from a statsmodels GLM results object.

    Leverage and Cook's distance come from ``GLMInfluence``. statsmodels has
    no externally studentized residual for GLMs, so ``student_resid`` follows
    R's ``rstudent.glm``::

        r_i = sign(d_i) sqrt(d_i^2 + h_i p_i^2 / (1 - h_i))

    (``d`` deviance, ``p`` Pearson residuals), divided by the leave-one-out
    deviance-based sigma for families with an estimated dispersion (i.e. not
    binomial/poisson). For a gaussian/identity GLM this equals the OLS
    externally studentized residual.
    """
    import statsmodels.api as sm

    infl = results.get_influence()
    h = np.asarray(infl.hat_matrix_diag, dtype=float)
    cooks = np.asarray(infl.cooks_distance[0], dtype=float)
    dev = np.asarray(results.resid_deviance, dtype=float)
    pear = np.asarray(results.resid_pearson, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sign(dev) * np.sqrt(dev**2 + h * pear**2 / (1.0 - h))
        fixed_scale = isinstance(results.model.family, (sm.families.Binomial, sm.families.Poisson))
        if not fixed_scale:
            n = dev.shape[0]
            p = int(round(n - float(results.df_resid)))
            denom = n - p - 1
            if denom > 0:
                sigma_i = np.sqrt((np.sum(dev**2) - dev**2 / (1.0 - h)) / denom)
                r = r / sigma_i
            else:
                r = np.full(n, np.nan)
    r = np.where(np.isfinite(r), r, np.nan)
    return {"leverage": h, "cooks_d": cooks, "student_resid": r}


def append_influence_columns(
    outputs: pd.DataFrame, influence: Optional[Dict[str, np.ndarray]]
) -> pd.DataFrame:
    """Append the three influence columns to an ``outputs`` frame in place.

    Train rows (``split == "train"``, in order) receive the values; every
    other row is NaN. If ``influence`` is None or its length does not match
    the number of train rows, all values are NaN (columns are still added so
    the schema is stable).
    """
    if outputs is None or outputs.empty or "split" not in outputs.columns:
        return outputs
    train_mask = (outputs["split"] == "train").to_numpy()
    n_train = int(train_mask.sum())
    for col in INFLUENCE_COLUMNS:
        values = np.full(len(outputs), np.nan)
        if influence is not None:
            arr = np.asarray(influence.get(col), dtype=float)
            if arr.ndim == 1 and arr.shape[0] == n_train:
                values[train_mask] = arr
        outputs[col] = values
    return outputs


def safe_influence(compute, *args, **kwargs) -> Optional[Dict[str, np.ndarray]]:
    """Run an influence computation, returning None (with a warning) on failure."""
    try:
        result: Optional[Dict[str, np.ndarray]] = compute(*args, **kwargs)
        return result
    except Exception as exc:  # numerical failure must not break extract_outputs
        warnings.warn(
            f"Influence diagnostics could not be computed ({type(exc).__name__}: {exc}); "
            "leverage/cooks_d/student_resid set to NaN.",
            UserWarning,
            stacklevel=3,
        )
        return None


# ---------------------------------------------------------------------------
# Public flagging helper
# ---------------------------------------------------------------------------


def _resolve_outputs(fit_or_outputs: Any) -> pd.DataFrame:
    if isinstance(fit_or_outputs, pd.DataFrame):
        outputs = fit_or_outputs
    elif hasattr(fit_or_outputs, "extract_outputs"):
        outputs = fit_or_outputs.extract_outputs()[0]
    else:
        raise TypeError(
            "fit_or_outputs must be a fitted model/workflow (with extract_outputs()) "
            f"or an outputs DataFrame, got {type(fit_or_outputs).__name__}"
        )
    missing = [c for c in INFLUENCE_COLUMNS if c not in outputs.columns]
    if missing:
        raise ValueError(
            f"{_describe_source(fit_or_outputs)} has no influence columns {missing} "
            "(expected leverage, cooks_d, student_resid). Influence diagnostics are "
            "produced only by statsmodels-backed fits: linear_reg (statsmodels or sklearn "
            "engine), glm (statsmodels engine) and poisson_reg (statsmodels engine). "
            'For a logistic model fit glm(family="binomial") instead of logistic_reg '
            "(sklearn engine)."
        )
    return outputs


def _describe_source(obj: Any) -> str:
    """Name the model type and engine of a fit for error messages."""
    if isinstance(obj, pd.DataFrame):
        return "outputs frame"
    spec = getattr(obj, "spec", None)
    if spec is None:
        inner = getattr(obj, "fit", None)
        spec = getattr(inner, "spec", None)
    model_type = getattr(spec, "model_type", None)
    engine = getattr(spec, "engine", None)
    if model_type:
        return f"{model_type} fit (engine '{engine}')"
    return type(obj).__name__


_K_OVER_N = re.compile(r"^\s*(\d+(?:\.\d+)?)?\s*(p)?\s*/\s*n\s*$", re.IGNORECASE)


def _threshold(value: ThresholdLike, n: int, p: float, name: str) -> float:
    """Resolve a numeric or ``"k/n"`` / ``"kp/n"`` threshold."""
    if value is None:
        return np.inf
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        m = _K_OVER_N.match(value)
        if m:
            k = float(m.group(1)) if m.group(1) else 1.0
            if m.group(2):
                k *= p
            return k / n if n > 0 else np.inf
    raise ValueError(f"{name} must be a number or a string like '4/n' or '2p/n', got {value!r}")


def influence_outliers(
    fit_or_outputs: Any,
    cooks_threshold: ThresholdLike = "4/n",
    resid_threshold: Optional[float] = 3.0,
    leverage_threshold: ThresholdLike = None,
) -> pd.DataFrame:
    """Return training rows flagged as influential / outlying.

    A row is flagged when ANY active rule fires:

    - ``cooks_d > cooks_threshold`` (default ``"4/n"``)
    - ``|student_resid| > resid_threshold`` (default ``3.0``)
    - ``leverage > leverage_threshold`` (default off; e.g. ``"2p/n"``)

    String thresholds of the form ``"k/n"`` or ``"kp/n"`` are evaluated with
    ``n`` = number of train rows and ``p`` = trace of the hat matrix (the
    number of estimated coefficients). With a ``group`` column holding more
    than one value (nested fits) thresholds are evaluated per group. Pass
    ``None`` to disable a rule.

    Args:
        fit_or_outputs: ModelFit / WorkflowFit / NestedWorkflowFit, or the
            ``outputs`` frame from ``extract_outputs()``.

    Returns:
        Subset of the train rows (original index preserved) with boolean
        ``flag_cooks``, ``flag_resid``, ``flag_leverage`` columns appended,
        sorted by descending Cook's distance.
    """
    outputs = _resolve_outputs(fit_or_outputs)
    if "split" in outputs.columns:
        train = outputs[outputs["split"] == "train"].copy()
    else:
        train = outputs.copy()
    train = train[train["leverage"].notna()]

    if "group" in train.columns and train["group"].nunique() > 1:
        groups = [g for _, g in train.groupby("group", sort=False)]
    else:
        groups = [train]

    pieces = []
    for g in groups:
        n = len(g)
        p = float(g["leverage"].sum())
        c_thr = _threshold(cooks_threshold, n, p, "cooks_threshold")
        l_thr = _threshold(leverage_threshold, n, p, "leverage_threshold")
        r_thr = np.inf if resid_threshold is None else float(resid_threshold)
        g = g.copy()
        g["flag_cooks"] = (g["cooks_d"] > c_thr).to_numpy()
        g["flag_resid"] = (g["student_resid"].abs() > r_thr).to_numpy()
        g["flag_leverage"] = (g["leverage"] > l_thr).to_numpy()
        pieces.append(g)

    result = (
        pd.concat(pieces)
        if pieces
        else train.assign(flag_cooks=False, flag_resid=False, flag_leverage=False)
    )
    for col in ("flag_cooks", "flag_resid", "flag_leverage"):
        result[col] = result[col].astype(bool)
    mask = result["flag_cooks"] | result["flag_resid"] | result["flag_leverage"]
    return result[mask].sort_values("cooks_d", ascending=False, kind="mergesort")


__all__ = [
    "INFLUENCE_COLUMNS",
    "hat_values_from_design",
    "ols_influence",
    "penalized_hat_values",
    "statsmodels_ols_influence",
    "statsmodels_glm_influence",
    "append_influence_columns",
    "influence_outliers",
]
