"""
Curve-based model evaluation (auditor-style).

Tidy curve data for regression and classification diagnostics:

* :func:`rec_curve` / :func:`rec_aoc` -- Regression Error Characteristic curve
  (Bi & Bennett, 2003) and the area over it.
* :func:`rroc_curve` / :func:`rroc_aoc` -- Regression ROC (Hernandez-Orallo, 2013):
  total over- vs under-estimation as the predictions are shifted, and its area.
* :func:`halfnormal` -- half-normal plot data with a simulated envelope
  (Atkinson, 1985), from residuals or a fitted model.
* :func:`pr_curve` / :func:`auprc` -- precision-recall curve and average precision.
* :func:`gain_curve` / :func:`lift_curve` -- cumulative gain and lift, for
  classification (captured events) and regression (captured share of the outcome
  total, ranking by prediction).
* :func:`trend_score` -- rank/linear correlation of residuals with the
  observation order (or another variable).
* :func:`ecdf_residuals` -- two-sided ECDF of positive and negative residuals.

Curve functions return tidy DataFrames; scalar summaries (area, etc.) are also
attached to ``DataFrame.attrs``. Scalar score functions return the standard
yardstick ``metric`` / ``value`` frame.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .directions import register_metric_direction

__all__ = [
    "rec_curve",
    "rec_aoc",
    "rroc_curve",
    "rroc_aoc",
    "halfnormal",
    "roc_curve",
    "pr_curve",
    "auprc",
    "pr_auc",
    "gain_curve",
    "lift_curve",
    "trend_score",
    "ecdf_residuals",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _paired_numeric(truth, estimate) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(truth, dtype=float).ravel()
    e = np.asarray(estimate, dtype=float).ravel()
    if t.shape != e.shape:
        raise ValueError(f"truth and estimate must have the same length ({t.size} != {e.size})")
    mask = np.isfinite(t) & np.isfinite(e)
    t, e = t[mask], e[mask]
    if t.size == 0:
        raise ValueError("No finite (truth, estimate) pairs to evaluate")
    return t, e


def _binary_truth(truth, prob, positive_class) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(truth).ravel()
    p = np.asarray(prob, dtype=float).ravel()
    if t.shape != p.shape:
        raise ValueError(f"truth and prob must have the same length ({t.size} != {p.size})")
    keep = np.isfinite(p) & ~pd.isna(t)
    t, p = t[keep], p[keep]
    if t.size == 0:
        raise ValueError("No finite (truth, prob) pairs to evaluate")
    y = (t == positive_class).astype(float)
    return y, p


def _clf_curve(y: np.ndarray, s: np.ndarray):
    """Cumulative ``(fps, tps, thresholds)`` at each distinct score, descending.

    Tied scores collapse to a single point (the last index of each tie group), so the
    curves match scikit-learn's ``drop_intermediate=False`` output.
    """
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.where(np.diff(s_sorted))[0]
    idx = np.r_[distinct, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[idx].astype(float)
    fps = (1 + idx) - tps
    return fps, tps, s_sorted[idx]


def _trapezoid_area(y, x) -> float:
    """Trapezoidal-rule area of 1-D ``y`` over ``x``.

    Replacement for ``np.trapezoid`` (NumPy >= 2.0 only) / ``np.trapz`` (removed in
    NumPy 2.0), so the result does not depend on the NumPy major version (the package
    supports ``numpy>=1.25``).
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    return float(np.sum(np.diff(xs) * (ys[1:] + ys[:-1]) / 2.0))


def _metric_frame(name: str, value: float) -> pd.DataFrame:
    return pd.DataFrame({"metric": [name], "value": [float(value)]})


# ---------------------------------------------------------------------------
# REC
# ---------------------------------------------------------------------------


def rec_curve(truth, estimate, error: str = "absolute") -> pd.DataFrame:
    """Regression Error Characteristic curve.

    For each tolerance ``t`` the curve gives the fraction of observations whose
    error is ``<= t``. The curve is the empirical CDF of the errors, evaluated at
    0 and at every distinct error.

    Args:
        truth: Observed values.
        estimate: Predicted values.
        error: ``"absolute"`` (``|y - yhat|``, default) or ``"squared"``.

    Returns:
        DataFrame with columns ``tolerance`` and ``accuracy``.
        ``attrs["aoc"]`` holds the area over the curve (see :func:`rec_aoc`).
    """
    t, e = _paired_numeric(truth, estimate)
    if error == "absolute":
        err = np.abs(t - e)
    elif error == "squared":
        err = (t - e) ** 2
    else:
        raise ValueError("error must be 'absolute' or 'squared'")
    n = err.size
    tol = np.unique(np.concatenate([[0.0], err]))
    acc = np.searchsorted(np.sort(err), tol, side="right") / n
    out = pd.DataFrame({"tolerance": tol, "accuracy": acc})
    out.attrs["aoc"] = _rec_aoc_from(err)
    out.attrs["error"] = error
    return out


def _rec_aoc_from(err: np.ndarray) -> float:
    # Area over the (step) REC curve from tolerance 0 to max(err):
    # integral of (1 - F(t)) dt = mean error (Bi & Bennett 2003, eq. 1).
    return float(np.mean(err))


def rec_aoc(truth, estimate, error: str = "absolute", **kwargs) -> pd.DataFrame:
    """Area over the REC curve (auditor ``score_rec``); 0 for a perfect model.

    Computed exactly for the step REC curve over tolerances ``[0, max error]``,
    which equals the mean (absolute or squared) error.
    """
    return _metric_frame("rec_aoc", rec_curve(truth, estimate, error=error).attrs["aoc"])


# ---------------------------------------------------------------------------
# RROC
# ---------------------------------------------------------------------------


def rroc_curve(truth, estimate) -> pd.DataFrame:
    """Regression ROC curve (Hernandez-Orallo 2013).

    Errors are ``e = estimate - truth``. For each shift ``s`` the predictions
    become ``estimate + s`` and the curve records total over-estimation
    ``OVER(s) = sum(max(e + s, 0))`` and total under-estimation
    ``UNDER(s) = sum(min(e + s, 0))`` (non-positive). Shifts are taken at every
    ``-e_i`` (the curve is piecewise linear between them).

    Returns:
        DataFrame with columns ``shift``, ``over``, ``under`` sorted by shift.
        ``attrs``: ``aoc`` (area over the curve, ``n^2 * var(e) / 2``),
        ``over`` / ``under`` (the unshifted model's point).
    """
    t, e = _paired_numeric(truth, estimate)
    err = e - t
    shifts = np.unique(-err)
    over = np.array([np.sum(np.maximum(err + s, 0.0)) for s in shifts])
    under = np.array([np.sum(np.minimum(err + s, 0.0)) for s in shifts])
    out = pd.DataFrame({"shift": shifts, "over": over, "under": under})
    if len(shifts) > 1:
        aoc = float(np.sum(np.diff(over) * (np.abs(under[1:]) + np.abs(under[:-1])) / 2.0))
    else:
        aoc = 0.0
    out.attrs["aoc"] = aoc
    out.attrs["over"] = float(np.sum(np.maximum(err, 0.0)))
    out.attrs["under"] = float(np.sum(np.minimum(err, 0.0)))
    return out


def rroc_aoc(truth, estimate, **kwargs) -> pd.DataFrame:
    """Area over the RROC curve (auditor ``score_rroc``); 0 for a perfect model."""
    return _metric_frame("rroc_aoc", rroc_curve(truth, estimate).attrs["aoc"])


# ---------------------------------------------------------------------------
# Half-normal plot with simulated envelope
# ---------------------------------------------------------------------------


def _residuals_from_fit(fit) -> tuple[np.ndarray, str]:
    """Return (residuals, type) from a ModelFit / WorkflowFit.

    Prefers internally studentized residuals: statsmodels results via
    ``get_influence()``, or sklearn linear models through the hat matrix of
    ``X_train``. Otherwise residuals are standardized by their sample SD.
    """
    if hasattr(fit, "extract_fit_parsnip"):
        fit = fit.extract_fit_parsnip()
    fit_data = getattr(fit, "fit_data", None) or {}
    model = fit_data.get("model")

    if model is not None and hasattr(model, "get_influence"):
        try:
            r = np.asarray(model.get_influence().resid_studentized_internal, dtype=float)
            return r, "studentized"
        except Exception:
            pass

    resid = fit_data.get("residuals")
    if resid is None:
        outputs, _, _ = fit.extract_outputs()
        if "split" in outputs.columns:
            outputs = outputs[outputs["split"] == "train"]
        resid = outputs["residuals"]
    resid = np.asarray(resid, dtype=float).ravel()

    X = fit_data.get("X_train")
    if model is not None and hasattr(model, "coef_") and X is not None:
        try:
            Xm = np.asarray(X, dtype=float)
            if Xm.ndim == 2 and Xm.shape[0] == resid.size:
                if getattr(model, "fit_intercept", False):
                    Xm = np.column_stack([np.ones(Xm.shape[0]), Xm])
                n, p = Xm.shape
                if n > p:
                    q, _ = np.linalg.qr(Xm)
                    h = np.sum(q**2, axis=1)
                    s = np.sqrt(np.sum(resid**2) / (n - np.linalg.matrix_rank(Xm)))
                    if s > 0 and np.all(h < 1 - 1e-10):
                        return resid / (s * np.sqrt(1.0 - h)), "studentized"
        except Exception:
            pass

    finite = resid[np.isfinite(resid)]
    sd = np.std(finite, ddof=1) if finite.size > 1 else 0.0
    if sd <= 0:
        raise ValueError("Residuals have zero variance; cannot standardize")
    return (resid - np.mean(finite)) / sd, "standardized"


def halfnormal(
    x: Any,
    n_sim: int = 99,
    seed: Optional[int] = None,
    level: float = 0.95,
    standardize: bool = True,
) -> pd.DataFrame:
    """Half-normal plot data with a simulated envelope.

    The absolute (studentized or standardized) residuals are sorted and paired
    with half-normal quantiles ``Phi^-1((n + i - 0.125) / (2n + 0.5))``. The
    envelope is pointwise: ``n_sim`` samples of ``n`` iid N(0, 1) values are
    drawn, their sorted absolute values form the reference distribution of each
    order statistic, and the ``(1-level)/2``, 0.5 and ``(1+level)/2`` quantiles
    give ``lower``/``median``/``upper``. Under a correct model with normal
    errors each point falls inside its band with probability ~``level``.

    Args:
        x: Residuals (array-like) or a fitted ``ModelFit`` / ``WorkflowFit``.
            For a fit, internally studentized residuals are used when available
            (statsmodels, sklearn linear models); otherwise standardized ones.
        n_sim: Number of simulations for the envelope.
        seed: Random seed.
        level: Envelope coverage level.
        standardize: For raw residuals, divide by their SD first (default True).

    Returns:
        DataFrame with columns ``order``, ``theoretical``, ``residual``
        (sorted absolute residual), ``lower``, ``median``, ``upper``, ``inside``
        and ``observation`` (position of the residual in the input).
        ``attrs``: ``residual_type``, ``coverage`` (fraction inside the
        envelope), ``score`` (auditor ``score_halfnormal``-style goodness of
        fit: ``sum_i |P(sim_i <= r_i) - 0.5|`` over points; lower is better).
    """
    if not (0 < level < 1):
        raise ValueError("level must be in (0, 1)")
    if n_sim < 2:
        raise ValueError("n_sim must be >= 2")

    if isinstance(x, (np.ndarray, pd.Series, list, tuple)):
        r = np.asarray(x, dtype=float).ravel()
        r = r[np.isfinite(r)]
        if standardize:
            sd = np.std(r, ddof=1) if r.size > 1 else 0.0
            if sd <= 0:
                raise ValueError("Residuals have zero variance; cannot standardize")
            r = (r - r.mean()) / sd
            rtype = "standardized"
        else:
            rtype = "raw"
        obs_idx = np.arange(r.size)
    else:
        r_all, rtype = _residuals_from_fit(x)
        obs_idx = np.where(np.isfinite(r_all))[0]
        r = r_all[obs_idx]

    n = r.size
    if n < 2:
        raise ValueError("Need at least 2 residuals")
    absr = np.abs(r)
    order = np.argsort(absr, kind="stable")
    sorted_abs = absr[order]
    i = np.arange(1, n + 1)
    theo = stats.norm.ppf((n + i - 0.125) / (2 * n + 0.5))

    rng = np.random.default_rng(seed)
    sims = np.sort(np.abs(rng.standard_normal((n_sim, n))), axis=1)
    alpha = (1 - level) / 2
    lower = np.quantile(sims, alpha, axis=0)
    median = np.quantile(sims, 0.5, axis=0)
    upper = np.quantile(sims, 1 - alpha, axis=0)
    inside = (sorted_abs >= lower) & (sorted_abs <= upper)
    score = float(np.sum(np.abs(np.mean(sims <= sorted_abs[None, :], axis=0) - 0.5)))

    out = pd.DataFrame(
        {
            "order": i,
            "theoretical": theo,
            "residual": sorted_abs,
            "lower": lower,
            "median": median,
            "upper": upper,
            "inside": inside,
            "observation": obs_idx[order],
        }
    )
    out.attrs["residual_type"] = rtype
    out.attrs["coverage"] = float(inside.mean())
    out.attrs["score"] = score
    return out


# ---------------------------------------------------------------------------
# Precision-recall
# ---------------------------------------------------------------------------


def roc_curve(truth, prob, positive_class=1) -> pd.DataFrame:
    """ROC curve points.

    Thresholds are the distinct predicted probabilities, from highest to lowest;
    tied scores collapse to one point.

    Returns:
        DataFrame with columns ``threshold``, ``fpr``, ``tpr``. The first row is the
        (0, 0) point with ``threshold = inf``.
    """
    y, p = _binary_truth(truth, prob, positive_class)
    n_pos = y.sum()
    if n_pos == 0 or n_pos == y.size:
        raise ValueError(
            "roc_curve needs both positive and negative observations "
            f"(positive_class={positive_class!r}, got {int(n_pos)} of {y.size} positive)"
        )
    fps, tps, thr = _clf_curve(y, p)
    return pd.DataFrame(
        {
            "threshold": np.r_[np.inf, thr],
            "fpr": np.r_[0.0, fps / fps[-1]],
            "tpr": np.r_[0.0, tps / tps[-1]],
        }
    )


def pr_curve(truth, prob, positive_class=1) -> pd.DataFrame:
    """Precision-recall curve.

    Thresholds are the distinct predicted probabilities, from highest to lowest;
    an observation is predicted positive when ``prob >= threshold``. A starting
    point ``(threshold=inf, recall=0, precision=1)`` is included.

    Returns:
        DataFrame with columns ``threshold``, ``recall``, ``precision``.
        ``attrs["auprc"]`` holds the average precision.
    """
    y, p = _binary_truth(truth, prob, positive_class)
    n_pos = y.sum()
    if n_pos == 0:
        raise ValueError(f"No observations of the positive class {positive_class!r}")
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # keep the last index of each tied threshold
    last = np.r_[np.where(np.diff(ps) != 0)[0], ps.size - 1]
    tp, fp, thr = tp[last], fp[last], ps[last]
    recall = tp / n_pos
    precision = tp / (tp + fp)
    out = pd.DataFrame(
        {
            "threshold": np.r_[np.inf, thr],
            "recall": np.r_[0.0, recall],
            "precision": np.r_[1.0, precision],
        }
    )
    out.attrs["auprc"] = float(np.sum(np.diff(out["recall"].to_numpy()) * precision))
    return out


def auprc(truth, estimate_prob, positive_class=1, **kwargs) -> pd.DataFrame:
    """Area under the precision-recall curve (average precision, step-wise)."""
    return _metric_frame("auprc", pr_curve(truth, estimate_prob, positive_class).attrs["auprc"])


def pr_auc(truth, estimate_prob, positive_class=1, **kwargs) -> pd.DataFrame:
    """Area under the precision-recall curve by the trapezoidal rule.

    Matches ``sklearn.metrics.auc(recall, precision)``; contrast :func:`auprc`, the
    step-wise average precision. Returns NaN when the positive class is absent.
    """
    try:
        c = pr_curve(truth, estimate_prob, positive_class)
        value = _trapezoid_area(c["precision"], c["recall"])
    except ValueError:
        value = np.nan
    return _metric_frame("pr_auc", value)


# ---------------------------------------------------------------------------
# Gain / lift
# ---------------------------------------------------------------------------


def _resolve_mode(truth, mode: str) -> str:
    if mode in ("classification", "regression"):
        return mode
    if mode != "auto":
        raise ValueError("mode must be 'auto', 'classification' or 'regression'")
    t = pd.Series(np.asarray(truth).ravel()).dropna()
    if not pd.api.types.is_numeric_dtype(t) or t.nunique() <= 2:
        return "classification"
    return "regression"


def gain_curve(
    truth,
    estimate,
    positive_class=1,
    mode: str = "auto",
    n_bins: Optional[int] = None,
) -> pd.DataFrame:
    """Cumulative gain curve.

    Observations are ranked by ``estimate`` (descending). For classification
    ``estimate`` is the positive-class probability and ``percent_found`` is the
    share of all positive events captured in the top ``percent_tested``% of the
    ranking. For regression (auditor-style) ``percent_found`` is the share of
    the total of ``truth`` captured by the top-ranked predictions (``truth``
    must have a positive total).

    Args:
        truth: Class labels (classification) or numeric outcome (regression).
        estimate: Score used for ranking (probability or prediction).
        positive_class: Event label for classification.
        mode: ``"auto"`` (binary/non-numeric truth -> classification),
            ``"classification"`` or ``"regression"``.
        n_bins: If given, evaluate only at ``k / n_bins`` of the population
            (e.g. 10 for deciles); otherwise at every distinct estimate.

    Tied estimates collapse to one point (evaluated at the end of the tie group); with
    ``n_bins`` a bin edge that falls inside a tie group snaps up to the group's end.

    Returns:
        DataFrame with columns ``n``, ``n_events``, ``percent_tested``,
        ``percent_found`` (both in 0-100), starting at (0, 0).
        ``attrs["mode"]`` records the mode used.
    """
    mode = _resolve_mode(truth, mode)
    if mode == "classification":
        y, s = _binary_truth(truth, estimate, positive_class)
    else:
        y, s = _paired_numeric(truth, estimate)
    total = y.sum()
    if total <= 0:
        raise ValueError(
            "gain/lift need a positive total: no positive events (classification) "
            "or non-positive sum of truth (regression)"
        )
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(y[order])
    n = y.size
    # Tied estimates have no defined internal order, so evaluate only at the end of each
    # tie group (like pr_curve); a count that falls inside a group snaps up to its end.
    s_sorted = s[order]
    tie_ends = np.r_[np.where(np.diff(s_sorted) != 0)[0] + 1, n]
    if n_bins is None:
        counts = tie_ends
    else:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        wanted = np.ceil(np.arange(1, n_bins + 1) * n / n_bins).astype(int)
        counts = np.unique(tie_ends[np.searchsorted(tie_ends, wanted, side="left")])
    events = cum[counts - 1]
    out = pd.DataFrame(
        {
            "n": np.r_[0, counts],
            "n_events": np.r_[0.0, events],
            "percent_tested": np.r_[0.0, 100.0 * counts / n],
            "percent_found": np.r_[0.0, 100.0 * events / total],
        }
    )
    out.attrs["mode"] = mode
    return out


def lift_curve(
    truth,
    estimate,
    positive_class=1,
    mode: str = "auto",
    n_bins: Optional[int] = None,
) -> pd.DataFrame:
    """Cumulative lift curve: ``percent_found / percent_tested``.

    A random ranking has lift 1; an informative one has lift > 1 in the top
    ranks. Arguments as in :func:`gain_curve`.

    Returns:
        DataFrame with columns ``n``, ``percent_tested``, ``lift``.
    """
    g = gain_curve(truth, estimate, positive_class=positive_class, mode=mode, n_bins=n_bins)
    g = g[g["n"] > 0].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "n": g["n"],
            "percent_tested": g["percent_tested"],
            "lift": g["percent_found"] / g["percent_tested"],
        }
    )
    out.attrs["mode"] = g.attrs["mode"]
    return out


# ---------------------------------------------------------------------------
# Residual trend / ECDF
# ---------------------------------------------------------------------------


def trend_score(
    residuals, by=None, estimate=None, method: str = "spearman", **kwargs
) -> pd.DataFrame:
    """Correlation of residuals with observation order (or a variable).

    A score near 0 means no monotone (Spearman) or linear (Pearson) trend left
    in the residuals. Works as ``trend_score(residuals)``,
    ``trend_score(residuals, by=x)`` or, metric-style,
    ``trend_score(truth, estimate=yhat)`` (residuals = truth - estimate).

    Returns:
        ``metric``/``value`` frame with rows ``trend_score`` (correlation) and
        ``trend_score_p`` (two-sided p-value).
    """
    r = np.asarray(residuals, dtype=float).ravel()
    if estimate is not None:
        r = r - np.asarray(estimate, dtype=float).ravel()
    z = np.arange(r.size, dtype=float) if by is None else np.asarray(by, dtype=float).ravel()
    if z.size != r.size:
        raise ValueError("`by` must have the same length as residuals")
    mask = np.isfinite(r) & np.isfinite(z)
    r, z = r[mask], z[mask]
    if r.size < 3:
        raise ValueError("Need at least 3 finite residuals")
    if method == "spearman":
        res = stats.spearmanr(z, r)
    elif method == "pearson":
        res = stats.pearsonr(z, r)
    elif method == "kendall":
        res = stats.kendalltau(z, r)
    else:
        raise ValueError("method must be 'spearman', 'pearson' or 'kendall'")
    stat, p = float(res[0]), float(res[1])
    return pd.DataFrame({"metric": ["trend_score", "trend_score_p"], "value": [stat, p]})


def ecdf_residuals(residuals, estimate=None) -> pd.DataFrame:
    """Two-sided ECDF of residuals (auditor ``plot_tsecdf`` data).

    Positive and negative residuals get separate ECDFs of their magnitude:
    ``ecdf`` is the share of same-sign residuals whose absolute value is
    ``<=`` this one. Zero residuals are counted as positive.

    Returns:
        DataFrame with columns ``residual``, ``sign`` (``"positive"`` /
        ``"negative"``), ``ecdf``, sorted by sign then magnitude.
    """
    r = np.asarray(residuals, dtype=float).ravel()
    if estimate is not None:
        r = r - np.asarray(estimate, dtype=float).ravel()
    r = r[np.isfinite(r)]
    frames = []
    for sign, part in (("negative", r[r < 0]), ("positive", r[r >= 0])):
        if part.size == 0:
            continue
        mag = np.sort(np.abs(part))
        ecdf = np.searchsorted(mag, mag, side="right") / mag.size
        vals = mag if sign == "positive" else -mag
        frames.append(pd.DataFrame({"residual": vals, "sign": sign, "ecdf": ecdf}))
    if not frames:
        return pd.DataFrame({"residual": [], "sign": [], "ecdf": []})
    return pd.concat(frames, ignore_index=True)


register_metric_direction("auprc", "maximize")
register_metric_direction("pr_auc", "maximize")
register_metric_direction("rec_aoc", "minimize")
register_metric_direction("rroc_aoc", "minimize")
