"""
Causal inference diagnostics.

Provides tools for checking the assumptions underlying causal effect estimation:
- Covariate balance between treatment and control groups
- Propensity score overlap
- Refutation tests (placebo treatment, data subset)
- overlap_plot(): a propensity-score overlap diagnostic plot (used to assess the
  positivity / common-support assumption that underpins AIPW)
"""

from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd
import plotly.graph_objects

from py_causal.aipw import AIPWEstimate
from py_causal.meta_learners import CausalEstimate


def balance_check(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
) -> pd.DataFrame:
    """Check covariate balance between treatment and control groups.

    Computes the standardized mean difference (SMD) for each covariate.
    An SMD < 0.1 is typically considered well-balanced.

    Args:
        data: DataFrame with treatment and covariate columns.
        treatment: Name of the binary treatment column (0/1).
        covariates: List of covariate column names.

    Returns:
        DataFrame with columns: covariate, mean_treated, mean_control, smd.
    """
    mask_1 = data[treatment] == 1
    mask_0 = data[treatment] == 0

    rows = []
    for cov in covariates:
        vals_1 = data.loc[mask_1, cov].values.astype(float)
        vals_0 = data.loc[mask_0, cov].values.astype(float)

        mean_1 = np.mean(vals_1)
        mean_0 = np.mean(vals_0)
        var_1 = np.var(vals_1, ddof=1) if len(vals_1) > 1 else 0.0
        var_0 = np.var(vals_0, ddof=1) if len(vals_0) > 1 else 0.0

        pooled_std = np.sqrt((var_1 + var_0) / 2)
        smd = abs(mean_1 - mean_0) / pooled_std if pooled_std > 0 else 0.0

        rows.append(
            {
                "covariate": cov,
                "mean_treated": mean_1,
                "mean_control": mean_0,
                "smd": smd,
            }
        )

    return pd.DataFrame(rows)


def overlap_check(
    data: pd.DataFrame,
    treatment: str,
    covariates: List[str],
) -> pd.DataFrame:
    """Check propensity score overlap between treatment and control groups.

    Fits a logistic regression propensity score model and returns per-observation
    propensity scores along with the treatment indicator.

    Args:
        data: DataFrame with treatment and covariate columns.
        treatment: Name of the binary treatment column (0/1).
        covariates: List of covariate column names.

    Returns:
        DataFrame with columns: propensity_score, treatment.
    """
    from sklearn.linear_model import LogisticRegression

    X = data[covariates].values
    t = data[treatment].values

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, t)
    propensity = model.predict_proba(X)[:, 1]

    return pd.DataFrame(
        {
            "propensity_score": propensity,
            "treatment": t,
        }
    )


def refutation_test(
    estimate: CausalEstimate,
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    method: str = "placebo",
    n_simulations: int = 100,
    base_model: Optional[object] = None,
) -> pd.DataFrame:
    """Run refutation tests to validate causal estimates.

    Available methods:
    - "placebo": Randomly assign treatment and re-estimate ATE. Under the null
      of no treatment effect, the placebo ATE should be close to 0.
    - "subset": Repeatedly subsample the data and re-estimate ATE. The subset
      ATEs should be similar to the original ATE.

    Args:
        estimate: The original CausalEstimate to refute.
        data: Original DataFrame.
        outcome: Name of the outcome column.
        treatment: Name of the binary treatment column.
        covariates: List of covariate column names.
        method: Refutation method ("placebo" or "subset").
        n_simulations: Number of refutation simulations.
        base_model: sklearn-compatible regressor (passed to meta-learner).

    Returns:
        DataFrame with columns: simulation, ate, original_ate, test.
    """
    from py_causal.effects import estimate_ate

    rng = np.random.default_rng(42)
    original_method = estimate.method

    results = []
    for i in range(n_simulations):
        if method == "placebo":
            # Random treatment assignment
            data_copy = data.copy()
            data_copy[treatment] = rng.choice([0, 1], size=len(data))
            est = estimate_ate(
                data_copy,
                outcome,
                treatment,
                covariates,
                method=original_method,
                base_model=base_model,
                n_bootstrap=0,  # only the point estimate is used
            )
            results.append(
                {
                    "simulation": i,
                    "ate": est.ate,
                    "original_ate": estimate.ate,
                    "test": "placebo",
                }
            )
        elif method == "subset":
            # Random 80% subsample
            n_sub = int(0.8 * len(data))
            idx = rng.choice(len(data), size=n_sub, replace=False)
            data_sub = data.iloc[idx].reset_index(drop=True)
            est = estimate_ate(
                data_sub,
                outcome,
                treatment,
                covariates,
                method=original_method,
                base_model=base_model,
                n_bootstrap=0,  # only the point estimate is used
            )
            results.append(
                {
                    "simulation": i,
                    "ate": est.ate,
                    "original_ate": estimate.ate,
                    "test": "subset",
                }
            )
        else:
            raise ValueError(
                f"Unknown refutation method '{method}'. Supported: 'placebo', 'subset'"
            )

    return pd.DataFrame(results)


def _resolve_overlap_inputs(
    source: Union[pd.DataFrame, "AIPWEstimate", object],
    data: Optional[pd.DataFrame],
    treatment: Optional[str],
    covariates: Optional[List[str]],
    propensity_C: float,
) -> tuple:
    """Resolve (propensity_scores, treatment_array) from flexible inputs.

    Accepts three call styles:

    1. ``overlap_plot(data, treatment=..., covariates=[...])`` — fits a logistic
       propensity model and uses its scores.
    2. ``overlap_plot(aipw_estimate)`` — uses the (post-trimming) propensity
       scores *and* treatment indicator stored directly on the
       :class:`AIPWEstimate` (``propensity_scores`` / ``treatment_used``, which
       are already row-for-row aligned since both come from the same trimming
       mask inside ``aipw_ate()``). ``data`` / ``treatment`` are not needed for
       this style and are ignored if passed.
    3. ``overlap_plot(propensity_df)`` — a DataFrame already holding
       ``propensity_score`` and ``treatment`` columns (the ``overlap_check``
       output).
    """
    # Style 2: AIPWEstimate carries propensity_scores + treatment_used, both
    # already restricted to (and aligned on) the retained, post-trimming rows.
    if hasattr(source, "propensity_scores") and hasattr(source, "n_used"):
        scores = np.asarray(source.propensity_scores, dtype=float)
        if not hasattr(source, "treatment_used"):
            raise ValueError(
                "AIPWEstimate has no 'treatment_used' attribute, so the "
                "per-observation treatment indicator for the retained "
                "(post-trimming) rows cannot be recovered. Re-run aipw_ate() to "
                "produce an estimate with 'treatment_used' populated."
            )
        t = np.asarray(source.treatment_used, dtype=int)
        if len(t) != len(scores):
            raise ValueError(
                f"AIPWEstimate.treatment_used has length {len(t)} but "
                f"propensity_scores has length {len(scores)}; these must be "
                "row-aligned."
            )
        return scores, t

    if isinstance(source, pd.DataFrame):
        # Style 3: pre-computed propensity DataFrame.
        if "propensity_score" in source.columns and "treatment" in source.columns:
            return (
                source["propensity_score"].to_numpy(dtype=float),
                source["treatment"].to_numpy(dtype=int),
            )
        # Style 1: raw data — fit a propensity model.
        if treatment is None or covariates is None:
            raise ValueError(
                "When passing a raw data DataFrame, both 'treatment' and "
                "'covariates' must be provided so a propensity model can be fit."
            )
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = source[covariates].to_numpy(dtype=float)
        t = source[treatment].to_numpy(dtype=int)
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("logit", LogisticRegression(max_iter=1000, C=propensity_C, random_state=42)),
            ]
        )
        model.fit(X, t)
        scores = model.predict_proba(X)[:, 1]
        return np.asarray(scores, dtype=float), t

    raise TypeError(
        "overlap_plot() expects a data DataFrame, a propensity-score DataFrame, "
        f"or an AIPWEstimate; got {type(source).__name__}."
    )


def overlap_plot(
    source: Union[pd.DataFrame, Any],
    data: Optional[pd.DataFrame] = None,
    treatment: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    propensity_C: float = 1.0,
    nbins: int = 40,
    title: str = "Propensity Score Overlap (Common Support)",
    trim_lower: Optional[float] = 0.01,
    trim_upper: Optional[float] = 0.99,
) -> "plotly.graph_objects.Figure":
    """Plot the propensity-score overlap between treated and control groups.

    This is the standard positivity / common-support diagnostic for AIPW and other
    propensity-based estimators: well-overlapping treated and control distributions
    indicate that, at every covariate profile, both treated and untreated units are
    observed, which is the assumption AIPW relies on. Mass piling up near 0 or 1
    signals weak overlap and motivates the extreme-propensity trimming applied by
    :func:`py_causal.aipw.aipw_ate`.

    Accepts flexible inputs:

    * a raw ``data`` DataFrame plus ``treatment`` and ``covariates`` (fits a
      logistic propensity model internally),
    * the ``overlap_check()`` output DataFrame (``propensity_score`` / ``treatment``
      columns), or
    * an :class:`py_causal.aipw.AIPWEstimate` (uses its stored, row-aligned
      ``propensity_scores`` and ``treatment_used`` for the retained,
      post-trimming rows).

    Args:
        source: Data DataFrame, propensity DataFrame, or AIPWEstimate.
        data: Original DataFrame (used only for the raw-data style; not needed for
            the AIPWEstimate style, which carries its own treatment indicator).
        treatment: Binary treatment column name (required for the raw-data style).
        covariates: Covariate column names (required for the raw-data style).
        propensity_C: Inverse-regularisation strength for the fitted propensity.
        nbins: Number of histogram bins.
        title: Plot title.
        trim_lower: If not None, draw a dashed line at this lower trimming bound.
        trim_upper: If not None, draw a dashed line at this upper trimming bound.

    Returns:
        Plotly Figure with overlaid treated/control propensity histograms.
    """
    import plotly.graph_objects as go

    scores, t = _resolve_overlap_inputs(source, data, treatment, covariates, propensity_C)

    try:
        from py_visualize.themes import THEMES

        c = THEMES["corporate"]["colors"]
        col_control, col_treated, col_text = c["primary"], c["secondary"], c["text"]
        col_bg, col_paper, col_crit = c["background"], c["paper"], c["critical"]
    except (ImportError, KeyError):
        col_control, col_treated, col_text = "#1f77b4", "#ff7f0e", "#2c3e50"
        col_bg, col_paper, col_crit = "#ffffff", "#f8f9fa", "#d62728"

    control = scores[t == 0]
    treated = scores[t == 1]

    fig = go.Figure()
    if len(control) > 0:
        fig.add_trace(
            go.Histogram(
                x=control,
                nbinsx=nbins,
                marker_color=col_control,
                opacity=0.6,
                name="Control",
            )
        )
    if len(treated) > 0:
        fig.add_trace(
            go.Histogram(
                x=treated,
                nbinsx=nbins,
                marker_color=col_treated,
                opacity=0.6,
                name="Treated",
            )
        )

    for bound, label in ((trim_lower, "trim low"), (trim_upper, "trim high")):
        if bound is not None:
            fig.add_vline(
                x=bound,
                line_dash="dash",
                line_color=col_crit,
                annotation_text=label,
                annotation_position="top",
            )

    fig.update_layout(
        title=title,
        xaxis_title="Propensity Score  e(x) = P(T=1 | X)",
        yaxis_title="Count",
        barmode="overlay",
        template="plotly_white",
        plot_bgcolor=col_bg,
        paper_bgcolor=col_paper,
        font=dict(color=col_text),
    )
    fig.update_xaxes(range=[0, 1])
    return fig
