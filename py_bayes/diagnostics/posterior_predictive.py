"""
Posterior Predictive Checks for Bayesian models.

Generates replicated data from the posterior predictive distribution (via each
fit's own ``predict(type="predictive")``, so replicates carry real posterior/
parameter uncertainty and family-appropriate observation noise) and compares
summary statistics to the observed data. Useful for detecting model misfit
(e.g. the model can't reproduce key features of the data).
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def posterior_predictive_check(
    fit: Any,
    data: Optional[pd.DataFrame] = None,
    statistics: Optional[List[str]] = None,
    n_samples: int = 500,
    random_state: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Run posterior predictive checks on a Bayesian model fit.

    Generates replicated datasets from the posterior predictive distribution
    and compares summary statistics to the observed data. Returns p-values
    (proportion of replications more extreme than observed) and summary stats.

    Replications come from the fit's own ``predict(type="predictive")`` --
    each replicate is drawn from an actual posterior sample (so it carries
    real parameter/posterior uncertainty, not a single fixed point estimate)
    using the family-appropriate observation noise the fitting engine itself
    uses (Gaussian for linear_reg/pymc_hierarchical, Poisson counts for
    poisson_bayes, Bernoulli {0,1} draws for logistic_bayes).

    Args:
        fit: ModelFit from a Bayesian engine (pymc, pymc_hierarchical, etc.)
        data: Observed data (default: uses training data from fit)
        statistics: Summary statistics to check. Default: ["mean", "std", "min", "max"].
        n_samples: Number of posterior draws to use (default 500). May be
            capped to the number of available posterior draws.
        random_state: Seed forwarded to the engine's prediction call where honored.

    Returns:
        Dictionary with:
            - observed: dict of observed summary statistics
            - replicated_mean: dict of mean replicated statistics
            - p_values: dict of Bayesian p-values per statistic
            - calibrated: True if all p-values are in [0.05, 0.95]
            - n_samples: number of posterior draws actually used
    """
    if "posterior_samples" not in fit.fit_data:
        raise ValueError(
            "No posterior samples found in fit. "
            "Only Bayesian models support posterior predictive checks."
        )

    if statistics is None:
        statistics = ["mean", "std", "min", "max"]

    if data is not None:
        y_obs = data[fit.fit_data.get("outcome_col", "y")].values
        predict_data = data
    else:
        y_obs = fit.fit_data.get("y_train")
        if y_obs is None:
            raise ValueError("No observed data available — pass data= explicitly.")
        if hasattr(y_obs, "values"):
            y_obs = y_obs.values
        predict_data = fit.fit_data.get("original_training_data")
        if predict_data is None:
            raise ValueError(
                "Fit has no stored training data (original_training_data) to draw "
                "posterior predictive replications from — pass data= explicitly."
            )

    y_obs = np.asarray(y_obs, dtype=float)
    valid = ~np.isnan(y_obs)
    y_obs = y_obs[valid]

    y_rep = _generate_replications(fit, predict_data, len(y_obs), n_samples, random_state)
    # The engine may cap n_samples to the number of posterior draws actually available.
    n_samples = y_rep.shape[0]

    observed_stats = _compute_statistics(y_obs, statistics)
    replicated_stats = {
        stat: np.array([_compute_stat(y_rep[i], stat) for i in range(n_samples)])
        for stat in statistics
    }

    p_values = {}
    replicated_means = {}
    for stat in statistics:
        obs_val = observed_stats[stat]
        rep_vals = replicated_stats[stat]
        replicated_means[stat] = float(np.mean(rep_vals))
        p_values[stat] = float(np.mean(rep_vals >= obs_val))

    calibrated = all(0.05 <= p <= 0.95 for p in p_values.values())

    return {
        "observed": observed_stats,
        "replicated_mean": replicated_means,
        "p_values": p_values,
        "calibrated": calibrated,
        "n_samples": n_samples,
    }


def _generate_replications(
    fit: Any,
    predict_data: pd.DataFrame,
    n_obs: int,
    n_samples: int,
    random_state: Optional[int],
) -> np.ndarray:
    """Draw genuine posterior predictive replicates from the fitted model.

    Delegates to the fit's own ``predict(type="predictive")`` instead of
    fabricating replicates locally, so every replicate reflects an actual
    posterior draw (parameter uncertainty) plus whatever family-appropriate
    observation noise the fitting engine applies -- rather than i.i.d.
    Gaussian noise around one fixed point estimate, which discards posterior
    uncertainty entirely and is invalid outside the Gaussian family (e.g. it
    can put logistic_bayes "probabilities" outside [0, 1] or poisson_bayes
    "counts" outside the non-negative integers).
    """
    predictive = fit.predict(
        predict_data, type="predictive", n_samples=n_samples, random_state=random_state
    )

    sample_cols = [c for c in predictive.columns if "_sample_" in c]
    if not sample_cols:
        raise ValueError(
            "fit.predict(type='predictive') returned no per-draw sample columns "
            f"(got columns {list(predictive.columns)!r}); this engine does not "
            "support posterior predictive checks."
        )
    sample_cols.sort(key=lambda c: int(c.rsplit("_", 1)[-1]))

    y_rep = predictive[sample_cols].to_numpy(dtype=float).T  # (n_draws, n_rows)

    if y_rep.shape[1] != n_obs:
        y_rep = y_rep[:, :n_obs]

    return y_rep


def _compute_statistics(y: np.ndarray, statistics: List[str]) -> Dict[str, float]:
    """Compute summary statistics on an array."""
    return {stat: _compute_stat(y, stat) for stat in statistics}


def _compute_stat(y: np.ndarray, stat: str) -> float:
    """Compute a single summary statistic."""
    if stat == "mean":
        return float(np.mean(y))
    elif stat == "std":
        return float(np.std(y))
    elif stat == "min":
        return float(np.min(y))
    elif stat == "max":
        return float(np.max(y))
    elif stat == "median":
        return float(np.median(y))
    elif stat == "skew":
        from scipy.stats import skew

        return float(skew(y))
    elif stat == "kurtosis":
        from scipy.stats import kurtosis

        return float(kurtosis(y))
    else:
        raise ValueError(f"Unknown statistic: {stat!r}")
