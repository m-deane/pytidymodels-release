"""
Model comparison utilities for Bayesian models.

Wraps ArviZ model comparison functions (LOO, WAIC) for convenient
comparison of multiple Bayesian models.
"""

from typing import Dict, Optional

import pandas as pd


def compare_models(
    models: Dict[str, object],
    ic: str = "loo",
    scale: str = "log",
) -> pd.DataFrame:
    """Compare multiple Bayesian models using information criteria.

    Wraps ``arviz.compare()`` to provide a convenient interface for
    comparing Bayesian models fitted with py_bayes engines.

    Args:
        models: Dict mapping model names to either:
            - ``arviz.InferenceData`` objects (with posterior and observed data)
            - ``ModelFit`` objects (trace extracted from ``fit_data["posterior_samples"]``)
        ic: Information criterion to use. One of "loo" (Leave-One-Out
            cross-validation, default) or "waic" (Widely Applicable
            Information Criterion).
        scale: Scale for the information criterion. One of "log"
            (log-likelihood, default), "negative_log" or "deviance".

    Returns:
        DataFrame with comparison results, sorted by the chosen IC.
        Columns include: rank, elpd (expected log pointwise predictive
        density), p (effective number of parameters), elpd_diff,
        weight, se, dse, warning, scale.

    Raises:
        ImportError: If arviz is not installed.
        ValueError: If fewer than 2 models are provided, or if ic is
            not "loo" or "waic".

    Examples:
        >>> from py_bayes.analysis import compare_models
        >>>
        >>> # Compare with InferenceData objects
        >>> results = compare_models({
        ...     "linear": linear_fit.fit_data["posterior_samples"],
        ...     "quadratic": quad_fit.fit_data["posterior_samples"],
        ... })
        >>> print(results)
        >>>
        >>> # Compare with ModelFit objects directly
        >>> results = compare_models(
        ...     {"m1": model_fit_1, "m2": model_fit_2},
        ...     ic="waic"
        ... )
    """
    try:
        import arviz as az
    except ImportError:
        raise ImportError(
            "ArviZ is required for model comparison. " "Install with: pip install arviz>=0.16.0"
        )

    if len(models) < 2:
        raise ValueError(f"At least 2 models are required for comparison, got {len(models)}")

    valid_ic = ("loo", "waic")
    if ic not in valid_ic:
        raise ValueError(f"ic must be one of {valid_ic}, got '{ic}'")

    valid_scales = ("log", "negative_log", "deviance")
    if scale not in valid_scales:
        raise ValueError(f"scale must be one of {valid_scales}, got '{scale}'")

    # Extract InferenceData from ModelFit objects if needed
    trace_dict = {}
    for name, model in models.items():
        if hasattr(model, "fit_data") and "posterior_samples" in model.fit_data:
            trace_dict[name] = model.fit_data["posterior_samples"]
        elif hasattr(model, "posterior"):
            # Already an InferenceData object
            trace_dict[name] = model
        else:
            raise ValueError(
                f"Model '{name}' must be an arviz.InferenceData object or "
                f"a ModelFit with fit_data['posterior_samples']. "
                f"Got type: {type(model)}"
            )

    comparison = az.compare(trace_dict, ic=ic, scale=scale)

    return comparison
