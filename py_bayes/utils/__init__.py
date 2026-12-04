"""Utility functions for Bayesian models."""

import warnings
from typing import Dict, Any, Optional


def validate_n_samples(n_samples: int, trace, parameter_name: str = "Intercept") -> int:
    """
    Validate and cap n_samples to the available posterior samples.

    Bayesian models generate (chains × draws) posterior samples. This function
    ensures that the requested n_samples doesn't exceed available samples,
    preventing cryptic indexing errors.

    Args:
        n_samples: Requested number of posterior samples
        trace: ArviZ InferenceData object with posterior samples
        parameter_name: Name of a parameter to check for sample count

    Returns:
        Validated n_samples (capped if necessary)

    Warns:
        UserWarning: If n_samples was reduced to fit available samples

    Examples:
        >>> n_samples = validate_n_samples(1000, trace)  # Caps to chains*draws if smaller
        >>> samples = trace.posterior["alpha"].values.flatten()[:n_samples]
    """
    # Get available samples from the trace
    try:
        # Try to get sample count from the specified parameter
        param_values = trace.posterior[parameter_name].values
        # Shape is (chains, draws, ...) - total samples is chains * draws
        available_samples = param_values.shape[0] * param_values.shape[1]
    except (KeyError, AttributeError):
        # Try to get from any available parameter
        try:
            first_param = list(trace.posterior.data_vars.keys())[0]
            param_values = trace.posterior[first_param].values
            available_samples = param_values.shape[0] * param_values.shape[1]
        except (KeyError, AttributeError, IndexError):
            # Can't determine available samples, return requested (will fail later if too large)
            return n_samples

    # Cap n_samples if it exceeds available
    if n_samples > available_samples:
        warnings.warn(
            f"Requested n_samples={n_samples} exceeds available posterior samples "
            f"({available_samples} = chains × draws). Using n_samples={available_samples}.",
            UserWarning,
        )
        return available_samples

    return n_samples


def get_available_samples(trace) -> int:
    """
    Get the total number of available posterior samples from a trace.

    Args:
        trace: ArviZ InferenceData object with posterior samples

    Returns:
        Total available samples (chains × draws)

    Examples:
        >>> total = get_available_samples(trace)
        >>> print(f"Available samples: {total}")
    """
    try:
        first_param = list(trace.posterior.data_vars.keys())[0]
        param_values = trace.posterior[first_param].values
        return param_values.shape[0] * param_values.shape[1]
    except (KeyError, AttributeError, IndexError):
        return 0


def compute_ic_stats(trace) -> Dict[str, Any]:
    """
    Compute WAIC and LOO information criteria from an ArviZ InferenceData trace.

    ``az.waic`` / ``az.loo`` called with ``scale="deviance"`` return values that are
    **already** on the deviance scale (i.e., ``-2 * elpd``).  Earlier versions of
    these engines mistakenly applied another ``* -2`` / ``* 2``, inflating every IC.
    This helper stores the returned attributes directly so the fix lives in one place.

    Args:
        trace: ArviZ InferenceData object produced by ``pm.sample``.

    Returns:
        Dict with keys: ``waic``, ``waic_se``, ``loo``, ``loo_se``, ``loo_p``.
        Any IC that cannot be computed is stored as ``None``.

    Examples:
        >>> ic = compute_ic_stats(trace)
        >>> stats_dict.update({k: v for k, v in ic.items() if v is not None})
    """
    try:
        import arviz as az
    except ImportError:
        raise ImportError("ArviZ is required. Install with: pip install arviz>=0.16.0")

    result: Dict[str, Any] = {
        "waic": None,
        "waic_se": None,
        "loo": None,
        "loo_se": None,
        "loo_p": None,
    }

    try:
        waic = az.waic(trace, scale="deviance")
        # scale="deviance" already returns deviance-scaled elpd — store directly.
        result["waic"] = float(waic.elpd_waic)
        result["waic_se"] = float(waic.se)
    except Exception as e:
        warnings.warn(f"Could not compute WAIC: {e}")

    try:
        loo = az.loo(trace, scale="deviance")
        # scale="deviance" already returns deviance-scaled elpd — store directly.
        result["loo"] = float(loo.elpd_loo)
        result["loo_se"] = float(loo.se)
        result["loo_p"] = float(loo.p_loo)
    except Exception as e:
        warnings.warn(f"Could not compute LOO: {e}")

    return result


#: Keys that are *identity* columns rather than metrics. They are carried
#: through to every row of the long-format ``stats`` frame instead of being
#: melted into ``metric``/``value`` pairs. This mirrors the long three-DataFrame
#: contract used by the sklearn engines (``split``/``model``/``model_group_name``/
#: ``group``) plus the Bayesian-specific row identifiers (``n_obs``/``n_groups``).
_STATS_IDENTITY_KEYS = (
    "split",
    "n_obs",
    "n_groups",
    "model",
    "model_group_name",
    "group",
)


def stats_dict_to_long(stats_dict: Dict[str, Any]):
    """Convert a wide ``stats_dict`` into a long-format ``stats`` DataFrame.

    The Bayesian engines historically built a single-row *wide* frame
    (``rmse``/``mae``/``r_squared``/``max_rhat``/... as columns). That violated
    the three-DataFrame contract — every other engine emits a *long* ``stats``
    frame with ``metric``/``value`` columns, and the contract validator in
    ``py_parsnip.engine_registry`` warns when ``metric``/``value`` are absent.

    This helper melts every non-identity key into one ``metric``/``value`` row
    while broadcasting the identity keys (``split``, ``n_obs``, ``model``,
    ``model_group_name``, ``group``, and ``n_groups`` when present) across all
    rows, so no information from the wide frame is dropped. Column order is
    normalised via :func:`py_parsnip.utils.output_ordering.reorder_stats_columns`
    so identity columns precede ``metric``/``value`` consistently.

    Args:
        stats_dict: Wide mapping of stat-name -> scalar value, including the
            identity keys listed in :data:`_STATS_IDENTITY_KEYS`.

    Returns:
        Long-format ``pandas.DataFrame`` with columns ``metric`` and ``value``
        (one row per metric) plus any identity columns present in
        ``stats_dict``.

    Examples:
        >>> stats = stats_dict_to_long(
        ...     {"split": "train", "n_obs": 80, "rmse": 0.5, "mae": 0.4,
        ...      "model": "linear_reg", "model_group_name": "pymc", "group": None}
        ... )
        >>> set(stats.columns) >= {"metric", "value"}
        True
        >>> float(stats.loc[stats["metric"] == "rmse", "value"].iloc[0])
        0.5
    """
    import pandas as pd

    identity = {k: stats_dict[k] for k in _STATS_IDENTITY_KEYS if k in stats_dict}
    rows = []
    for key, value in stats_dict.items():
        if key in _STATS_IDENTITY_KEYS:
            continue
        row = {"metric": key, "value": value}
        row.update(identity)
        rows.append(row)

    stats = pd.DataFrame(rows)

    # Normalise column ordering (split, metric, value, then metadata) to match
    # the canonical long-format stats frame emitted by the sklearn engines.
    try:
        from py_parsnip.utils.output_ordering import reorder_stats_columns

        stats = reorder_stats_columns(stats)
    except Exception:
        # Ordering is cosmetic — never let it break extraction.
        pass

    return stats


def posterior_sample_indices(total_samples: int, n_samples: int, seed: int = 0):
    """
    Return sorted random indices for unbiased posterior subsampling.

    ``trace.posterior[param].values.flatten()`` arranges samples in
    chain-major order (all draws from chain 0 first, then chain 1, ...).
    Slicing ``[:n_samples]`` therefore draws exclusively from the first
    chain(s), introducing bias when chains have different mixing behaviour.

    This helper generates a **shared** set of random indices so that
    multiple parameters can be subsampled at the same positions, preserving
    joint posterior structure.

    Args:
        total_samples: Length of the flattened posterior array
            (``chains * draws``).
        n_samples: Number of samples to draw.  Must be
            ``<= total_samples`` (use ``validate_n_samples`` first).
        seed: RNG seed for reproducibility (default 0).

    Returns:
        Sorted 1-D numpy array of *n_samples* indices drawn without
        replacement, or ``None`` when no subsampling is needed
        (``n_samples >= total_samples``).

    Examples:
        >>> idx = posterior_sample_indices(4000, 1000)
        >>> intercept = trace.posterior["Intercept"].values.flatten()[idx]
        >>> beta      = trace.posterior["beta"].values.reshape(-1, p)[idx]
    """
    import numpy as np

    if n_samples >= total_samples:
        return None  # no subsampling needed — use the full array

    rng = np.random.default_rng(seed)
    idx = rng.choice(total_samples, size=n_samples, replace=False)
    idx.sort()  # preserve temporal ordering within each chain
    return idx


__all__ = [
    "validate_n_samples",
    "get_available_samples",
    "compute_ic_stats",
    "stats_dict_to_long",
    "posterior_sample_indices",
]
