"""
Morris Elementary Effects engine.

Wraps SALib's Morris sampler + analyzer to produce screening-grade global
sensitivity indices. For each binding, returns:

- ``mu``: mean elementary effect (signed)
- ``mu_star``: mean absolute elementary effect (used as the primary
  importance score — this is the standard Morris ranking)
- ``sigma``: standard deviation of elementary effects (flags nonlinearity
  / interaction)

SALib is an optional dependency (``pip install py-tidymodels[sensitivity]``).
If SALib is not installed, this engine raises a clear ImportError at call
time rather than at package import time.

Morris always uses Strategy A (raw perturbation + re-bake): the sampler
generates trajectories over raw input bounds, and each sample point is
passed through the workflow's bake step before prediction.
"""

from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    model_label,
    predict_from_fit,
)
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult


def run(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "raw",
    n_trajectories: int = 10,
    morris_levels: int = 4,
    random_state: Optional[int] = 42,
    sample_size: Optional[int] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    **_unused: Any,
) -> SensitivityResult:
    """
    Run Morris elementary effects on the fitted model.

    Parameters
    ----------
    n_trajectories:
        Number of Morris trajectories (r). Total model evaluations are
        ``r * (k + 1)`` where k is the number of active bindings. Low
        values (4-20) are typical for screening.
    morris_levels:
        Number of grid levels (p) used by the sampler. 4 is the SALib
        default. Use an even value: an odd value still runs, and SALib
        warns that the sample may be biased.
    bounds:
        Optional ``{variable: (low, high)}`` overriding the sampled range of
        a variable. Variables not listed use the observed min and max, whose
        corners often never occur in the data (see ``metadata['caveats']``,
        code ``morris_off_support``, for the share of design points with no
        observed row nearby). Pass inner quantiles to stay on the data.
    """
    try:
        from SALib.sample import morris as morris_sample
        from SALib.analyze import morris as morris_analyze
    except ImportError as exc:
        raise SensitivityError(
            "Morris elementary effects requires SALib. Install via "
            "`pip install py-tidymodels2[sensitivity]`."
        ) from exc

    # Filter to bindings that have a valid primary_column in data
    usable_bindings = [
        b for b in bindings if not b.is_deterministic and b.primary_column in data.columns
    ]
    if not usable_bindings:
        raise SensitivityError(
            "No usable variables for Morris analysis. All bindings were "
            "either deterministic or missing from the evaluation data."
        )

    # Compute bounds for each binding from the data
    names = [b.name for b in usable_bindings]
    overrides = _validate_bounds(bounds, names)
    bounds_list = []
    constant_inputs = []
    for b in usable_bindings:
        if b.name in overrides:
            bounds_list.append(list(overrides[b.name]))
            continue
        col = data[b.primary_column].to_numpy(dtype=float)
        col = col[~np.isnan(col)]
        if len(col) == 0:
            raise SensitivityError(
                f"Cannot compute Morris bounds for {b.name!r}: column is all NaN."
            )
        lo, hi = float(np.min(col)), float(np.max(col))
        if lo == hi:
            constant_inputs.append(b.name)
            # Degenerate range; nudge so SALib doesn't reject a mixed run.
            hi = lo + 1e-9
        bounds_list.append([lo, hi])

    if len(constant_inputs) == len(usable_bindings):
        raise SensitivityError(
            "Morris cannot score "
            f"{constant_inputs}: every analysed input is constant, so the "
            "elementary effect is undefined."
        )

    problem = {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds_list,
    }

    param_values = morris_sample.sample(
        problem,
        N=int(n_trajectories),
        num_levels=int(morris_levels),
        seed=random_state,
    )

    # Evaluate the model for each sample point
    baseline = data.copy()
    if sample_size is not None and len(baseline) > sample_size:
        baseline = baseline.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    y_values = np.zeros(len(param_values))
    for i, sample in enumerate(param_values):
        perturbed = baseline.copy()
        for j, b in enumerate(usable_bindings):
            perturbed[b.primary_column] = sample[j]
        pred = predict_from_fit(fit, bridge, perturbed)
        y_values[i] = float(np.mean(pred))

    # Run the analyzer
    try:
        indices = morris_analyze.analyze(
            problem,
            param_values,
            y_values,
            num_levels=int(morris_levels),
            print_to_console=False,
            seed=random_state,
        )
    except Exception as exc:
        raise SensitivityError(f"SALib Morris analysis failed: {exc}") from exc

    unsupported_share = _unsupported_share(
        param_values, data, [b.primary_column for b in usable_bindings], random_state
    )
    caveats: List[Dict[str, Any]] = []
    if constant_inputs:
        joined = ", ".join(constant_inputs)
        verb = "is" if len(constant_inputs) == 1 else "are"
        caveats.append(
            {
                "code": "constant_input",
                "features": list(constant_inputs),
                "message": (
                    f"{joined} {verb} constant in the evaluation rows, so the Morris "
                    "range was widened by 1e-9 and the elementary effect is not a "
                    "measured slope."
                ),
            }
        )
    if unsupported_share > 0:
        n_pts = len(param_values)
        caveats.append(
            {
                "code": "morris_off_support",
                "share": unsupported_share,
                "message": (
                    f"{unsupported_share:.0%} of the {n_pts} design points have no observed "
                    f"row nearby: Morris samples each input over its range independently, "
                    f"so it scores input combinations that never occur in the data. Pass "
                    f"bounds= with inner quantiles to stay closer to the data."
                ),
            }
        )

    lbl = model_label(fit)
    rows = []
    for i, b in enumerate(usable_bindings):
        rows.append(
            {
                "feature": b.name,
                "baked_feature": b.name,
                "importance": float(indices["mu_star"][i]),
                "importance_std": float(indices["sigma"][i]),
                "n_samples_used": int(len(param_values)),
                "model": lbl,
                "mu": float(indices["mu"][i]),
                "mu_star": float(indices["mu_star"][i]),
                "sigma": float(indices["sigma"][i]),
            }
        )

    # Any bindings that were filtered out should still appear with zero
    # importance so the result schema is stable — including the Morris-
    # specific mu / mu_star / sigma columns so pandas doesn't produce a
    # mixed-schema frame where only some rows carry those keys.
    existing_names = {r["feature"] for r in rows}
    for b in bindings:
        if b.name in existing_names:
            continue
        rows.append(
            {
                "feature": b.name,
                "baked_feature": b.name,
                "importance": 0.0,
                "importance_std": float("nan"),
                "n_samples_used": 0,
                "model": lbl,
                "mu": float("nan"),
                "mu_star": float("nan"),
                "sigma": float("nan"),
            }
        )

    return SensitivityResult(
        method="morris",
        perturb=perturb,
        scores=pd.DataFrame(rows),
        curves=None,
        metadata={
            "n_trajectories": n_trajectories,
            "morris_levels": morris_levels,
            "n_samples_evaluated": int(len(param_values)),
            "sample_size": sample_size,
            "bounds": {n: (float(b[0]), float(b[1])) for n, b in zip(names, bounds_list)},
            "unsupported_share": unsupported_share,
            "caveats": caveats,
        },
    )


def _validate_bounds(
    bounds: Optional[Dict[str, Tuple[float, float]]], names: List[str]
) -> Dict[str, Tuple[float, float]]:
    if not bounds:
        return {}
    out = {}
    for name, pair in bounds.items():
        if name not in names:
            raise SensitivityError(
                f"bounds= names {name!r}, which is not one of the Morris variables {names}."
            )
        try:
            lo, hi = float(pair[0]), float(pair[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise SensitivityError(
                f"bounds[{name!r}] must be a (low, high) pair of numbers."
            ) from exc
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise SensitivityError(f"bounds[{name!r}] = ({lo}, {hi}) must satisfy low < high.")
        out[name] = (lo, hi)
    return out


def _unsupported_share(
    points: np.ndarray,
    data: pd.DataFrame,
    columns: List[str],
    random_state: Optional[int],
    max_rows: int = 1000,
) -> float:
    """
    Share of design points with no observed row nearby.

    Distances are Euclidean on columns scaled by their standard deviation.
    A point counts as supported when its nearest observed row is no farther
    than the 95th percentile of the observed rows' own nearest-neighbour
    distances (each row measured against the others).
    """
    from scipy.spatial import cKDTree

    obs = data[columns].to_numpy(dtype=float)
    obs = obs[~np.isnan(obs).any(axis=1)]
    if len(obs) < 3:
        return float("nan")
    if len(obs) > max_rows:
        rng = np.random.default_rng(random_state)
        obs = obs[rng.choice(len(obs), max_rows, replace=False)]
    sd = obs.std(axis=0)
    sd[sd < 1e-12] = 1.0
    obs_z = obs / sd
    pts_z = np.asarray(points, dtype=float) / sd
    tree = cKDTree(obs_z)
    own = tree.query(obs_z, k=2)[0][:, 1]
    radius = float(np.percentile(own, 95))
    d = tree.query(pts_z, k=1)[0]
    return float(np.mean(d > radius))
