"""
partial_effects: convenience wrapper for GAM partial effects and generic PDP fallback.

For GAM fits (gen_additive_mod / pygam engine) this extracts the spline smooth
curves directly from the fitted model — no re-running the pipeline, no SHAP, no
sampling noise.  For non-GAM fits it falls back to sklearn's
``partial_dependence`` (PDP) so the same call signature works everywhere.

Public API
----------
- ``partial_effects(fit, feature=None, grid_resolution=50)``
    Returns a tidy long-format DataFrame with columns:
    ``feature``, ``x_grid``, ``y_effect``, ``method``.

Notes on ALE (G26 sparse-data warning)
---------------------------------------
When Accumulated Local Effects are requested via the sensitivity API on sparse
data, the number of data points per ALE bin may be very small, making the
local effect estimate unreliable.  ``partial_effects`` does not run ALE itself
but the ALE engines in py_sensitivity can be directed here.  The warning logic
is documented at the bottom of this module for reference.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, List, Optional, Union

import numpy as np
import pandas as pd

from py_interpret.shap_engine import refuse_raw_path_explanation
from py_sensitivity import sensitivity, sensitivity_caveats

if TYPE_CHECKING:
    pass  # avoid heavy import cycle at module level


# ---------------------------------------------------------------------------
# Minimum-bin-size ALE warning helper (G26)
# ---------------------------------------------------------------------------
_ALE_MIN_BIN_SIZE = 10  # warn when any ALE bin has fewer points than this


def _check_ale_bin_sizes(data: pd.DataFrame, feature: str, n_bins: int = 20) -> None:
    """
    Emit a UserWarning when an ALE grid would produce bins that are too sparse.

    Parameters
    ----------
    data:
        The evaluation dataset (pre-baked, numeric).
    feature:
        Column name to bin.
    n_bins:
        Number of ALE intervals requested.

    The warning fires only when at least one bin would hold fewer than
    ``_ALE_MIN_BIN_SIZE`` observations.  Callers can suppress it with the
    standard ``warnings.filterwarnings`` mechanism.
    """
    if feature not in data.columns:
        return
    col = data[feature].dropna()
    n = len(col)
    if n == 0:
        return
    expected_per_bin = n / max(n_bins, 1)
    if expected_per_bin < _ALE_MIN_BIN_SIZE:
        warnings.warn(
            f"ALE on feature '{feature}': with {n} observations and {n_bins} bins "
            f"the expected bin size is {expected_per_bin:.1f} rows "
            f"(threshold: {_ALE_MIN_BIN_SIZE}).  ALE estimates may be unreliable "
            f"on sparse data.  Consider reducing n_bins or collecting more data.",
            UserWarning,
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------


def partial_effects(
    fit,
    feature: Optional[Union[str, List[str]]] = None,
    grid_resolution: int = 50,
    *,
    engine: str = "native",
) -> pd.DataFrame:
    """
    Extract partial / smooth effects for each feature in a fitted model.

    For **GAM** fits (``gen_additive_mod`` with ``pygam`` engine) the spline
    smooth curves are read directly from the fitted ``LinearGAM`` object via
    ``model.partial_dependence()``.  This gives you the exact marginal curve
    the model uses, not a post-hoc approximation.

    For all **other** fit types (linear regression, tree models, etc.) the
    function falls back to sklearn's
    ``sklearn.inspection.partial_dependence`` (PDP), which is a proper
    model-agnostic marginal expectation estimate.

    Parameters
    ----------
    fit:
        A ``ModelFit`` (from ``py_parsnip``) or ``WorkflowFit`` (from
        ``py_workflows``).  The model must already be fitted.
    feature:
        One or more feature names.  Pass ``None`` (default) to compute effects
        for all numeric predictors in the model.  For GAM fits, names must
        match the preprocessed column names stored in the blueprint.  For a
        ``WorkflowFit`` built on a recipe, the names and the ``x_grid`` values
        are those of the baked (preprocessed) columns the model was fitted on,
        e.g. the normalised scale after ``step_normalize``.
    grid_resolution:
        Number of equally-spaced grid points over each feature's range.
        Default: 50.
    engine:
        ``"native"`` (default) reads a GAM smooth or runs sklearn's partial
        dependence, which returns the average prediction on a 5th-95th
        percentile grid. ``"sensitivity"`` calls ``py_sensitivity`` PDP and
        returns that curve: quantile grid from min to max, centred so the
        curve mean is 0. The column is still ``y_effect``.

    Returns
    -------
    pd.DataFrame
        Long-format tidy frame with columns:

        - ``feature``  — predictor name
        - ``x_grid``   — feature value at that grid point
        - ``y_effect`` — partial effect (GAM smooth curve value *or* PDP value)
        - ``method``   — ``"gam_smooth"``, ``"pdp"``, or ``"pdp_sensitivity"``

    Raises
    ------
    ValueError
        If the fit object does not expose ``fit_data`` / ``blueprint`` (i.e. is
        not a standard py-tidymodels ``ModelFit`` or a ``WorkflowFit`` wrapping
        one), or if the PDP fallback could not be computed for any requested
        feature that the model has (the message names the reason).

    Examples
    --------
    >>> # GAM fit — direct spline curves
    >>> spec = gen_additive_mod().set_engine("pygam").set_mode("regression")
    >>> gam_fit = spec.fit(train_df, "sales ~ price + temp")
    >>> df = partial_effects(gam_fit)
    >>> df.head()
    #    feature     x_grid  y_effect    method
    # 0  price    12.5    108.3   gam_smooth
    # ...

    >>> # Linear regression — PDP fallback
    >>> spec = linear_reg()
    >>> fit = spec.fit(train_df, "sales ~ price + temp")
    >>> df = partial_effects(fit, feature="price")

    >>> # WorkflowFit — uses the baked predictor names
    >>> wf_fit = wf.fit(train_df)
    >>> df = partial_effects(wf_fit, feature="price", grid_resolution=100)
    """
    if engine not in ("native", "sensitivity"):
        raise ValueError("engine must be 'native' or 'sensitivity', got {0!r}.".format(engine))

    # Raw-path fits have no forge-able model matrix for the native path.
    # engine='sensitivity' is the adapter, so it is allowed through.
    if engine == "native":
        refuse_raw_path_explanation(fit, action="partial_effects()")

    # ------------------------------------------------------------------
    # Unwrap WorkflowFit -> ModelFit if needed
    # ------------------------------------------------------------------
    # py_workflows.WorkflowFit wraps a ModelFit in .fit
    model_fit = _resolve_model_fit(fit)

    if model_fit is None:
        raise ValueError(
            "partial_effects() requires a ModelFit or WorkflowFit object with "
            "a fitted model accessible via .fit_data['model'] and a .blueprint.  "
            f"Received: {type(fit)}"
        )

    model = model_fit.fit_data.get("model") if hasattr(model_fit, "fit_data") else None
    if engine == "sensitivity":
        requested = None
        if isinstance(feature, str):
            requested = [feature]
        elif feature is not None:
            requested = list(feature)
        return _sensitivity_partial_effects(model_fit, requested, grid_resolution)

    if model is None:
        raise ValueError(
            "partial_effects(): fit_data['model'] is None.  "
            "The model may not have been fitted yet."
        )

    # ------------------------------------------------------------------
    # Determine feature list
    # ------------------------------------------------------------------
    _CONSTANT_COLS = frozenset(("Intercept", "const", "intercept"))

    blueprint = getattr(model_fit, "blueprint", None)
    if blueprint is not None and hasattr(blueprint, "column_order"):
        all_features: List[str] = [c for c in blueprint.column_order if c not in _CONSTANT_COLS]
    else:
        # Fall back to X_train column names
        X_train = model_fit.fit_data.get("X_train") if hasattr(model_fit, "fit_data") else None
        if X_train is not None and hasattr(X_train, "columns"):
            all_features = [c for c in X_train.columns if c not in _CONSTANT_COLS]
        else:
            raise ValueError(
                "partial_effects(): cannot determine feature names — no blueprint "
                "column_order and no X_train DataFrame in fit_data.  "
                "Pass 'feature=' explicitly."
            )

    if feature is None:
        features_to_plot = all_features
    elif isinstance(feature, str):
        features_to_plot = [feature]
    else:
        features_to_plot = list(feature)

    # ------------------------------------------------------------------
    # Route: GAM smooth vs generic PDP
    # ------------------------------------------------------------------
    model_type = getattr(getattr(model_fit, "spec", None), "model_type", "")
    engine_name = getattr(getattr(model_fit, "spec", None), "engine", "")
    is_gam = model_type == "gen_additive_mod" and engine_name == "pygam"

    if is_gam:
        return _gam_partial_effects(
            model_fit, model, features_to_plot, all_features, grid_resolution
        )
    else:
        return _pdp_partial_effects(
            model_fit, model, features_to_plot, all_features, grid_resolution
        )


# ---------------------------------------------------------------------------
# GAM path
# ---------------------------------------------------------------------------


def _gam_partial_effects(
    model_fit,
    model,
    features_to_plot: List[str],
    all_features: List[str],
    grid_resolution: int,
) -> pd.DataFrame:
    """Extract smooth curves directly from a fitted pygam LinearGAM."""
    X_train = model_fit.fit_data.get("X_train")
    X_array = X_train.values if isinstance(X_train, pd.DataFrame) else np.array(X_train)
    # Full column list (may include Intercept at index 0) — used for correct
    # term indexing into model.partial_dependence().
    if isinstance(X_train, pd.DataFrame):
        full_col_list = list(X_train.columns)
    else:
        full_col_list = list(all_features)  # best-effort fallback

    rows = []
    for feat_name in features_to_plot:
        # Resolve term index against the *full* column list (including Intercept)
        if feat_name in full_col_list:
            feat_idx = full_col_list.index(feat_name)
        elif feat_name in all_features:
            feat_idx = all_features.index(feat_name)
        else:
            warnings.warn(
                f"partial_effects(): feature '{feat_name}' not found in model "
                f"blueprint.  Skipping.  Available: {all_features}",
                UserWarning,
                stacklevel=2,
            )
            continue

        if feat_idx >= X_array.shape[1]:
            continue

        x_min = float(X_array[:, feat_idx].min())
        x_max = float(X_array[:, feat_idx].max())
        grid = np.linspace(x_min, x_max, grid_resolution)

        try:
            y_vals = model.partial_dependence(term=feat_idx, X=grid)
        except (ValueError, IndexError, AttributeError, TypeError):
            # Older pygam API: pass a full mesh grid
            try:
                XX = np.tile(X_array.mean(axis=0), (grid_resolution, 1))
                XX[:, feat_idx] = grid
                y_vals = model.partial_dependence(feat_idx, XX)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"partial_effects(): failed to compute GAM partial dependence "
                    f"for '{feat_name}': {exc}.  Skipping.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

        y_vals = np.asarray(y_vals).ravel()
        if len(y_vals) != grid_resolution:
            y_vals = y_vals[:grid_resolution] if len(y_vals) > grid_resolution else y_vals

        for x_val, y_val in zip(grid[: len(y_vals)], y_vals):
            rows.append(
                {
                    "feature": feat_name,
                    "x_grid": x_val,
                    "y_effect": y_val,
                    "method": "gam_smooth",
                }
            )

    return pd.DataFrame(rows, columns=["feature", "x_grid", "y_effect", "method"])


# ---------------------------------------------------------------------------
# PDP fallback
# ---------------------------------------------------------------------------


def _pdp_partial_effects(
    model_fit,
    model,
    features_to_plot: List[str],
    all_features: List[str],
    grid_resolution: int,
) -> pd.DataFrame:
    """Generic PDP fallback using sklearn.inspection.partial_dependence."""
    try:
        from sklearn.inspection import partial_dependence as _sklearn_pdp
    except ImportError:
        raise ImportError(
            "partial_effects() requires scikit-learn for non-GAM models.  "
            "Install with: pip install scikit-learn>=1.3"
        )

    X_train = model_fit.fit_data.get("X_train") if hasattr(model_fit, "fit_data") else None
    if X_train is None:
        raise ValueError(
            "partial_effects() PDP fallback requires training data in "
            "fit_data['X_train'].  This is stored automatically for standard "
            "py-parsnip fits."
        )

    # The model was fitted on every column of X_train, including a constant
    # ``Intercept`` column where the engine keeps one (xgboost, lightgbm,
    # statsmodels).  The matrix handed to the model therefore keeps all columns;
    # constant columns are only excluded from the features that can be requested.
    if hasattr(X_train, "columns"):
        full_cols = list(X_train.columns)
    else:
        X_train = pd.DataFrame(np.asarray(X_train), columns=list(all_features))
        full_cols = list(all_features)
    available_cols = [c for c in full_cols if c not in ("Intercept", "const", "intercept")]

    if not hasattr(model, "predict"):
        raise ValueError(
            f"partial_effects() PDP fallback: the fitted model in fit_data['model'] "
            f"({type(model).__name__}) has no predict() method, so partial dependence "
            f"cannot be computed for it.  Use fit.sensitivity(method='pdp') instead, "
            f"which predicts through the fit."
        )
    # sklearn's partial_dependence only accepts scikit-learn estimators.  Other
    # fitted models (e.g. statsmodels results) get the same brute-force average
    # computed here from model.predict().
    use_sklearn = hasattr(model, "fit")

    rows = []
    failures = []
    for feat_name in features_to_plot:
        if feat_name not in available_cols:
            warnings.warn(
                f"partial_effects(): feature '{feat_name}' not found in X_train "
                f"columns.  Skipping.  Available: {available_cols}",
                UserWarning,
                stacklevel=2,
            )
            continue

        feat_idx = full_cols.index(feat_name)

        try:
            if use_sklearn:
                # sklearn >= 1.3 returns a Bunch; older returns a tuple
                result = _sklearn_pdp(
                    model,
                    X_train,
                    features=[feat_idx],
                    grid_resolution=grid_resolution,
                    kind="average",
                )
                if hasattr(result, "average"):
                    y_vals = result.average[0]
                    grid = result.grid_values[0]
                else:
                    y_vals, grid_list = result
                    grid = grid_list[0]
                    y_vals = y_vals[0]
            else:
                grid, y_vals = _brute_partial_dependence(model, X_train, feat_name, grid_resolution)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"'{feat_name}': {exc}")
            warnings.warn(
                f"partial_effects() PDP failed for '{feat_name}': {exc}.  " f"Skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue

        y_vals = np.asarray(y_vals).ravel()
        grid = np.asarray(grid).ravel()

        for x_val, y_val in zip(grid, y_vals):
            rows.append(
                {
                    "feature": feat_name,
                    "x_grid": x_val,
                    "y_effect": y_val,
                    "method": "pdp",
                }
            )

    if not rows and failures:
        raise ValueError(
            f"partial_effects() PDP fallback could not be computed for any requested "
            f"feature of this {type(model).__name__} fit: " + "; ".join(failures) + ".  "
            f"Use fit.sensitivity(method='pdp') instead, which predicts through the fit."
        )

    frame = pd.DataFrame(rows, columns=["feature", "x_grid", "y_effect", "method"])
    numeric = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    frame.attrs["caveats"] = sensitivity_caveats("pdp", numeric, features=available_cols)
    frame.attrs["pdp_scale"] = "average_prediction"
    return frame


def _brute_partial_dependence(model, X_train: pd.DataFrame, feat_name: str, grid_resolution: int):
    """Average ``model.predict`` over ``X_train`` with one column held at each grid value.

    The grid follows sklearn's ``partial_dependence`` defaults: the unique values
    when there are fewer than ``grid_resolution`` of them, otherwise
    ``grid_resolution`` equally spaced points between the 5th and 95th percentiles.
    """
    values = np.asarray(X_train[feat_name], dtype=float)
    values = values[~np.isnan(values)]
    uniques = np.unique(values)
    if len(uniques) < grid_resolution:
        grid = uniques
    else:
        low, high = np.percentile(values, [5, 95])
        grid = np.linspace(low, high, grid_resolution)

    y_vals = []
    X_eval = X_train.copy()
    for value in grid:
        X_eval[feat_name] = value
        y_vals.append(float(np.mean(np.asarray(model.predict(X_eval), dtype=float))))
    return grid, np.asarray(y_vals)


# ---------------------------------------------------------------------------
# Helper: resolve ModelFit from any supported wrapper
# ---------------------------------------------------------------------------


def _outcome_name(model_fit) -> Optional[str]:
    roles = getattr(getattr(model_fit, "blueprint", None), "roles", None) or {}
    outcome = roles.get("outcome") or ()
    return str(outcome[0]) if outcome else None


def _sensitivity_partial_effects(model_fit, features: Optional[List[str]], grid_resolution: int):
    """Centred PDP from ``py_sensitivity``, in the ``partial_effects`` columns."""
    raw = (
        model_fit.fit_data.get("original_training_data") if hasattr(model_fit, "fit_data") else None
    )
    target = _outcome_name(model_fit)
    if not isinstance(raw, pd.DataFrame):
        X_train = model_fit.fit_data.get("X_train") if hasattr(model_fit, "fit_data") else None
        y_train = model_fit.fit_data.get("y_train") if hasattr(model_fit, "fit_data") else None
        if not isinstance(X_train, pd.DataFrame) or y_train is None:
            raise ValueError(
                "partial_effects(engine='sensitivity') needs the training frame "
                "stored on the fit (original_training_data, or X_train and y_train)."
            )
        target = target or "y"
        raw = X_train.copy()
        raw[target] = np.asarray(y_train).ravel()

    result = sensitivity(
        model_fit,
        raw,
        method="pdp",
        variables=features,
        target=target,
        grid_resolution=grid_resolution,
        caveats=True,
    )
    curves = result.curves
    if curves is None or len(curves) == 0:
        raise ValueError(
            "py_sensitivity PDP returned no curve for this fit. "
            "Call fit.sensitivity(data, method='pdp') for the underlying result."
        )
    frame = pd.DataFrame(
        {
            "feature": curves["feature"].to_numpy(),
            "x_grid": curves["feature_value"].to_numpy(dtype=float),
            "y_effect": curves["effect"].to_numpy(dtype=float),
            "method": "pdp_sensitivity",
        }
    )
    frame.attrs["caveats"] = list((result.metadata or {}).get("caveats") or [])
    frame.attrs["pdp_scale"] = "centred"
    return frame


def _resolve_model_fit(fit):
    """Return the underlying ModelFit from a ModelFit or WorkflowFit (else None)."""
    # Direct ModelFit
    if hasattr(fit, "fit_data") and hasattr(fit, "blueprint"):
        return fit

    # WorkflowFit keeps its parsnip ModelFit in the ``fit`` field
    # (``extract_fit_parsnip()`` returns the same object).  ``fit_result`` is
    # kept for wrappers that used the older name.
    for attr in ("fit", "fit_result"):
        inner = getattr(fit, attr, None)
        if inner is not None and hasattr(inner, "fit_data") and hasattr(inner, "blueprint"):
            return inner

    return None
