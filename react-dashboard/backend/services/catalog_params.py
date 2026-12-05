"""Catalog → factory param coercion shared by the executor and residuals.

DASH-EXEC-GOD slice 3: extracted from ``workflow_executor.py``. Public
executor entrypoints are unchanged; ``workflow_executor.py`` re-exports
these names so existing imports
(``from services.workflow_executor import coerce_model_params`` /
``ENGINE_EXTRA_ARGS`` / ``CAUSAL_MODEL_TYPES`` /
``EXECUTOR_HANDLED_MODEL_PARAMS`` / ``_parse_int_list``) keep working.

``MODEL_FACTORIES`` stays on the executor. This module never imports it
at module level (that would cycle: the executor imports us). The
``recursive_reg`` branch lazy-imports the table only when a string
``base_model`` needs resolving.

Bake-preview (``api/routes/recipes.py``) imports ``_parse_int_list``
from this module directly so lag/lead parsing cannot drift from the
coercion helper the executor uses.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from py_parsnip.models.linear_reg import linear_reg

logger = logging.getLogger(__name__)


# Causal model types. Their engines require a binary column literally named
# `treatment` in the training data; the dashboard exposes a `treatment_col`
# model param that the EXECUTOR consumes (renaming the user's column to
# `treatment` before fitting) — it must never reach the model factory.
CAUSAL_MODEL_TYPES = {
    "causal_forest",
    "slearner_reg",
    "tlearner_reg",
    "xlearner_reg",
    "rlearner_reg",
}

# Params consumed by the executor itself, never by a factory.
# ``mode`` and ``quantile_levels`` are applied with ``ModelSpec.set_mode``.
EXECUTOR_HANDLED_MODEL_PARAMS = {"treatment_col", "mode", "quantile_levels"}

# Params honored by the ENGINE via ``spec.args`` but absent from the factory
# signature.  Several py_parsnip factories and their engines drifted: the
# engine reads these keys with ``args.get(...)`` while the factory either does
# not accept them as kwargs, or stores the factory's own kwargs under keys the
# engine never reads (e.g. ets_boost's ``seasonal`` / ``seasonal_period`` vs the
# engine's ``season`` / ``season_period``; gam_boost's ``n_splines`` /
# ``select_features`` vs the engine's ``adjust_deg_free`` / ``select_splines``;
# tbats_reg's ``seasonal_period`` vs the engine's ``seasonal_periods``).  The
# executor routes ONLY those genuinely-unmapped keys through
# ``ModelSpec.set_args()`` after the factory call so the dashboard knobs take
# effect.  Verified against the engine sources AND the current factory
# signatures (2026-06-14): the shared XGBoost stage-2 knobs (min_n, sample_size,
# mtry, loss_reduction, stop_iter) are now accepted by the ets_boost / gam_boost
# factories under the SAME keys the engine reads, so they pass through the
# factory call directly and MUST NOT be duplicated here (the parity test
# ``test_extra_args_do_not_overlap_factory_signature`` enforces this — an entry
# that also exists in the factory signature is stale).  Engine reads:
#   - hybrid_ets_xgboost reads: season, season_period, damping, smooth_level,
#     smooth_trend, smooth_seasonal (these factory kwargs are absent / dead, so
#     they still need set_args routing)
#   - hybrid_gam_xgboost reads: adjust_deg_free, select_splines (the factory's
#     n_splines / select_features map to these engine keys via coerce, so they
#     still need set_args routing)
#   - hybrid_auto_arima_boost reads: stop_iter (arima_boost factory has no
#     stop_iter kwarg)
#   - statsforecast_tbats reads: seasonal_periods (plural; factory kwarg is the
#     singular seasonal_period)
ENGINE_EXTRA_ARGS = {
    "ets_boost": {
        "season",
        "season_period",
        "damping",
        "smooth_level",
        "smooth_trend",
        "smooth_seasonal",
    },
    "gam_boost": {
        "adjust_deg_free",
        "select_splines",
    },
    "arima_boost": {"stop_iter"},
    "tbats_reg": {"seasonal_periods"},
    # dynamic_reg's factory signature is (prior_coef_drift, prior_sigma,
    # engine) only -- draws/chains/tune/target_accept are MCMC-runtime
    # knobs meant to be set via ModelSpec.set_engine()/.set_args(), not
    # constructor kwargs (see py_parsnip/models/dynamic_reg.py's own
    # docstring example). The dashboard catalog (api/routes/models.py)
    # exposes exactly these 4 as tunable params, so route them through
    # set_args() -- the pymc_dynamic_reg engine already reads them from
    # spec.args (fit_raw: args.get("draws", ...) etc).
    "dynamic_reg": {"draws", "chains", "tune", "target_accept"},
    # panel_reg factory is (random_effects, penalty, intercept, engine);
    # slope_var is engine-only via ModelSpec.set_args().
    "panel_reg": {"slope_var"},
    # boost_tree's factory covers the cross-engine params (trees/tree_depth/
    # learn_rate/...). Structural constraints and the compute device are
    # XGBoost-specific, so the xgboost engine reads them from spec.args.
    "boost_tree": {"monotone_constraints", "interaction_constraints", "device"},
    # adam_reg's factory is (error, trend, season, distribution, orders,
    # engine). Everything else smooth.ADAM accepts is engine-only: the
    # smooth_adam engine reads seasonal_period (-> ADAM `lags`) and the
    # _ENGINE_PASSTHROUGH keys (ic, loss, constant, bounds, ...) straight off
    # spec.args. The dashboard catalog exposes seasonal_period + ic.
    "adam_reg": {"seasonal_period", "ic"},
    # PyMC engines on established models (W3-B): the factories have no MCMC
    # kwargs, so the sampler knobs (and the pymc-only garch_in_mean /
    # trend_type engine args) are routed through set_args(); the pymc engines
    # read them from spec.args, other engines ignore them.
    "stoch_vol_reg": {"draws", "chains", "tune", "target_accept"},
    # linear_reg's factory is (penalty, mixture, intercept, engine); the
    # pymc / pymc_hierarchical engines (py_bayes) read the sampler knobs from
    # spec.args. Without this entry they reached linear_reg() as kwargs and
    # the model could not be created.
    "linear_reg": {"draws", "chains", "tune", "target_accept"},
    "arima_reg": {"draws", "chains", "tune", "target_accept"},
    "garch_reg": {"draws", "chains", "tune", "target_accept", "garch_in_mean"},
    "exp_smoothing": {"draws", "chains", "tune", "target_accept", "trend_type"},
    "mars": {"draws", "chains", "tune", "target_accept"},
    "gen_additive_mod": {"draws", "chains", "tune", "target_accept"},
}


def _parse_int_list(value) -> Optional[List[int]]:
    """Coerce ``12`` / ``"12"`` / ``"12,24"`` / ``[12, 24]`` to a list of ints."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace("[", "").replace("]", "").split(",")]
        return [int(float(p)) for p in parts if p]
    return [int(value)]


def coerce_model_params(model_type: str, fixed_params: Dict[str, Any]):
    """Map dashboard/catalog param names onto the real py_parsnip factory
    signatures (ultra-review 04-H1).

    Returns ``(model_type, factory_params, extra_args)`` where
    ``factory_params`` are passed to the model factory and ``extra_args`` are
    applied afterwards via ``ModelSpec.set_args()`` (engine-honored args the
    factory does not accept — see ENGINE_EXTRA_ARGS).

    This function is the single place where catalog→factory param-name drift
    is reconciled; the catalog parity tests
    (react-dashboard/tests/test_catalog_parity.py) round-trip every catalog
    entry through it and the real factory, so any future drift fails CI.
    """
    params = dict(fixed_params)

    # Executor-handled plumbing params never reach the factory.
    for key in EXECUTOR_HANDLED_MODEL_PARAMS:
        params.pop(key, None)

    # Parse quantiles from comma-separated string to list of floats
    # (frontend sends "0.1,0.5,0.9" but boost_tree expects List[float]).
    if "quantiles" in params and isinstance(params["quantiles"], str):
        try:
            q_str = params["quantiles"].strip().strip("[]")
            params["quantiles"] = [float(q.strip()) for q in q_str.split(",") if q.strip()]
        except ValueError:
            logger.warning(f"Could not parse quantiles '{params['quantiles']}', removing param")
            del params["quantiles"]

    # M-09 / L-01: deprecated model redirect.
    if model_type == "sarimax_reg":
        logger.warning(
            "sarimax_reg is deprecated. Redirecting to arima_reg, "
            "which supports all SARIMAX functionality."
        )
        model_type = "arima_reg"

    if model_type == "exp_smoothing":
        for key in ("trend", "season", "error"):
            if params.get(key) == "none":
                params[key] = None
        # Normalize common param name variations
        if "season_period" in params and "seasonal_period" not in params:
            params["seasonal_period"] = params.pop("season_period")
        # The statsmodels exp_smoothing engine does not read smooth_* args —
        # drop them rather than crash the factory (04-H1).
        for key in ("smooth_level", "smooth_trend", "smooth_seasonal"):
            if params.pop(key, None) is not None:
                logger.warning(
                    f"exp_smoothing: dropping unsupported param '{key}' "
                    "(not honored by the statsmodels engine)"
                )

    if model_type == "ets_boost":
        # H-D2: mirror exp_smoothing coercion for the ETS component of ets_boost
        for key in ("trend", "season", "seasonal"):
            if params.get(key) == "none":
                params[key] = None
        # The hybrid_ets_xgboost engine reads `season` / `season_period` from
        # spec.args (NOT the factory's `seasonal` / `seasonal_period`).
        if "seasonal" in params and "season" not in params:
            params["season"] = params.pop("seasonal")
        else:
            params.pop("seasonal", None)
        if "seasonal_period" in params and "season_period" not in params:
            params["season_period"] = params.pop("seasonal_period")
        else:
            params.pop("seasonal_period", None)

    if model_type == "gam_boost":
        # The hybrid_gam_xgboost engine reads `adjust_deg_free` /
        # `select_splines` from spec.args; the factory's `n_splines` /
        # `select_features` kwargs are stored under keys the engine ignores.
        if "n_splines" in params and "adjust_deg_free" not in params:
            params["adjust_deg_free"] = params.pop("n_splines")
        if "select_features" in params and "select_splines" not in params:
            params["select_splines"] = params.pop("select_features")

    if model_type == "stl_boost":
        # Factory param is `season_period` (no "al"); normalize the common
        # `seasonal_period` variant the frontend used to send (04-H1).
        if "seasonal_period" in params and "season_period" not in params:
            params["season_period"] = params.pop("seasonal_period")

    if model_type == "tbats_reg":
        # Factory param is `seasonal_period` (Optional[List[int]]); the
        # statsforecast engine reads `seasonal_periods` (plural) from
        # spec.args. Accept either name, coerce to a list of ints, and route
        # to BOTH so the knob works today and survives a py_parsnip fix.
        raw = params.pop("seasonal_periods", params.pop("seasonal_period", None))
        periods = _parse_int_list(raw)
        if periods is not None:
            params["seasonal_period"] = periods
            params["seasonal_periods"] = periods

    if model_type == "adam_reg":
        # The factory takes ARIMA orders as ONE `orders` dict, but the catalog
        # exposes three scalar ints (mirroring arima_reg's names) because the
        # dashboard param types have no dict. Fold them back here; an all-zero
        # (p, d, q) means "no ARIMA component", which is `orders=None`.
        p = params.pop("non_seasonal_ar", None)
        d = params.pop("non_seasonal_differences", None)
        q = params.pop("non_seasonal_ma", None)
        if any(v is not None for v in (p, d, q)):
            ar, i, ma = int(p or 0), int(d or 0), int(q or 0)
            if (ar, i, ma) != (0, 0, 0):
                params["orders"] = {"ar": ar, "i": i, "ma": ma}
        # error/trend/season/distribution need no renaming: the factory's own
        # _resolve_component already accepts "auto"/"none"/"additive"/
        # "multiplicative"/"damped_*", and _resolve_distribution accepts
        # "default" and every friendly distribution name the catalog offers.

    if model_type == "theta_reg":
        if params.pop("theta", None) is not None:
            logger.warning(
                "theta_reg: dropping unsupported param 'theta' "
                "(the statsforecast theta engine has no theta knob; "
                "use decomposition_type / seasonal_period)"
            )

    if model_type == "prophet_boost":
        if params.pop("stop_iter", None) is not None:
            logger.warning(
                "prophet_boost: dropping unsupported param 'stop_iter' "
                "(the hybrid_prophet_xgboost engine has no early stopping)"
            )

    if model_type == "naive_bayes":
        # parsnip-style factory param is `smoothness` (the sklearn engine maps
        # it to GaussianNB var_smoothing).
        if "var_smoothing" in params and "smoothness" not in params:
            params["smoothness"] = params.pop("var_smoothing")

    if model_type == "panel_reg":
        # Map frontend random_effects values: "none" → None, bool True → "intercept", bool False → None
        re_val = params.get("random_effects")
        if re_val == "none" or re_val is False:
            params["random_effects"] = None
        elif re_val is True:
            params["random_effects"] = "intercept"

    if model_type == "recursive_reg":
        # The factory REQUIRES base_model (a ModelSpec). The dashboard cannot
        # supply a Python object; accept a model-type string and default to
        # linear_reg (caught by the catalog parity test — recursive_reg was
        # previously unrunnable from the dashboard).
        # Lazy-import MODEL_FACTORIES: this module is imported by the
        # executor, so a module-level import would cycle. linear_reg is a
        # leaf and is imported at the top of this file.
        base = params.get("base_model")
        if base is None or isinstance(base, str):
            from services.workflow_executor import MODEL_FACTORIES

            base_factory = MODEL_FACTORIES.get(str(base)) if base else None
            params["base_model"] = (base_factory or linear_reg)()

    # Split off engine-honored extras the factory cannot accept.
    extra_keys = ENGINE_EXTRA_ARGS.get(model_type, set())
    extra_args = {k: params.pop(k) for k in list(params) if k in extra_keys}

    return model_type, params, extra_args
