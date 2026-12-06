"""Feature Selection page service.

All logic for the standalone Feature Selection page lives here; the router in
``api/routes/feature_selection.py`` is a thin wrapper.

Design rules (see ``.claude_plans/feature_selection_page_contract.md``):

* Every score, kept and dropped column comes from a real ``py_recipes`` step
  ``prep()``/``bake()`` call. Nothing is fabricated.
* Each method runs in its own ``spawn`` process, so a method that crashes the
  interpreter (a segfault in a native library, an out-of-memory kill) takes
  down only that process. The child entry point is module-level and returns a
  plain dict. There is no row cap and no per-method deadline. An operator can
  set ``FEATURE_SELECTION_MAX_RUN_SECONDS`` (0, the default, means no limit):
  a run that reaches it is stopped like a cancelled one and reports
  ``timed_out=True``.
* A run is a list of tasks: one full-data run per method, plus one run per
  stability fold when folds are requested. A thread pool runs the tasks, each
  in its own process, ``n_jobs`` at a time.
* A failing method is reported as a per-method ``status="error"``; it never
  fails the whole request.
* A run that carries a ``run_id`` can be cancelled by a second request. Its
  live child processes are terminated, no further task starts, and the tasks
  that did not finish are reported as ``status="cancelled"``.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import multiprocessing
import os
import queue
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from services import feature_selection_objects as objects
from services.feature_selection_catalogue import load_feature_selection_catalogue
from services.feature_selection_objects import ObjectParam, ObjectParamError

MAX_METHODS = 25
MAX_CORRELATION_COLUMNS = 60
EDA_HISTOGRAM_BINS = 20
MAX_WARNINGS_PER_METHOD = 20
#: Seconds between checks on a running child process.
_POLL_SECONDS = 0.25

#: Steps whose ``prep()`` imports optional packages; step -> import names.
#: py_recipes has no optional-dependency registry, so this map is kept by hand.
_OPTIONAL_DEPENDENCIES: Dict[str, Tuple[str, ...]] = {
    "step_select_psi": ("feature_engine",),
    "step_select_smart_corr": ("feature_engine",),
    "step_select_hsic_lasso": ("pyHSICLasso",),
    "step_select_powershap": ("powershap",),
    "step_select_shaprfecv": ("probatus",),
    "step_select_shap": ("shap",),
    "step_select_purged_background_shap": ("shap",),
    "step_select_knockoff": ("knockpy",),
    "step_select_sgl": ("asgl",),
    "step_select_sage": ("sage",),
    "step_safe": ("ruptures", "kneed"),
    "step_safe_v2": ("ruptures",),
    # With its default settings the step trains a policy network.
    "step_select_genetic_rl": ("torch",),
}

#: A nested step that keeps the predictors correlated with the outcome: cheap,
#: deterministic and accepted by every step that wraps another step.
_CORR_WITH_OUTCOME: Dict[str, Any] = {
    "step": "step_select_corr",
    "params": {"method": "outcome", "threshold": 0.3},
}
_RANDOM_FOREST: Dict[str, Any] = {"estimator": "random_forest", "params": {}}
_GRADIENT_BOOSTING: Dict[str, Any] = {"estimator": "gradient_boosting", "params": {}}

#: Nested steps a wrapping step accepts, each list checked by running the
#: wrapper around the step on real data and comparing with the step alone.
#: A step is listed for a wrapper only when the wrapper used its selection.
_NESTED_FOR_STABILITY: Tuple[str, ...] = (
    "step_vif",
    "step_select_corr",
    "step_select_corr_cluster",
    "step_filter_anova",
    "step_filter_rf_importance",
    "step_filter_mutual_info",
    "step_pvalue",
    "step_select_probe",
    "step_select_lofo",
    "step_select_block_permutation",
    "step_select_fold_aware_importance",
    "step_select_knockoff",
    "step_select_stability",
    "step_select_lasso",
    "step_select_elastic_net",
    "step_select_stepwise",
    "step_select_granger",
    "step_select_ensemble",
    "step_select_screening",
    "step_select_monotonic",
)
#: step_select_two_stage chains ``prep`` and ``bake``, so it takes any
#: selection step that drops columns; steps that build new columns are left out.
_NESTED_FOR_TWO_STAGE: Tuple[str, ...] = (
    "step_zv",
    "step_nzv",
    "step_lincomb",
    "step_filter_missing",
    "step_vif",
    "step_select_psi",
    "step_select_variance_threshold",
    "step_select_stationary",
    "step_select_seasonal",
    "step_select_corr",
    "step_select_corr_cluster",
    "step_select_smart_corr",
    "step_filter_anova",
    "step_filter_rf_importance",
    "step_filter_mutual_info",
    "step_pvalue",
    "step_select_univariate",
    "step_select_probe",
    "step_mrmr",
    "step_select_hsic_lasso",
    "step_select_lofo",
    "step_boruta",
    "step_rfe",
    "step_vip",
    "step_select_powershap",
    "step_select_shaprfecv",
    "step_select_block_permutation",
    "step_select_fold_aware_importance",
    "step_select_knockoff",
    "step_select_stability",
    "step_select_consensus_boruta",
    "step_select_lasso",
    "step_select_ridge",
    "step_select_elastic_net",
    "step_select_sgl",
    "step_select_stepwise",
    "step_select_granger",
    "step_select_autocorr_filter",
    "step_select_ensemble",
    "step_select_screening",
    "step_select_monotonic",
)
_NESTED_FOR_AGGREGATOR: Tuple[str, ...] = (
    "step_vif",
    "step_select_corr_cluster",
    "step_filter_anova",
    "step_filter_rf_importance",
    "step_filter_mutual_info",
    "step_pvalue",
    "step_select_probe",
    "step_select_lofo",
    "step_select_block_permutation",
    "step_select_fold_aware_importance",
    "step_select_knockoff",
    "step_select_stability",
    "step_select_lasso",
    "step_select_elastic_net",
    "step_select_stepwise",
    "step_select_granger",
    "step_select_ensemble",
    "step_select_screening",
    "step_select_monotonic",
)
_NESTED_FOR_GROUPED: Tuple[str, ...] = (
    "step_select_corr",
    "step_select_corr_cluster",
    "step_select_fold_aware_importance",
)

#: Object parameters the page can set; step -> parameter -> how it is built.
#: Every entry here was run end to end on real data with a built object.
_OBJECT_PARAMS: Dict[str, Dict[str, ObjectParam]] = {
    "step_select_shap": {
        "model": ObjectParam(
            "estimator",
            _RANDOM_FOREST,
            family="regressor",
            description="Regressor whose SHAP values rank the columns (fitted per fold).",
        )
    },
    "step_select_permutation": {
        "model": ObjectParam(
            "estimator",
            _RANDOM_FOREST,
            family="regressor",
            description="Regressor whose permutation importance ranks the columns.",
        )
    },
    "step_select_sage": {
        "estimator": ObjectParam(
            "estimator",
            _RANDOM_FOREST,
            family="regressor",
            fitted=True,
            fit_on_arrays=True,
            description=(
                "Regressor explained by SAGE; fitted on the candidate columns before the step."
            ),
        )
    },
    "step_safe": {
        "surrogate_model": ObjectParam(
            "estimator",
            _GRADIENT_BOOSTING,
            family="regressor",
            description="Surrogate model; the step fits it.",
        )
    },
    "step_safe_v2": {
        "surrogate_model": ObjectParam(
            "estimator",
            _GRADIENT_BOOSTING,
            family="regressor",
            description="Surrogate model; the step fits it.",
        )
    },
    "step_eix": {
        "tree_model": ObjectParam(
            "estimator",
            {"estimator": "xgboost", "params": {}},
            family="boosted_trees",
            fitted=True,
            description=(
                "Boosted tree ensemble whose trees the step reads; fitted on the "
                "candidate columns before the step."
            ),
        )
    },
    "step_select_genetic_algorithm": {
        "model": ObjectParam(
            "estimator",
            {"estimator": "linear_reg", "params": {}},
            family="model_spec",
            description="Model specification that scores each candidate subset.",
        )
    },
    "step_select_ts_cv": {
        "cv": ObjectParam(
            "cv",
            {"splitter": "time_series_split", "params": {}},
            family="splitter",
            description="Splitter whose folds the importances are computed on.",
        )
    },
    "step_select_ts_stability": {
        "base_step": ObjectParam(
            "step",
            _CORR_WITH_OUTCOME,
            steps=_NESTED_FOR_STABILITY,
            description="Selection step run on each rolling fold.",
        )
    },
    "step_select_genetic_rl": {
        "ga_step": ObjectParam(
            "step",
            {"step": "step_select_genetic_algorithm", "params": {}},
            steps=("step_select_genetic_algorithm",),
            description="Genetic algorithm step whose mutation the policy replaces.",
        )
    },
    "step_select_two_stage": {
        "first": ObjectParam(
            "step",
            {"step": "step_vif", "params": {}},
            steps=_NESTED_FOR_TWO_STAGE,
            description="Selection step run first.",
        ),
        "second": ObjectParam(
            "step",
            {"step": "step_select_lasso", "params": {}},
            steps=_NESTED_FOR_TWO_STAGE,
            description="Selection step run on the columns the first one kept.",
        ),
    },
    "step_select_aggregator": {
        "steps": ObjectParam(
            "steps",
            [
                {"step": "step_select_lasso", "params": {}},
                {"step": "step_filter_rf_importance", "params": {}},
                {"step": "step_pvalue", "params": {}},
            ],
            steps=_NESTED_FOR_AGGREGATOR,
            prepared=True,
            description="Selection steps whose kept columns are combined; each is prepared first.",
        )
    },
    "step_select_grouped": {
        "global_step": ObjectParam(
            "step",
            _CORR_WITH_OUTCOME,
            steps=_NESTED_FOR_GROUPED,
            description="Selection step run on the pooled panel.",
        )
    },
}

#: Parameters filled from the page's column roles; step -> parameter -> role.
_ROLE_PARAMS: Dict[str, Dict[str, str]] = {"step_select_grouped": {"group_col": "group"}}

_NEEDS_GROUP_REASON = "needs a group column: choose one under Column roles"

#: Deepest nesting of steps inside steps a request may carry.
_MAX_NESTING = 2

_FILTER_CUTOFF_KEYS: Tuple[str, ...] = ("threshold", "top_n", "top_p")
_SCREENING_CUTOFF_KEYS: Tuple[str, ...] = ("refined_top_n", "refined_threshold")


def _keep_half_by_share(n_candidates: int) -> Dict[str, Any]:
    return {"top_p": 0.5}


def _keep_half_by_count(n_candidates: int) -> Dict[str, Any]:
    return {"refined_top_n": max(1, int(math.ceil(n_candidates / 2.0)))}


#: Steps that raise unless a cutoff is given. When the user sets none of the
#: step's cutoff parameters, the run keeps half of the candidates. This is a
#: per-step map, not a signature rule: step_select_univariate has the same
#: all-None cutoff signature and runs without one.
_DEFAULT_CUTOFF: Dict[str, Tuple[Tuple[str, ...], Callable[[int], Dict[str, Any]]]] = {
    "step_filter_anova": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_filter_rf_importance": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_filter_mutual_info": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_filter_roc_auc": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_filter_chisq": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_select_lofo": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_select_shap": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_select_permutation": (_FILTER_CUTOFF_KEYS, _keep_half_by_share),
    "step_select_screening": (_SCREENING_CUTOFF_KEYS, _keep_half_by_count),
}

#: Allowed values the step's signature and docstring do not spell out in a
#: form that can be read; (step, parameter) -> values, from the step's source.
_CHOICES: Dict[Tuple[str, str], List[str]] = {}


def _static_choices(step: str, name: str) -> Optional[List[str]]:
    """Values from ``_CHOICES``, or read from the step's source (imported lazily)."""
    if (step, name) == ("step_select_for_model", "model_type"):
        # Anything outside the four routing tables passes every column through.
        from py_recipes.steps import model_coupling as coupling

        return sorted(
            coupling._TREE_MODELS
            | coupling._LINEAR_MODELS
            | coupling._TS_MODELS
            | coupling._NEURAL_MODELS
        )
    return _CHOICES.get((step, name))


#: Parameters whose annotation does not say what they take; (step, parameter)
#: -> kind. step_boruta's ``n_estimators: Any = "auto"`` takes a tree count or
#: "auto" (py_recipes/steps/feature_selection_advanced.py uses 100 trees for
#: anything that is not an int).
_KIND_OVERRIDES: Dict[Tuple[str, str], str] = {("step_boruta", "n_estimators"): "int"}

#: String parameters whose docstring quotes example values, not a closed set.
_FREE_TEXT: frozenset = frozenset()

#: Parameters handled globally by the service, never exposed as method params.
_HIDDEN_PARAMS = frozenset({"self", "outcome", "columns", "group_by"})

#: Recipe bookkeeping on every step: ``skip`` makes a step do nothing (and its
#: bake then fails) and ``id`` only names it. Neither changes a selection.
_PLUMBING_PARAMS = frozenset({"skip", "id"})

#: Annotations of parameters that take a Python object with no JSON form
#: (an estimator, a splitter, a step). Not offered unless ``_OBJECT_PARAMS``
#: says how to build one; the step then uses its own default object.
_PYTHON_OBJECT_ANNOTATIONS = frozenset({"typing.Any", "typing.Optional[typing.Any]"})

#: Seed applied when a step takes ``random_state`` (default None) and the
#: request leaves it unset, so a rerun of the same request keeps the same columns.
DEFAULT_RANDOM_STATE = 42

#: Library messages about the page's process isolation or the step's own
#: internals, not about the user's data or selection.
_NOISE_WARNINGS = re.compile(
    r"Loky-backed parallel loops cannot be called in a multiprocessing"
    r"|has feature names, but \w+ was fitted without feature names"
    r"|does not have valid feature names, but \w+ was fitted with feature names"
)

#: Warnings of steps that selected nothing and kept every candidate instead.
_KEEP_ALL_WARNING = re.compile(
    r"keep(?:ing)? all|will be kept|falling back to (?:keeping )?all|fall back to all"
    r"|passing through all|no features have p-value|insufficient data for p-value",
    re.IGNORECASE,
)

#: Attributes in which a prepared step lists the columns it selected.
_SELECTED_ATTRS: Tuple[str, ...] = ("selected_features", "_selected_features", "selected_features_")

_KEPT_ALL_NOTE = (
    "This method selected nothing and fell back to keeping every candidate, so it is "
    "left out of the consensus vote."
)

#: Columns a step takes as fixed inputs and always keeps; step -> parameters
#: naming them. They are not selections, so they are not counted as kept.
_FIXED_INPUT_PARAMS: Dict[str, Tuple[str, ...]] = {
    "step_select_iv": ("treatment_col", "instrument_cols"),
}

#: Heuristic: steps that are computationally heavy or may need optional deps.
_HEAVY_PATTERN = re.compile(
    r"boruta|rfe|permutation|shap|sage|genetic|knockoff|stability|causal|lofo"
    r"|powershap|pcmci|dynotears|varlingam|dowhy|ccm|ci_tests|transfer_entropy"
    r"|fold_aware|ensemble|two_stage|aggregator|cointegration|ges$|step_safe"
)

#: Score-like attributes read from a prepared step, in priority order, for
#: steps without an entry in ``_STEP_SCORES``: (attribute, label, direction).
_SCORE_ATTRS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("scores_", "score", "higher"),
    ("feature_scores_", "score", "higher"),
    ("importances_", "importance", "higher"),
    ("importance_", "importance", "higher"),
    ("vif_", "vif", "lower"),
    ("p_values_", "p_value", "lower"),
    ("_vif_scores", "vif", "lower"),
    ("_variances", "variance", "higher"),
)

#: What each step's prepared object publishes per input column, read from the
#: step's own attributes; step -> (attribute, label, direction).
#:
#: ``direction`` says how to read the number: "higher" (a larger value speaks
#: for the column), "lower" (a smaller value does: p-values, ranks),
#: "magnitude" (signed; the size matters, not the sign) or None when the step
#: does not order columns by it. A leading "@" names a reader in
#: ``_SCORE_READERS`` instead of a plain attribute.
_STEP_SCORES: Dict[str, Tuple[str, str, Optional[str]]] = {
    "step_select_stationary": ("_pvalues", "stationarity test p-value", "lower"),
    "step_select_seasonal": ("_seasonal_strength", "seasonal strength", None),
    "step_pvalue": ("@pvalue", "p-value", "lower"),
    "step_select_univariate": ("_scores", "univariate score", "higher"),
    "step_select_auto": ("@desirability", "desirability", "higher"),
    "step_predictors_best": ("@desirability", "desirability", "higher"),
    "step_predictors_desirability": ("@desirability", "desirability", "higher"),
    "step_select_probe": ("_importances", "importance", "higher"),
    "step_mrmr": ("_feature_scores", "mRMR score", "higher"),
    "step_select_hsic_lasso": ("_hsic_scores", "HSIC score", "higher"),
    "step_select_lofo": ("_importances", "LOFO importance", "higher"),
    "step_boruta": ("feature_ranks", "Boruta rank (1 = confirmed)", "lower"),
    "step_rfe": ("feature_ranks", "RFE rank (1 = kept)", "lower"),
    "step_vip": ("vip_scores", "VIP score", "higher"),
    "step_select_sage": ("_sage_values", "SAGE value", "higher"),
    "step_select_purged_background_shap": ("_importances", "mean |SHAP|", "higher"),
    "step_select_block_permutation": ("_importances", "permutation importance", "higher"),
    "step_select_fold_aware_importance": ("_importances", "importance", "higher"),
    "step_select_knockoff": ("_knockoff_stats", "knockoff statistic", "higher"),
    "step_select_stability": ("_selection_frequencies", "selection frequency", "higher"),
    "step_select_ts_stability": ("selection_frequencies", "selection frequency", "higher"),
    "step_select_consensus_boruta": ("_selection_frequencies", "selection frequency", "higher"),
    "step_select_ts_cv": ("_mean_importances", "mean fold importance", "higher"),
    "step_select_lasso": ("@lasso", "lasso coefficient", "magnitude"),
    "step_select_ridge": ("_coefficients", "ridge coefficient", "magnitude"),
    "step_select_elastic_net": ("_coefficients", "elastic net coefficient", "magnitude"),
    "step_select_sgl": ("@sgl", "sparse group lasso coefficient", "magnitude"),
    "step_select_granger": ("_pvalues", "Granger test p-value", "lower"),
    "step_select_pcmci": ("effect_sizes", "PCMCI effect size", "higher"),
    "step_select_transfer_entropy": ("te_scores", "transfer entropy", "higher"),
    "step_select_ccm": ("ccm_scores", "CCM skill", "higher"),
    "step_select_dynotears": ("edge_weights", "edge weight", "higher"),
    "step_select_dowhy": ("causal_effects", "estimated causal effect", "magnitude"),
    "step_select_cointegration": ("_pvalues", "cointegration test p-value", "lower"),
    "step_select_autocorr_filter": ("_ccf_scores", "cross-correlation score", "higher"),
    "step_eix": ("@eix", "sum of gain", "higher"),
    "step_select_aggregator": ("_vote_counts", "votes", "higher"),
    "step_select_ensemble": ("_aggregated_scores", "aggregated score", "higher"),
    "step_select_screening": ("_refined_scores", "refined score", "higher"),
    "step_select_monotonic": ("_monotonicity_scores", "monotonicity score", "magnitude"),
    "step_select_causal_impact": ("feature_weights", "absolute regression weight", "higher"),
}

_NO_SCORE_NOTE = "This step publishes no per-column score, only the columns it kept and dropped."

#: Steps that publish something other than one number per input column.
_SCORE_NOTES: Dict[str, str] = {
    "step_safe": "This step scores the features it derives, not the input columns.",
    "step_safe_v2": "This step scores the features it derives, not the input columns.",
    "step_sir": "This step replaces the inputs with projections; it scores no input column.",
    "step_h_stat": "This step scores pairs of columns (interaction strength), not single columns.",
    "step_splitwise": "This step records a split decision per column, not a score.",
    "step_best_lag": "This step records the lags it chose per column, not a score.",
    "step_select_corr_cluster": "This step records each column's cluster, not a score.",
    "step_select_ci_tests": "This step publishes one p-value per test and column, not one score.",
    "step_select_regime_aware": "This step publishes scores per regime, not one score per column.",
    "step_select_varlingam": "This step publishes a causal matrix, not one score per column.",
    "step_select_ges": "This step publishes the learned graph, not one score per column.",
    "step_select_genetic_algorithm": (
        "This step searches over subsets; it publishes the chosen subset, not a column score."
    ),
    "step_select_genetic_rl": (
        "This step searches over subsets; it publishes the chosen subset, not a column score."
    ),
}


class FeatureSelectionError(Exception):
    """Request-level failure. The router maps it to an HTTP status."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _finite_or_none(value: Any) -> Optional[float]:
    """Return a rounded float, or None for NaN / inf / non-numeric values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, 6)


def _score_number(value: Any) -> Optional[float]:
    """A finite score kept to 6 significant figures, so small p-values stay ordered."""
    number = _finite_or_none_raw(value)
    if number is None:
        return None
    return float("{0:.6g}".format(number))


def _finite_or_none_raw(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    """Convert a parameter default into a JSON-serialisable value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _finite_or_none(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)


def _kind_from_annotation(annotation: Any, default: Any) -> str:
    """Classify a parameter as int/float/bool/str/list/other."""
    if annotation is not inspect.Parameter.empty:
        text = str(annotation)
        if re.search(r"\b(Dict|dict|Mapping|Callable)\b", text):
            return "other"
        if re.search(r"\b(List|list|Sequence|Tuple|tuple|Set|set)\b", text):
            return "list"
        if re.search(r"\bbool\b", text):
            return "bool"
        has_int = re.search(r"\bint\b", text)
        has_float = re.search(r"\bfloat\b", text)
        if has_float:
            return "float"
        if has_int:
            return "int"
        if re.search(r"\bstr\b", text):
            return "str"
    if default is inspect.Parameter.empty or default is None:
        return "other"
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        return "str"
    if isinstance(default, (list, tuple)):
        return "list"
    return "other"


def _is_heavy(step: str) -> bool:
    return bool(_HEAVY_PATTERN.search(step))


def _is_runnable(step: str) -> bool:
    if not re.match(r"^step_[a-z0-9_]+$", step or ""):
        return False
    from py_recipes import Recipe

    return callable(getattr(Recipe, step, None))


def _package_missing(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is None
    except (ImportError, ValueError):
        return True


def _not_runnable_reason(step: str, params: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
    """Why a run of ``step`` from this page cannot succeed, or None when it can.

    Shared by GET /steps (the ``runnable`` flag) and POST /run (skipped
    results), so the page never offers a step that the run then refuses.
    ``params`` is the step's introspected parameter list when the caller
    already has it.
    """
    if not _is_runnable(step):
        return "Recipe has no method named {0}".format(step)
    missing = [m for m in _OPTIONAL_DEPENDENCIES.get(step, ()) if _package_missing(m)]
    if missing:
        return "needs the optional package{0} {1}, which {2} not installed".format(
            "s" if len(missing) > 1 else "",
            " and ".join("'{0}'".format(m) for m in missing),
            "are" if len(missing) > 1 else "is",
        )
    if params is None:
        params = _introspect_params(step)
    object_params = [p["name"] for p in params if p["required"] and p["kind"] == "other"]
    if object_params:
        return (
            "needs a Python object for '{0}' (estimator, step or splitter), "
            "which the parameter editor cannot set".format(object_params[0])
        )
    for name, spec in _OBJECT_PARAMS.get(step, {}).items():
        if spec.kind in ("step", "steps") and not _nested_options(spec):
            return "no selection step that '{0}' accepts can run on this server".format(name)
    return None


def _nested_options(spec: ObjectParam) -> List[str]:
    """The nested steps of a step / steps parameter that can run on this server."""
    return [name for name in spec.steps if _not_runnable_reason(name) is None]


def _nested_default(spec: ObjectParam) -> Any:
    """The parameter's default, without nested steps that cannot run here."""
    allowed = set(_nested_options(spec))
    if spec.kind == "step":
        if spec.default["step"] in allowed or not allowed:
            return spec.default
        return {"step": sorted(allowed)[0], "params": {}}
    kept = [value for value in spec.default if value["step"] in allowed]
    return kept or [{"step": name, "params": {}} for name in sorted(allowed)[:1]]


def _object_param_info(name: str, spec: ObjectParam) -> Dict[str, Any]:
    """GET /steps entry of an object parameter."""
    if spec.kind in ("step", "steps"):
        options = [{"id": step, "label": step, "params": []} for step in _nested_options(spec)]
        default = _nested_default(spec)
    else:
        options = objects.options_json(spec)
        default = spec.default
    return {
        "name": name,
        "kind": spec.kind,
        "default": default,
        "required": False,
        "description": spec.description,
        "choices": None,
        "options": options,
    }


def _resolve_nested_value(owner: str, spec: ObjectParam, value: Any, depth: int) -> Dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("step"), str):
        raise ObjectParamError("{0} must be an object with 'step' and 'params'".format(owner))
    extra = sorted(set(value) - {"step", "params"})
    if extra:
        raise ObjectParamError("{0}: unknown field {1}".format(owner, ", ".join(map(str, extra))))
    nested = value["step"]
    if nested not in spec.steps:
        raise ObjectParamError(
            "{0}: {1!r} is not an allowed step (allowed: {2})".format(
                owner, nested, ", ".join(spec.steps)
            )
        )
    reason = _not_runnable_reason(nested)
    if reason is not None:
        raise ObjectParamError("{0}: {1} {2}".format(owner, nested, reason))
    params = value.get("params") or {}
    if not isinstance(params, dict):
        raise ObjectParamError("{0}: params must be an object".format(owner))
    params = _validate_params(nested, params, owner)
    return {"step": nested, "params": _resolve_object_params(nested, params, depth + 1)}


def _resolve_object_params(step: str, params: Dict[str, Any], depth: int = 0) -> Dict[str, Any]:
    """Validate the object parameters of ``step`` and fill in their defaults.

    Returns ``params`` with every object parameter in its full wire format.
    Raises ``ObjectParamError`` for a value the allowlists do not permit.
    """
    specs = _OBJECT_PARAMS.get(step, {})
    if depth > _MAX_NESTING:
        raise ObjectParamError("steps are nested too deeply")
    resolved = dict(params)
    for name, spec in specs.items():
        owner = "{0}.{1}".format(step, name)
        if spec.kind in ("estimator", "cv"):
            value = params.get(name)
            resolved[name] = objects.resolve_entry_value(
                spec, spec.default if value is None else value, owner
            )
            continue
        value = params.get(name)
        if value is None:
            value = _nested_default(spec)
        if spec.kind == "step":
            resolved[name] = _resolve_nested_value(owner, spec, value, depth)
            continue
        if not isinstance(value, list) or not value:
            raise ObjectParamError("{0} must be a non-empty list of steps".format(owner))
        if len(value) > objects.MAX_NESTED_STEPS:
            raise ObjectParamError(
                "{0} takes at most {1} steps".format(owner, objects.MAX_NESTED_STEPS)
            )
        resolved[name] = [_resolve_nested_value(owner, spec, item, depth) for item in value]
    return resolved


class _Code(str):
    """Source text that ``repr`` shows as written, for the method's code line."""

    def __repr__(self) -> str:
        return str(self)


def _build_nested_step(
    value: Dict[str, Any],
    frame: pd.DataFrame,
    candidates: List[str],
    outcome: str,
    group_column: Optional[str],
) -> Tuple[Any, _Code]:
    """A real step instance, built by the step's own ``Recipe`` method."""
    from py_recipes import Recipe

    step = value["step"]
    params, _ = _apply_default_cutoff(step, dict(value["params"]), len(candidates))
    params, _ = _apply_default_seed(step, params)
    kwargs, code_kwargs = _build_object_kwargs(
        step, params, frame, candidates, outcome, group_column
    )
    signature_names = inspect.signature(getattr(Recipe, step)).parameters
    if "outcome" in signature_names:
        kwargs["outcome"] = outcome
        code_kwargs["outcome"] = outcome
    rec = Recipe(formula="{0} ~ .".format(outcome), template=frame)
    rec = getattr(rec, step)(**kwargs)
    code = _Code("recipe().{0}.steps[-1]".format(_format_code(step, code_kwargs)[len("rec.") :]))
    return rec.steps[-1], code


def _build_object_kwargs(
    step: str,
    params: Dict[str, Any],
    frame: pd.DataFrame,
    candidates: List[str],
    outcome: str,
    group_column: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Turn validated object parameter values into the objects the step takes.

    Returns the keyword arguments for the step and a copy for the code line,
    in which each object is the expression that builds it.
    """
    kwargs = dict(params)
    code_kwargs = dict(params)
    for name, spec in _OBJECT_PARAMS.get(step, {}).items():
        value = params[name]
        if spec.kind in ("estimator", "cv"):
            built = objects.build_entry(spec, value)
            if spec.fitted:
                features = frame[candidates]
                built.fit(features.to_numpy() if spec.fit_on_arrays else features, frame[outcome])
            kwargs[name] = built
            code_kwargs[name] = _Code(
                objects.entry_code(spec, value) + (".fit(X, y)" if spec.fitted else "")
            )
            continue
        values = [value] if spec.kind == "step" else list(value)
        instances: List[Any] = []
        codes: List[str] = []
        for item in values:
            instance, code = _build_nested_step(item, frame, candidates, outcome, group_column)
            if spec.prepared:
                instance = instance.prep(frame, training=True)
                code = _Code("{0}.prep(data)".format(code))
            instances.append(instance)
            codes.append(code)
        if spec.kind == "step":
            kwargs[name] = instances[0]
            code_kwargs[name] = codes[0]
        else:
            kwargs[name] = instances
            code_kwargs[name] = _Code("[{0}]".format(", ".join(codes)))
    return kwargs, code_kwargs


def _apply_default_cutoff(
    step: str, params: Dict[str, Any], n_candidates: int
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Fill a cutoff for steps that raise without one, unless the user set one."""
    entry = _DEFAULT_CUTOFF.get(step)
    if entry is None:
        return params, None
    keys, default = entry
    if any(params.get(key) is not None for key in keys):
        return params, None
    applied = default(n_candidates)
    note = "No cutoff set; applied {0}.".format(
        ", ".join("{0}={1!r}".format(k, v) for k, v in applied.items())
    )
    return {**params, **applied}, note


def _column_role(series: pd.Series) -> str:
    from pandas.api import types as ptypes

    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    if ptypes.is_bool_dtype(series):
        return "categorical"
    if ptypes.is_numeric_dtype(series):
        return "numeric"
    if (
        ptypes.is_object_dtype(series)
        or ptypes.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return "categorical"
    return "other"


def _numeric_candidates(df: pd.DataFrame, exclude: List[Optional[str]]) -> List[str]:
    from pandas.api import types as ptypes

    excluded = {c for c in exclude if c}
    return [
        str(col)
        for col in df.columns
        if col not in excluded
        and ptypes.is_numeric_dtype(df[col])
        and not ptypes.is_bool_dtype(df[col])
        and not ptypes.is_datetime64_any_dtype(df[col])
    ]


# ---------------------------------------------------------------------------
# GET /steps
# ---------------------------------------------------------------------------


_DOC_SECTION = re.compile(
    r"^(Args|Arguments|Parameters|Returns|Raises|Examples?|Notes?|References?)\b"
)
#: "name: text" (Google style) or "name : type" (numpy style) at the start of a line.
_DOC_ENTRY = re.compile(r"^(\*{0,2}[A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*:\s?(.*)$")
#: A quoted word that is a value, not the right-hand side of ``name='value'``.
_QUOTED_VALUE = re.compile(r"""(?<![=\w])`{0,2}(['"])([A-Za-z][A-Za-z0-9_\-]*)\1""")
_MAX_DESCRIPTION = 240


def _docstring_params(doc: Optional[str]) -> Dict[str, str]:
    """Each parameter's text from the Args / Parameters section of a docstring.

    Handles the two layouts the steps use: Google style (``name: text`` with
    indented continuation lines) and numpy style (``name : type`` followed by
    an indented description).
    """
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    entries: Dict[str, List[str]] = {}
    in_params = False
    numpy_style = False
    base_indent: Optional[int] = None
    current: Optional[str] = None
    for raw in lines:
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        if indent == 0 and _DOC_SECTION.match(stripped):
            in_params = stripped.split(":")[0].strip() in ("Args", "Arguments", "Parameters")
            numpy_style = not stripped.endswith(":")
            base_indent = None
            current = None
            continue
        if not in_params or not stripped or set(stripped) <= {"-"}:
            continue
        if base_indent is None:
            base_indent = indent
        match = _DOC_ENTRY.match(stripped) if indent == base_indent else None
        if match:
            current = match.group(1).lstrip("*")
            # numpy style: the text after the colon is the type, not the description.
            entries[current] = [] if numpy_style else [match.group(2)]
        elif current is not None and indent > base_indent:
            entries[current].append(stripped)
    return {
        name: " ".join(part for part in parts if part).strip() for name, parts in entries.items()
    }


def _one_line(text: str) -> Optional[str]:
    """The first sentence of a parameter's docstring text, without markup."""
    text = re.sub(r"``", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    cut = re.search(r"(?<=[a-z0-9)\]'\"])\.\s|\s-\s['\"]", text)
    if cut:
        text = text[: cut.start() + (1 if text[cut.start()] == "." else 0)]
    if len(text) > _MAX_DESCRIPTION:
        text = text[: _MAX_DESCRIPTION - 1].rstrip() + "\u2026"
    return text


def _literal_choices(annotation: Any) -> Optional[List[str]]:
    """String values of a ``Literal[...]`` annotation (also inside ``Optional``)."""
    import typing

    if typing.get_origin(annotation) is typing.Literal:
        values = [v for v in typing.get_args(annotation) if isinstance(v, str)]
        return values or None
    for arg in typing.get_args(annotation):
        found = _literal_choices(arg)
        if found:
            return found
    return None


def _docstring_choices(text: str, default: Any) -> Optional[List[str]]:
    """Quoted values a parameter's docstring text lists, when they name its choices.

    The text counts as a list of choices only when it quotes at least two
    values and the parameter's default is one of them; a quoted word that is
    the right-hand side of ``other_param='value'`` is not a value of this one,
    and a list that ends in "etc." is not a closed set.
    """
    if not isinstance(default, str) or re.search(r"\betc\b", text):
        return None
    values: List[str] = []
    for match in _QUOTED_VALUE.finditer(text):
        if match.group(2) not in values:
            values.append(match.group(2))
    if len(values) < 2 or default not in values:
        return None
    return values


def _introspect_params(step: str) -> List[Dict[str, Any]]:
    from py_recipes import Recipe

    method = getattr(Recipe, step)
    signature = inspect.signature(method)
    documented = _docstring_params(inspect.getdoc(method))
    params: List[Dict[str, Any]] = []
    object_specs = _OBJECT_PARAMS.get(step, {})
    for name, param in signature.parameters.items():
        if _withheld_reason(step, name, param) is not None:
            continue
        if name in object_specs:
            params.append(_object_param_info(name, object_specs[name]))
            continue
        default = param.default
        required = default is inspect.Parameter.empty
        kind = _KIND_OVERRIDES.get((step, name)) or _kind_from_annotation(param.annotation, default)
        text = documented.get(name, "")
        choices = None
        if kind == "str":
            choices = _static_choices(step, name) or _literal_choices(param.annotation)
            if choices is None and (step, name) not in _FREE_TEXT:
                choices = _docstring_choices(text, default)
        elif kind in ("int", "float") and isinstance(default, str):
            # A number or one of the named values the step also takes
            # (Union[int, str] = "auto", Union[float, str] = "mean"): ``choices``
            # lists the named values.
            choices = _docstring_choices(text, default) or [default]
        params.append(
            {
                "name": name,
                "kind": kind,
                "default": None if required else _json_safe(default),
                "required": required,
                "description": _one_line(text),
                "choices": choices,
                "options": None,
            }
        )
    return params


def _withheld_reason(step: str, name: str, param: inspect.Parameter) -> Optional[str]:
    """Why a signature parameter is not a method parameter of the page, or None."""
    if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        return "is not a named parameter"
    if name in _HIDDEN_PARAMS:
        return "is set by the page from the column roles, not as a method parameter"
    if name in _ROLE_PARAMS.get(step, {}):
        return "is filled from the page's column roles"
    if name in _PLUMBING_PARAMS:
        return "is recipe bookkeeping and does not change a selection"
    if (
        name not in _OBJECT_PARAMS.get(step, {})
        and (step, name) not in _KIND_OVERRIDES
        and param.default is not inspect.Parameter.empty
        and str(param.annotation) in _PYTHON_OBJECT_ANNOTATIONS
    ):
        return "takes a Python object the page cannot build; the step uses its own default"
    return None


def _check_value(owner: str, info: Dict[str, Any], value: Any, takes_text: bool = False) -> Any:
    """``value`` checked against the parameter's published kind and choices.

    Returns the value to pass on (an integral float for an int parameter
    becomes an int). Raises ``ObjectParamError`` for a value the page's own
    editor could not have sent. None always means the step's default.
    ``takes_text`` marks a number parameter annotated ``Union[number, str]``
    with no named values (a required ``intervention_index`` takes a date or a
    row number): any text passes. With named values, text must be one of them.
    """
    if value is None or info.get("options") is not None:
        return value
    kind = info["kind"]
    choices = info.get("choices") or []
    label = "{0}.{1}".format(owner, info["name"])
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ObjectParamError("{0} must be true or false".format(label))
        return value
    if kind in ("int", "float"):
        if isinstance(value, str) and (value in choices or (takes_text and not choices)):
            return value
        named = " or one of {0}".format(", ".join(choices)) if choices else ""
        if not is_number or (isinstance(value, float) and not math.isfinite(value)):
            raise ObjectParamError("{0} must be a number{1}".format(label, named))
        if kind == "int":
            if isinstance(value, float):
                if not value.is_integer():
                    raise ObjectParamError("{0} must be an integer{1}".format(label, named))
                value = int(value)
            if info["name"] == "random_state" and not 0 <= value <= 2**32 - 1:
                raise ObjectParamError("{0} must be between 0 and 4294967295".format(label))
        return value
    if kind == "str":
        if not isinstance(value, str):
            raise ObjectParamError("{0} must be text".format(label))
        if choices and value not in choices:
            raise ObjectParamError(
                "{0} must be one of {1} (got {2!r})".format(label, ", ".join(choices), value)
            )
        return value
    if kind == "list":
        if not isinstance(value, list):
            raise ObjectParamError("{0} must be a list".format(label))
        return value
    return value


def _validate_params(
    step: str, params: Dict[str, Any], owner: Optional[str] = None
) -> Dict[str, Any]:
    """Check request parameters against the step's published parameters.

    A name the page does not offer (unknown, a column role, recipe bookkeeping,
    a Python object) is refused, as is a value outside its kind or choices.
    Raises ``ObjectParamError``.
    """
    from py_recipes import Recipe

    owner = owner or step
    method = getattr(Recipe, step, None)
    if method is None:
        return dict(params)
    signature = inspect.signature(method).parameters
    published = {p["name"]: p for p in _introspect_params(step)}
    checked: Dict[str, Any] = {}
    for name, value in params.items():
        if name not in published:
            reason = _withheld_reason(step, name, signature[name]) if name in signature else None
            if reason is None:
                raise ObjectParamError(
                    "{0}: {1} has no parameter named {2}".format(owner, step, name)
                )
            raise ObjectParamError("{0}: '{1}' {2}".format(owner, name, reason))
        annotation = str(signature[name].annotation) if name in signature else ""
        takes_text = (step, name) not in _KIND_OVERRIDES and bool(re.search(r"\bstr\b", annotation))
        checked[name] = _check_value(owner, published[name], value, takes_text)
    return checked


def _apply_default_seed(step: str, params: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """Seed a random step the request left unseeded, so reruns keep the same columns."""
    from py_recipes import Recipe

    method = getattr(Recipe, step, None)
    if method is None:
        return params, None
    param = inspect.signature(method).parameters.get("random_state")
    if param is None or param.default is not None or params.get("random_state") is not None:
        return params, None
    note = (
        "No random_state set; applied random_state={0} so a rerun keeps the same "
        "columns.".format(DEFAULT_RANDOM_STATE)
    )
    return {**params, "random_state": DEFAULT_RANDOM_STATE}, note


def list_feature_selection_steps() -> List[Dict[str, Any]]:
    """Catalogue rows merged with introspected ``Recipe`` parameter schemas."""
    rows = load_feature_selection_catalogue()
    steps: List[Dict[str, Any]] = []
    for row in rows:
        step = str(row["step"])
        params = _introspect_params(step) if _is_runnable(step) else []
        reason = _not_runnable_reason(step, params)
        # A step that reads the page's group column cannot run on a dataset
        # without one, so it is not offered as runnable here. The page turns
        # it on once a group column is chosen.
        needs_group = reason is None and "group" in _ROLE_PARAMS.get(step, {}).values()
        if needs_group:
            reason = _NEEDS_GROUP_REASON
        steps.append(
            {
                "step": step,
                "group": str(row["group"]),
                "role": str(row["role"]),
                "needs_outcome": bool(row["needs_outcome"]),
                "allowlist": bool(row["allowlist"]),
                "runnable": reason is None,
                "not_runnable_reason": reason,
                "runnable_with_group_column": needs_group,
                "params": params,
                "heavy": _is_heavy(step),
            }
        )
    return steps


# ---------------------------------------------------------------------------
# GET /eda/{file_id}
# ---------------------------------------------------------------------------


def _load_dataset(file_id: str) -> pd.DataFrame:
    # Imported lazily: the router module imports this service at load time.
    from api.routes.data import _get_data

    return _get_data(file_id)


def _column_eda(name: str, series: pd.Series, n_rows: int) -> Dict[str, Any]:
    role = _column_role(series)
    n_missing = int(series.isna().sum())
    pct_missing = round(100.0 * n_missing / n_rows, 4) if n_rows else 0.0
    entry: Dict[str, Any] = {
        "name": str(name),
        "dtype": str(series.dtype),
        "role": role,
        "n_missing": n_missing,
        "pct_missing": pct_missing,
        "n_unique": int(series.nunique(dropna=True)),
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "skew": None,
        "histogram": None,
    }
    if role != "numeric":
        return entry
    values = pd.to_numeric(series, errors="coerce").astype(float)
    finite = values[np.isfinite(values.to_numpy())]
    if finite.empty:
        return entry
    entry["mean"] = _finite_or_none(finite.mean())
    entry["std"] = _finite_or_none(finite.std(ddof=1)) if len(finite) > 1 else None
    entry["min"] = _finite_or_none(finite.min())
    entry["max"] = _finite_or_none(finite.max())
    entry["skew"] = _finite_or_none(finite.skew()) if len(finite) > 2 else None
    counts, edges = np.histogram(finite.to_numpy(), bins=EDA_HISTOGRAM_BINS)
    entry["histogram"] = {
        "edges": [_finite_or_none(e) for e in edges],
        "counts": [int(c) for c in counts],
    }
    return entry


def _capped_by_variance(work: pd.DataFrame, columns: List[str]) -> Tuple[List[str], bool]:
    """Keep the highest-variance columns (original order), capped at 60."""
    if len(columns) <= MAX_CORRELATION_COLUMNS:
        return columns, False
    variances = work[columns].var(ddof=1).fillna(-np.inf)
    top = set(variances.sort_values(ascending=False).index[:MAX_CORRELATION_COLUMNS])
    return [c for c in columns if c in top], True


def build_eda_report(
    file_id: str,
    group_column: Optional[str] = None,
    outcome: Optional[str] = None,
    date_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Column profile, correlation matrix and VIF for an uploaded dataset.

    Every row of the file is profiled: there is no row cap. ``rows`` is the
    file's row count. The correlation matrix covers the numeric columns,
    outcome included; VIF covers the candidate predictors only (the outcome,
    date and group columns left out), the columns the methods will see.
    ``n_groups`` is the group column's group count (None without one).
    """
    work = _load_dataset(file_id)
    total_rows = int(len(work))
    warns: List[str] = []

    if group_column is not None and group_column not in work.columns:
        raise FeatureSelectionError(422, "group column '{0}' not in dataset".format(group_column))
    if outcome is not None and outcome not in work.columns:
        raise FeatureSelectionError(422, "outcome '{0}' not in dataset".format(outcome))
    if date_column is not None and date_column not in work.columns:
        raise FeatureSelectionError(422, "date column '{0}' not in dataset".format(date_column))

    columns = [_column_eda(str(c), work[c], len(work)) for c in work.columns]
    for col in columns:
        if col["pct_missing"] > 50.0:
            warns.append(
                "Column '{0}' is {1:.1f}% missing.".format(col["name"], col["pct_missing"])
            )
        if col["n_unique"] <= 1 and col["n_missing"] < len(work):
            warns.append("Column '{0}' is constant.".format(col["name"]))

    n_groups = None
    if group_column is not None:
        n_groups = int(work[group_column].nunique(dropna=True))

    numeric_cols = _numeric_candidates(work, [group_column])

    correlation = None
    vif_rows: Optional[List[Dict[str, Any]]] = None
    if numeric_cols:
        keep, capped = _capped_by_variance(work, numeric_cols)
        if capped:
            warns.append(
                "Correlation and VIF show {0} of {1} numeric columns (highest variance).".format(
                    len(keep), len(numeric_cols)
                )
            )
        num = work[keep].astype(float)
        corr = num.corr(method="pearson")
        correlation = {
            "columns": [str(c) for c in keep],
            "matrix": [[_finite_or_none(v) for v in row] for row in corr.to_numpy()],
        }
        vif_rows = _vif_rows(
            num.drop(columns=[c for c in (outcome, date_column) if c in num.columns]), warns
        )

    return {
        "rows": total_rows,
        "n_groups": n_groups,
        "columns": columns,
        "correlation": correlation,
        "vif": vif_rows,
        "warnings": warns,
    }


def _vif_rows(num: pd.DataFrame, warns: List[str]) -> Optional[List[Dict[str, Any]]]:
    """Variance inflation factors via statsmodels on complete cases."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    varying = [c for c in num.columns if num[c].nunique(dropna=True) > 1]
    constant = [c for c in num.columns if c not in varying]
    for c in constant:
        warns.append("VIF skipped constant column '{0}'.".format(c))
    if len(varying) < 2:
        return None
    complete = num[varying].replace([np.inf, -np.inf], np.nan).dropna()
    varying = [c for c in varying if complete[c].nunique() > 1]
    complete = complete[varying]
    p = len(varying)
    if p < 2:
        return None
    if len(complete) <= p + 1:
        warns.append(
            "VIF skipped: only {0} complete rows for {1} columns.".format(len(complete), p)
        )
        return None
    exog = np.column_stack([np.ones(len(complete)), complete.to_numpy(dtype=float)])
    rows: List[Dict[str, Any]] = []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, name in enumerate(varying, start=1):
            value = _finite_or_none(variance_inflation_factor(exog, i))
            if value is None:
                warns.append("VIF for '{0}' is not finite (perfect collinearity).".format(name))
            rows.append({"name": str(name), "vif": value})
    return rows


# ---------------------------------------------------------------------------
# POST /run
# ---------------------------------------------------------------------------


def _format_code(step: str, kwargs: Dict[str, Any]) -> str:
    args = ", ".join("{0}={1!r}".format(k, v) for k, v in kwargs.items())
    return "rec.{0}({1})".format(step, args)


def _read_pvalue(prepared: Any) -> Any:
    """step_pvalue selects on the adjusted p-values when a correction is on."""
    adjusted = getattr(prepared, "_adjusted_pvalues", None)
    return adjusted if adjusted else getattr(prepared, "_pvalues", None)


def _read_desirability(prepared: Any) -> Any:
    table = getattr(prepared, "desirability_", None)
    if isinstance(table, pd.DataFrame) and {"variable", "desirability"} <= set(table.columns):
        return dict(zip(table["variable"], table["desirability"]))
    return None


def _read_lasso(prepared: Any) -> Any:
    """Coefficients of the fitted lasso, in the order of the columns it was fitted on."""
    model = getattr(prepared, "_fitted_model", None)
    columns = getattr(prepared, "_candidate_columns", None) or []
    coefs = getattr(model, "coef_", None)
    if coefs is None or len(coefs) != len(columns):
        return None
    return dict(zip(columns, coefs))


def _read_sgl(prepared: Any) -> Any:
    columns = getattr(prepared, "_all_candidate_columns", None) or []
    coefs = getattr(prepared, "coef_", None)
    if coefs is None or len(coefs) != len(columns) or not len(columns):
        return None
    return dict(zip(columns, coefs))


def _read_eix(prepared: Any) -> Any:
    """Gain of the single variables in the EIX importance table (not the interactions)."""
    table = getattr(prepared, "_importance_table", None)
    if not isinstance(table, pd.DataFrame) or not {"name", "sumGain"} <= set(table.columns):
        return None
    if "type" in table.columns:
        table = table[table["type"].astype(str).str.lower() == "variable"]
    return dict(zip(table["name"], table["sumGain"]))


_SCORE_READERS: Dict[str, Callable[[Any], Any]] = {
    "@pvalue": _read_pvalue,
    "@desirability": _read_desirability,
    "@lasso": _read_lasso,
    "@sgl": _read_sgl,
    "@eix": _read_eix,
}


def _extract_scores(
    prepped: Any, candidates: List[str], step: Optional[str] = None
) -> Tuple[Dict[str, Optional[float]], Optional[str], Optional[str]]:
    """One published number per candidate column: (scores, label, direction).

    Read from the prepared step's own attributes; never fabricated. A column
    the step gives no finite number is left out.
    """
    candidate_set = set(candidates)
    sources: List[Tuple[str, str, Optional[str]]] = []
    if step in _STEP_SCORES:
        sources.append(_STEP_SCORES[step])
    sources.extend(_SCORE_ATTRS)
    for prepared in getattr(prepped, "prepared_steps", None) or []:
        for attr, label, direction in sources:
            try:
                reader = _SCORE_READERS.get(attr)
                value = reader(prepared) if reader else getattr(prepared, attr, None)
            except (ValueError, AttributeError, TypeError):
                value = None
            if value is None:
                continue
            mapping = _to_score_mapping(value)
            if mapping is None:
                continue
            scores = {}
            for key, raw in mapping.items():
                number = _score_number(raw)
                if key in candidate_set and number is not None:
                    scores[key] = number
            if scores:
                return scores, label, direction
    return {}, None, None


def _score_note(step: str, has_scores: bool) -> Optional[str]:
    """One sentence for a method that shows no score chart; None when it has scores."""
    if has_scores:
        return None
    if step in _STEP_SCORES:
        # The step publishes a per-column number, but none was finite here.
        return "This step published no finite per-column {0} on this data.".format(
            _STEP_SCORES[step][1]
        )
    return _SCORE_NOTES.get(step, _NO_SCORE_NOTE)


def _extract_score_table(prepped: Any) -> Optional[List[Dict[str, Any]]]:
    """The filter steps' tidy ``scores_`` table (variable, score, rank, selected).

    Only steps that publish the full table return rows: the supervised filters
    (``rank``/``selected``) and ``step_predictor_retain`` (whose ``retained``
    flag is mapped to ``selected``, with ``rank`` None). Others return ``None``.
    """
    for prepared in getattr(prepped, "prepared_steps", None) or []:
        try:
            table = getattr(prepared, "scores_", None)
        except (ValueError, AttributeError):
            table = None
        if not isinstance(table, pd.DataFrame) or "variable" not in table.columns:
            continue
        columns = set(table.columns)
        if "selected" not in columns and "retained" in columns:
            # step_predictor_retain publishes ``variable``, one column per
            # filter score and a boolean ``retained`` flag, with no rank.
            # Map it onto the score-table contract: ``selected`` comes from
            # ``retained``, ``rank`` is None (the step applies an expression,
            # it does not rank), and ``score`` is the single score column when
            # the expression uses exactly one score (otherwise None; every
            # score column is still passed through as an extra field).
            score_cols = [c for c in table.columns if c not in ("variable", "retained")]
            table = table.copy()
            table["selected"] = table["retained"].astype(bool)
            if "rank" not in columns:
                table["rank"] = None
            if "score" not in columns:
                table["score"] = table[score_cols[0]] if len(score_cols) == 1 else None
            columns = set(table.columns)
        if not {"rank", "selected"} <= columns:
            continue
        rows = []
        for record in table.to_dict(orient="records"):
            row: Dict[str, Any] = {"variable": str(record["variable"])}
            for key, value in record.items():
                if key == "variable":
                    continue
                if isinstance(value, (bool, np.bool_)):
                    row[str(key)] = bool(value)
                elif isinstance(value, (int, float, np.integer, np.floating)):
                    row[str(key)] = _score_number(value)
                else:
                    row[str(key)] = None if value is None else str(value)
            rows.append(row)
        return rows
    return None


def _to_score_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, pd.Series):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        name_col = next(
            (c for c in ("feature", "variable", "term", "name", "column") if c in value.columns),
            None,
        )
        numeric = [
            c for c in value.columns if c != name_col and pd.api.types.is_numeric_dtype(value[c])
        ]
        if not numeric:
            return None
        if name_col is not None:
            return {str(k): v for k, v in zip(value[name_col], value[numeric[0]])}
        return {str(k): v for k, v in value[numeric[0]].items()}
    return None


def _derived_columns_note(new_cols: List[str], any_kept: bool) -> str:
    """Warning for a step that adds columns of its own (projections, encodings).

    Derived columns are not candidates, so they never count as kept. When no
    candidate survives, the step replaced the inputs rather than choosing among
    them, and the note says so instead of leaving a bare "0 kept".
    """
    shown = ", ".join(new_cols[:5]) + (", ..." if len(new_cols) > 5 else "")
    if any_kept:
        return (
            "step created {0} new columns ({1}); they are not candidates, "
            "so they are not counted as kept".format(len(new_cols), shown)
        )
    return (
        "step replaced every candidate with {0} derived columns ({1}): it builds new "
        "features instead of choosing among the inputs, so no input column is kept".format(
            len(new_cols), shown
        )
    )


def _execute_method(
    step: str,
    params: Dict[str, Any],
    data: pd.DataFrame,
    candidates: List[str],
    outcome: str,
    group_column: Optional[str],
) -> Dict[str, Any]:
    """Run one recipe step. Executed inside the isolated child process."""
    from py_recipes import Recipe

    method = getattr(Recipe, step)
    signature_names = inspect.signature(method).parameters
    role_params = _ROLE_PARAMS.get(step, {})
    uses_group = bool(group_column) and (
        "group_by" in signature_names or "group" in role_params.values()
    )
    columns = list(candidates) + [outcome] + ([group_column] if uses_group else [])
    frame = data[columns].copy()

    kwargs: Dict[str, Any] = dict(params)
    code_kwargs: Dict[str, Any] = dict(params)
    build_error: Optional[str] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kwargs, code_kwargs = _build_object_kwargs(
                step, params, frame, candidates, outcome, group_column
            )
    except Exception as exc:  # noqa: BLE001 - reported per method below
        build_error = "could not build an object parameter: {0}".format(
            str(exc) or type(exc).__name__
        )
    for target in (kwargs, code_kwargs):
        if "outcome" in signature_names:
            target["outcome"] = outcome
        if uses_group and "group_by" in signature_names:
            target["group_by"] = group_column
        for name, role in role_params.items():
            if role == "group" and group_column:
                target[name] = group_column

    result: Dict[str, Any] = {
        "step": step,
        "status": "ok",
        "error": None,
        "kept": [],
        "dropped": [],
        "scores": {},
        "score_label": None,
        "score_direction": None,
        "score_table": None,
        "score_note": None,
        "kept_all_fallback": False,
        "warnings": [],
        "code": _format_code(step, code_kwargs),
    }
    if build_error is not None:
        result["status"] = "error"
        result["error"] = build_error
        return result
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rec = Recipe(formula="{0} ~ .".format(outcome), template=frame)
            rec = getattr(rec, step)(**kwargs)
            prepped = rec.prep(frame)
            baked = prepped.bake(frame)
        messages = []
        for w in caught:
            text = str(w.message)
            if text not in messages and not _NOISE_WARNINGS.search(text):
                messages.append(text)
        result["warnings"].extend(messages[:MAX_WARNINGS_PER_METHOD])

        fixed = _fixed_inputs(step, params, candidates)
        if fixed:
            result["warnings"].append(
                "{0} {1} this step, which keeps {2} whatever it selects; not counted as "
                "kept or dropped.".format(
                    ", ".join(fixed),
                    "is a fixed input of" if len(fixed) == 1 else "are fixed inputs of",
                    "it" if len(fixed) == 1 else "them",
                )
            )
        selectable = [c for c in candidates if c not in fixed]
        baked_cols = [str(c) for c in baked.columns]
        result["kept"] = [c for c in selectable if c in baked_cols]
        result["dropped"] = [c for c in selectable if c not in baked_cols]
        new_cols = [c for c in baked_cols if c not in frame.columns]
        if new_cols:
            result["warnings"].append(_derived_columns_note(new_cols, bool(result["kept"])))
        scores, label, direction = _extract_scores(prepped, selectable, step)
        if _kept_all_fallback(prepped, selectable, result["kept"], messages, scores, direction):
            result["kept_all_fallback"] = True
            result["warnings"].insert(0, _KEPT_ALL_NOTE)
        result["scores"] = scores
        result["score_label"] = label
        result["score_direction"] = direction
        result["score_table"] = _extract_score_table(prepped)
        result["score_note"] = _score_note(step, bool(scores))
    except Exception as exc:  # noqa: BLE001 - reported per method, never swallowed
        result["status"] = "error"
        result["error"] = str(exc) or type(exc).__name__
        result["kept"] = []
        result["dropped"] = []
        result["scores"] = {}
        result["score_label"] = None
    return result


def _fixed_inputs(step: str, params: Dict[str, Any], candidates: List[str]) -> List[str]:
    """Candidates the step takes as fixed inputs (``_FIXED_INPUT_PARAMS``), in candidate order."""
    named: set = set()
    for name in _FIXED_INPUT_PARAMS.get(step, ()):
        value = params.get(name)
        if isinstance(value, str):
            named.add(value)
        elif isinstance(value, (list, tuple)):
            named.update(str(v) for v in value)
    return [c for c in candidates if c in named]


def _kept_all_fallback(
    prepped: Any,
    selectable: List[str],
    kept: List[str],
    messages: List[str],
    scores: Optional[Dict[str, Optional[float]]] = None,
    direction: Optional[str] = None,
) -> bool:
    """True when the step kept every candidate only because it selected none.

    Read from the step itself: a warning that says it kept everything, a
    prepared step whose list of selected columns is empty while bake kept all,
    or an importance/coefficient (``higher``/``magnitude``) of exactly zero for
    every column, which ranks none above another. A step that kept every
    column on its merits (no such warning, a full selected list, some non-zero
    score) is not flagged.
    """
    if not selectable or len(kept) != len(selectable):
        return False
    if any(_KEEP_ALL_WARNING.search(text) for text in messages):
        return True
    if (
        direction in ("higher", "magnitude")
        and scores
        and set(scores) >= set(selectable)
        and all(scores[c] == 0 for c in selectable)
    ):
        return True
    for prepared in getattr(prepped, "prepared_steps", None) or []:
        for attr in _SELECTED_ATTRS:
            value = getattr(prepared, attr, None)
            if isinstance(value, (list, tuple)) and len(value) == 0:
                return True
    return False


def _constant_columns(frame: pd.DataFrame, candidates: List[str]) -> List[str]:
    """Candidates with at most one distinct value in ``frame`` (missing values ignored).

    A column with no variance in the rows a method sees says nothing about the
    outcome, so it is not offered to the methods and counts as not kept.
    """
    return [c for c in candidates if frame[c].nunique(dropna=True) <= 1]


def _method_worker(result_queue: Any, payload: Dict[str, Any]) -> None:
    """Child-process entry point. Module-level so it pickles under ``spawn``."""
    try:
        outcome = _execute_method(**payload)
    except BaseException as exc:  # noqa: BLE001 - last-resort guard in the child
        outcome = {
            "step": payload.get("step", ""),
            "status": "error",
            "error": str(exc) or type(exc).__name__,
            "kept": [],
            "dropped": [],
            "scores": {},
            "score_label": None,
            "warnings": [],
            "code": "",
        }
    result_queue.put(outcome)


def _run_isolated(
    payload: Dict[str, Any], cancel: Optional[threading.Event] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[int]]:
    """Run one method in a spawn process and wait for it. Returns (result, exitcode).

    There is no deadline: the call returns when the child sends its result,
    exits without one (a crash), or ``cancel`` is set, in which case the child
    is terminated. The result is None in the last two cases.
    """
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    # daemon=True is the process cap inside a method, keep it: a daemonic
    # process cannot start children, so joblib runs a step's n_jobs=-1 loop
    # (step_select_permutation publishes n_jobs=-1) with one worker instead of
    # a loky pool of cpu_count processes that would also outlive a cancelled
    # or timed-out method. A run is then at most _worker_count(...) processes.
    # tests/test_feature_selection_process_limit.py fails without it.
    process = ctx.Process(target=_method_worker, args=(result_queue, payload), daemon=True)
    process.start()
    result: Optional[Dict[str, Any]] = None
    try:
        while True:
            try:
                result = result_queue.get(timeout=_POLL_SECONDS)
                break
            except queue.Empty:
                if cancel is not None and cancel.is_set():
                    break
                if not process.is_alive():
                    # The child may have put its result just before exiting.
                    try:
                        result = result_queue.get(timeout=1.0)
                    except queue.Empty:
                        result = None
                    break
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        exitcode = process.exitcode
        result_queue.close()
    return result, exitcode


def _skipped(step: str, reason: str) -> Dict[str, Any]:
    return {
        "step": step,
        "status": "skipped",
        "error": reason,
        "kept": [],
        "dropped": [],
        "scores": {},
        "score_label": None,
        "elapsed_seconds": 0.0,
        "warnings": [],
        "code": "",
    }


def _votes(result: Dict[str, Any]) -> bool:
    """A method's kept columns count in consensus: it finished ok and selected something.

    A method that fell back to keeping every candidate (``kept_all_fallback``)
    made no selection, so it casts no vote.
    """
    return result["status"] == "ok" and not result.get("kept_all_fallback")


def _build_consensus(candidates: List[str], results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ok = [r for r in results if _votes(r)]
    rows = []
    for column in candidates:
        kept_by = [r["step"] for r in ok if column in r["kept"]]
        rows.append(
            {
                "column": column,
                "n_kept": len(kept_by),
                "n_methods": len(ok),
                "kept_by": kept_by,
            }
        )
    rows.sort(key=lambda row: (-row["n_kept"], row["column"]))
    return rows


def _build_stability(
    candidates: List[str],
    full_results: List[Dict[str, Any]],
    fold_results: Dict[int, List[Optional[Dict[str, Any]]]],
    n_folds: int,
) -> List[Dict[str, Any]]:
    """Per (method, candidate) share of folds in which the method selected the column.

    Only methods whose full-data run finished ``ok`` get rows. A fold counts
    when it votes (``_votes``): it finished ``ok`` and made a selection.
    ``n_folds`` in a row is the number of folds that voted for that method and
    is the denominator of ``frequency``; when none voted the frequency is None.
    A failed fold, and a fold that kept every candidate as a fallback (it
    selected nothing, so it says nothing about any column), is reported in the
    method's warnings and left out of the frequency.
    """
    rows: List[Dict[str, Any]] = []
    for index, full in enumerate(full_results):
        if full["status"] != "ok" or index not in fold_results:
            continue
        voting_folds: List[Dict[str, Any]] = []
        for fold_index, fold in enumerate(fold_results[index], start=1):
            if fold is not None and _votes(fold):
                voting_folds.append(fold)
            elif fold is not None and fold["status"] == "ok":
                full["warnings"].append(
                    "fold {0}/{1} selected nothing and kept every candidate (fallback): "
                    "no stability vote".format(fold_index, n_folds)
                )
            else:
                error = (fold or {}).get("error") or "no result"
                full["warnings"].append(
                    "fold {0}/{1} failed: {2}".format(fold_index, n_folds, error)
                )
        n_voting = len(voting_folds)
        for column in candidates:
            n_selected = sum(1 for fold in voting_folds if column in fold["kept"])
            rows.append(
                {
                    "step": full["step"],
                    "column": column,
                    "n_folds": n_voting,
                    "n_selected": n_selected,
                    "frequency": (n_selected / n_voting) if n_voting else None,
                }
            )
    return rows


def _fold_frames(frame: pd.DataFrame, n_folds: int) -> List[pd.DataFrame]:
    """Leave-one-block-out folds: contiguous blocks of the (date-sorted) frame.

    Fold ``i`` keeps every row except block ``i``.
    """
    blocks = np.array_split(np.arange(len(frame)), n_folds)
    folds = []
    for held_out in range(n_folds):
        keep = np.concatenate([b for i, b in enumerate(blocks) if i != held_out])
        folds.append(frame.iloc[keep].reset_index(drop=True))
    return folds


def _worker_count(n_jobs: Optional[int], n_tasks: int) -> int:
    """Threads that run tasks at once: n_jobs, capped at the cores and the task count."""
    if n_jobs is None:
        requested = 1
    else:
        from py_workflows.parallel_utils import get_n_workers

        requested = get_n_workers(int(n_jobs))
    return max(1, min(requested, os.cpu_count() or 1, n_tasks))


def _cancelled(step: str, elapsed: float = 0.0) -> Dict[str, Any]:
    return {
        "step": step,
        "status": "cancelled",
        "error": "Cancelled before it finished.",
        "kept": [],
        "dropped": [],
        "scores": {},
        "score_label": None,
        "elapsed_seconds": elapsed,
        "warnings": [],
        "code": "",
    }


def _run_task(payload: Dict[str, Any], cancel: Optional[threading.Event] = None) -> Dict[str, Any]:
    """Run one (method, data) task in its own process and time it in this thread.

    A task whose run was cancelled before it started never starts a process;
    one killed mid-run is reported as cancelled. A result that arrived before
    the cancellation is kept.
    """
    if cancel is not None and cancel.is_set():
        return _cancelled(payload["step"])
    started = time.monotonic()
    result, exitcode = _run_isolated(payload, cancel)
    elapsed = round(time.monotonic() - started, 4)
    if result is None and cancel is not None and cancel.is_set():
        return _cancelled(payload["step"], elapsed)
    if result is None:
        result = {
            "step": payload["step"],
            "status": "error",
            "error": "worker process exited (code {0}) without a result".format(exitcode),
            "kept": [],
            "dropped": [],
            "scores": {},
            "score_label": None,
            "warnings": [],
            "code": "",
        }
    result["step"] = payload["step"]
    result["elapsed_seconds"] = elapsed
    return result


_RUN_SLOTS = threading.BoundedSemaphore(2)

#: Cancel flags of the runs in flight that carry a run id; run_id -> event.
_LIVE_RUNS: Dict[str, threading.Event] = {}
_LIVE_RUNS_LOCK = threading.Lock()


class RunProgress:
    """What a run in flight has done so far, for ``GET /run/{run_id}/status``.

    One entry per method (per method and group in a per-group run), declared
    before the tasks start and updated by the pool threads as each child
    process starts and finishes. A method's tasks are its full-data run plus
    one per stability fold; its status is ``pending`` until a task starts,
    ``running`` until all are done, then the status of its full-data run
    (``ok``, ``error`` or ``cancelled``). A method that will not run is
    ``skipped`` from the start. Only counts, names and times are kept here;
    results stay with the run's own request.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._order: List[int] = []
        self._entries: Dict[int, Dict[str, Any]] = {}

    def declare(
        self,
        slot: int,
        step: str,
        n_tasks: int,
        group: Optional[str] = None,
        skipped: bool = False,
    ) -> None:
        with self._lock:
            if slot not in self._entries:
                self._order.append(slot)
            self._entries[slot] = {
                "step": step,
                "group": group,
                "status": "skipped" if skipped else "pending",
                "tasks_total": 0 if skipped else int(n_tasks),
                "tasks_done": 0,
                "tasks_running": 0,
                "first_start": None,
                "last_end": None,
                "full_status": None,
            }

    def task_started(self, slot: int) -> None:
        with self._lock:
            entry = self._entries.get(slot)
            if entry is None:
                return
            entry["tasks_running"] += 1
            if entry["first_start"] is None:
                entry["first_start"] = time.monotonic()
            entry["status"] = "running"

    def task_finished(
        self, slot: int, fold: Optional[int], status: str, started: bool = True
    ) -> None:
        """Record a task's end; ``started=False`` for one cancelled before it began."""
        with self._lock:
            entry = self._entries.get(slot)
            if entry is None:
                return
            if started:
                entry["tasks_running"] = max(0, entry["tasks_running"] - 1)
            entry["tasks_done"] += 1
            entry["last_end"] = time.monotonic()
            if fold is None:
                entry["full_status"] = status
            if entry["tasks_done"] >= entry["tasks_total"]:
                entry["status"] = entry["full_status"] or status

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            methods = []
            for slot in self._order:
                entry = self._entries[slot]
                seconds = None
                if entry["first_start"] is not None:
                    finished = entry["tasks_done"] >= entry["tasks_total"]
                    end = entry["last_end"] if finished and entry["last_end"] else now
                    seconds = round(max(0.0, end - entry["first_start"]), 2)
                methods.append(
                    {
                        "step": entry["step"],
                        "group": entry["group"],
                        "status": entry["status"],
                        "tasks_total": entry["tasks_total"],
                        "tasks_done": entry["tasks_done"],
                        "seconds": seconds,
                    }
                )
            return {
                "elapsed_seconds": round(now - self._started, 2),
                "tasks_total": sum(m["tasks_total"] for m in methods),
                "tasks_done": sum(m["tasks_done"] for m in methods),
                "tasks_running": sum(e["tasks_running"] for e in self._entries.values()),
                "methods": methods,
            }


#: Progress of the runs in flight that carry a run id; run_id -> RunProgress.
_RUN_PROGRESS: Dict[str, RunProgress] = {}


def register_run(run_id: str) -> threading.Event:
    """Record a run in flight and return its cancel flag. Pair with ``unregister_run``."""
    with _LIVE_RUNS_LOCK:
        if run_id in _LIVE_RUNS:
            raise FeatureSelectionError(409, "a run with this run_id is already in progress")
        cancel = threading.Event()
        _LIVE_RUNS[run_id] = cancel
        _RUN_PROGRESS[run_id] = RunProgress()
        return cancel


def unregister_run(run_id: str) -> None:
    with _LIVE_RUNS_LOCK:
        _LIVE_RUNS.pop(run_id, None)
        _RUN_PROGRESS.pop(run_id, None)


def run_progress(run_id: str) -> Optional[RunProgress]:
    """The progress record of a run in flight, or None when no such run is in flight."""
    with _LIVE_RUNS_LOCK:
        return _RUN_PROGRESS.get(run_id)


def run_status(run_id: str) -> Optional[Dict[str, Any]]:
    """Progress of a run in flight: task counts and each method's state. None when not in flight."""
    with _LIVE_RUNS_LOCK:
        progress = _RUN_PROGRESS.get(run_id)
        cancel = _LIVE_RUNS.get(run_id)
    if progress is None or cancel is None:
        return None
    return {"run_id": run_id, "cancelling": cancel.is_set(), **progress.snapshot()}


def cancel_run(run_id: str) -> bool:
    """Ask a run in flight to stop. False when no such run is in flight."""
    with _LIVE_RUNS_LOCK:
        cancel = _LIVE_RUNS.get(run_id)
    if cancel is None:
        return False
    cancel.set()
    return True


def _tracked_task(
    slot: int,
    fold: Optional[int],
    payload: Dict[str, Any],
    cancel: Optional[threading.Event],
    progress: Optional[RunProgress],
) -> Dict[str, Any]:
    """``_run_task`` that also reports the task's start and end to the run's progress record."""
    if progress is None:
        return _run_task(payload, cancel)
    started = not (cancel is not None and cancel.is_set())
    if started:
        progress.task_started(slot)
    status = "error"
    try:
        result = _run_task(payload, cancel)
        status = str(result.get("status", "error"))
        return result
    finally:
        progress.task_finished(slot, fold, status, started)


def _run_tasks(
    tasks: List[Tuple[int, Optional[int], Dict[str, Any]]],
    n_jobs: Optional[int],
    cancel: Optional[threading.Event],
    results: List[Optional[Dict[str, Any]]],
    fold_results: Dict[int, List[Optional[Dict[str, Any]]]],
    n_folds: int,
    progress: Optional[RunProgress] = None,
) -> None:
    """Run the tasks on a thread pool, each in its own process, filling the results in place."""
    if not tasks:
        return
    with ThreadPoolExecutor(
        max_workers=_worker_count(n_jobs, len(tasks)),
        thread_name_prefix="feature-selection",
    ) as pool:
        futures = [
            (index, fold, pool.submit(_tracked_task, index, fold, payload, cancel, progress))
            for index, fold, payload in tasks
        ]
        for index, fold, future in futures:
            outcome_result = future.result()
            if fold is None:
                results[index] = outcome_result
            else:
                fold_results.setdefault(index, [None] * n_folds)[fold] = outcome_result


#: Rows a group needs, after the run's row filters, to be run in per-group mode.
DEFAULT_MIN_GROUP_ROWS = 30

_USES_GROUP_REASON = "uses the group column; run it pooled"


def _uses_group_column(step: str) -> bool:
    """True when a pooled run would hand this step the group column.

    That is a step with a ``group_by`` parameter or a parameter filled from the
    group role (``_ROLE_PARAMS``), the same rule ``_execute_method`` applies.
    """
    from py_recipes import Recipe

    method = getattr(Recipe, step, None)
    if method is None:
        return False
    if "group" in _ROLE_PARAMS.get(step, {}).values():
        return True
    return "group_by" in inspect.signature(method).parameters


def _prepare_methods(
    methods: List[Dict[str, Any]],
    group_column: Optional[str],
    n_candidates: int,
    per_group: bool,
) -> List[Dict[str, Any]]:
    """Check each requested method once, in request order.

    Each entry has ``step`` and either ``skip`` (the reason it will not run) or
    ``params`` (resolved, with any default cutoff and seed applied) and
    ``notes`` (one sentence per default applied).
    An object parameter outside the allowlists is a 422 even for a step that
    would be skipped.
    """
    prepared: List[Dict[str, Any]] = []
    for spec in methods:
        step = str(spec.get("step", ""))
        params = dict(spec.get("params") or {})
        try:
            params = _validate_params(step, params)
            params = _resolve_object_params(step, params)
        except ObjectParamError as exc:
            raise FeatureSelectionError(422, str(exc)) from exc
        reason = _not_runnable_reason(step)
        if reason is None and per_group and _uses_group_column(step):
            reason = _USES_GROUP_REASON
        if reason is None and "group" in _ROLE_PARAMS.get(step, {}).values() and not group_column:
            reason = _NEEDS_GROUP_REASON
        if reason is not None:
            prepared.append({"step": step, "skip": reason})
            continue
        params, cutoff_note = _apply_default_cutoff(step, params, n_candidates)
        params, seed_note = _apply_default_seed(step, params)
        notes = [note for note in (cutoff_note, seed_note) if note]
        prepared.append({"step": step, "skip": None, "params": params, "notes": notes})
    return prepared


def _run_with_limit(
    tasks: List[Tuple[int, Optional[int], Dict[str, Any]]],
    n_jobs: Optional[int],
    cancel: Optional[threading.Event],
    results: List[Optional[Dict[str, Any]]],
    fold_results: Dict[int, List[Optional[Dict[str, Any]]]],
    n_folds: int,
    max_seconds: Optional[float],
    progress: Optional[RunProgress] = None,
) -> Tuple[Optional[threading.Event], bool, Optional[str]]:
    """Run the tasks under the optional run-time limit.

    Returns (cancel flag, timed out, limit note). Tasks stopped by the limit
    carry the note as their error.
    """
    timed_out = threading.Event()
    timer: Optional[threading.Timer] = None
    if tasks and max_seconds is not None and max_seconds > 0:
        if cancel is None:
            cancel = threading.Event()
        stop = cancel

        def _expire() -> None:
            timed_out.set()
            stop.set()

        timer = threading.Timer(max_seconds, _expire)
        timer.daemon = True
        timer.start()
    try:
        _run_tasks(tasks, n_jobs, cancel, results, fold_results, n_folds, progress)
    finally:
        if timer is not None:
            timer.cancel()
    limit_note = None
    if timed_out.is_set():
        limit_note = (
            "Stopped: the run reached the server's maximum run time of {0:g} seconds.".format(
                max_seconds
            )
        )
        for collected in [results] + list(fold_results.values()):
            for item in collected:
                if item is not None and item.get("status") == "cancelled":
                    item["error"] = limit_note
    return cancel, timed_out.is_set(), limit_note


def _constant_columns_warning(constant: List[str]) -> str:
    shown = ", ".join(constant[:10]) + (", ..." if len(constant) > 10 else "")
    return (
        "{0} {1} a single value in these rows ({2}): not offered to any method, so "
        "{3} as not kept.".format(
            len(constant),
            "column has" if len(constant) == 1 else "columns have",
            shown,
            "it counts" if len(constant) == 1 else "they count",
        )
    )


def _pooled_groups_warning(group_column: str, n_groups: int) -> str:
    """Run warning for a pooled run on a panel: the groups were stacked in one table."""
    return (
        "The group column '{0}' has {1} groups and this run stacked them in one table. "
        "Methods that use the order of rows (lags, Granger tests, autocorrelation) read "
        "across group boundaries. Tick 'Run per group' to run each group on its own rows."
    ).format(group_column, n_groups)


def run_feature_selection(
    file_id: str,
    outcome: str,
    methods: List[Dict[str, Any]],
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    n_jobs: Optional[int] = None,
    stability_folds: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
    max_seconds: Optional[float] = None,
    per_group: bool = False,
    min_group_rows: int = DEFAULT_MIN_GROUP_ROWS,
    groups: Optional[List[str]] = None,
    max_per_group_tasks: Optional[int] = None,
    group_min_votes: Optional[int] = None,
    progress: Optional[RunProgress] = None,
) -> Dict[str, Any]:
    """Run each requested method in isolation and build the consensus table.

    Every row with an outcome is used. ``n_jobs`` follows the library
    convention (1/None sequential, -1 all cores, -2 all but one, N workers) and
    is capped at the machine's cores. With ``stability_folds=k`` each method
    also runs on k leave-one-block-out folds and the response carries a
    ``stability`` table.

    Setting ``cancel`` (from another thread) terminates the live child
    processes and stops further tasks from starting. The call then returns
    with ``cancelled=True``: finished methods keep their results and the rest
    have ``status="cancelled"``.

    ``max_seconds`` (None or 0: no limit) stops the run the same way once that
    many seconds have passed since the tasks started. The response then has
    ``timed_out=True`` and the stopped methods say they hit the limit.

    ``per_group=True`` (needs ``group_column``) runs every method on each
    group's own rows instead; see ``_run_per_group``.
    """
    if len(methods) > MAX_METHODS:
        raise FeatureSelectionError(
            422, "at most {0} methods per request (got {1})".format(MAX_METHODS, len(methods))
        )
    if stability_folds is not None and stability_folds < 2:
        raise FeatureSelectionError(422, "stability_folds must be at least 2")
    if per_group and not group_column:
        raise FeatureSelectionError(422, "per_group needs a group column")
    if not per_group and groups is not None:
        raise FeatureSelectionError(422, "groups applies only to a per-group run (per_group=true)")
    if per_group and min_group_rows < 1:
        raise FeatureSelectionError(422, "min_group_rows must be at least 1")
    if not per_group and group_min_votes is not None:
        raise FeatureSelectionError(
            422, "group_min_votes applies only to a per-group run (per_group=true)"
        )
    if group_min_votes is not None and not 1 <= group_min_votes <= MAX_METHODS:
        raise FeatureSelectionError(
            422, "group_min_votes must be between 1 and {0}".format(MAX_METHODS)
        )
    data = _load_dataset(file_id)
    run_warnings: List[str] = []

    if outcome not in data.columns:
        raise FeatureSelectionError(422, "outcome '{0}' not in dataset".format(outcome))
    if not pd.api.types.is_numeric_dtype(data[outcome]) or pd.api.types.is_bool_dtype(
        data[outcome]
    ):
        raise FeatureSelectionError(422, "outcome '{0}' must be numeric".format(outcome))
    if date_column is not None and date_column not in data.columns:
        raise FeatureSelectionError(422, "date column '{0}' not in dataset".format(date_column))
    if group_column is not None and group_column not in data.columns:
        raise FeatureSelectionError(422, "group column '{0}' not in dataset".format(group_column))
    if group_column is not None and group_column == outcome:
        raise FeatureSelectionError(422, "group column must differ from the outcome")

    frame = data.copy()
    if date_column is not None:
        n_undated = int(frame[date_column].isna().sum())
        if n_undated:
            frame = frame[frame[date_column].notna()]
            run_warnings.append(
                "Dropped {0} rows with a missing '{1}' value.".format(n_undated, date_column)
            )
        frame = frame.sort_values(date_column, kind="mergesort")
    frame = frame.reset_index(drop=True)

    n_missing_outcome = int(frame[outcome].isna().sum())
    if n_missing_outcome:
        frame = frame[frame[outcome].notna()].reset_index(drop=True)
        run_warnings.append("Dropped {0} rows with a missing outcome.".format(n_missing_outcome))
    if frame.empty:
        raise FeatureSelectionError(
            422,
            "no rows have a value for the outcome '{0}'{1}; choose another outcome".format(
                outcome, " and the date column" if date_column is not None else ""
            ),
        )

    candidates = _numeric_candidates(frame, [outcome, date_column, group_column])
    if not candidates:
        raise FeatureSelectionError(
            422, "no numeric predictors remain after excluding the outcome, date and group columns"
        )
    n_nan_candidates = int(frame[candidates].isna().any(axis=0).sum())
    if n_nan_candidates:
        run_warnings.append(
            "{0} candidate columns contain missing values; steps may drop rows or fail.".format(
                n_nan_candidates
            )
        )
    if not per_group and len(frame) < DEFAULT_MIN_GROUP_ROWS:
        # Per-group runs skip groups below min_group_rows; a pooled run on so few
        # rows still runs, but says plainly that its selections rest on little data.
        run_warnings.append(
            "Only {0} row{1} have a value for the outcome, fewer than {2}; "
            "selections from so few rows are unreliable.".format(
                len(frame), "" if len(frame) == 1 else "s", DEFAULT_MIN_GROUP_ROWS
            )
        )
    if not per_group and group_column is not None:
        n_groups = int(frame[group_column].nunique(dropna=True))
        if n_groups > 1:
            run_warnings.append(_pooled_groups_warning(group_column, n_groups))
    if per_group:
        assert group_column is not None
        return _run_per_group(
            file_id=file_id,
            outcome=outcome,
            frame=frame,
            candidates=candidates,
            methods=methods,
            group_column=group_column,
            groups=groups,
            min_group_rows=min_group_rows,
            stability_folds=stability_folds,
            n_jobs=n_jobs,
            cancel=cancel,
            max_seconds=max_seconds,
            run_warnings=run_warnings,
            max_tasks=max_per_group_tasks,
            group_min_votes=group_min_votes,
            progress=progress,
        )
    constant = _constant_columns(frame, candidates)
    if len(constant) == len(candidates):
        raise FeatureSelectionError(
            422,
            "every numeric predictor has a single value in the rows with an outcome; "
            "there is nothing to select",
        )
    if constant:
        run_warnings.append(_constant_columns_warning(constant))
    # Methods see only the columns with variance; consensus and stability still
    # list every candidate, so a constant column reads as not kept.
    offered = [c for c in candidates if c not in constant]
    if stability_folds is not None and stability_folds > len(frame):
        raise FeatureSelectionError(
            422,
            "stability_folds={0} exceeds the {1} usable rows".format(stability_folds, len(frame)),
        )
    folds = _fold_frames(frame, stability_folds) if stability_folds else []

    # One full-data task per runnable method, then one task per (method, fold).
    results: List[Optional[Dict[str, Any]]] = [None] * len(methods)
    default_notes: Dict[int, List[str]] = {}
    tasks: List[Tuple[int, Optional[int], Dict[str, Any]]] = []
    for index, entry in enumerate(_prepare_methods(methods, group_column, len(offered), False)):
        step = entry["step"]
        if entry["skip"] is not None:
            results[index] = _skipped(step, entry["skip"])
            if progress is not None:
                progress.declare(index, step, 0, skipped=True)
            continue
        if progress is not None:
            progress.declare(index, step, 1 + len(folds))
        if entry["notes"]:
            default_notes[index] = entry["notes"]
        base = {
            "step": step,
            "params": entry["params"],
            "candidates": offered,
            "outcome": outcome,
            "group_column": group_column,
        }
        tasks.append((index, None, {**base, "data": frame}))
        for fold_index, fold_frame in enumerate(folds):
            tasks.append((index, fold_index, {**base, "data": fold_frame}))

    fold_results: Dict[int, List[Optional[Dict[str, Any]]]] = {}
    cancel, timed_out, limit_note = _run_with_limit(
        tasks, n_jobs, cancel, results, fold_results, len(folds), max_seconds, progress
    )
    if limit_note:
        run_warnings.append(limit_note)

    full_results: List[Dict[str, Any]] = [r for r in results if r is not None]
    for index, notes in default_notes.items():
        result = results[index]
        if result is not None:
            result["warnings"] = list(notes) + list(result.get("warnings") or [])

    stability = None
    if stability_folds:
        # Every method index holds a result (run or skipped), so full_results
        # and fold_results share the request's method indices.
        stability = _build_stability(candidates, full_results, fold_results, stability_folds)

    return {
        "file_id": file_id,
        "outcome": outcome,
        "n_rows_used": int(len(frame)),
        "candidate_columns": candidates,
        "results": full_results,
        "consensus": _build_consensus(candidates, full_results),
        "stability": stability,
        "cancelled": cancel is not None and cancel.is_set(),
        "timed_out": timed_out,
        "warnings": run_warnings,
    }


# ---------------------------------------------------------------------------
# Per-group mode
# ---------------------------------------------------------------------------


def _group_labels(series: pd.Series) -> pd.Series:
    """Each row's group as text (the key requests and responses use); None when missing."""
    return series.map(lambda value: None if pd.isna(value) else str(value))


def _group_row_counts(frame: pd.DataFrame, group_column: str) -> Tuple[Dict[str, int], int]:
    """Usable rows per group label, in sorted label order, and rows with no group."""
    labels = _group_labels(frame[group_column])
    n_missing = int(labels.isna().sum())
    counts = labels.dropna().value_counts()
    return {label: int(counts[label]) for label in sorted(counts.index)}, n_missing


def list_groups(
    file_id: str,
    group_column: str,
    outcome: Optional[str] = None,
    date_column: Optional[str] = None,
    max_tasks: Optional[int] = None,
) -> Dict[str, Any]:
    """Groups of ``group_column`` with the rows a run would use in each.

    The same row filters as a run apply: rows with a missing date (when a date
    column is given) or a missing outcome (when an outcome is given) are left out.
    """
    data = _load_dataset(file_id)
    for name, label in ((group_column, "group"), (outcome, "outcome"), (date_column, "date")):
        if name is not None and name not in data.columns:
            raise FeatureSelectionError(422, "{0} column '{1}' not in dataset".format(label, name))
    frame = data
    if date_column is not None:
        frame = frame[frame[date_column].notna()]
    if outcome is not None:
        frame = frame[frame[outcome].notna()]
    counts, n_missing = _group_row_counts(frame, group_column)
    return {
        "group_column": group_column,
        "groups": [{"group": label, "n_rows": n} for label, n in counts.items()],
        "n_missing_group": n_missing,
        "max_tasks": int(max_tasks) if max_tasks else None,
    }


def _group_min_votes(n_voting: int, min_votes: Optional[int]) -> int:
    """Methods that must keep a feature for it to count as kept in one group.

    ``min_votes=None`` is a majority of the group's voting methods,
    ``ceil(n / 2)``. A given value is held between 1 and the group's voting
    methods, so a group where a method failed can still keep a feature.
    """
    wanted = min_votes if min_votes is not None else -(-n_voting // 2)
    return max(1, min(int(wanted), max(1, n_voting)))


def _build_cross_group_consensus(
    candidates: List[str],
    group_entries: List[Dict[str, Any]],
    min_votes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Per candidate: in how many groups that group's own consensus keeps it.

    A feature is kept in a group when at least ``_group_min_votes`` of that
    group's voting methods kept it: by default a majority of them
    (``ceil(n / 2)``), or ``min_votes`` when the request gives one (held to the
    group's voting methods). ``n_groups`` counts the groups with at least one
    ok method that selected something (``_votes``); a group without one has
    no consensus and is left out of it.
    """
    eligible = [g for g in group_entries if any(_votes(r) for r in g["results"])]
    kept_lookup = []
    for g in eligible:
        n_voting = sum(1 for r in g["results"] if _votes(r))
        threshold = _group_min_votes(n_voting, min_votes)
        kept_lookup.append(
            (g["group"], {row["column"] for row in g["consensus"] if row["n_kept"] >= threshold})
        )
    rows = []
    for column in candidates:
        kept_in = [label for label, kept in kept_lookup if column in kept]
        rows.append(
            {
                "column": column,
                "n_groups_kept": len(kept_in),
                "n_groups": len(eligible),
                "kept_in": kept_in,
            }
        )
    rows.sort(key=lambda row: (-row["n_groups_kept"], row["column"]))
    return rows


def _run_per_group(
    file_id: str,
    outcome: str,
    frame: pd.DataFrame,
    candidates: List[str],
    methods: List[Dict[str, Any]],
    group_column: str,
    groups: Optional[List[str]],
    min_group_rows: int,
    stability_folds: Optional[int],
    n_jobs: Optional[int],
    cancel: Optional[threading.Event],
    max_seconds: Optional[float],
    run_warnings: List[str],
    max_tasks: Optional[int] = None,
    group_min_votes: Optional[int] = None,
    progress: Optional[RunProgress] = None,
) -> Dict[str, Any]:
    """Run every method on each group's own rows.

    ``frame`` has had the run's row filters applied (date sorted, missing date
    and outcome dropped). Each group's rows are cut from it and handed to the
    method tasks alone, so no group's rows reach another group's selection; the
    group column itself is not passed to any step. Tasks of every group share
    one thread pool, so ``n_jobs``, cancel and ``max_seconds`` act on the whole
    run. Candidates are the pooled candidate columns less any column with a
    single value in that group's rows (not offered there, counted as not kept);
    a group where every candidate has a single value is skipped.

    A group with fewer than ``min_group_rows`` usable rows is skipped (never
    pooled). With ``stability_folds=k`` the folds are cut from each group's own
    rows; a group with fewer than k rows reports its stability as unavailable.
    Methods that would use the group column are skipped in every group.

    ``max_tasks`` (None or 0: no limit) refuses the run with a 422 before any
    group frame or task is built when the processes it would start exceed it.
    """
    labels = _group_labels(frame[group_column])
    counts, n_missing = _group_row_counts(frame, group_column)
    if n_missing:
        run_warnings.append(
            "Left out {0} rows with a missing '{1}' value.".format(n_missing, group_column)
        )
    if groups is None:
        requested = list(counts)
    else:
        unknown = [g for g in groups if g not in counts]
        if unknown:
            raise FeatureSelectionError(
                422,
                "groups not in column '{0}' (after the row filters): {1}".format(
                    group_column, ", ".join(unknown[:10])
                ),
            )
        wanted = set(groups)
        requested = [label for label in counts if label in wanted]

    groups_run: List[str] = []
    groups_skipped: List[Dict[str, Any]] = []
    # Per group: the candidates with variance in that group's rows. A column
    # constant in a group is not offered to that group's methods.
    offered_by_group: Dict[str, List[str]] = {}
    constant_by_group: List[Tuple[str, List[str]]] = []
    # One grouped pass (no per-group frame is cut before the task limit check).
    distinct = frame[candidates].groupby(labels).nunique(dropna=True)
    for label in requested:
        n_rows = counts[label]
        if n_rows < min_group_rows:
            groups_skipped.append(
                {
                    "group": label,
                    "n_rows": n_rows,
                    "reason": "{0} usable rows, fewer than the minimum of {1} per group".format(
                        n_rows, min_group_rows
                    ),
                }
            )
            continue
        constant = [c for c in candidates if distinct.at[label, c] <= 1]
        if len(constant) == len(candidates):
            groups_skipped.append(
                {
                    "group": label,
                    "n_rows": n_rows,
                    "reason": "every candidate column has a single value in this group",
                }
            )
            continue
        if constant:
            constant_by_group.append((label, constant))
        offered_by_group[label] = [c for c in candidates if c not in constant]
        groups_run.append(label)
    if constant_by_group:
        shown = "; ".join(
            "{0} ({1})".format(label, ", ".join(cols)) for label, cols in constant_by_group[:10]
        )
        run_warnings.append(
            "Columns with a single value in a group's rows were not offered to that group's "
            "methods and count as not kept there: {0}{1}.".format(
                shown, "; ..." if len(constant_by_group) > 10 else ""
            )
        )

    prepared = _prepare_methods(methods, group_column, len(candidates), True)
    n_methods = len(prepared)
    n_folds = stability_folds or 0
    if max_tasks:
        n_runnable = sum(1 for entry in prepared if entry["skip"] is None)
        n_tasks = sum(
            n_runnable * (1 + (n_folds if n_folds and n_folds <= counts[label] else 0))
            for label in groups_run
        )
        if n_tasks > max_tasks:
            raise FeatureSelectionError(
                422,
                "this per-group run would start {0:,} method runs ({1} methods x {2} groups"
                "{3}), above the server's limit of {4:,}. Choose fewer groups or methods, "
                "drop the stability folds, or raise the minimum rows per group.".format(
                    n_tasks,
                    n_runnable,
                    len(groups_run),
                    " x (1 + {0} folds)".format(n_folds) if n_folds else "",
                    max_tasks,
                ),
            )
    results: List[Optional[Dict[str, Any]]] = [None] * (n_methods * len(groups_run))
    tasks: List[Tuple[int, Optional[int], Dict[str, Any]]] = []
    group_frames: Dict[str, pd.DataFrame] = {}
    folds_available: Dict[str, bool] = {}
    for g_index, label in enumerate(groups_run):
        group_frame = frame[labels == label].reset_index(drop=True)
        group_frames[label] = group_frame
        folds_available[label] = bool(n_folds) and n_folds <= len(group_frame)
        folds = _fold_frames(group_frame, n_folds) if folds_available[label] else []
        for m_index, entry in enumerate(prepared):
            slot = g_index * n_methods + m_index
            if entry["skip"] is not None:
                results[slot] = _skipped(entry["step"], entry["skip"])
                if progress is not None:
                    progress.declare(slot, entry["step"], 0, group=label, skipped=True)
                continue
            if progress is not None:
                progress.declare(slot, entry["step"], 1 + len(folds), group=label)
            base = {
                "step": entry["step"],
                "params": entry["params"],
                "candidates": offered_by_group[label],
                "outcome": outcome,
                # Never handed to a step: a per-group run sees one group only.
                "group_column": None,
            }
            tasks.append((slot, None, {**base, "data": group_frame}))
            for fold_index, fold_frame in enumerate(folds):
                tasks.append((slot, fold_index, {**base, "data": fold_frame}))

    fold_results: Dict[int, List[Optional[Dict[str, Any]]]] = {}
    cancel, timed_out, limit_note = _run_with_limit(
        tasks, n_jobs, cancel, results, fold_results, n_folds, max_seconds, progress
    )
    if limit_note:
        run_warnings.append(limit_note)

    group_entries: List[Dict[str, Any]] = []
    for g_index, label in enumerate(groups_run):
        start = g_index * n_methods
        group_results: List[Dict[str, Any]] = []
        for m_index, entry in enumerate(prepared):
            result = results[start + m_index]
            assert result is not None
            notes = entry.get("notes") or []
            if notes:
                result["warnings"] = list(notes) + list(result.get("warnings") or [])
            group_results.append(result)
        stability = None
        stability_note = None
        if n_folds:
            if folds_available[label]:
                local_folds = {
                    m_index: fold_results[start + m_index]
                    for m_index in range(n_methods)
                    if start + m_index in fold_results
                }
                stability = _build_stability(candidates, group_results, local_folds, n_folds)
            else:
                stability_note = (
                    "Stability unavailable: this group has {0} usable rows, fewer than the "
                    "{1} stability folds."
                ).format(len(group_frames[label]), n_folds)
        n_voting = sum(1 for r in group_results if _votes(r))
        group_entries.append(
            {
                "group": label,
                "n_rows_used": int(len(group_frames[label])),
                "results": group_results,
                "consensus": _build_consensus(candidates, group_results),
                "n_voting_methods": n_voting,
                # Methods that must keep a feature for the cross-group consensus
                # to count it as kept in this group.
                "min_votes": _group_min_votes(n_voting, group_min_votes),
                "stability": stability,
                "stability_note": stability_note,
            }
        )

    return {
        "file_id": file_id,
        "outcome": outcome,
        "per_group": True,
        "group_column": group_column,
        "min_group_rows": int(min_group_rows),
        "n_rows_used": int(sum(len(f) for f in group_frames.values())),
        "candidate_columns": candidates,
        "groups_run": groups_run,
        "groups_skipped": groups_skipped,
        "groups": group_entries,
        # None: a majority of each group's voting methods.
        "group_min_votes": int(group_min_votes) if group_min_votes is not None else None,
        "cross_group_consensus": _build_cross_group_consensus(
            candidates, group_entries, group_min_votes
        ),
        "cancelled": cancel is not None and cancel.is_set(),
        "timed_out": timed_out,
        "warnings": run_warnings,
    }
