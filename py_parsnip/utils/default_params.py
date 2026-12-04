"""
Frequency-adaptive default-parameter resolver (KEYSTONE).

This module is the SINGLE central place where "unset" (None / absent) overfit-relevant
model hyper-parameters are resolved to conservative, frequency- and length-aware defaults
at FIT TIME (when the data and date column are known).

Design contract (read this before touching any model spec / engine file)
=======================================================================
1.  SENTINEL CONVENTION — ``None`` (or *absent from* ``spec.args``) means "auto / please
    resolve me". An explicit non-None value supplied by the user is an OVERRIDE and is
    returned UNCHANGED. This reproduces today's behaviour exactly for any param the user
    set, and is non-negotiable for backward compatibility.

2.  RESOLVER SIGNATURE — the only public entry point is::

        resolve_default_params(model_type, engine, params, *, freq=None,
                               n_obs=None, n_features=None) -> dict

    ``params`` is a plain dict (a copy of ``spec.args``). The returned dict is a NEW dict:
    every explicit (present, non-None) entry is copied verbatim; every param the policy
    registry owns that is currently unset (absent or None) is filled with the resolved
    default for the (frequency-bucket, length-bucket) cell. Params the registry does not
    know about are left untouched.

3.  CENTRAL WIRING — resolution is invoked exactly once per fit, centrally, inside
    ``ModelSpec.fit()`` (see ``py_parsnip/model_spec.py``), on BOTH fit paths:
        * the standard mold/forge path  (``engine.fit(spec, molded, ...)``)
        * the raw path                  (``engine.fit_raw(spec, data, formula, ...)``)
    The fit method derives ``freq`` (via ``pd.infer_freq`` on the date column, reusing
    ``TimeSeriesEngine._infer_frequency`` semantics), ``n_obs`` (row count) and
    ``n_features`` (numeric predictor count) from the fit-time data, calls this resolver,
    and builds a RESOLVED COPY of the frozen spec with ``dataclasses.replace(spec,
    args=resolved_args)``. The frozen ModelSpec is NEVER mutated.

4.  ENGINE CONSUMPTION (Phase 2) — every in-scope engine must read its overfit params
    from the (already-resolved) ``spec.args`` and MUST NOT hard-code its own overfit
    default for any param this registry owns. Where an engine today does
    ``model_args.setdefault("max_depth", 6)`` or ``args.get("tree_depth", 6)``, that
    library-default fallback must be removed (or made a last-resort only-if-truly-absent
    guard) so the resolved value is authoritative. Frequency/length resolution lives HERE,
    not in the engine.

5.  GRACEFUL FALLBACK — if ``freq`` is None / uninferable, a documented conservative
    STATIC fallback is used per param (the most-regularised "short"/low-frequency cell,
    biasing to regularise per the project rule), unless that param's table has an
    explicit ``unknown`` row. ``gen_additive_mod`` ``adjust_deg_free`` does: no date
    frequency resolves to 10, and a yearly short series still resolves to 3. The
    resolver NEVER raises; any internal error falls back to returning the input
    params unchanged.

Frequency bucketing
-------------------
A pandas frequency string is mapped to a coarse family::

    D, B, C*           -> "daily"
    W*                 -> "weekly"
    M, MS, ME, BM*     -> "monthly"
    Q, QS, QE, BQ*     -> "quarterly"
    A, Y, AS, YS, ...  -> "yearly"
    H / T / S / etc.   -> "daily"   (sub-daily treated as the high-frequency / daily cell)

Length bucketing
----------------
``short`` / ``medium`` / ``long`` are derived from ``n_obs`` using frequency-aware
thresholds (a "long" series has many complete cycles; a "short" series has few). The
thresholds below follow the JSON rationale ("a SARIMA coefficient costs ~10-15 obs",
"never more than ~n_obs/10 changepoints"):

    daily      : short < 180,  medium < 730,  else long   (~6mo / ~2yr)
    weekly     : short < 52,   medium < 156,  else long   (~1yr / ~3yr)
    monthly    : short < 36,   medium < 72,   else long   (~3yr / ~6yr)
    quarterly  : short < 16,   medium < 40,   else long   (~4yr / ~10yr)
    yearly     : short < 10,   medium < 20,   else long
    (unknown)  : short < 60,   medium < 200,  else long   (generic fallback)

When ``n_obs`` is None, the conservative "short" bucket is used.
"""

from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Bucketing helpers
# ---------------------------------------------------------------------------

# Coarse frequency families used as policy keys.
FREQ_FAMILIES = ("daily", "weekly", "monthly", "quarterly", "yearly")

# Conservative static fallback family when frequency is unknown/uninferable.
# A policy table may opt into this bucket by name. Tables without an ``unknown``
# row reuse the most-regularised "short"+conservative-frequency cell.
UNKNOWN_FREQ = "unknown"

# Frequency-aware length thresholds: (short_max_exclusive, medium_max_exclusive).
# A value of n_obs < short_max -> "short"; < medium_max -> "medium"; else "long".
_LENGTH_THRESHOLDS = {
    "daily": (180, 730),
    "weekly": (52, 156),
    "monthly": (36, 72),
    "quarterly": (16, 40),
    "yearly": (10, 20),
    UNKNOWN_FREQ: (60, 200),
}


def freq_to_bucket(freq: Optional[str]) -> str:
    """Map a pandas frequency string to a coarse frequency family.

    Returns one of FREQ_FAMILIES, or UNKNOWN_FREQ when ``freq`` is None / unrecognised.
    Sub-daily frequencies (H, T/min, S, ms, ...) are bucketed as "daily" (the
    high-frequency cell). Never raises.
    """
    if freq is None:
        return UNKNOWN_FREQ
    try:
        f = str(freq).strip().upper()
    except Exception:
        return UNKNOWN_FREQ
    if not f:
        return UNKNOWN_FREQ

    # Strip a leading multiplier (e.g. "2W-SUN" -> "W-SUN", "15T" -> "T").
    i = 0
    while i < len(f) and (f[i].isdigit() or f[i] in "+-"):
        i += 1
    f = f[i:]
    if not f:
        return UNKNOWN_FREQ

    # Take the alias root before any anchor suffix (e.g. "W-SUN" -> "W", "QS-OCT" -> "QS").
    root = f.split("-", 1)[0]

    # Yearly: A, Y, AS, YS, BA, BY, AS-JAN, ...
    if root.startswith(("A", "Y", "BA", "BY")):
        return "yearly"
    # Quarterly: Q, QS, QE, BQ, ...
    if root.startswith("Q") or root.startswith("BQ"):
        return "quarterly"
    # Minute (sub-daily) MUST be checked BEFORE the monthly branch: pandas 2.x emits the
    # 'min' alias for minute data (also 'T', '2min', '15T' normalise to 'min'/'T'), and
    # 'MIN'/'MI' both start with 'M' so the monthly check below would otherwise swallow
    # them and (wrongly) return "monthly". Sub-daily -> daily (high-frequency cell), per
    # the module docstring and CONTRACT item 2 ("sub-daily -> daily").
    if root.startswith(("MIN", "MI")) or root == "T":
        return "daily"
    # Monthly: M, MS, ME, BM, BMS, CBM, SM (semi-month treated monthly), ...
    if root.startswith(("M", "BM", "CBM", "SM", "ME", "MS")):
        return "monthly"
    # Weekly
    if root.startswith("W"):
        return "weekly"
    # Daily / business-daily / custom-daily
    if root.startswith(("D", "B", "C")):
        return "daily"
    # Sub-daily -> high-frequency cell (daily). Minute aliases (min/MIN/MI/T) are handled
    # in the dedicated branch above (before the monthly check); this catches the remaining
    # sub-daily families: hour (H/h), second (S/s), milli (L/ms), micro (U/us), nano (N/ns).
    if root.startswith(("H", "S", "L", "U", "N")):
        return "daily"
    return UNKNOWN_FREQ


def length_to_bucket(n_obs: Optional[int], freq_bucket: str) -> str:
    """Map an observation count to "short" / "medium" / "long".

    Uses frequency-aware thresholds (see module docstring). When ``n_obs`` is None or
    non-positive, returns the conservative "short" bucket. Never raises.
    """
    if n_obs is None:
        return "short"
    try:
        n = int(n_obs)
    except (TypeError, ValueError):
        return "short"
    if n <= 0:
        return "short"
    short_max, medium_max = _LENGTH_THRESHOLDS.get(freq_bucket, _LENGTH_THRESHOLDS[UNKNOWN_FREQ])
    if n < short_max:
        return "short"
    if n < medium_max:
        return "medium"
    return "long"


# ---------------------------------------------------------------------------
# Policy schedule encoding
# ---------------------------------------------------------------------------
#
# Each param policy is a dict with one of three "kind"s:
#
#   kind="freq_length"   -> table keyed first by frequency family, then by length bucket.
#                           Stored as {freq_family: {length_bucket: value}}.
#   kind="length"        -> table keyed by length bucket only ({length_bucket: value}).
#   kind="constant"      -> single value for all cells.
#   kind="fraction"      -> like freq_length but the value is a FRACTION of n_features;
#                           resolved to max(1, round(fraction * n_features)) when
#                           n_features is known, else left UNSET (no resolution) so the
#                           engine keeps its own scale-relative default.
#
# A None value in any cell means "do not resolve this cell" (leave the param unset so the
# engine/library default applies). This is used e.g. for tree_depth where null=unlimited.
#
# The conservative STATIC fallback when frequency is unknown is the (short, lowest-freq)
# corner, fetched by looking up bucket="short" under the conservative frequency family
# defined per policy (default: "yearly", the most-regularised column). For length-only and
# constant policies the fallback is simply the "short" / constant value.


def _fl(table: Dict[str, Dict[str, Any]], *, phase2_only: bool = False) -> Dict[str, Any]:
    return {"kind": "freq_length", "table": table, "phase2_only": phase2_only}


def _len(table: Dict[str, Any], *, phase2_only: bool = False) -> Dict[str, Any]:
    return {"kind": "length", "table": table, "phase2_only": phase2_only}


def _const(value: Any, *, phase2_only: bool = False) -> Dict[str, Any]:
    return {"kind": "constant", "value": value, "phase2_only": phase2_only}


def _frac(table: Dict[str, Dict[str, str]], *, phase2_only: bool = False) -> Dict[str, Any]:
    return {"kind": "fraction", "table": table, "phase2_only": phase2_only}


# Shared boosting schedules (XGBoost == LightGBM == CatBoost for most params, per JSON).
_BOOST_LEARN_RATE = _fl(
    {
        "daily": {"short": 0.03, "medium": 0.05, "long": 0.08},
        "weekly": {"short": 0.03, "medium": 0.05, "long": 0.05},
        "monthly": {"short": 0.02, "medium": 0.03, "long": 0.05},
        "quarterly": {"short": 0.02, "medium": 0.03, "long": 0.03},
        "yearly": {"short": 0.02, "medium": 0.02, "long": 0.03},
    }
)
_BOOST_TREES = _fl(
    {
        "daily": {"short": 300, "medium": 500, "long": 1000},
        "weekly": {"short": 300, "medium": 500, "long": 700},
        "monthly": {"short": 300, "medium": 400, "long": 600},
        "quarterly": {"short": 200, "medium": 300, "long": 400},
        "yearly": {"short": 200, "medium": 200, "long": 300},
    }
)
_BOOST_STOP_ITER = _fl(
    {
        "daily": {"short": 30, "medium": 40, "long": 50},
        "weekly": {"short": 25, "medium": 30, "long": 40},
        "monthly": {"short": 20, "medium": 30, "long": 40},
        "quarterly": {"short": 20, "medium": 25, "long": 30},
        "yearly": {"short": 15, "medium": 20, "long": 25},
    }
)
_BOOST_TREE_DEPTH = _fl(
    {
        "daily": {"short": 3, "medium": 4, "long": 6},
        "weekly": {"short": 3, "medium": 4, "long": 5},
        "monthly": {"short": 2, "medium": 3, "long": 4},
        "quarterly": {"short": 2, "medium": 3, "long": 3},
        "yearly": {"short": 2, "medium": 2, "long": 3},
    }
)
_BOOST_MIN_N = _fl(
    {
        "daily": {"short": 20, "medium": 10, "long": 5},
        "weekly": {"short": 15, "medium": 10, "long": 7},
        "monthly": {"short": 10, "medium": 7, "long": 5},
        "quarterly": {"short": 7, "medium": 5, "long": 5},
        "yearly": {"short": 5, "medium": 5, "long": 5},
    }
)
_BOOST_SAMPLE_SIZE = _fl(
    {
        "daily": {"short": 0.7, "medium": 0.8, "long": 0.8},
        "weekly": {"short": 0.7, "medium": 0.8, "long": 0.8},
        "monthly": {"short": 0.8, "medium": 0.8, "long": 0.8},
        "quarterly": {"short": 0.8, "medium": 0.9, "long": 0.9},
        "yearly": {"short": 0.9, "medium": 0.9, "long": 1.0},
    }
)
_BOOST_MTRY = _fl(
    {
        "daily": {"short": 0.7, "medium": 0.8, "long": 0.8},
        "weekly": {"short": 0.7, "medium": 0.8, "long": 0.8},
        "monthly": {"short": 0.7, "medium": 0.8, "long": 0.8},
        "quarterly": {"short": 0.8, "medium": 0.8, "long": 0.9},
        "yearly": {"short": 0.8, "medium": 0.9, "long": 0.9},
    }
)
_BOOST_LOSS_REDUCTION = _fl(
    {
        "daily": {"short": 0.1, "medium": 0.05, "long": 0.0},
        "weekly": {"short": 0.1, "medium": 0.05, "long": 0.0},
        "monthly": {"short": 0.2, "medium": 0.1, "long": 0.05},
        "quarterly": {"short": 0.2, "medium": 0.1, "long": 0.1},
        "yearly": {"short": 0.2, "medium": 0.1, "long": 0.1},
    }
)
_BOOST_REG_LAMBDA = _fl(
    {
        "daily": {"short": 2.0, "medium": 1.5, "long": 1.0},
        "weekly": {"short": 2.0, "medium": 1.5, "long": 1.0},
        "monthly": {"short": 3.0, "medium": 2.0, "long": 1.5},
        "quarterly": {"short": 3.0, "medium": 2.0, "long": 2.0},
        "yearly": {"short": 3.0, "medium": 2.0, "long": 2.0},
    }
)
# reg_alpha: single conservative value (no frequency dependence) -> 0.0 everywhere.
_BOOST_REG_ALPHA = _const(0.0)

# Hybrid stage-2 XGBoost schedules (keys "daily_short" etc. in JSON -> normalised here).
_HYB_TREE_DEPTH = _fl(
    {
        "daily": {"short": 2, "medium": 3, "long": 4},
        "weekly": {"short": 2, "medium": 3, "long": 3},
        "monthly": {"short": 2, "medium": 2, "long": 3},
        "quarterly": {"short": 1, "medium": 2, "long": 2},
        "yearly": {"short": 1, "medium": 1, "long": 2},
    }
)
_HYB_TREES = _fl(
    {
        "daily": {"short": 300, "medium": 500, "long": 800},
        "weekly": {"short": 250, "medium": 400, "long": 600},
        "monthly": {"short": 150, "medium": 300, "long": 500},
        "quarterly": {"short": 100, "medium": 200, "long": 300},
        "yearly": {"short": 80, "medium": 150, "long": 250},
    }
)
_HYB_LEARN_RATE = _fl(
    {
        "daily": {"short": 0.03, "medium": 0.05, "long": 0.08},
        "weekly": {"short": 0.03, "medium": 0.05, "long": 0.07},
        "monthly": {"short": 0.02, "medium": 0.04, "long": 0.06},
        "quarterly": {"short": 0.02, "medium": 0.03, "long": 0.05},
        "yearly": {"short": 0.02, "medium": 0.03, "long": 0.04},
    }
)
_HYB_MIN_N = _fl(
    {
        "daily": {"short": 8, "medium": 5, "long": 3},
        "weekly": {"short": 8, "medium": 5, "long": 4},
        "monthly": {"short": 10, "medium": 6, "long": 4},
        "quarterly": {"short": 10, "medium": 8, "long": 5},
        "yearly": {"short": 10, "medium": 8, "long": 6},
    }
)
_HYB_SAMPLE_SIZE = _fl(
    {
        "daily": {"short": 0.8, "medium": 0.8, "long": 0.8},
        "weekly": {"short": 0.8, "medium": 0.8, "long": 0.8},
        "monthly": {"short": 0.9, "medium": 0.85, "long": 0.8},
        "quarterly": {"short": 0.9, "medium": 0.9, "long": 0.85},
        "yearly": {"short": 1.0, "medium": 0.9, "long": 0.85},
    }
)
_HYB_MTRY = _fl(
    {
        "daily": {"short": 0.9, "medium": 0.8, "long": 0.8},
        "weekly": {"short": 0.9, "medium": 0.8, "long": 0.8},
        "monthly": {"short": 0.9, "medium": 0.85, "long": 0.8},
        "quarterly": {"short": 1.0, "medium": 0.9, "long": 0.85},
        "yearly": {"short": 1.0, "medium": 0.9, "long": 0.85},
    }
)
_HYB_LOSS_REDUCTION = _fl(
    {
        "daily": {"short": 0.5, "medium": 0.1, "long": 0.0},
        "weekly": {"short": 0.5, "medium": 0.1, "long": 0.0},
        "monthly": {"short": 1.0, "medium": 0.3, "long": 0.1},
        "quarterly": {"short": 1.0, "medium": 0.5, "long": 0.1},
        "yearly": {"short": 1.0, "medium": 0.5, "long": 0.2},
    }
)
_HYB_STOP_ITER = _fl(
    {
        "daily": {"short": 20, "medium": 30, "long": 50},
        "weekly": {"short": 20, "medium": 30, "long": 40},
        "monthly": {"short": 15, "medium": 25, "long": 40},
        "quarterly": {"short": 10, "medium": 20, "long": 30},
        "yearly": {"short": 10, "medium": 15, "long": 25},
    }
)

# Classical-ML linear ridge schedule (linear_reg / poisson_reg).
_LINEAR_PENALTY = _fl(
    {
        "daily": {"short": 0.1, "medium": 0.03, "long": 0.0},
        "weekly": {"short": 0.1, "medium": 0.05, "long": 0.01},
        "monthly": {"short": 0.3, "medium": 0.1, "long": 0.03},
        "quarterly": {"short": 0.5, "medium": 0.2, "long": 0.05},
        "yearly": {"short": 1.0, "medium": 0.3, "long": 0.1},
    }
)
_PURE_L2_MIXTURE = _const(0.0)

# SVM cost schedule (shared by svm_rbf / svm_linear / svm_poly cost).
_SVM_COST = _fl(
    {
        "daily": {"short": 0.3, "medium": 1.0, "long": 1.0},
        "weekly": {"short": 0.3, "medium": 0.5, "long": 1.0},
        "monthly": {"short": 0.1, "medium": 0.3, "long": 0.5},
        "quarterly": {"short": 0.1, "medium": 0.3, "long": 0.5},
        "yearly": {"short": 0.1, "medium": 0.1, "long": 0.3},
    }
)


# ---------------------------------------------------------------------------
# POLICY REGISTRY: (model_type, engine) -> {tidymodels_param: policy}
# ---------------------------------------------------------------------------
# Engine key "*" matches any engine for that model_type (used where the schedule is
# engine-independent). An exact (model_type, engine) key takes precedence over "*".

POLICY_REGISTRY: Dict[str, Dict[str, Dict[str, Any]]] = {
    # ----- TREES -----
    # REVERTED 2026-06-15 (empirical reconciliation): the frequency-adaptive
    # tree_depth / min_n / cost_complexity schedule was neutralized to pass-through
    # because it produced a large, robust OUT-OF-SAMPLE REGRESSION on the only real
    # series available (monthly AirPassengers, n=144). Under the documented/realistic
    # TS recipe (step_date + step_fourier with keep_original_date=False), the date
    # column is consumed before the model fits, so pd.infer_freq returns None on the
    # baked predictors. The resolver therefore fell back to the conservative STATIC
    # cell (yearly+short -> tree_depth=2 / min_n=10 / cost_complexity=0.005), collapsing
    # the tree to 4 leaves which cannot track the strongly-trending series. Result:
    # OOS RMSE 48.73 -> 78.25 (+60.6%, far past the +2% revert threshold); the overfit
    # gap did NOT shrink (48.73 -> 48.97) — NEW merely traded train-memorization for
    # test underfit. Robust across prop in {0.75,0.80,0.85} x lags = 6 configs (+60% to
    # +121% OOS every time). Counterfactual confirms the POLICY itself is fine when freq
    # infers correctly (date kept -> monthly/long cell -> gap 55.3->37.1, OOS flat), but
    # under realistic usage the freq=None fallback over-regularizes into underfit.
    # Mirror of the linear_reg precedent: empty policy -> sklearn DecisionTreeRegressor
    # keeps its library defaults (unlimited depth, min_samples_split=2, ccp_alpha=0.0).
    # Pre-revert schedule preserved below for reference / future re-tuning.
    "decision_tree|sklearn": {},
    # Pre-revert schedule (do not delete — restore here if freq=None fallback is fixed):
    #     "tree_depth": _fl({
    #         "daily": {"short": 4, "medium": 6, "long": 10},
    #         "weekly": {"short": 4, "medium": 6, "long": 8},
    #         "monthly": {"short": 3, "medium": 4, "long": 6},
    #         "quarterly": {"short": 3, "medium": 4, "long": 5},
    #         "yearly": {"short": 2, "medium": 3, "long": 4}}),
    #     "min_n": _fl({
    #         "daily": {"short": 10, "medium": 14, "long": 20},
    #         "weekly": {"short": 10, "medium": 12, "long": 16},
    #         "monthly": {"short": 12, "medium": 16, "long": 20},
    #         "quarterly": {"short": 12, "medium": 14, "long": 16},
    #         "yearly": {"short": 10, "medium": 12, "long": 14}}),
    #     "cost_complexity": _len({"short": 0.01, "medium": 0.005, "long": 0.001}),
    "rand_forest|sklearn": {
        "trees": _const(500),
        "mtry": _frac(
            {
                "daily": {"short": "0.33", "medium": "0.4", "long": "0.4"},
                "weekly": {"short": "0.33", "medium": "0.4", "long": "0.4"},
                "monthly": {"short": "0.33", "medium": "0.33", "long": "0.4"},
                "quarterly": {"short": "0.33", "medium": "0.33", "long": "0.4"},
                "yearly": {"short": "0.33", "medium": "0.33", "long": "0.4"},
            }
        ),
        "min_n": _fl(
            {
                "daily": {"short": 5, "medium": 5, "long": 5},
                "weekly": {"short": 5, "medium": 5, "long": 5},
                "monthly": {"short": 8, "medium": 6, "long": 5},
                "quarterly": {"short": 8, "medium": 6, "long": 5},
                "yearly": {"short": 8, "medium": 6, "long": 5},
            }
        ),
        # tree_depth is NOT yet a rand_forest spec arg and the sklearn engine's param_map
        # does not map it -> injecting it today would crash RandomForest(**args).
        # Encoded for completeness but gated phase2_only until Phase 2 adds the spec arg +
        # param_map entry (tree_depth -> max_depth). Until then control overfit via mtry +
        # min_n (which ARE wired).
        "tree_depth": _len({"short": 8, "medium": None, "long": None}, phase2_only=True),
    },
    "bag_tree|sklearn": {
        "tree_depth": _fl(
            {
                "daily": {"short": 6, "medium": 8, "long": None},
                "weekly": {"short": 6, "medium": 8, "long": 12},
                "monthly": {"short": 5, "medium": 6, "long": 8},
                "quarterly": {"short": 4, "medium": 5, "long": 6},
                "yearly": {"short": 3, "medium": 4, "long": 5},
            }
        ),
        "min_n": _fl(
            {
                "daily": {"short": 6, "medium": 6, "long": 5},
                "weekly": {"short": 6, "medium": 6, "long": 5},
                "monthly": {"short": 10, "medium": 8, "long": 6},
                "quarterly": {"short": 10, "medium": 8, "long": 6},
                "yearly": {"short": 10, "medium": 8, "long": 6},
            }
        ),
        "cost_complexity": _len({"short": 0.005, "medium": 0.001, "long": 0.0}),
        "trees": _len({"short": 50, "medium": 100, "long": 100}),
    },
    "extra_trees|sklearn": {
        "trees": _const(300),
        "mtry": _frac(
            {
                "daily": {"short": "0.5", "medium": "0.5", "long": "0.6"},
                "weekly": {"short": "0.5", "medium": "0.5", "long": "0.6"},
                "monthly": {"short": "0.4", "medium": "0.5", "long": "0.6"},
                "quarterly": {"short": "0.4", "medium": "0.5", "long": "0.6"},
                "yearly": {"short": "0.4", "medium": "0.5", "long": "0.6"},
            }
        ),
        "min_n": _fl(
            {
                "daily": {"short": 5, "medium": 5, "long": 5},
                "weekly": {"short": 5, "medium": 5, "long": 5},
                "monthly": {"short": 8, "medium": 6, "long": 5},
                "quarterly": {"short": 8, "medium": 6, "long": 5},
                "yearly": {"short": 8, "medium": 6, "long": 5},
            }
        ),
        # tree_depth: NOT yet an extra_trees spec arg / not in the sklearn engine param_map.
        # Gated phase2_only (same reason as rand_forest). Control overfit via mtry + min_n.
        "tree_depth": _len({"short": 10, "medium": None, "long": None}, phase2_only=True),
    },
    # ----- BOOSTING -----
    # REVERTED 2026-06-15 (empirical reconciliation): the shared _BOOST_* schedules were
    # neutralized to pass-through for ALL THREE gradient-boosting engines. On the only real
    # series available (monthly AirPassengers, n=144) the NEW boost_tree|xgboost defaults
    # collapsed the booster into severe UNDERFIT: NEW OOS RMSE 100.68 vs OLD 29.91
    # (+236.6%, far past the +2% revert threshold; OOS MAE +280.2%, same direction). The
    # resolver DID meet its variance-reduction goal (OOS/IN overfit ratio 31062x -> 3.83x),
    # but boosted trees cannot EXTRAPOLATE a deterministic upward trend: AirPassengers truth
    # climbs 359->550 in the test window, yet NEW's shallow (depth-2), slow (lr 0.02),
    # gamma-penalised, early-stopped trees saturate flat at ~359-367 (below the training
    # ceiling of 478). OLD (depth 6, lr 0.3, unregularised) rides the lag_1/lag_12 signal up.
    # lightgbm/catboost share the identical _BOOST_* schedule and the identical
    # trend-extrapolation failure mode, so the whole boosting family is reverted for
    # consistency (xgboost is the empirically tested representative). Mirror of the
    # linear_reg precedent: empty policy -> each engine keeps its own library defaults
    # (xgboost: n_estimators=100, max_depth=6, learning_rate=0.3, no early stopping; etc.).
    # The _BOOST_* schedule constants are retained above for reference / future re-tuning
    # (e.g. a trend-aware guard, or only regularizing on mean-reverting / multivariate data).
    "boost_tree|xgboost": {},
    "boost_tree|lightgbm": {},
    "boost_tree|catboost": {},
    # ----- HYBRID TS BOOST (shared XGBoost stage-2 schedules) -----
    # These apply the stage-2 booster knobs centrally. learn_rate is included for the
    # specs that today default to 0.3 (ets_boost/gam_boost); explicit user values still win.
    "arima_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
    },
    "prophet_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
        # Prophet base-model knobs:
        "changepoint_prior_scale": _fl(
            {
                "daily": {"short": 0.01, "medium": 0.03, "long": 0.05},
                "weekly": {"short": 0.01, "medium": 0.02, "long": 0.04},
                "monthly": {"short": 0.005, "medium": 0.01, "long": 0.03},
                "quarterly": {"short": 0.005, "medium": 0.01, "long": 0.02},
                "yearly": {"short": 0.001, "medium": 0.005, "long": 0.01},
            }
        ),
        "n_changepoints": _fl(
            {
                "daily": {"short": 5, "medium": 15, "long": 25},
                "weekly": {"short": 5, "medium": 12, "long": 20},
                "monthly": {"short": 3, "medium": 8, "long": 15},
                "quarterly": {"short": 2, "medium": 5, "long": 10},
                "yearly": {"short": 0, "medium": 3, "long": 5},
            }
        ),
        "changepoint_range": _len({"short": 0.7, "medium": 0.8, "long": 0.8}),
        "seasonality_prior_scale": _fl(
            {
                "daily": {"short": 1.0, "medium": 5.0, "long": 10.0},
                "weekly": {"short": 1.0, "medium": 5.0, "long": 10.0},
                "monthly": {"short": 1.0, "medium": 3.0, "long": 8.0},
                "quarterly": {"short": 0.5, "medium": 2.0, "long": 5.0},
                "yearly": {"short": 0.1, "medium": 1.0, "long": 3.0},
            }
        ),
    },
    "lm_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
        "penalty": _fl(
            {
                "daily": {"short": 1.0, "medium": 0.1, "long": 0.01},
                "weekly": {"short": 1.0, "medium": 0.1, "long": 0.05},
                "monthly": {"short": 1.0, "medium": 0.5, "long": 0.1},
                "quarterly": {"short": 2.0, "medium": 1.0, "long": 0.5},
                "yearly": {"short": 2.0, "medium": 1.0, "long": 0.5},
            }
        ),
        "mixture": _PURE_L2_MIXTURE,
    },
    "stl_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
        "robust": _len({"short": True, "medium": True, "long": False}),
    },
    "ets_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
        # ETS base-model components: None means "no component" (valid; never the string).
        "seasonal": _fl(
            {
                "daily": {"short": None, "medium": "additive", "long": "additive"},
                "weekly": {"short": None, "medium": "additive", "long": "additive"},
                "monthly": {"short": None, "medium": "additive", "long": "additive"},
                "quarterly": {"short": None, "medium": "additive", "long": "additive"},
                "yearly": {"short": None, "medium": None, "long": None},
            }
        ),
        "trend": _fl(
            {
                "daily": {"short": None, "medium": "additive", "long": "additive"},
                "weekly": {"short": None, "medium": "additive", "long": "additive"},
                "monthly": {"short": None, "medium": "additive", "long": "additive"},
                "quarterly": {"short": None, "medium": "additive", "long": "additive"},
                "yearly": {"short": None, "medium": "additive", "long": "additive"},
            }
        ),
    },
    "gam_boost|*": {
        "tree_depth": _HYB_TREE_DEPTH,
        "trees": _HYB_TREES,
        "learn_rate": _HYB_LEARN_RATE,
        "min_n": _HYB_MIN_N,
        "sample_size": _HYB_SAMPLE_SIZE,
        "mtry": _HYB_MTRY,
        "loss_reduction": _HYB_LOSS_REDUCTION,
        "stop_iter": _HYB_STOP_ITER,
        "n_splines": _fl(
            {
                "daily": {"short": 6, "medium": 10, "long": 15},
                "weekly": {"short": 6, "medium": 10, "long": 12},
                "monthly": {"short": 5, "medium": 8, "long": 12},
                "quarterly": {"short": 4, "medium": 6, "long": 10},
                "yearly": {"short": 4, "medium": 5, "long": 8},
            }
        ),
        "select_features": _len({"short": True, "medium": True, "long": False}),
    },
    # ----- NEURAL -----
    "mlp|sklearn": {
        "hidden_units": _fl(
            {
                "daily": {"short": 16, "medium": 32, "long": 64},
                "weekly": {"short": 16, "medium": 32, "long": 48},
                "monthly": {"short": 8, "medium": 16, "long": 32},
                "quarterly": {"short": 8, "medium": 12, "long": 24},
                "yearly": {"short": 8, "medium": 12, "long": 16},
            }
        ),
        "penalty": _fl(
            {
                "daily": {"short": 0.01, "medium": 0.001, "long": 0.0003},
                "weekly": {"short": 0.01, "medium": 0.003, "long": 0.001},
                "monthly": {"short": 0.05, "medium": 0.01, "long": 0.003},
                "quarterly": {"short": 0.05, "medium": 0.02, "long": 0.01},
                "yearly": {"short": 0.1, "medium": 0.05, "long": 0.02},
            }
        ),
        "epochs": _len({"short": 300, "medium": 400, "long": 500}),
        "learn_rate": _fl(
            {
                "daily": {"short": 0.001, "medium": 0.001, "long": 0.001},
                "weekly": {"short": 0.001, "medium": 0.001, "long": 0.001},
                "monthly": {"short": 0.0005, "medium": 0.001, "long": 0.001},
                "quarterly": {"short": 0.0005, "medium": 0.001, "long": 0.001},
                "yearly": {"short": 0.0005, "medium": 0.0005, "long": 0.001},
            }
        ),
        # Early-stopping triple (2026-08-10 fix): the docstring/engine comments have long
        # promised "enabled on medium/long series, disabled on short series where a held-out
        # validation slice is unreliable" — length_to_bucket() is already frequency-aware
        # (thresholds vary per FREQ_FAMILIES), so a length-only schedule here matches that
        # contract exactly, mirroring the boolean-by-length precedent used by
        # "gam_boost|*"'s select_features.
        "early_stopping": _len({"short": False, "medium": True, "long": True}),
        # Only meaningful once early_stopping=True; short leaves both unset (None cell ->
        # not resolved) so the unused-when-off params don't clutter model_args.
        "validation_fraction": _len({"short": None, "medium": 0.15, "long": 0.1}),
        "n_iter_no_change": _len({"short": None, "medium": 15, "long": 20}),
    },
    "neural_prophet_reg|neuralprophet": {
        "epochs": _fl(
            {
                "daily": {"short": 50, "medium": 80, "long": 100},
                "weekly": {"short": 50, "medium": 80, "long": 100},
                "monthly": {"short": 40, "medium": 60, "long": 100},
                "quarterly": {"short": 40, "medium": 60, "long": 80},
                "yearly": {"short": 30, "medium": 50, "long": 80},
            }
        ),
        "n_changepoints": _fl(
            {
                "daily": {"short": 5, "medium": 10, "long": 15},
                "weekly": {"short": 5, "medium": 8, "long": 12},
                "monthly": {"short": 3, "medium": 6, "long": 10},
                "quarterly": {"short": 2, "medium": 4, "long": 8},
                "yearly": {"short": 0, "medium": 2, "long": 5},
            }
        ),
        "trend_reg": _fl(
            {
                "daily": {"short": 1.0, "medium": 0.5, "long": 0.1},
                "weekly": {"short": 1.0, "medium": 0.5, "long": 0.2},
                "monthly": {"short": 2.0, "medium": 1.0, "long": 0.5},
                "quarterly": {"short": 2.0, "medium": 1.0, "long": 0.5},
                "yearly": {"short": 3.0, "medium": 2.0, "long": 1.0},
            }
        ),
        "seasonality_reg": _fl(
            {
                "daily": {"short": 1.0, "medium": 0.5, "long": 0.1},
                "weekly": {"short": 1.0, "medium": 0.5, "long": 0.2},
                "monthly": {"short": 1.0, "medium": 0.5, "long": 0.3},
                "quarterly": {"short": 2.0, "medium": 1.0, "long": 0.5},
                "yearly": {"short": 2.0, "medium": 1.0, "long": 0.5},
            }
        ),
    },
    # ----- CLASSICAL ML -----
    # linear_reg: bare linear_reg() stays OLS by design decision (2026-06-15). The
    # frequency-adaptive ridge schedule is intentionally NOT applied to the core linear
    # model — regularization is opt-in via penalty=/mixture=. (_LINEAR_PENALTY is retained
    # above because poisson_reg's gated phase2 path still references its table.)
    "linear_reg|sklearn": {},
    "poisson_reg|statsmodels": {
        # The statsmodels Poisson GLM engine currently REJECTS a penalty (raises
        # ValueError). Per the policy's own note, penalty resolution must only fire once a
        # regularized path (fit_regularized L2) exists in the engine. Gated phase2_only
        # until the engine adds that path; the schedule data is preserved for Phase 2.
        "penalty": _fl(_LINEAR_PENALTY["table"], phase2_only=True),
        "mixture": _const(0.0, phase2_only=True),
    },
    "gen_additive_mod|pygam": {
        "adjust_deg_free": _fl(
            {
                "daily": {"short": 4, "medium": 6, "long": 10},
                "weekly": {"short": 4, "medium": 6, "long": 8},
                "monthly": {"short": 3, "medium": 5, "long": 7},
                "quarterly": {"short": 3, "medium": 4, "long": 6},
                # AC-14 calls freq="YS", n_obs=20 a short series. That count is the
                # first long bucket, so the yearly column is 3 throughout.
                "yearly": {"short": 3, "medium": 3, "long": 3},
                # No date frequency is cross-sectional, not a short yearly series.
                "unknown": {"short": 10, "medium": 10, "long": 10},
            }
        ),
        "select_features": _len({"short": True, "medium": True, "long": False}),
    },
    "svm_rbf|sklearn": {
        "cost": _SVM_COST,
    },
    "svm_linear|sklearn": {
        "cost": _SVM_COST,
    },
    "svm_poly|sklearn": {
        "cost": _SVM_COST,
        "degree": _fl(
            {
                "daily": {"short": 2, "medium": 2, "long": 3},
                "weekly": {"short": 2, "medium": 2, "long": 3},
                "monthly": {"short": 2, "medium": 2, "long": 2},
                "quarterly": {"short": 2, "medium": 2, "long": 2},
                "yearly": {"short": 2, "medium": 2, "long": 2},
            }
        ),
    },
    "nearest_neighbor|sklearn": {
        "neighbors": _fl(
            {
                "daily": {"short": 7, "medium": 10, "long": 15},
                "weekly": {"short": 5, "medium": 7, "long": 10},
                "monthly": {"short": 5, "medium": 7, "long": 7},
                "quarterly": {"short": 5, "medium": 5, "long": 7},
                "yearly": {"short": 5, "medium": 5, "long": 5},
            }
        ),
        "weight_func": _len({"short": "distance", "medium": "uniform", "long": "uniform"}),
    },
    "mars|pyearth": {
        "num_terms": _fl(
            {
                "daily": {"short": 8, "medium": 15, "long": 25},
                "weekly": {"short": 8, "medium": 12, "long": 20},
                "monthly": {"short": 6, "medium": 10, "long": 15},
                "quarterly": {"short": 5, "medium": 8, "long": 12},
                "yearly": {"short": 5, "medium": 6, "long": 10},
            }
        ),
        "prod_degree": _fl(
            {
                "daily": {"short": 1, "medium": 1, "long": 2},
                "weekly": {"short": 1, "medium": 1, "long": 2},
                "monthly": {"short": 1, "medium": 1, "long": 1},
                "quarterly": {"short": 1, "medium": 1, "long": 1},
                "yearly": {"short": 1, "medium": 1, "long": 1},
            }
        ),
    },
    "pls|sklearn": {
        "num_comp": _fl(
            {
                "daily": {"short": 2, "medium": 3, "long": 5},
                "weekly": {"short": 2, "medium": 3, "long": 4},
                "monthly": {"short": 2, "medium": 2, "long": 3},
                "quarterly": {"short": 1, "medium": 2, "long": 3},
                "yearly": {"short": 1, "medium": 2, "long": 2},
            }
        ),
    },
    "huber_reg|sklearn": {
        "penalty": _fl(
            {
                "daily": {"short": 0.001, "medium": 0.0003, "long": 0.0001},
                "weekly": {"short": 0.001, "medium": 0.0005, "long": 0.0001},
                "monthly": {"short": 0.01, "medium": 0.003, "long": 0.001},
                "quarterly": {"short": 0.03, "medium": 0.01, "long": 0.003},
                "yearly": {"short": 0.05, "medium": 0.01, "long": 0.005},
            }
        ),
    },
    "quantile_reg|sklearn": {
        "penalty": _fl(
            {
                "daily": {"short": 0.01, "medium": 0.003, "long": 0.0},
                "weekly": {"short": 0.01, "medium": 0.005, "long": 0.001},
                "monthly": {"short": 0.03, "medium": 0.01, "long": 0.003},
                "quarterly": {"short": 0.05, "medium": 0.02, "long": 0.005},
                "yearly": {"short": 0.1, "medium": 0.03, "long": 0.01},
            }
        ),
    },
    "rule_fit|imodels": {
        "tree_depth": _fl(
            {
                "daily": {"short": 2, "medium": 3, "long": 3},
                "weekly": {"short": 2, "medium": 3, "long": 3},
                "monthly": {"short": 2, "medium": 2, "long": 3},
                "quarterly": {"short": 2, "medium": 2, "long": 2},
                "yearly": {"short": 2, "medium": 2, "long": 2},
            }
        ),
        "max_rules": _fl(
            {
                "daily": {"short": 10, "medium": 20, "long": 40},
                "weekly": {"short": 10, "medium": 15, "long": 30},
                "monthly": {"short": 8, "medium": 12, "long": 20},
                "quarterly": {"short": 6, "medium": 10, "long": 15},
                "yearly": {"short": 5, "medium": 8, "long": 12},
            }
        ),
        "penalty": _fl(
            {
                "daily": {"short": 0.05, "medium": 0.02, "long": 0.01},
                "weekly": {"short": 0.05, "medium": 0.03, "long": 0.01},
                "monthly": {"short": 0.1, "medium": 0.05, "long": 0.02},
                "quarterly": {"short": 0.2, "medium": 0.1, "long": 0.03},
                "yearly": {"short": 0.3, "medium": 0.1, "long": 0.05},
            }
        ),
    },
    # ----- TS NATIVE -----
    # arima_reg auto-search caps. These tidymodels params double as max-order caps in the
    # auto path; capping the UNSET default constrains the search space conservatively.
    "arima_reg|*": {
        "non_seasonal_ar": _fl(
            {
                "daily": {"short": 2, "medium": 3, "long": 5},
                "weekly": {"short": 2, "medium": 3, "long": 4},
                "monthly": {"short": 1, "medium": 2, "long": 3},
                "quarterly": {"short": 1, "medium": 2, "long": 3},
                "yearly": {"short": 1, "medium": 1, "long": 2},
            }
        ),
        "non_seasonal_ma": _fl(
            {
                "daily": {"short": 2, "medium": 3, "long": 5},
                "weekly": {"short": 2, "medium": 3, "long": 4},
                "monthly": {"short": 1, "medium": 2, "long": 3},
                "quarterly": {"short": 1, "medium": 2, "long": 3},
                "yearly": {"short": 1, "medium": 1, "long": 2},
            }
        ),
    },
    "prophet_reg|prophet": {
        "n_changepoints": _fl(
            {
                "daily": {"short": 5, "medium": 15, "long": 25},
                "weekly": {"short": 5, "medium": 10, "long": 20},
                "monthly": {"short": 0, "medium": 5, "long": 10},
                "quarterly": {"short": 0, "medium": 3, "long": 6},
                "yearly": {"short": 0, "medium": 2, "long": 5},
            }
        ),
        "changepoint_prior_scale": _fl(
            {
                "daily": {"short": 0.01, "medium": 0.03, "long": 0.05},
                "weekly": {"short": 0.01, "medium": 0.03, "long": 0.05},
                "monthly": {"short": 0.005, "medium": 0.02, "long": 0.05},
                "quarterly": {"short": 0.005, "medium": 0.02, "long": 0.04},
                "yearly": {"short": 0.005, "medium": 0.01, "long": 0.03},
            }
        ),
        "seasonality_prior_scale": _fl(
            {
                "daily": {"short": 1.0, "medium": 5.0, "long": 10.0},
                "weekly": {"short": 1.0, "medium": 5.0, "long": 10.0},
                "monthly": {"short": 1.0, "medium": 3.0, "long": 8.0},
                "quarterly": {"short": 1.0, "medium": 3.0, "long": 6.0},
                "yearly": {"short": 1.0, "medium": 2.0, "long": 5.0},
            }
        ),
        "changepoint_range": _len({"short": 0.7, "medium": 0.8, "long": 0.8}),
    },
    "exp_smoothing|statsmodels": {
        # damping only applies when a trend is set; resolving a default is harmless.
        "damping": _len({"short": True, "medium": True, "long": False}),
    },
    "varmax_reg|statsmodels": {
        "non_seasonal_ar": _fl(
            {
                "daily": {"short": 1, "medium": 1, "long": 2},
                "weekly": {"short": 1, "medium": 1, "long": 2},
                "monthly": {"short": 1, "medium": 1, "long": 1},
                "quarterly": {"short": 1, "medium": 1, "long": 1},
                "yearly": {"short": 1, "medium": 1, "long": 1},
            }
        ),
        "non_seasonal_ma": _const(0),
    },
    "recursive_reg|skforecast": {
        "lags": _fl(
            {
                "daily": {"short": 7, "medium": 14, "long": 28},
                "weekly": {"short": 4, "medium": 8, "long": 13},
                "monthly": {"short": 6, "medium": 12, "long": 12},
                "quarterly": {"short": 4, "medium": 4, "long": 8},
                "yearly": {"short": 1, "medium": 2, "long": 3},
            }
        ),
    },
    "window_reg|parsnip": {
        "window_size": _fl(
            {
                "daily": {"short": 7, "medium": 7, "long": 7},
                "weekly": {"short": 4, "medium": 4, "long": 4},
                "monthly": {"short": 3, "medium": 6, "long": 12},
                "quarterly": {"short": 4, "medium": 4, "long": 4},
                "yearly": {"short": 3, "medium": 3, "long": 5},
            }
        ),
    },
}


# Conservative frequency family used for the STATIC fallback when freq is unknown.
# The most-regularised column per the project bias-to-regularize rule.
_CONSERVATIVE_FREQ_FAMILY = "yearly"


# ---------------------------------------------------------------------------
# Cell lookup + resolution
# ---------------------------------------------------------------------------


def _lookup_cell(
    policy: Dict[str, Any],
    freq_bucket: str,
    length_bucket: str,
    n_features: Optional[int],
) -> "tuple[bool, Any]":
    """Return (resolved_flag, value) for a single param policy.

    resolved_flag=False means "do not resolve this param" (leave it unset). This happens
    when a policy cell is explicitly None (e.g. tree_depth null=unlimited) or when a
    fraction policy has no n_features to resolve against.
    """
    kind = policy["kind"]

    if kind == "constant":
        return True, policy["value"]

    if kind == "length":
        value = policy["table"].get(length_bucket)
        if value is None and length_bucket in policy["table"]:
            # Explicit None cell -> leave unset.
            return False, None
        return True, value

    if kind == "freq_length":
        fam = freq_bucket
        table = policy["table"]
        if fam == UNKNOWN_FREQ and fam in table and length_bucket in table[fam]:
            value = table[fam][length_bucket]
            if value is None:
                return False, None
            return True, value
        if fam == UNKNOWN_FREQ or fam not in table:
            fam = _CONSERVATIVE_FREQ_FAMILY
            length_bucket = "short" if freq_bucket == UNKNOWN_FREQ else length_bucket
        cell = table.get(fam, {})
        if length_bucket not in cell:
            return False, None
        value = cell[length_bucket]
        if value is None:
            # Explicit None cell (e.g. unlimited depth) -> leave unset.
            return False, None
        return True, value

    if kind == "fraction":
        if n_features is None:
            # No feature count at fit time -> cannot resolve a fraction; leave unset.
            return False, None
        try:
            nf = int(n_features)
        except (TypeError, ValueError):
            return False, None
        if nf <= 0:
            return False, None
        fam = freq_bucket
        lb = length_bucket
        if fam == UNKNOWN_FREQ or fam not in policy["table"]:
            fam = _CONSERVATIVE_FREQ_FAMILY
            lb = "short" if freq_bucket == UNKNOWN_FREQ else length_bucket
        cell = policy["table"].get(fam, {})
        if lb not in cell:
            return False, None
        frac = float(cell[lb])
        resolved = max(1, int(round(frac * nf)))
        return True, resolved

    return False, None


def _get_policies(model_type: str, engine: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """Return the param->policy map for (model_type, engine), or None.

    An exact "model_type|engine" key wins; otherwise a "model_type|*" wildcard key.
    """
    exact = POLICY_REGISTRY.get(f"{model_type}|{engine}")
    if exact is not None:
        return exact
    return POLICY_REGISTRY.get(f"{model_type}|*")


# (model_type, engine) -> {param whose default is NOT filled: user params that supersede it}.
# rule_fit/imodels: an explicit penalty (alpha) overrides max_rules, so a user-set
# max_rules must not receive a resolver-filled penalty.
_SUPERSEDED_WHEN_SET: Dict[Tuple[str, str], Dict[str, Tuple[str, ...]]] = {
    ("rule_fit", "imodels"): {"penalty": ("max_rules",)},
}


def resolve_default_params(
    model_type: str,
    engine: str,
    params: Dict[str, Any],
    *,
    freq: Optional[str] = None,
    n_obs: Optional[int] = None,
    n_features: Optional[int] = None,
) -> Dict[str, Any]:
    """Fill UNSET overfit-relevant params with frequency/length-aware conservative defaults.

    Args:
        model_type: parsnip model type, e.g. "decision_tree", "boost_tree".
        engine: engine name, e.g. "sklearn", "xgboost".
        params: a dict of the user's currently-set params (a copy of ``spec.args``).
            Params absent from this dict, or present with value None, are considered
            "unset" and eligible for resolution. Present non-None entries are OVERRIDES
            and are returned unchanged.
        freq: pandas frequency string inferred from the date column at fit time
            (e.g. "D", "MS", "W"). None / uninferable -> conservative static fallback.
        n_obs: number of training observations (rows). None -> conservative "short".
        n_features: number of numeric predictors at fit time. Needed only to resolve
            FRACTION params (mtry); when None, fraction params are left unset.

    Returns:
        A NEW dict: every explicit entry from ``params`` copied verbatim, plus every
        registry-owned unset param filled with its resolved default. Unknown params and
        params with no policy cell are left untouched. NEVER raises — any internal error
        returns the input params unchanged (defensive: resolution must never break a fit).
    """
    # Defensive copy first so explicit values are always preserved verbatim.
    try:
        resolved = dict(params) if params else {}
    except Exception:
        return dict(params) if isinstance(params, dict) else {}

    try:
        policies = _get_policies(model_type, engine)
        if not policies:
            return resolved

        freq_bucket = freq_to_bucket(freq)
        length_bucket = length_to_bucket(n_obs, freq_bucket)

        # A param the user set explicitly can supersede another param's policy cell:
        # imodels treats an explicit alpha (our ``penalty``) as OVERRIDING ``max_rules``,
        # so filling ``penalty`` would silently make a user-set ``max_rules`` inert.
        suppressed = set()
        for target, setters in _SUPERSEDED_WHEN_SET.get((model_type, engine), {}).items():
            if any((params or {}).get(setter) is not None for setter in setters):
                suppressed.add(target)

        for param_name, policy in policies.items():
            if param_name in suppressed:
                continue
            # PHASE-2 GATE: params flagged phase2_only are not yet wired into the target
            # engine (no spec arg / no param_map entry). Encoding them now would crash the
            # engine constructor, so skip resolution until Phase 2 wires the engine. The
            # policy DATA is still present for Phase 2 to consume.
            if policy.get("phase2_only"):
                continue
            # SENTINEL: only resolve params that are absent OR explicitly None.
            current = resolved.get(param_name, None)
            if current is not None:
                # Explicit user override -> never touch.
                continue
            do_resolve, value = _lookup_cell(policy, freq_bucket, length_bucket, n_features)
            if do_resolve:
                resolved[param_name] = value
            # else: leave unset so the engine/library default applies.

        return resolved
    except Exception:
        # Resolution must never break a fit; fall back to caller-supplied params.
        return resolved
