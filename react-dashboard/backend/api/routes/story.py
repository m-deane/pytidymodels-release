"""
Model storytelling routes for stakeholder-friendly explanations.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Literal, Optional, Tuple
from pydantic import BaseModel
import pandas as pd
import numpy as np
import uuid
import asyncio
import json
import os
import re
import logging
import threading
from pathlib import Path
from datetime import datetime

import joblib

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory

router = APIRouter()
logger = logging.getLogger(__name__)

# In-memory storage for stories (use Redis/database in production)
_stories: Dict[str, Dict[str, Any]] = {}
# The create routes run in the thread pool (plain def), so they add and evict
# stories while event-loop routes read them. Every change to ``_stories``, and
# every read that iterates it or looks a story up, holds this lock.
_stories_lock = threading.RLock()
_MAX_STORIES = settings.MAX_STORIES  # Limit in-memory story storage to prevent unbounded growth

# Narrative audiences accepted by /create-from-job. 'analyst' is what the
# frontend StoryTab offers alongside executive/technical.
StoryAudience = Literal["executive", "technical", "general", "analyst"]
_VALID_AUDIENCES = frozenset(StoryAudience.__args__)

# Upper bound (seconds) on one LLM summary enhancement. The call runs in a worker
# thread so it never blocks the event loop; on timeout the plain summary is served.
_LLM_ENHANCE_TIMEOUT_S = float(os.environ.get("STORY_LLM_TIMEOUT_S", "20"))


class StoryConfig(BaseModel):
    """Configuration for creating a model story."""
    workflow_id: str  # Reference to fitted workflow/model
    data_file_id: str
    target_col: str
    importance_method: str = "auto"  # auto, shap, permutation, coefficients
    top_features: int = 10
    generate_narratives: bool = True
    causal_graph: Optional[Dict[str, List[str]]] = None  # Feature -> causes
    domain_knowledge: Optional[Dict[str, str]] = None  # Feature -> description
    feature_units: Optional[Dict[str, str]] = None  # Feature -> unit label (e.g. "degree", "dollar")


class StoryCreateRequest(BaseModel):
    """Request to create a model story."""
    config: StoryConfig
    name: Optional[str] = None


class CompareStoriesRequest(BaseModel):
    """Request to compare multiple models."""
    story_ids: List[str]
    comparison_name: Optional[str] = None


class FeatureImportance(BaseModel):
    """Feature importance information."""
    feature: str
    importance: float
    rank: int
    category: str  # critical, moderate, minor
    percentage_importance: Optional[float] = None  # Normalized importance as percentage (0-100)
    shap_importance: Optional[float] = None
    coefficient: Optional[float] = None
    p_value: Optional[float] = None
    is_binary: Optional[bool] = None  # True if feature is binary (0/1)


class FeatureRelationship(BaseModel):
    """Feature-target relationship."""
    feature: str
    relationship_type: str  # linear, nonlinear, threshold, interaction
    effect_direction: str  # positive, negative, neutral, mixed
    data_points: List[Dict[str, float]]  # For plotting
    narrative: Optional[str] = None
    shape_type: Optional[str] = None  # diminishing_returns, accelerating, u_shaped, etc.
    ice_description: Optional[str] = None  # ICE heterogeneity description


class StorySummary(BaseModel):
    """High-level model story summary."""
    story_id: str
    name: Optional[str] = None
    # Null when the stored run does not say; the story then leaves the name out
    # and ``notices`` says so (never a made-up "Unknown Model" / "target").
    model_type: Optional[str] = None
    target: Optional[str] = None
    # The one model (and group) of the run this story describes.
    model_id: Optional[str] = None
    group: Optional[str] = None
    notices: List[str] = []
    executive_summary: str
    key_drivers: List[str]
    key_driver_percentages: Optional[Dict[str, float]] = None  # Feature -> percentage importance
    performance: Dict[str, float]
    reliability_score: Optional[float] = None  # 0-1, or null when not computable
    # Provenance flags (FB-6/DD-1): a real R-squared-based score vs. an error-ratio
    # proxy vs. "unavailable" must be distinguishable — never a hardcoded constant.
    reliability_source: str = "unavailable"  # "r_squared" | "error_ratio_proxy" | "unavailable"
    reliability_approximate: bool = True
    model_mechanism: Optional[str] = None  # HOW THE MODEL WORKS explanation
    residual_patterns: Optional[str] = None  # Residual analysis narrative
    strengths_limitations: Optional[str] = None  # Model strengths and limitations
    causal_features: Optional[List[str]] = None
    predictive_features: Optional[List[str]] = None
    summary_sections: Optional[Dict[str, str]] = None  # Parsed sections from executive summary


class StoryResult(BaseModel):
    """Result from story operation."""
    story_id: str
    status: str
    message: Optional[str] = None
    created_at: str


class InteractionEffect(BaseModel):
    """Interaction between features."""
    feature1: str
    feature2: str
    interaction_strength: float
    narrative: Optional[str] = None
    # Provenance flags (FB-4): real SHAP interaction values vs. a correlation
    # proxy must never be served through the same field without a label.
    source: str = "shap"  # "shap" | "correlation_proxy"
    approximate: bool = False


class ComparisonResult(BaseModel):
    """Result from comparing multiple models."""
    comparison_id: str
    story_ids: List[str]
    winner: Optional[str] = None  # Story ID of best model
    rankings: List[Dict[str, Any]]
    feature_agreement: Dict[str, float]  # Feature -> agreement score
    recommendation: str
    consensus_story: Optional[str] = None  # From StorySet.generate_consensus_story()
    stable_features: Optional[List[Dict[str, Any]]] = None  # From identify_stable_features()
    importance_comparison: Optional[Dict[str, Any]] = None  # From compare_importance()


class FeatureStoryResponse(BaseModel):
    """Rich per-feature narrative from FeatureNarrator."""
    feature: str
    narrative: str  # Full 3-9 sentence narrative


class CausalClassificationResponse(BaseModel):
    """Causal vs predictive classification for a feature."""
    feature: str
    causal_evidence: str  # "strong", "moderate", "weak", "none"
    causal_source: Optional[str] = None
    classification: str  # "causal" or "predictive"


class KeyRangeResponse(BaseModel):
    """Operational ranges where a feature has strongest/weakest impact."""
    feature: str
    strongest_range: Optional[Dict[str, float]] = None  # {start, end, effect}
    weakest_range: Optional[Dict[str, float]] = None  # {start, end}


# ============================================================================
# Helper Functions
# ============================================================================


def _evict_oldest_stories() -> None:
    """Evict oldest stories when the cache exceeds _MAX_STORIES."""
    with _stories_lock:
        if len(_stories) < _MAX_STORIES:
            return
        # Sort by created_at and remove the oldest
        sorted_ids = sorted(
            _stories.keys(),
            key=lambda sid: _stories[sid].get("created_at", ""),
        )
        while len(_stories) >= _MAX_STORIES and sorted_ids:
            old_id = sorted_ids.pop(0)
            del _stories[old_id]
            logger.info(f"Evicted oldest story {old_id} (cache full at {_MAX_STORIES})")


def _store_story(story_id: str, story_data: Dict[str, Any]) -> None:
    """Evict the oldest stories when full, then add this one, as one step."""
    with _stories_lock:
        _evict_oldest_stories()
        _stories[story_id] = story_data


# Text used for the outcome inside narrative sentences when the run does not
# record its name ("... predicts the outcome"). The summary then also carries a
# notice, and its ``target`` field is null.
_UNRESOLVED_OUTCOME = "the outcome"

# Coefficient-table rows that are parameters of the model, not input columns:
# intercepts, ARIMA lag / variance terms, exponential-smoothing and GARCH
# parameters, stored hyperparameters. They are never drivers of a story.
_PARAMETER_TERM_RE = re.compile(
    r"""^(
        \(?intercept\)? | const | constant | drift
      | sigma_?2?(\[\d+\])? | sigma_sq
      | (ar|ma)\.(s\.)?l\d+
      | smoothing_\w+ | damping_\w+ | initial_\w+
      | (alpha|beta|gamma|omega)\[\d+\] | omega
      | hyperparam_\w+
    )$""",
    re.IGNORECASE | re.VERBOSE,
)


def _is_parameter_term(name: Any) -> bool:
    """True for a coefficient row that names a model parameter, not an input."""
    return bool(_PARAMETER_TERM_RE.match(str(name).strip()))


def _is_ungrouped(group: Any) -> bool:
    return group is None or str(group).strip().lower() in ("", "global", "-")


def _row_model_ids(row: dict) -> set:
    return {str(v) for v in (row.get("model_id"), row.get("wflow_id")) if v}


def _result_model_ids(results: dict) -> List[str]:
    """Model ids of a stored run, in the order the run stored them."""
    seen: List[str] = []
    known: set = set()
    for key in ("stats", "coefficients", "outputs"):
        rows = results.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_id = row.get("model_id") or row.get("wflow_id")
            if model_id and str(model_id) not in known:
                known.add(str(model_id))
                seen.append(str(model_id))
        if seen:
            break
    return seen


def _scope_results_to_model(
    results: dict, model_id: Optional[str], group: Optional[str]
) -> Tuple[dict, Optional[str]]:
    """Return ``(results of one model, its model id)``.

    A story describes one model. Rows of the run's other models are dropped
    from ``coefficients`` / ``stats`` / ``model_stats`` / ``outputs`` so their
    terms are never ranked together. With a ``group``, a table keeps that
    group's rows when it has any (a nested fit) and the model's ungrouped rows
    otherwise (one model fitted on every group). ``model_id`` None picks the
    run's first model. An unknown model id raises 404.
    """
    known = _result_model_ids(results)
    if not known:
        if model_id:
            raise HTTPException(
                status_code=404, detail=f"Model '{model_id}' is not part of this run."
            )
        return results, None
    if model_id is None:
        model_id = known[0]
    elif model_id not in known:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' is not part of this run.")

    scoped = dict(results)
    for key in ("coefficients", "stats", "model_stats", "outputs", "ranked_results"):
        rows = results.get(key)
        if not isinstance(rows, list):
            continue
        own = [r for r in rows if isinstance(r, dict) and model_id in _row_model_ids(r)]
        if group and not _is_ungrouped(group):
            of_group = [r for r in own if str(r.get("group")) == str(group)]
            own = of_group or [r for r in own if _is_ungrouped(r.get("group"))]
        scoped[key] = own
    return scoped, model_id


def _stat_value(results: dict, metric: str) -> Optional[str]:
    """Value of a text statistic (``formula``, ``model_type``) of the stored rows."""
    rows = results.get("stats")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and row.get("metric") == metric:
            value = row.get("value")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _outcome_from_results(results: dict) -> Optional[str]:
    """Outcome column recorded in a stored run: the left side of its formula."""
    formula = _stat_value(results, "formula")
    if formula is None:
        rows = results.get("stats")
        for row in rows if isinstance(rows, list) else []:
            candidate = row.get("formula") if isinstance(row, dict) else None
            if isinstance(candidate, str) and "~" in candidate:
                formula = candidate
                break
    if formula is None or "~" not in formula:
        return None
    outcome = formula.split("~", 1)[0].strip()
    # One plain column name only: a transformed or multi-column left side is
    # not a column the story can name.
    return outcome if re.fullmatch(r"[A-Za-z_][\w.]*", outcome) else None


def _data_file_id_from_results(results: dict) -> Optional[str]:
    """Upload id of the dataset a stored run was fitted on, if it recorded one."""
    data_file = (results.get("metadata") or {}).get("data_file")
    if not isinstance(data_file, str) or not data_file.strip():
        return None
    return Path(data_file.strip()).stem or None


def _story_notices(config: dict, model_type: Optional[str]) -> List[str]:
    """Plain sentences for what the story could not name."""
    notices: List[str] = []
    if not config.get("target_resolved", True):
        notices.append(
            "This run does not record its outcome column, so the story calls it "
            '"the outcome". Rerun the workflow to have it named.'
        )
    if not model_type:
        notices.append(
            "This run does not record the model type, so the story does not name it."
        )
    return notices


def _load_results(job_id: str) -> dict:
    """Load JSON results from disk."""
    validate_safe_id(job_id, "job_id")

    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)

    if not result_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for job {job_id}."
        )

    try:
        with open(result_path, "r") as f:
            results = json.load(f)
        # Quick win #8: re-inflate the model_stats / stats alias. The executor
        # writes `model_stats: None` when it was a byte-identical alias of stats
        # (dedup on disk). Restore it so the target-column inference below (which
        # reads results["model_stats"]) sees the same data as before the dedup.
        if results.get("model_stats") is None and results.get("stats") is not None:
            results["model_stats"] = results["stats"]
        return results
    except json.JSONDecodeError as e:
        logger.error(f"Corrupt results JSON for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Results file for job {job_id} is corrupt.",
        )
    except (FileNotFoundError, PermissionError) as e:
        logger.error(f"Cannot access results for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Cannot access results: {e}")


def _load_workflow_fit(
    workflow_id: str, model_id: Optional[str] = None, group: Optional[str] = None
):
    """
    Try to load a pickled WorkflowFit/ModelFit object.

    The workflow executor saves fitted objects as {job_id}_fitted.pkl
    using joblib.dump. We try both naming conventions.

    With ``model_id`` the fit of that model is returned (``group`` picks a
    nested run's per-group fit), or None when the file holds no fit for it:
    never another model's fit.

    Returns the fitted object or None if no pickle is available.
    """
    validate_safe_id(workflow_id, "workflow_id")

    # Try the naming convention used by workflow_executor._persist_fitted_object
    pkl_path_fitted = settings.RESULTS_DIR / f"{workflow_id}_fitted.pkl"
    # Also try plain .pkl for backwards compat
    pkl_path_plain = settings.RESULTS_DIR / f"{workflow_id}.pkl"

    for pkl_path in [pkl_path_fitted, pkl_path_plain]:
        if not pkl_path.exists():
            continue
        try:
            validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
        except HTTPException:
            continue
        try:
            fit_data = joblib.load(pkl_path)
            logger.info(f"Loaded pickled workflow fit from {pkl_path}")
            # The executor stores a dict of {wflow_id: WorkflowFit}
            # Return the first fitted workflow for story analysis
            if isinstance(fit_data, dict) and fit_data:
                if model_id:
                    return _pick_model_fit(fit_data, model_id, group)
                first_fit = next(iter(fit_data.values()))
                return first_fit
            return fit_data
        except (ImportError, ModuleNotFoundError):
            # H-D4: joblib is now a hard dependency (imported at module top);
            # on the unlikely error load via joblib.load(f) rather than bare
            # pickle.load(f) so we never deserialize unvetted pickles directly.
            try:
                with open(pkl_path, "rb") as f:
                    fit = joblib.load(f)
                logger.info(f"Loaded pickled workflow fit from {pkl_path}")
                if isinstance(fit, dict) and fit:
                    if model_id:
                        return _pick_model_fit(fit, model_id, group)
                    return next(iter(fit.values()))
                return fit
            except (FileNotFoundError, PermissionError) as e:
                logger.warning(f"Failed to load pickled fit from {pkl_path}: {e}")
        except (FileNotFoundError, PermissionError) as e:
            logger.warning(f"Cannot access pickle file {pkl_path}: {e}")
        except Exception as e:
            logger.warning(f"Failed to load pickled fit from {pkl_path}: {e}")

    return None


def _pick_model_fit(fits: dict, model_id: str, group: Optional[str]):
    """The stored fit of one model: its group's own fit in a nested run."""
    if group and not _is_ungrouped(group):
        own = fits.get(f"{model_id}__{group}")
        if own is not None:
            return own
    return fits.get(model_id)


def _importance_from_results(results: dict, target_col: str) -> pd.DataFrame:
    """
    Extract feature importance from stored JSON results (coefficients/stats).

    This is the graceful degradation path when no pickled WorkflowFit is
    available to run full SHAP analysis.
    """
    coefficients = results.get("coefficients", [])

    if not coefficients:
        return pd.DataFrame(columns=[
            "feature", "importance", "rank", "importance_category",
            "shap_importance", "coefficient"
        ])

    # Build DataFrame from stored coefficients
    rows = []
    for coef in coefficients:
        feature = coef.get("variable") or coef.get("term") or coef.get("feature")
        if not feature or str(feature) == target_col or _is_parameter_term(feature):
            continue

        coef_val = coef.get("coefficient") or coef.get("estimate") or 0.0
        p_val = coef.get("p_value") or coef.get("p.value")
        # Skip non-numeric coefficient values (e.g. hyperparameter strings like 'seasonal_naive')
        try:
            coef_float = float(coef_val) if coef_val is not None else 0.0
        except (ValueError, TypeError):
            continue
        rows.append({
            "feature": feature,
            "coefficient": coef_float,
            "abs_coefficient": abs(coef_float),
            "p_value": float(p_val) if p_val is not None else None,
        })

    if not rows:
        return pd.DataFrame(columns=[
            "feature", "importance", "rank", "importance_category",
            "shap_importance", "coefficient"
        ])

    df = pd.DataFrame(rows)

    # Normalize absolute coefficients to 0-1 scale for importance
    max_abs = df["abs_coefficient"].max()
    if max_abs > 0:
        df["importance"] = df["abs_coefficient"] / max_abs
    else:
        df["importance"] = 0.0

    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    # Categorize importance
    df["importance_category"] = df["importance"].apply(
        lambda x: "critical" if x >= 0.5 else ("moderate" if x >= 0.2 else "minor")
    )

    # SHAP not available in fallback mode
    df["shap_importance"] = None

    return df[["feature", "importance", "rank", "importance_category",
               "shap_importance", "coefficient", "p_value"]]


def _relationships_from_data(
    data: pd.DataFrame,
    target_col: str,
    features: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Compute simple feature-target relationships from raw data.

    Uses correlation and binned averages as a lightweight fallback
    when a fitted model is not available for PDP computation.
    """
    result = {}

    if target_col not in data.columns:
        return result

    y = data[target_col].dropna()

    for feature in features:
        if feature not in data.columns:
            continue

        col = data[feature].dropna()
        common_idx = y.index.intersection(col.index)
        if len(common_idx) < 5:
            continue

        x_vals = col.loc[common_idx]
        y_vals = y.loc[common_idx]

        # Determine if numeric
        if pd.api.types.is_numeric_dtype(x_vals):
            n_bins = min(20, x_vals.nunique())
            if n_bins < 2:
                continue

            # Bin the feature and compute average target per bin
            try:
                bins = pd.qcut(x_vals, q=n_bins, duplicates="drop")
            except ValueError:
                bins = pd.cut(x_vals, bins=n_bins, duplicates="drop")

            grouped = y_vals.groupby(bins)
            bin_means = grouped.mean()
            bin_x = [interval.mid for interval in bin_means.index]

            rel_df = pd.DataFrame({
                "feature_value": bin_x,
                "effect": bin_means.values,
            })

            result[feature] = rel_df
        else:
            # Categorical: compute mean per category
            grouped = y_vals.groupby(x_vals)
            cat_means = grouped.mean()

            rel_df = pd.DataFrame({
                "feature_value": range(len(cat_means)),
                "effect": cat_means.values,
                "label": cat_means.index.tolist(),
            })
            result[feature] = rel_df

    return result


def _classify_relationship(values: list) -> tuple:
    """Classify a sequence of effect values as linear/nonlinear and direction."""
    if len(values) < 2:
        return "linear", "neutral"

    arr = np.array(values, dtype=float)
    diff = np.diff(arr)

    if np.all(diff >= 0):
        direction = "positive"
    elif np.all(diff <= 0):
        direction = "negative"
    elif abs(diff.sum()) < 0.1 * np.abs(diff).sum():
        direction = "mixed"
    else:
        direction = "positive" if diff.sum() > 0 else "negative"

    # Check linearity: R^2 of a linear fit
    x = np.arange(len(arr))
    if len(arr) >= 3:
        coeffs = np.polyfit(x, arr, 1)
        predicted = np.polyval(coeffs, x)
        ss_res = np.sum((arr - predicted) ** 2)
        ss_tot = np.sum((arr - arr.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
        rel_type = "linear" if r2 > 0.85 else "nonlinear"
    else:
        rel_type = "linear"

    return rel_type, direction


def _get_or_create_story(story_id: str):
    """
    Get the ModelStory object for a story, creating it if needed.

    Returns (ModelStory_or_None, story_dict, is_real_story).
    When a real ModelStory is available, is_real_story=True.
    Otherwise, returns None and the caller should use fallback helpers.
    """
    with _stories_lock:
        story_data = _stories.get(story_id)
    if story_data is None:
        raise HTTPException(status_code=404, detail=f"Story not found: {story_id}")

    # If we already have a ModelStory object, return it
    if story_data.get("story_object") is not None:
        return story_data["story_object"], story_data, True

    return None, story_data, False


def _compute_reliability_score(
    results: dict,
) -> Tuple[Optional[float], str, bool]:
    """
    Compute a reliability score (0-1) from stored model statistics.

    Returns a ``(score, source, approximate)`` tuple so callers can label the
    provenance of the value rather than presenting every number as a real,
    R-squared-based reliability estimate (FB-6/DD-1).

    - Real R-squared available -> ``(r2_clamped, "r_squared", False)``.
    - Only error metrics available -> a MAE/RMSE-ratio *proxy*, explicitly
      flagged ``(ratio, "error_ratio_proxy", True)``. This is NOT a calibrated
      reliability score; it is a consistency heuristic and is labelled as such.
    - No usable metrics -> ``(None, "unavailable", True)``. We return ``None``
      (surfaced as JSON ``null``) instead of a fabricated constant such as 0.5.
    """
    stats = results.get("stats", {})
    if isinstance(stats, list) and stats:
        stats = stats[0]
    if not isinstance(stats, dict):
        return None, "unavailable", True

    r2 = stats.get("rsq") or stats.get("r_squared") or stats.get("r2")
    if r2 is not None:
        try:
            return min(max(float(r2), 0.0), 1.0), "r_squared", False
        except (ValueError, TypeError):
            pass

    # Fallback: an explicitly-flagged error-ratio proxy (not a real R-squared).
    rmse = stats.get("rmse")
    mae = stats.get("mae")
    if rmse is not None and mae is not None:
        try:
            rmse_f = float(rmse)
            mae_f = float(mae)
            if rmse_f > 0:
                # If the MAE/RMSE ratio is close to 1, errors are consistent
                # (few large outliers). This is a heuristic, hence approximate.
                ratio = min(mae_f / rmse_f, 1.0)
                return ratio, "error_ratio_proxy", True
        except (ValueError, TypeError):
            pass

    # No usable metrics: return null + flag, never a hardcoded constant.
    return None, "unavailable", True


def _get_model_type(results: dict) -> Optional[str]:
    """Model type recorded in stored results, or None when they do not say."""
    model_type = results.get("model_type") or (results.get("model_spec") or {}).get("type")
    if model_type:
        return str(model_type)

    # The run's long-format statistics carry one ``model_type`` row per model.
    model_type = _stat_value(results, "model_type")
    if model_type:
        return model_type
    for key in ("stats", "coefficients"):
        rows = results.get(key)
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and isinstance(row.get("model"), str) and row["model"]:
                return row["model"]

    # Try to extract from workflow metadata
    wflow_id = results.get("wflow_id") or results.get("workflow_id", "")
    if "forest" in wflow_id.lower() or "rf" in wflow_id.lower():
        return "Random Forest"
    if "boost" in wflow_id.lower() or "xgb" in wflow_id.lower():
        return "Gradient Boosting"
    if "linear" in wflow_id.lower() or "lm" in wflow_id.lower():
        return "Linear Regression"
    if "arima" in wflow_id.lower():
        return "ARIMA"

    return None


def _model_phrase(model_type: Optional[str]) -> str:
    """"This <type> model", or "This model" when the type is not recorded."""
    return f"This {model_type} model" if model_type else "This model"


def _parse_summary_sections(executive_summary: str) -> Dict[str, str]:
    """
    Parse an executive summary string into named sections.

    Looks for section headers like 'EXECUTIVE SUMMARY', 'HOW THE MODEL WORKS:',
    'KEY DRIVERS:', 'RESIDUAL PATTERNS:', 'ACTIONABLE LEVERS:',
    'MODEL STRENGTHS & LIMITATIONS:', etc.

    Returns a dict with keys:
    - data_scope, mechanism, performance, residuals,
      key_drivers, coverage, levers, strengths_limitations
    """
    import re

    sections: Dict[str, str] = {}

    # Define section header → key mapping (order matters for sequential parsing)
    section_map = [
        (r"EXECUTIVE SUMMARY\s*\n", "data_scope"),
        (r"HOW THE MODEL WORKS:\s*\n?", "mechanism"),
        (r"KEY DRIVERS:\s*\n?", "key_drivers"),
        (r"RESIDUAL PATTERNS:\s*\n?", "residuals"),
        (r"ACTIONABLE LEVERS:\s*\n?", "levers"),
        (r"MODEL STRENGTHS & LIMITATIONS:\s*\n?", "strengths_limitations"),
    ]

    # Find positions of all section headers
    header_positions = []
    for pattern, key in section_map:
        match = re.search(pattern, executive_summary)
        if match:
            header_positions.append((match.start(), match.end(), key))

    # Sort by position
    header_positions.sort(key=lambda x: x[0])

    # Extract text between consecutive headers
    for i, (start, end, key) in enumerate(header_positions):
        if i + 1 < len(header_positions):
            next_start = header_positions[i + 1][0]
            text = executive_summary[end:next_start].strip()
        else:
            text = executive_summary[end:].strip()

        if text:
            sections[key] = text

    # Try to extract performance section from the data_scope/mechanism gap
    # Performance text appears between mechanism and key_drivers but has no header
    if "mechanism" in sections and "key_drivers" in sections:
        mech_text = sections["mechanism"]
        # If the mechanism section contains performance metrics (R-squared, RMSE),
        # split it at the paragraph boundary
        paragraphs = mech_text.split("\n\n")
        if len(paragraphs) >= 2:
            # Check if later paragraphs look like performance text
            for idx, para in enumerate(paragraphs):
                if any(kw in para.lower() for kw in ("r-squared", "rmse", "mae", "explains", "variance")):
                    sections["mechanism"] = "\n\n".join(paragraphs[:idx]).strip()
                    sections["performance"] = "\n\n".join(paragraphs[idx:]).strip()
                    break

    # Also look for performance section standalone (between mechanism end and KEY DRIVERS)
    if "performance" not in sections:
        # Check the data_scope section — it may contain performance text
        if "data_scope" in sections:
            ds_text = sections["data_scope"]
            paragraphs = ds_text.split("\n\n")
            if len(paragraphs) >= 2:
                for idx, para in enumerate(paragraphs):
                    if any(kw in para.lower() for kw in ("r-squared", "rmse", "mae", "explains", "variance")):
                        sections["data_scope"] = "\n\n".join(paragraphs[:idx]).strip()
                        sections["performance"] = "\n\n".join(paragraphs[idx:]).strip()
                        break

    # Try to extract feature coverage — it sits between KEY DRIVERS and ACTIONABLE LEVERS
    if "key_drivers" in sections:
        kd_text = sections["key_drivers"]
        paragraphs = kd_text.split("\n\n")
        if len(paragraphs) >= 2:
            # Driver lines typically start with [CAUSAL], [PREDICTIVE], or numbered
            driver_lines = []
            coverage_lines = []
            found_coverage = False
            for para in paragraphs:
                if not found_coverage and (
                    para.strip().startswith("[") or para.strip().startswith("1.") or not para.strip()
                ):
                    driver_lines.append(para)
                else:
                    found_coverage = True
                    coverage_lines.append(para)

            if coverage_lines:
                sections["key_drivers"] = "\n\n".join(driver_lines).strip()
                sections["coverage"] = "\n\n".join(coverage_lines).strip()

    return sections


# ============================================================================
# Route Handlers
# ============================================================================


@router.post("/create", response_model=StoryResult)
def create_story(request: StoryCreateRequest) -> StoryResult:
    """
    Create a ModelStory from fitted workflow.

    Analyzes the model and generates stakeholder-friendly explanations
    including feature importance, relationships, and narratives.

    Parameters
    ----------
    request : StoryCreateRequest
        Story configuration

    Returns
    -------
    StoryResult
        Story ID and creation status

    Examples
    --------
    ```json
    {
      "config": {
        "workflow_id": "job-123",
        "data_file_id": "sales-data",
        "target_col": "sales",
        "importance_method": "shap",
        "top_features": 10,
        "generate_narratives": true,
        "domain_knowledge": {
          "temperature": "Average daily temperature in Fahrenheit",
          "promotion": "Binary indicator of promotional campaign"
        }
      },
      "name": "Q4 Sales Model Story"
    }
    ```
    """
    try:
        story_id = str(uuid.uuid4())

        # Validate workflow exists (validate the id first so the existence
        # check below can't be used to probe for arbitrary .json files).
        validate_safe_id(request.config.workflow_id, "workflow_id")
        workflow_path = settings.RESULTS_DIR / f"{request.config.workflow_id}.json"
        validate_path_within_directory(workflow_path, settings.RESULTS_DIR)
        if not workflow_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Workflow not found: {request.config.workflow_id}"
            )

        # Load data
        from api.routes.data import _get_data
        data = _get_data(request.config.data_file_id)

        # Validate target column
        if request.config.target_col not in data.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{request.config.target_col}' not found in data"
            )

        # Load stored JSON results
        results = _load_results(request.config.workflow_id)

        # Try to load pickled workflow fit for full ModelStory
        workflow_fit = _load_workflow_fit(request.config.workflow_id)

        story_object = None
        status = "created"
        message = "Story created successfully"

        if workflow_fit is not None:
            # Full path: use real ModelStory with fitted model
            try:
                from py_story.story import ModelStory

                story_object = ModelStory(
                    fit=workflow_fit,
                    data=data,
                    target_col=request.config.target_col,
                    causal_graph=(
                        pd.DataFrame(request.config.causal_graph)
                        if request.config.causal_graph else None
                    ),
                    domain_knowledge=request.config.domain_knowledge,
                    feature_units=request.config.feature_units,
                )

                # Run initial analysis
                story_object.analyze_importance(
                    method=request.config.importance_method,
                    top_n=request.config.top_features,
                )

                status = "completed"
                message = "Story created with full ModelStory analysis"
                logger.info(f"Created full ModelStory for {request.config.workflow_id}")

            except ImportError:
                logger.warning("py_story not available, using results-based fallback")
                story_object = None
                status = "completed"
                message = "Story created from stored results (py_story not available)"
            except Exception as e:
                logger.warning(f"ModelStory creation failed, using fallback: {e}")
                story_object = None
                status = "completed"
                message = f"Story created from stored results (ModelStory error: {str(e)[:100]})"
        else:
            # Fallback path: extract analysis from stored results
            status = "completed"
            message = "Story created from stored results (no fitted model pickle available)"
            logger.info(
                f"No pickle for {request.config.workflow_id}, "
                "using results-based analysis"
            )

        # Store story data, evicting the oldest stories if at capacity
        created_at = datetime.utcnow().isoformat()
        _store_story(
            story_id,
            {
                "story_id": story_id,
                "name": request.name,
                "status": status,
                "config": request.config.model_dump(),
                "created_at": created_at,
                "results": results,
                "data": data,
                "story_object": story_object,
            },
        )

        logger.info(f"Created story {story_id} for workflow {request.config.workflow_id}")

        return StoryResult(
            story_id=story_id,
            status=status,
            message=message,
            created_at=created_at,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create story: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create story: {str(e)}")


class StoryFromJobRequest(BaseModel):
    """Simplified request to create a story directly from a job ID."""
    job_id: str
    # The model (and, for a grouped run, the group) the story is about. A story
    # describes one model; omitted, it is the run's first model.
    model_id: Optional[str] = None
    group: Optional[str] = None
    importance_method: str = "auto"
    top_features: int = 10
    generate_narratives: bool = True
    enhance_llm: bool = False
    audience: StoryAudience = "executive"
    name: Optional[str] = None
    feature_units: Optional[Dict[str, str]] = None  # Feature -> unit label (e.g. "degree", "dollar")


@router.post("/create-from-job", response_model=StoryResult)
def create_story_from_job(request: StoryFromJobRequest) -> StoryResult:
    """
    Create a ModelStory directly from a job ID.

    Automatically resolves the data file, target column, and model
    information from the stored workflow config and results.
    This is the preferred endpoint for the dashboard frontend.
    """
    try:
        story_id = str(uuid.uuid4())
        job_id = request.job_id

        # Load the results JSON saved by the workflow executor
        results, model_id = _scope_results_to_model(
            _load_results(job_id), request.model_id, request.group
        )
        group = request.group if request.group and not _is_ungrouped(request.group) else None

        # Try to find the data file and target column from the workflow execution config.
        # The workflow route passes workflow.model_dump() to the executor,
        # so the config is embedded in the _jobs dict on the workflow route.
        # Since _jobs is in-memory and may be lost on restart, we also try to
        # extract the target from the results themselves (e.g. from coefficients or outputs).
        target_col = None
        data = None

        # Strategy 1: Look up the job in the workflow route's in-memory store
        try:
            from api.routes.workflow import _jobs
            job_info = _jobs.get(job_id, {})
            workflow_config = job_info.get("config")
            if workflow_config:
                col_roles = workflow_config.get("column_roles", {})
                target_col = col_roles.get("target") or col_roles.get("outcome")
                data_file_id = workflow_config.get("data_file_id")
                if data_file_id:
                    try:
                        from api.routes.data import _get_data
                        data = _get_data(data_file_id)
                    except Exception:
                        logger.warning(f"Could not load data file {data_file_id}")
        except ImportError:
            pass

        # Strategy 2: the persisted result. The in-memory job store is empty
        # after a backend restart, but the result file keeps each model's
        # formula and the run's data file.
        if target_col is None:
            target_col = _outcome_from_results(results)

        target_resolved = target_col is not None
        if target_col is None:
            target_col = _UNRESOLVED_OUTCOME
            logger.warning(f"Could not determine the outcome column for job {job_id}")

        if data is None:
            stored_file_id = _data_file_id_from_results(results)
            if stored_file_id:
                try:
                    from api.routes.data import _get_data

                    data = _get_data(stored_file_id)
                except Exception:
                    logger.warning(f"Could not load data file {stored_file_id}")

        # If we still don't have data, try to find any uploaded CSV
        if data is None:
            try:
                from api.routes.data import _get_data, _data_cache, _data_cache_lock
                # Try the job_id as data_file_id (some workflows may use it)
                try:
                    data = _get_data(job_id)
                except Exception:
                    # Try to find any data file in the cache
                    with _data_cache_lock:
                        data_file_id = next(iter(_data_cache), None)
                        if data_file_id is not None:
                            data = _data_cache[data_file_id]
                    if data_file_id is not None:
                        logger.info(f"Using cached data file: {data_file_id}")
            except ImportError:
                pass

        if data is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Could not load data for job {job_id}. "
                    "The uploaded data may no longer be in memory. "
                    "Try re-uploading the data file and re-running the workflow."
                ),
            )

        # Validate target column exists in data
        if target_col not in data.columns:
            # Try to find a column that looks like a target
            possible_targets = [c for c in data.columns if c.lower() in ("y", "target", "value", "sales")]
            if possible_targets and not target_resolved:
                target_col = possible_targets[0]
                target_resolved = True
            else:
                logger.warning(
                    f"Target column '{target_col}' not in data columns {list(data.columns)[:10]}. "
                    "Story will use coefficients-based analysis only."
                )

        # Load pickled workflow fit
        workflow_fit = _load_workflow_fit(job_id, model_id, group)
        if not target_resolved or target_col not in data.columns:
            # A ModelStory needs the outcome column; without it the story is
            # written from the stored results.
            workflow_fit = None

        story_object = None
        status = "created"
        message = "Story created successfully"

        # Try LLM enhancement if requested
        llm_enhancer = None
        if request.enhance_llm:
            llm_enhancer = _get_llm_enhancer()
            if llm_enhancer is None:
                logger.info("LLM enhancement requested but no API key configured")

        if workflow_fit is not None:
            try:
                from py_story.story import ModelStory

                story_object = ModelStory(
                    fit=workflow_fit,
                    data=data,
                    target_col=target_col,
                    feature_units=request.feature_units,
                )

                story_object.analyze_importance(
                    method=request.importance_method,
                    top_n=request.top_features,
                )

                status = "completed"
                message = "Story created with full ModelStory analysis"
                logger.info(f"Created full ModelStory for job {job_id}")

            except ImportError:
                logger.warning("py_story not available, using results-based fallback")
                story_object = None
                status = "completed"
                message = "Story created from stored results (py_story not available)"
            except Exception as e:
                logger.warning(f"ModelStory creation failed, using fallback: {e}")
                story_object = None
                status = "completed"
                message = f"Story created from stored results (ModelStory error: {str(e)[:100]})"
        else:
            status = "completed"
            message = "Story created from stored results (no fitted model pickle available)"

        # Store story data
        config_dict = {
            "workflow_id": job_id,
            "data_file_id": job_id,
            "target_col": target_col,
            "target_resolved": target_resolved,
            "model_id": model_id,
            "group": group,
            "importance_method": request.importance_method,
            "top_features": request.top_features,
            "generate_narratives": request.generate_narratives,
            "feature_units": request.feature_units,
            "audience": request.audience,
        }

        # Evict the oldest stories if at capacity, then store this one
        created_at = datetime.utcnow().isoformat()
        _store_story(
            story_id,
            {
                "story_id": story_id,
                "name": request.name or f"Story - {request.audience}",
                "status": status,
                "config": config_dict,
                "created_at": created_at,
                "results": results,
                "data": data,
                "story_object": story_object,
                "llm_enhancer": llm_enhancer,
            },
        )

        logger.info(
            f"Created story {story_id} for job {job_id} "
            f"(target={target_col}, has_fit={workflow_fit is not None}, "
            f"llm={'yes' if llm_enhancer else 'no'})"
        )

        return StoryResult(
            story_id=story_id,
            status=status,
            message=message,
            created_at=created_at,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create story from job: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create story: {str(e)}",
        )


def _get_llm_enhancer():
    """
    Get a NarrativeEnhancer configured from environment variables.

    Checks for ANTHROPIC_API_KEY first, then OPENAI_API_KEY.
    Returns None if no API key is set.
    """
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if anthropic_key:
        try:
            from py_story.llm import NarrativeEnhancer, DEFAULT_ANTHROPIC_MODEL
            return NarrativeEnhancer(
                backend="anthropic",
                api_key=anthropic_key,
                model=DEFAULT_ANTHROPIC_MODEL,
                timeout=_LLM_ENHANCE_TIMEOUT_S,
            )
        except Exception as e:
            logger.warning(f"Failed to create Anthropic enhancer: {e}")
            return None

    if openai_key:
        try:
            from py_story.llm import NarrativeEnhancer
            return NarrativeEnhancer(
                backend="openai",
                api_key=openai_key,
                timeout=_LLM_ENHANCE_TIMEOUT_S,
            )
        except Exception as e:
            logger.warning(f"Failed to create OpenAI enhancer: {e}")
            return None

    return None


@router.get("/llm-status")
def get_llm_status() -> dict:
    """
    Check LLM availability and configuration.

    Returns which LLM backend (if any) is configured via environment variables.
    """
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    backend = None
    sdk_module = None
    if anthropic_key:
        backend, sdk_module = "anthropic", "anthropic"
    elif openai_key:
        backend, sdk_module = "openai", "openai"

    if backend is not None:
        import importlib
        try:
            importlib.import_module(sdk_module)
        except ImportError:
            return {
                "available": False,
                "backend": backend,
                "reason": "sdk_missing",
                "message": (
                    f"{backend} API key is set but the '{sdk_module}' SDK is not installed. "
                    f"Install with: pip install {sdk_module}"
                ),
            }

    return {
        "available": backend is not None,
        "backend": backend,
        "message": (
            f"LLM enhancement available via {backend}"
            if backend
            else "No LLM API key configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable."
        ),
    }


async def _enhance_summary_off_loop(story_data: dict, enhancer, summary: str) -> str:
    """Enhance ``summary`` without blocking the event loop.

    The synchronous LLM client runs in a worker thread, bounded by
    ``_LLM_ENHANCE_TIMEOUT_S``; on timeout or error the plain summary is
    returned. Successful results are cached on the story per (summary,
    audience) so repeat page views do not re-call the LLM.
    """
    audience = story_data.get("config", {}).get("audience")
    if audience not in _VALID_AUDIENCES:
        audience = "executive"
    cache = story_data.setdefault("enhanced_summary_cache", {})
    key = (summary, audience)
    if key in cache:
        return cache[key]
    try:
        enhanced = await asyncio.wait_for(
            asyncio.to_thread(enhancer.enhance_summary, summary, audience=audience),
            timeout=_LLM_ENHANCE_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        logger.warning(
            f"LLM enhancement of summary exceeded {_LLM_ENHANCE_TIMEOUT_S}s; serving plain summary"
        )
        return summary
    except Exception as e:
        logger.warning(f"LLM enhancement of summary failed: {e}")
        return summary
    cache[key] = enhanced
    return enhanced


@router.get("/{story_id}/summary", response_model=StorySummary)
async def get_story_summary(story_id: str) -> StorySummary:
    """
    Get model summary narrative.

    Returns executive summary and key findings in plain language
    for stakeholders.

    Parameters
    ----------
    story_id : str
        Story identifier

    Returns
    -------
    StorySummary
        High-level model summary and key drivers

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/summary
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        results = story_data.get("results", {})

        model_mechanism = None
        residual_patterns = None
        strengths_limitations = None
        key_driver_percentages = None
        reliability_source = "unavailable"
        reliability_approximate = True

        if is_real and story_obj is not None:
            # Full ModelStory path
            executive_summary = story_obj.generate_executive_summary()

            # Get importance data for key drivers
            if story_obj._importance is None:
                story_obj.analyze_importance()
            importance_df = story_obj._importance
            # Model parameters (an ARIMA variance term, an intercept) are not drivers.
            importance_df = importance_df[
                ~importance_df["feature"].map(_is_parameter_term)
            ].reset_index(drop=True)
            key_drivers = importance_df.head(5)["feature"].tolist()

            # Compute percentage importance for key drivers
            total_importance = importance_df["importance"].sum()
            if total_importance > 0:
                key_driver_percentages = {}
                for _, row in importance_df.head(5).iterrows():
                    key_driver_percentages[str(row["feature"])] = round(
                        float(row["importance"]) / total_importance * 100, 1
                    )

            # Get causal classification
            causal_features = None
            predictive_features = None
            if story_obj._causal_classification is not None:
                cc = story_obj._causal_classification
                causal_features = cc[
                    cc["causal_evidence"].isin(["strong", "moderate"])
                ]["feature"].tolist()
                predictive_features = cc[
                    ~cc["causal_evidence"].isin(["strong", "moderate"])
                ]["feature"].tolist()

            # Extract performance from fitted model
            try:
                _, _, stats_df = story_obj.fit.extract_outputs()
                performance = {}
                for col in ["rmse", "mae", "rsq", "r_squared", "mape"]:
                    if col in stats_df.columns:
                        val = stats_df[col].iloc[0]
                        if pd.notna(val):
                            performance[col] = float(val)
            except Exception:
                performance = _extract_performance(results)

            model_type = _get_model_type(results)
            # Prefer the freshly-extracted performance metrics; fall back to the
            # stored JSON stats when extract_outputs yielded nothing usable.
            reliability, reliability_source, reliability_approximate = (
                _compute_reliability_score(
                    {"stats": performance} if performance else results
                )
            )

            # Generate model mechanism narrative
            try:
                from py_story.narrative.model_narrator import ModelNarrator
                model_narrator = ModelNarrator(target_col=config["target_col"])

                # Extract model_type and model_args from fit
                fit_model_type = None
                fit_model_args = {}
                try:
                    if hasattr(story_obj.fit, 'spec'):
                        fit_model_type = getattr(story_obj.fit.spec, 'model_type', None)
                        if hasattr(story_obj.fit.spec, 'args'):
                            fit_model_args = dict(story_obj.fit.spec.args) if story_obj.fit.spec.args else {}
                    elif hasattr(story_obj.fit, 'model_fit') and hasattr(story_obj.fit.model_fit, 'spec'):
                        fit_model_type = getattr(story_obj.fit.model_fit.spec, 'model_type', None)
                        if hasattr(story_obj.fit.model_fit.spec, 'args'):
                            fit_model_args = dict(story_obj.fit.model_fit.spec.args) if story_obj.fit.model_fit.spec.args else {}
                except Exception:
                    pass

                if fit_model_type:
                    model_mechanism = model_narrator.narrate_model_mechanism(
                        model_type=fit_model_type,
                        model_args=fit_model_args,
                    )

                # Generate residual patterns narrative
                try:
                    outputs_df, _, stats_for_sl = story_obj.fit.extract_outputs()
                    if outputs_df is not None and 'residuals' in outputs_df.columns:
                        residual_patterns = model_narrator.narrate_residual_patterns(outputs_df)

                    # Generate strengths & limitations
                    relationship_summary = None
                    try:
                        from py_story.analysis.relationships import RelationshipAnalyzer
                        top_feats = importance_df.head(5)['feature'].tolist()
                        ra = RelationshipAnalyzer(story_obj.fit, story_obj.data, config["target_col"])
                        relationship_summary = ra.get_relationship_summary(features=top_feats)
                    except Exception:
                        pass

                    strengths_limitations = model_narrator.narrate_strengths_limitations(
                        stats=stats_for_sl if stats_for_sl is not None else pd.DataFrame(),
                        importance_df=importance_df,
                        relationship_summary=relationship_summary,
                    )
                except Exception:
                    pass

            except ImportError:
                pass
            except Exception as e:
                logger.warning(f"Narrative generation for summary failed: {e}")

        else:
            # Fallback: build summary from stored results
            importance_df = _importance_from_results(results, config["target_col"])
            key_drivers = importance_df.head(5)["feature"].tolist() if len(importance_df) > 0 else []

            # Compute percentage importance for key drivers
            if len(importance_df) > 0:
                total_importance = importance_df["importance"].sum()
                if total_importance > 0:
                    key_driver_percentages = {}
                    for _, row in importance_df.head(5).iterrows():
                        key_driver_percentages[str(row["feature"])] = round(
                            float(row["importance"]) / total_importance * 100, 1
                        )

            performance = _extract_performance(results)
            model_type = _get_model_type(results)
            reliability, reliability_source, reliability_approximate = (
                _compute_reliability_score(results)
            )

            # Build executive summary from results
            executive_summary = _build_executive_summary(
                config["target_col"], key_drivers, performance, model_type
            )

            causal_features = None
            predictive_features = key_drivers[:] if key_drivers else None

        # Apply LLM enhancement if an enhancer is stored on the story
        llm_enhancer = story_data.get("llm_enhancer")
        if llm_enhancer is not None:
            executive_summary = await _enhance_summary_off_loop(
                story_data, llm_enhancer, executive_summary
            )

        # Parse executive summary into individual sections
        summary_sections = None
        try:
            parsed = _parse_summary_sections(executive_summary)
            if parsed:
                summary_sections = parsed
        except Exception as e:
            logger.debug(f"Failed to parse summary sections: {e}")

        summary = StorySummary(
            story_id=story_id,
            name=story_data.get("name"),
            model_type=model_type,
            target=config["target_col"] if config.get("target_resolved", True) else None,
            model_id=config.get("model_id"),
            group=config.get("group"),
            notices=_story_notices(config, model_type),
            executive_summary=executive_summary,
            key_drivers=key_drivers,
            key_driver_percentages=key_driver_percentages,
            performance=performance,
            reliability_score=reliability,
            reliability_source=reliability_source,
            reliability_approximate=reliability_approximate,
            model_mechanism=model_mechanism,
            residual_patterns=residual_patterns,
            strengths_limitations=strengths_limitations,
            causal_features=causal_features,
            predictive_features=predictive_features,
            summary_sections=summary_sections,
        )

        logger.debug(f"Retrieved summary for story {story_id}")
        return summary

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get story summary: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get summary: {str(e)}")


def _extract_performance(results: dict) -> Dict[str, float]:
    """Extract performance metrics from stored JSON results."""
    stats = results.get("stats", {})
    if isinstance(stats, list) and stats:
        stats = stats[0]

    performance = {}
    metric_keys = ["rmse", "mae", "rsq", "r_squared", "r2", "mape", "smape", "mase"]
    for key in metric_keys:
        val = stats.get(key)
        if val is not None:
            try:
                performance[key] = float(val)
            except (ValueError, TypeError):
                pass

    return performance


def _build_executive_summary(
    target_col: str,
    key_drivers: List[str],
    performance: Dict[str, float],
    model_type: Optional[str],
) -> str:
    """Build an executive summary from stored results data."""
    parts = [f"EXECUTIVE SUMMARY\n\n{_model_phrase(model_type)} predicts {target_col}"]

    r2 = performance.get("rsq") or performance.get("r_squared") or performance.get("r2")
    if r2 is not None:
        parts.append(f", achieving an R-squared of {r2:.2f} ({r2*100:.0f}% of variance explained)")
    parts.append(".\n\n")

    if key_drivers:
        parts.append("KEY DRIVERS:\n")
        for i, feature in enumerate(key_drivers, 1):
            parts.append(f"  {i}. {feature}\n")
        parts.append("\n")

    rmse = performance.get("rmse")
    mae = performance.get("mae")
    if rmse is not None or mae is not None:
        parts.append("MODEL PERFORMANCE:\n")
        if rmse is not None:
            parts.append(f"  RMSE: {rmse:.2f}\n")
        if mae is not None:
            parts.append(f"  MAE: {mae:.2f}\n")

    return "".join(parts)


@router.get("/{story_id}/features", response_model=List[FeatureImportance])
async def get_feature_importance(
    story_id: str,
    top_n: Optional[int] = None
) -> List[FeatureImportance]:
    """
    Get feature importance analysis.

    Returns unified feature importance across different methods
    (SHAP, permutation, coefficients) with categorization.

    Parameters
    ----------
    story_id : str
        Story identifier
    top_n : int, optional
        Return only top N features

    Returns
    -------
    list of FeatureImportance
        Feature importance rankings

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/features?top_n=10
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]

        if is_real and story_obj is not None:
            # Full ModelStory path
            importance_df = story_obj.analyze_importance(
                method=config.get("importance_method", "auto"),
                top_n=top_n,
            )
            # Model parameters are not features of the data.
            importance_df = importance_df[
                ~importance_df["feature"].map(_is_parameter_term)
            ].reset_index(drop=True)
        else:
            # Fallback: extract from stored results
            results = story_data.get("results", {})
            importance_df = _importance_from_results(results, config["target_col"])
            if top_n is not None:
                importance_df = importance_df.head(top_n)

        # Compute total importance for percentage calculation
        total_importance = importance_df["importance"].sum() if len(importance_df) > 0 else 0

        # Detect binary features from the underlying data
        data = story_data.get("data")
        binary_features: set = set()
        if data is not None:
            for _, row in importance_df.iterrows():
                feat = str(row["feature"])
                if feat in data.columns and pd.api.types.is_numeric_dtype(data[feat]):
                    col = data[feat].dropna()
                    unique_vals = col.unique()
                    if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                        binary_features.add(feat)

        # Convert DataFrame to list of FeatureImportance models
        features = []
        for _, row in importance_df.iterrows():
            imp_val = float(row["importance"])
            pct_importance = round(imp_val / total_importance * 100, 1) if total_importance > 0 else None
            feat_name = str(row["feature"])

            features.append(FeatureImportance(
                feature=feat_name,
                importance=imp_val,
                rank=int(row["rank"]),
                category=str(row["importance_category"]),
                percentage_importance=pct_importance,
                shap_importance=(
                    float(row["shap_importance"])
                    if pd.notna(row.get("shap_importance")) else None
                ),
                coefficient=(
                    float(row["coefficient"])
                    if pd.notna(row.get("coefficient")) else None
                ),
                p_value=(
                    float(row["p_value"])
                    if "p_value" in row.index and pd.notna(row.get("p_value")) else None
                ),
                is_binary=True if feat_name in binary_features else None,
            ))

        logger.debug(f"Retrieved feature importance for story {story_id}")
        return features

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get feature importance: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get importance: {str(e)}")


@router.get("/{story_id}/relationships", response_model=List[FeatureRelationship])
async def get_feature_relationships(
    story_id: str,
    features: Optional[List[str]] = None
) -> List[FeatureRelationship]:
    """
    Get feature relationships and effects.

    Returns partial dependence plots and relationship characterization
    for key features.

    Parameters
    ----------
    story_id : str
        Story identifier
    features : list of str, optional
        Specific features to analyze (default: top features)

    Returns
    -------
    list of FeatureRelationship
        Feature-target relationships with plotting data

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/relationships
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        target_col = config["target_col"]

        # Track shape and ICE info per feature (populated from ModelStory when available)
        shape_info_map: Dict[str, Dict] = {}
        ice_info_map: Dict[str, Dict] = {}

        if is_real and story_obj is not None:
            # Full ModelStory path: use real PDP analysis
            try:
                rel_dict = story_obj.analyze_relationships(features=features)
            except Exception as e:
                # Fallback to data-based relationships if model predict fails
                # (e.g., when raw data includes non-predictor columns like date/group)
                logger.warning(f"ModelStory PDP failed, falling back to data-based: {e}")
                data = story_data.get("data") or story_obj.data
                if features is None:
                    results = story_data.get("results", {})
                    importance_df = _importance_from_results(results, target_col)
                    features = importance_df.head(5)["feature"].tolist()
                rel_dict = _relationships_from_data(data, target_col, features)

            # Compute shape characterization and ICE heterogeneity
            try:
                from py_story.analysis.relationships import RelationshipAnalyzer
                ra = RelationshipAnalyzer(story_obj.fit, story_obj.data, target_col)

                feature_list = features or list(rel_dict.keys())
                for feat in feature_list:
                    try:
                        shape_info_map[feat] = ra.characterize_shape(feat)
                    except Exception:
                        pass
                    try:
                        ice_info_map[feat] = ra.compute_ice_heterogeneity(feat)
                    except Exception:
                        pass
            except ImportError:
                pass
            except Exception as e:
                logger.warning(f"Shape/ICE analysis failed: {e}")
        else:
            # Fallback: compute relationships from raw data
            data = story_data.get("data")
            if data is None:
                raise HTTPException(
                    status_code=404, detail="Data not available for relationship analysis"
                )

            # Determine features to analyze
            if features is None:
                results = story_data.get("results", {})
                importance_df = _importance_from_results(results, target_col)
                features = importance_df.head(5)["feature"].tolist()

            rel_dict = _relationships_from_data(data, target_col, features)

        # Convert to response models
        relationships = []
        for feature_name, rel_df in rel_dict.items():
            data_points = []
            for _, row in rel_df.iterrows():
                data_points.append({
                    "feature_value": float(row["feature_value"]),
                    "effect": float(row["effect"]),
                })

            effects = [dp["effect"] for dp in data_points]
            rel_type, direction = _classify_relationship(effects)

            # Build narrative
            narrative = None
            if config.get("generate_narratives", True) and data_points:
                narrative = _generate_relationship_narrative(
                    feature_name, target_col, rel_type, direction, data_points
                )

            # Get shape and ICE info for this feature
            shape_info = shape_info_map.get(feature_name)
            ice_info = ice_info_map.get(feature_name)

            shape_type = shape_info.get("shape_type") if shape_info else None
            ice_description = ice_info.get("description") if ice_info else None

            relationships.append(FeatureRelationship(
                feature=feature_name,
                relationship_type=rel_type,
                effect_direction=direction,
                data_points=data_points,
                narrative=narrative,
                shape_type=shape_type,
                ice_description=ice_description,
            ))

        # Filter by requested features if specified
        if features:
            relationships = [r for r in relationships if r.feature in features]

        logger.debug(f"Retrieved relationships for story {story_id}")
        return relationships

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get relationships: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get relationships: {str(e)}")


def _generate_relationship_narrative(
    feature: str,
    target: str,
    rel_type: str,
    direction: str,
    data_points: List[Dict[str, float]],
) -> str:
    """Generate a plain-language narrative for a feature relationship."""
    if not data_points:
        return f"{feature} has an unclear relationship with {target}."

    min_effect = min(dp["effect"] for dp in data_points)
    max_effect = max(dp["effect"] for dp in data_points)
    range_pct = ((max_effect - min_effect) / abs(min_effect) * 100) if min_effect != 0 else 0

    if rel_type == "linear" and direction == "positive":
        return (
            f"{feature} has a positive linear relationship with {target}. "
            f"As {feature} increases, {target} increases by up to {range_pct:.0f}%."
        )
    elif rel_type == "linear" and direction == "negative":
        return (
            f"{feature} has a negative linear relationship with {target}. "
            f"As {feature} increases, {target} decreases by up to {abs(range_pct):.0f}%."
        )
    elif direction == "mixed":
        return (
            f"{feature} shows a complex nonlinear pattern with {target}. "
            f"The effect varies across different values of {feature}."
        )
    else:
        return (
            f"{feature} has a {rel_type} {direction} relationship with {target}, "
            f"spanning a range of {abs(max_effect - min_effect):.2f}."
        )


@router.get("/{story_id}/interactions", response_model=List[InteractionEffect])
async def get_interaction_effects(
    story_id: str,
    allow_approximate: bool = True,
) -> List[InteractionEffect]:
    """
    Get feature interaction effects.

    Identifies significant interactions between features and
    their impact on predictions.

    Real interaction values come from SHAP interaction analysis on the fitted
    model. When SHAP is unavailable (no fitted model object, or SHAP raises),
    the endpoint falls back to a *correlation proxy* of the product of features
    against the target. That proxy is NOT a SHAP interaction value, so every
    returned item carries ``source`` ("shap" | "correlation_proxy") and
    ``approximate`` flags (FB-4). Set ``allow_approximate=false`` to receive a
    404 instead of the proxy when no real SHAP interaction values exist.

    Parameters
    ----------
    story_id : str
        Story identifier
    allow_approximate : bool, default True
        When False, return 404 rather than a correlation-proxy fallback.

    Returns
    -------
    list of InteractionEffect
        Feature interactions with narratives and provenance flags

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/interactions
    GET /story/550e8400-.../interactions?allow_approximate=false
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        target_col = config["target_col"]

        # Track provenance: real SHAP interaction values vs. correlation proxy.
        source = "shap"
        approximate = False

        if is_real and story_obj is not None:
            # Full ModelStory path: use SHAP interaction values
            try:
                interactions_df = story_obj.analyze_interactions()
            except Exception as e:
                # Fallback to correlation-based interactions if SHAP fails
                # (e.g., datetime columns cause TypeError in float() conversion)
                logger.warning(f"SHAP interactions failed, falling back to correlations: {e}")
                if not allow_approximate:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            "No real SHAP interaction values available for this story "
                            f"(SHAP analysis failed: {e}). Retry with allow_approximate=true "
                            "to receive a correlation-proxy approximation instead."
                        ),
                    )
                source = "correlation_proxy"
                approximate = True
                data = story_data.get("data") or story_obj.data
                results = story_data.get("results", {})
                importance_df = _importance_from_results(results, target_col)
                top_features = importance_df.head(5)["feature"].tolist()
                interactions_df = _interactions_from_correlations(data, target_col, top_features)
        else:
            # Fallback: compute pairwise correlations as proxy for interactions.
            # There is no fitted model object, so real SHAP interaction values
            # cannot be computed — this is always an approximation.
            if not allow_approximate:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "No fitted model available for SHAP interaction analysis on this "
                        "story. Retry with allow_approximate=true to receive a "
                        "correlation-proxy approximation instead."
                    ),
                )
            source = "correlation_proxy"
            approximate = True
            data = story_data.get("data")
            if data is None:
                return []

            results = story_data.get("results", {})
            importance_df = _importance_from_results(results, target_col)
            top_features = importance_df.head(5)["feature"].tolist()

            interactions_df = _interactions_from_correlations(data, target_col, top_features)

        # Convert to response models
        interactions = []
        if interactions_df is not None and len(interactions_df) > 0:
            for _, row in interactions_df.iterrows():
                feat1 = str(row.get("feature_1") or row.get("feature1", ""))
                feat2 = str(row.get("feature_2") or row.get("feature2", ""))
                strength = float(row.get("interaction_strength", 0.0))

                narrative = row.get("interpretation") or row.get("narrative")
                if narrative is None:
                    int_type = row.get("interaction_type", "correlated")
                    narrative = (
                        f"{feat1} and {feat2} show {int_type} interaction "
                        f"(strength: {strength:.2f})."
                    )
                if approximate:
                    narrative = (
                        f"{narrative} (Approximation: correlation proxy, not a SHAP "
                        f"interaction value.)"
                    )

                interactions.append(InteractionEffect(
                    feature1=feat1,
                    feature2=feat2,
                    interaction_strength=strength,
                    narrative=str(narrative),
                    source=source,
                    approximate=approximate,
                ))

        logger.debug(f"Retrieved interactions for story {story_id} (source={source})")
        return interactions

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get interactions: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get interactions: {str(e)}")


def _interactions_from_correlations(
    data: pd.DataFrame,
    target_col: str,
    features: List[str],
) -> pd.DataFrame:
    """
    Compute interaction proxies from pairwise feature correlations
    and their joint effect on the target.
    """
    valid_features = [f for f in features if f in data.columns and f != target_col]
    if len(valid_features) < 2 or target_col not in data.columns:
        return pd.DataFrame()

    numeric_data = data[valid_features + [target_col]].select_dtypes(include=[np.number]).dropna()
    if len(numeric_data) < 10:
        return pd.DataFrame()

    rows = []
    for i in range(len(valid_features)):
        for j in range(i + 1, len(valid_features)):
            f1 = valid_features[i]
            f2 = valid_features[j]

            if f1 not in numeric_data.columns or f2 not in numeric_data.columns:
                continue

            # Compute the interaction proxy:
            # correlation between the product of features and the target
            product = numeric_data[f1] * numeric_data[f2]
            if product.std() == 0:
                continue

            corr_product_target = product.corr(numeric_data[target_col])
            corr_f1_target = numeric_data[f1].corr(numeric_data[target_col])
            corr_f2_target = numeric_data[f2].corr(numeric_data[target_col])

            # Interaction strength: how much the joint effect exceeds individual effects
            individual_max = max(abs(corr_f1_target), abs(corr_f2_target))
            strength = abs(corr_product_target) - individual_max
            strength = max(strength, 0.0)

            int_type = "amplifying" if corr_product_target > 0 else "dampening"
            interpretation = (
                f"{f1} and {f2} show {int_type} interaction. "
                f"Their joint effect on {target_col} is "
                f"{'stronger' if int_type == 'amplifying' else 'weaker'} "
                f"than individual effects alone."
            )

            rows.append({
                "feature_1": f1,
                "feature_2": f2,
                "interaction_strength": strength,
                "interaction_type": int_type,
                "interpretation": interpretation,
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values("interaction_strength", ascending=False).head(10).reset_index(drop=True)


@router.post("/compare", response_model=ComparisonResult)
async def compare_stories(request: CompareStoriesRequest) -> ComparisonResult:
    """
    Compare multiple models (StorySet).

    Analyzes differences in feature importance, performance,
    and provides recommendation for model selection.

    Parameters
    ----------
    request : CompareStoriesRequest
        List of story IDs to compare

    Returns
    -------
    ComparisonResult
        Comparative analysis and recommendation

    Examples
    --------
    ```json
    {
      "story_ids": [
        "story-123",
        "story-456",
        "story-789"
      ],
      "comparison_name": "Q4 Model Selection"
    }
    ```
    """
    try:
        # Validate all stories exist, and keep each one for this comparison
        # even if a story created meanwhile evicts it.
        with _stories_lock:
            compared = {sid: _stories.get(sid) for sid in request.story_ids}
        for sid in request.story_ids:
            if compared[sid] is None:
                raise HTTPException(status_code=404, detail=f"Story not found: {sid}")

        comparison_id = str(uuid.uuid4())

        # Collect importance and performance for each story
        story_importance = {}
        story_performance = {}

        # Attempt to use StorySet.from_stories() when all stories have real
        # ModelStory objects, giving richer cross-model comparison narratives.
        real_story_objects: Dict[str, Any] = {}

        for sid in request.story_ids:
            story_obj, story_data, is_real = _get_or_create_story(sid)
            config = story_data["config"]
            results = story_data.get("results", {})

            if is_real and story_obj is not None:
                real_story_objects[sid] = story_obj

            # Get importance
            if is_real and story_obj is not None:
                if story_obj._importance is None:
                    story_obj.analyze_importance()
                imp_df = story_obj._importance
            else:
                imp_df = _importance_from_results(results, config["target_col"])

            story_importance[sid] = imp_df

            # Get performance
            perf = _extract_performance(results)
            story_performance[sid] = perf

        # If all stories have real ModelStory objects, construct a StorySet
        # for richer cross-model comparison narratives.
        consensus_story = None
        stable_features_list = None
        importance_comparison_dict = None
        _story_set = None

        if len(real_story_objects) == len(request.story_ids) and real_story_objects:
            try:
                from py_story.story import StorySet
                first_config = compared[request.story_ids[0]]["config"]
                _story_set = StorySet.from_stories(
                    stories=real_story_objects,
                    target_col=first_config["target_col"],
                )
                logger.info(
                    f"Created StorySet from {len(real_story_objects)} ModelStory objects "
                    f"for comparison {comparison_id}"
                )

                # Generate consensus story
                try:
                    consensus_story = _story_set.generate_consensus_story()
                except Exception as e:
                    logger.warning(f"Consensus story generation failed: {e}")

                # Identify stable features
                try:
                    stable_df = _story_set.identify_stable_features()
                    if len(stable_df) > 0:
                        stable_features_list = stable_df.to_dict(orient="records")
                except Exception as e:
                    logger.warning(f"Stable features identification failed: {e}")

                # Compare importance across models
                try:
                    comp_df = _story_set.compare_importance(normalize=True)
                    if len(comp_df) > 0:
                        # Convert to JSON-safe dict with feature as key
                        importance_comparison_dict = {
                            "features": comp_df.index.tolist(),
                            "models": [
                                c for c in comp_df.columns
                                if c not in ("mean", "std", "rank")
                            ],
                            "mean": comp_df["mean"].to_dict(),
                            "std": comp_df["std"].to_dict(),
                            "data": {
                                col: comp_df[col].to_dict()
                                for col in comp_df.columns
                                if col not in ("mean", "std", "rank")
                            },
                        }
                except Exception as e:
                    logger.warning(f"Importance comparison failed: {e}")

            except (ImportError, Exception) as e:
                logger.debug(f"StorySet.from_stories() unavailable or failed: {e}")

        # Build rankings
        rankings = []
        for sid in request.story_ids:
            perf = story_performance[sid]
            reliability, reliability_source, reliability_approximate = (
                _compute_reliability_score(compared[sid].get("results", {}))
            )

            ranking_entry = {
                "story_id": sid,
                "reliability": reliability,
                "reliability_source": reliability_source,
                "reliability_approximate": reliability_approximate,
            }
            ranking_entry.update(perf)
            rankings.append(ranking_entry)

        # Rank by R-squared (descending) then RMSE (ascending)
        def _rank_score(entry):
            r2 = entry.get("rsq") or entry.get("r_squared") or entry.get("r2") or 0.0
            rmse = entry.get("rmse") or float("inf")
            return (-r2, rmse)

        rankings.sort(key=_rank_score)
        for i, entry in enumerate(rankings, 1):
            entry["rank"] = i

        winner = rankings[0]["story_id"] if rankings else None

        # Compute feature agreement across stories
        feature_agreement = _compute_feature_agreement(story_importance)

        # Build recommendation
        recommendation = _build_comparison_recommendation(
            rankings, feature_agreement, request.story_ids
        )

        logger.info(f"Created comparison {comparison_id} with {len(request.story_ids)} models")

        return ComparisonResult(
            comparison_id=comparison_id,
            story_ids=request.story_ids,
            winner=winner,
            rankings=rankings,
            feature_agreement=feature_agreement,
            recommendation=recommendation,
            consensus_story=consensus_story,
            stable_features=stable_features_list,
            importance_comparison=importance_comparison_dict,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to compare stories: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to compare stories: {str(e)}")


def _compute_feature_agreement(
    story_importance: Dict[str, pd.DataFrame],
) -> Dict[str, float]:
    """
    Compute feature importance agreement across stories.

    Returns a dict mapping feature name to agreement score (0-1).
    Agreement = fraction of stories where the feature appears in the top features.
    """
    if not story_importance:
        return {}

    n_stories = len(story_importance)

    # Collect all features and their appearances
    feature_counts: Dict[str, int] = {}
    for sid, imp_df in story_importance.items():
        top_features = imp_df.head(10)["feature"].tolist() if len(imp_df) > 0 else []
        for f in top_features:
            feature_counts[f] = feature_counts.get(f, 0) + 1

    # Agreement = count / n_stories
    return {
        feature: round(count / n_stories, 2)
        for feature, count in sorted(
            feature_counts.items(), key=lambda x: -x[1]
        )
    }


def _build_comparison_recommendation(
    rankings: List[Dict[str, Any]],
    feature_agreement: Dict[str, float],
    story_ids: List[str],
) -> str:
    """Build a plain-language recommendation from comparison results."""
    if not rankings:
        return "No models to compare."

    best = rankings[0]
    best_id = best["story_id"][:8]

    parts = [f"Model {best_id}... is recommended based on highest overall score."]

    r2 = best.get("rsq") or best.get("r_squared") or best.get("r2")
    rmse = best.get("rmse")
    reliability = best.get("reliability", 0)

    metrics = []
    if r2 is not None:
        metrics.append(f"R-squared={r2:.2f}")
    if rmse is not None:
        metrics.append(f"RMSE={rmse:.2f}")
    if reliability:
        metrics.append(f"reliability={reliability:.2f}")

    if metrics:
        parts.append(f" It achieves {', '.join(metrics)}.")

    # Feature agreement summary
    high_agreement = [f for f, score in feature_agreement.items() if score >= 0.8]
    if high_agreement:
        parts.append(
            f" All models strongly agree on the importance of: "
            f"{', '.join(high_agreement[:3])}."
        )

    return " ".join(parts)


@router.get("/list")
async def list_stories() -> List[Dict[str, Any]]:
    """
    List all model stories.

    Returns
    -------
    list
        List of story metadata
    """
    try:
        story_list = []
        with _stories_lock:
            stored = list(_stories.items())
        for story_id, story_data in stored:
            story_list.append({
                "story_id": story_id,
                "name": story_data.get("name"),
                "status": story_data["status"],
                "workflow_id": story_data["config"]["workflow_id"],
                "target": story_data["config"]["target_col"],
                "model_id": story_data["config"].get("model_id"),
                "group": story_data["config"].get("group"),
                "created_at": story_data["created_at"],
            })

        return story_list

    except Exception as e:
        logger.error(f"Failed to list stories: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list stories: {str(e)}")


@router.delete("/delete/{story_id}")
async def delete_story(story_id: str) -> dict:
    """
    Delete a model story.

    Parameters
    ----------
    story_id : str
        Story identifier to delete

    Returns
    -------
    dict
        Deletion confirmation
    """
    validate_safe_id(story_id, "story_id")
    try:
        with _stories_lock:
            removed = _stories.pop(story_id, None)
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Story not found: {story_id}")

        logger.info(f"Deleted story {story_id}")
        return {"status": "deleted", "story_id": story_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete story: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete story: {str(e)}")


@router.get("/{story_id}/export/{format}")
async def export_story(story_id: str, format: str) -> dict:
    """
    Export story to various formats.

    Parameters
    ----------
    story_id : str
        Story identifier
    format : str
        Export format: html, pdf, pptx, json

    Returns
    -------
    dict
        Export file path or data

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/export/html
    """
    validate_safe_id(story_id, "story_id")
    try:
        if story_id not in _stories:
            raise HTTPException(status_code=404, detail=f"Story not found: {story_id}")

        valid_formats = ["html", "pdf", "pptx", "json"]
        if format not in valid_formats:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid format '{format}'. Valid options: {valid_formats}"
            )

        story_obj, story_data, is_real = _get_or_create_story(story_id)

        # Create exports directory
        exports_dir = settings.RESULTS_DIR / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)

        # Sanitize story_id for filename (already UUID, but be safe)
        safe_filename = f"{story_id}.{format}"
        output_path = str(exports_dir / safe_filename)
        validate_path_within_directory(exports_dir / safe_filename, settings.RESULTS_DIR)

        if is_real and story_obj is not None:
            # Use real ModelStory export
            try:
                actual_path = story_obj.export_report(
                    output_path=output_path,
                    title=story_data.get("name"),
                )
                logger.info(f"Exported story {story_id} to {format} via ModelStory")
                return {
                    "story_id": story_id,
                    "format": format,
                    "path": actual_path,
                    "status": "exported",
                }
            except Exception as e:
                logger.warning(f"ModelStory export failed, using JSON fallback: {e}")

        # Fallback: export as JSON with analysis data
        if format == "json":
            config = story_data["config"]
            results = story_data.get("results", {})
            importance_df = _importance_from_results(results, config["target_col"])

            export_data = {
                "story_id": story_id,
                "name": story_data.get("name"),
                "config": config,
                "created_at": story_data.get("created_at"),
                "performance": _extract_performance(results),
                "feature_importance": importance_df.to_dict(orient="records") if len(importance_df) > 0 else [],
            }

            with open(output_path, "w") as f:
                json.dump(export_data, f, indent=2, default=str)

            logger.info(f"Exported story {story_id} to JSON")
            return {
                "story_id": story_id,
                "format": format,
                "path": output_path,
                "status": "exported",
            }
        else:
            # For non-JSON formats without ModelStory, return informative error
            raise HTTPException(
                status_code=501,
                detail=(
                    f"Export to {format} requires a fitted model (pickle). "
                    "Only JSON export is available for results-based stories."
                )
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to export story: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to export story: {str(e)}")


@router.get("/{story_id}/mechanism")
async def get_model_mechanism(story_id: str) -> dict:
    """
    Get model mechanism explanation (HOW THE MODEL WORKS).

    Returns a detailed explanation of how the model makes predictions,
    generated by the ModelNarrator based on the model type and configuration.

    Parameters
    ----------
    story_id : str
        Story identifier

    Returns
    -------
    dict
        Model mechanism narrative and metadata

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/mechanism
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        results = story_data.get("results", {})

        model_type_str = _get_model_type(results)
        mechanism = None
        fit_model_type = None

        if is_real and story_obj is not None:
            try:
                from py_story.narrative.model_narrator import ModelNarrator
                model_narrator = ModelNarrator(target_col=config["target_col"])

                # Extract model_type and model_args from fit
                fit_model_args = {}
                try:
                    if hasattr(story_obj.fit, 'spec'):
                        fit_model_type = getattr(story_obj.fit.spec, 'model_type', None)
                        if hasattr(story_obj.fit.spec, 'args'):
                            fit_model_args = dict(story_obj.fit.spec.args) if story_obj.fit.spec.args else {}
                    elif hasattr(story_obj.fit, 'model_fit') and hasattr(story_obj.fit.model_fit, 'spec'):
                        fit_model_type = getattr(story_obj.fit.model_fit.spec, 'model_type', None)
                        if hasattr(story_obj.fit.model_fit.spec, 'args'):
                            fit_model_args = dict(story_obj.fit.model_fit.spec.args) if story_obj.fit.model_fit.spec.args else {}
                except Exception:
                    pass

                if fit_model_type:
                    # Get relationship summary for suitability assessment
                    relationship_summary = None
                    try:
                        from py_story.analysis.relationships import RelationshipAnalyzer
                        if story_obj._importance is not None:
                            top_feats = story_obj._importance.head(5)['feature'].tolist()
                            ra = RelationshipAnalyzer(story_obj.fit, story_obj.data, config["target_col"])
                            relationship_summary = ra.get_relationship_summary(features=top_feats)
                    except Exception:
                        pass

                    mechanism = model_narrator.narrate_model_mechanism(
                        model_type=fit_model_type,
                        model_args=fit_model_args,
                        relationship_summary=relationship_summary,
                    )
            except ImportError:
                pass
            except Exception as e:
                logger.warning(f"Model mechanism generation failed: {e}")

        if mechanism is None:
            mechanism = (
                f"{_model_phrase(model_type_str)} predicts {config['target_col']}. "
                f"Detailed mechanism explanation requires a fitted model object."
            )

        return {
            "story_id": story_id,
            "model_type": fit_model_type or model_type_str,
            "mechanism": mechanism,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get model mechanism: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get mechanism: {str(e)}")


@router.get("/{story_id}/feature-stories", response_model=List[FeatureStoryResponse])
async def get_feature_stories(
    story_id: str,
    max_features: int = 10,
) -> List[FeatureStoryResponse]:
    """
    Get rich per-feature narratives.

    Returns multi-sentence narratives for each feature generated by the
    FeatureNarrator, covering importance, causal evidence, relationship
    shape, and actionability.

    Parameters
    ----------
    story_id : str
        Story identifier
    max_features : int
        Maximum number of feature stories to return (default: 10)

    Returns
    -------
    list of FeatureStoryResponse
        Per-feature narratives

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/feature-stories?max_features=5
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        target_col = config["target_col"]

        if is_real and story_obj is not None:
            # Full ModelStory path: call generate_feature_stories()
            try:
                stories_dict = story_obj.generate_feature_stories(
                    max_features=max_features,
                )
                return [
                    FeatureStoryResponse(feature=feat, narrative=narrative)
                    for feat, narrative in stories_dict.items()
                ]
            except Exception as e:
                logger.warning(f"generate_feature_stories() failed, using fallback: {e}")
                # Fall through to fallback path

        # Fallback: build simple narratives from stored importance data
        results = story_data.get("results", {})
        importance_df = _importance_from_results(results, target_col)

        if len(importance_df) == 0:
            return []

        importance_df = importance_df.head(max_features)
        total_importance = importance_df["importance"].sum()

        response = []
        for _, row in importance_df.iterrows():
            feature = str(row["feature"])
            imp_val = float(row["importance"])
            pct = round(imp_val / total_importance * 100, 1) if total_importance > 0 else 0.0
            category = str(row["importance_category"])

            if category == "critical":
                narrative = (
                    f"{feature} is the most influential predictor of {target_col}, "
                    f"accounting for approximately {pct}% of the model's predictive power. "
                    f"Changes in {feature} are strongly associated with changes in {target_col}."
                )
            elif category == "moderate":
                narrative = (
                    f"{feature} has a moderate influence on {target_col}, "
                    f"contributing roughly {pct}% of the model's predictive power. "
                    f"It plays a supporting role alongside the primary drivers."
                )
            else:
                narrative = (
                    f"{feature} has a minor influence on {target_col} ({pct}% contribution). "
                    f"While included in the model, its effect is relatively small "
                    f"compared to the top drivers."
                )

            response.append(FeatureStoryResponse(feature=feature, narrative=narrative))

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get feature stories: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get feature stories: {str(e)}")


@router.get("/{story_id}/causal-classification", response_model=List[CausalClassificationResponse])
async def get_causal_classification(story_id: str) -> List[CausalClassificationResponse]:
    """
    Get causal vs predictive classification for each feature.

    Classifies features based on available causal evidence (domain knowledge,
    temporal precedence, PCMCI, VARLiNGAM) vs purely predictive association.

    Parameters
    ----------
    story_id : str
        Story identifier

    Returns
    -------
    list of CausalClassificationResponse
        Per-feature causal classification

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/causal-classification
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        target_col = config["target_col"]

        if is_real and story_obj is not None:
            # Full ModelStory path: call distinguish_causal_predictive()
            try:
                causal_df = story_obj.distinguish_causal_predictive()

                response = []
                for _, row in causal_df.iterrows():
                    evidence = str(row.get("causal_evidence", "none"))
                    source = row.get("causal_source")
                    source_str = str(source) if pd.notna(source) and source != "none" else None

                    classification = (
                        "causal" if evidence in ("strong", "moderate") else "predictive"
                    )

                    response.append(CausalClassificationResponse(
                        feature=str(row["feature"]),
                        causal_evidence=evidence,
                        causal_source=source_str,
                        classification=classification,
                    ))

                return response
            except Exception as e:
                logger.warning(f"distinguish_causal_predictive() failed, using fallback: {e}")
                # Fall through to fallback path

        # Fallback: all features are classified as "predictive" with no causal evidence
        results = story_data.get("results", {})
        importance_df = _importance_from_results(results, target_col)

        response = []
        for _, row in importance_df.iterrows():
            response.append(CausalClassificationResponse(
                feature=str(row["feature"]),
                causal_evidence="none",
                causal_source=None,
                classification="predictive",
            ))

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get causal classification: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get causal classification: {str(e)}",
        )


@router.get("/{story_id}/key-ranges", response_model=List[KeyRangeResponse])
async def get_key_ranges(
    story_id: str,
    features: Optional[str] = None,
) -> List[KeyRangeResponse]:
    """
    Get operational ranges where features have strongest/weakest impact.

    Uses PDP gradient analysis to identify the feature value ranges where
    the model is most and least sensitive to changes.

    Parameters
    ----------
    story_id : str
        Story identifier
    features : str, optional
        Comma-separated feature names to analyze (default: top features)

    Returns
    -------
    list of KeyRangeResponse
        Per-feature operational ranges

    Examples
    --------
    GET /story/550e8400-e29b-41d4-a716-446655440000/key-ranges?features=temperature,promotion
    """
    validate_safe_id(story_id, "story_id")
    try:
        story_obj, story_data, is_real = _get_or_create_story(story_id)
        config = story_data["config"]
        target_col = config["target_col"]

        # Parse comma-separated features
        feature_list = None
        if features is not None:
            feature_list = [f.strip() for f in features.split(",") if f.strip()]
            if not feature_list:
                feature_list = None

        if is_real and story_obj is not None:
            # Full ModelStory path: use RelationshipAnalyzer.get_key_ranges()
            try:
                from py_story.analysis.relationships import RelationshipAnalyzer

                ra = RelationshipAnalyzer(
                    story_obj.fit, story_obj.data, target_col
                )
                ranges_dict = ra.get_key_ranges(features=feature_list)

                response = []
                for feat, range_info in ranges_dict.items():
                    strongest = range_info.get("strongest_range")
                    weakest = range_info.get("weakest_range")
                    effect = range_info.get("strongest_effect", 0.0)

                    response.append(KeyRangeResponse(
                        feature=feat,
                        strongest_range={
                            "start": strongest[0],
                            "end": strongest[1],
                            "effect": effect,
                        } if strongest else None,
                        weakest_range={
                            "start": weakest[0],
                            "end": weakest[1],
                        } if weakest else None,
                    ))

                return response
            except ImportError:
                logger.warning("py_story not available for key ranges")
            except Exception as e:
                logger.warning(f"get_key_ranges() failed, using fallback: {e}")

        # Fallback: compute ranges from raw data binning
        data = story_data.get("data")
        if data is None:
            return []

        # Determine features
        if feature_list is None:
            results = story_data.get("results", {})
            importance_df = _importance_from_results(results, target_col)
            feature_list = importance_df.head(5)["feature"].tolist()

        response = []
        for feat in feature_list:
            if feat not in data.columns or target_col not in data.columns:
                continue
            if not pd.api.types.is_numeric_dtype(data[feat]):
                continue

            col = data[feat].dropna()
            if len(col) < 10:
                continue

            # Compute binned target averages
            try:
                n_bins = min(10, col.nunique())
                if n_bins < 3:
                    continue

                bins = pd.qcut(col, q=n_bins, duplicates="drop")
                grouped = data.loc[col.index].groupby(bins, observed=True)[target_col].mean()

                if len(grouped) < 3:
                    continue

                # Compute absolute gradient between bins
                bin_mids = [interval.mid for interval in grouped.index]
                effects = grouped.values

                gradients = []
                for i in range(len(effects) - 1):
                    dx = bin_mids[i + 1] - bin_mids[i]
                    dy = effects[i + 1] - effects[i]
                    gradients.append(abs(dy / (dx + 1e-10)))

                if not gradients:
                    continue

                strongest_idx = int(np.argmax(gradients))
                weakest_idx = int(np.argmin(gradients))

                strongest_effect = abs(effects[strongest_idx + 1] - effects[strongest_idx])

                response.append(KeyRangeResponse(
                    feature=feat,
                    strongest_range={
                        "start": float(bin_mids[strongest_idx]),
                        "end": float(bin_mids[strongest_idx + 1]),
                        "effect": float(strongest_effect),
                    },
                    weakest_range={
                        "start": float(bin_mids[weakest_idx]),
                        "end": float(bin_mids[weakest_idx + 1]),
                    },
                ))
            except Exception:
                continue

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get key ranges: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get key ranges: {str(e)}",
        )
