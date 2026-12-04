"""Per-model diagnostics on a stored fit: influence, curves and tree rules.

Every endpoint loads the joblib-persisted ``{job_id}_fitted.pkl`` (the same
store the What-If routes use), selects one ``WorkflowFit`` and calls the real
library function. Nothing is refit or approximated.

A group of a nested run has its own fit. A group of a pooled fit (one model
fitted on every group: a global fit, or a standard fit on panel data) has
none, so its diagnostics are that pooled fit's rows for the group. Responses
flag this with ``pooled`` and ``pooled_scope`` (``'group'`` when the rows are
the group's own, ``'all_groups'`` when the fit does not record which group
each row belongs to).

- ``POST /capabilities``: which diagnostics apply to the selected fit.
- ``POST /influence``: leverage / Cook's distance / studentized residuals and
  :func:`py_parsnip.influence_outliers` flags (linear_reg / glm).
- ``POST /curves``: :mod:`py_yardstick.curves` (REC, RROC, half-normal, gain,
  lift, residual ECDF, trend score; PR curve and AUPRC for binary outcomes).
- ``POST /rules``: :func:`py_interpret.extract_rules` and
  :func:`py_interpret.active_predictors` for tree models and ``rule_fit``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.validation import validate_path_within_directory
from config import settings
from api.routes.whatif import (
    _get_outcome_column,
    _get_training_data,
    _load_fitted_workflows,
    _pooled_group_column,
    _select_workflow,
    _split_composite_key,
)

router = APIRouter()
logger = logging.getLogger(__name__)

# Model types extract_rules supports (see py_interpret.rules).
RULE_MODEL_TYPES = {
    "decision_tree",
    "rand_forest",
    "extra_trees",
    "bag_tree",
    "boost_tree",
    "rule_fit",
    "cubist_rules",
    "C5_rules",
}
SINGLE_TREE_TYPES = {"decision_tree", "rule_fit"}
INFLUENCE_COLUMNS = ("leverage", "cooks_d", "student_resid")
REGRESSION_CURVES = ("rec", "rroc", "halfnormal", "gain", "lift", "ecdf", "trend")
BINARY_CURVES = ("pr", "gain", "lift")
MAX_POINTS = 2000
#: Rows the curve builders see; RROC is quadratic, so the input is capped too.
MAX_INPUT_ROWS = 5000


class DiagnosticsBase(BaseModel):
    workflow_id: str = Field(..., description="Job id whose fitted workflows are stored")
    model_id: Optional[str] = Field(None, description="Workflow id; first fit when omitted")
    group_val: Optional[str] = Field(
        None, description="Group of a nested fit, or a group of a pooled fit"
    )


class InfluenceRequest(DiagnosticsBase):
    cooks_threshold: Optional[Union[float, str]] = Field("4/n")
    resid_threshold: Optional[float] = Field(3.0)
    leverage_threshold: Optional[Union[float, str]] = Field(None)


class CurvesRequest(DiagnosticsBase):
    split: str = Field("test", description="'train', 'test' or 'all'")
    rec_error: str = Field("absolute", description="'absolute' or 'squared' for REC")
    n_sim: int = Field(99, ge=19, le=999, description="Half-normal envelope simulations")
    seed: Optional[int] = Field(42)


class RulesRequest(DiagnosticsBase):
    tree: int = Field(0, description="Ensemble member index (ignored for single trees)")
    max_rules: int = Field(200, ge=1, le=5000)


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _records(frame: pd.DataFrame, limit: int = MAX_POINTS) -> List[Dict[str, Any]]:
    """JSON-safe records; long frames are thinned evenly (endpoints kept)."""
    if len(frame) > limit:
        idx = np.unique(np.linspace(0, len(frame) - 1, limit).round().astype(int))
        frame = frame.iloc[idx]
    rows = []
    for record in frame.to_dict(orient="records"):
        clean = {}
        for key, value in record.items():
            if isinstance(value, (bool, np.bool_)):
                clean[str(key)] = bool(value)
            elif isinstance(value, (int, float, np.integer, np.floating)):
                clean[str(key)] = _finite(value)
            elif value is None or (isinstance(value, float) and value != value):
                clean[str(key)] = None
            else:
                clean[str(key)] = str(value)
        rows.append(clean)
    return rows


def _attrs(frame: pd.DataFrame) -> Dict[str, Any]:
    out = {}
    for key, value in (getattr(frame, "attrs", None) or {}).items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            out[str(key)] = _finite(value)
        elif isinstance(value, (str, bool)):
            out[str(key)] = value
    return out


def _model_info(wf_fit: Any) -> Dict[str, Optional[str]]:
    fit = getattr(wf_fit, "fit", wf_fit)
    spec = getattr(fit, "spec", None)
    return {
        "model_type": getattr(spec, "model_type", None),
        "engine": getattr(spec, "engine", None),
        "mode": getattr(spec, "mode", None),
    }


def _outputs(wf_fit: Any) -> pd.DataFrame:
    try:
        outputs = wf_fit.extract_outputs()[0]
    except Exception as exc:  # noqa: BLE001 - surfaced to the client
        raise HTTPException(status_code=422, detail=f"extract_outputs() failed: {exc}") from exc
    if not isinstance(outputs, pd.DataFrame) or outputs.empty:
        raise HTTPException(status_code=422, detail="The fit has no observation-level outputs.")
    return outputs


def _has_test_rows(outputs: pd.DataFrame) -> bool:
    return "split" in outputs.columns and bool((outputs["split"] == "test").any())


def _outputs_with_test_rows(job_id: str, wf_id: str, wf_fit: Any) -> tuple:
    """(outputs, test frame): the fit's outputs, with the run's test rows when it lacks them.

    A tuned model is refitted on the training rows and stored before it is
    scored, so its ``extract_outputs()`` holds training rows only although the
    run saved test rows. Those rows are scored here with the library's own
    ``evaluate()`` on a copy of the fit; the stored fit is not changed. A
    group's own fit of a nested run is left as stored, and when the test rows
    cannot be scored the training rows are returned alone. The test frame is
    the one the added rows were scored from (None when no rows were added), so
    a pooled fit's test rows can still be told apart by group.
    """
    outputs = _outputs(wf_fit)
    if _has_test_rows(outputs) or _split_composite_key(wf_id)[1] is not None:
        return outputs, None
    if not hasattr(wf_fit, "evaluate"):
        return outputs, None
    test_path = settings.RESULTS_DIR / f"{job_id}_testdata.parquet"
    try:
        validate_path_within_directory(test_path, settings.RESULTS_DIR)
        if not test_path.exists():
            return outputs, None
        test_data = pd.read_parquet(test_path)
        if test_data.empty:
            return outputs, None
        scored = wf_fit.evaluate(test_data, inplace=False).extract_outputs()[0]
    except Exception as exc:  # noqa: BLE001 - the training rows are still valid
        logger.warning("Could not score the saved test rows of %s/%s: %s", job_id, wf_id, exc)
        return outputs, None
    if isinstance(scored, pd.DataFrame) and _has_test_rows(scored):
        return scored, test_data
    return outputs, None


def _resolve(request: DiagnosticsBase):
    fitted = _load_fitted_workflows(request.workflow_id)
    return _select_workflow(fitted, request.model_id, request.group_val)


_UNGROUPED_LABELS = {"", "-", "global", "nan", "none"}


def _row_groups(
    wf_fit: Any,
    outputs: pd.DataFrame,
    group_val: str,
    test_data: Optional[pd.DataFrame] = None,
) -> Optional[pd.Series]:
    """Group of each ``outputs`` row of a pooled fit, or None when not recorded.

    A global fit labels its rows itself. A standard fit on panel data labels
    them all "global", so its train rows take their group from the training
    frame, but only when that frame lines up with the rows one to one (same
    length, same outcome values). Test rows scored from the run's saved test
    frame take their group from that frame under the same check.
    """
    if "group" in outputs.columns:
        own = outputs["group"].astype(str)
        if (own == str(group_val)).any():
            return own
        if not own.str.strip().str.lower().isin(_UNGROUPED_LABELS).all():
            return None

    training = _get_training_data(wf_fit)
    group_col = _pooled_group_column(wf_fit, training, group_val)
    if group_col is None or "split" not in outputs.columns or "actuals" not in outputs.columns:
        return None
    train = outputs[outputs["split"] == "train"]
    rest = outputs[outputs["split"] != "train"]
    if len(train) != len(training):
        return None
    outcome = _get_outcome_column(wf_fit)
    if outcome not in training.columns:
        return None

    def _lines_up(frame: pd.DataFrame, rows: pd.DataFrame) -> bool:
        recorded = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
        scored = pd.to_numeric(rows["actuals"], errors="coerce").to_numpy(dtype=float)
        return bool(np.allclose(recorded, scored, equal_nan=True))

    if not _lines_up(training, train):
        return None
    labels = pd.Series(index=outputs.index, dtype=object)
    labels.loc[train.index] = training[group_col].astype(str).to_numpy()
    if len(rest):
        if (
            test_data is None
            or not (rest["split"] == "test").all()
            or group_col not in test_data.columns
            or outcome not in test_data.columns
            or len(rest) != len(test_data)
            or not _lines_up(test_data, rest)
        ):
            return None
        labels.loc[rest.index] = test_data[group_col].astype(str).to_numpy()
    return labels


def _scoped_outputs(
    wf_id: str,
    wf_fit: Any,
    outputs: pd.DataFrame,
    group_val: Optional[str],
    test_data: Optional[pd.DataFrame] = None,
) -> tuple:
    """Rows of ``outputs`` for the requested group: (rows, pooled, pooled_scope).

    A fit selected under its own "{wf_id}__{group}" key already holds only that
    group's rows. A pooled fit is narrowed to the group when its rows can be
    told apart, and returned whole (``'all_groups'``) when they cannot.
    """
    if not group_val or _split_composite_key(wf_id)[1] is not None:
        return outputs, False, None
    labels = _row_groups(wf_fit, outputs, group_val, test_data)
    if labels is None:
        return outputs, True, "all_groups"
    return outputs[labels == str(group_val)], True, "group"


def _n_trees(wf_fit: Any, model_type: Optional[str]) -> int:
    if model_type in SINGLE_TREE_TYPES:
        return 1
    fit = getattr(wf_fit, "fit", wf_fit)
    model = (getattr(fit, "fit_data", None) or {}).get("model")
    for attr in ("estimators_",):
        members = getattr(model, attr, None)
        if members is not None:
            return int(len(members))
    if hasattr(model, "get_booster"):
        try:
            return int(len(model.get_booster().get_dump()))
        except Exception:  # noqa: BLE001
            pass
    if hasattr(model, "booster_"):
        try:
            return int(model.booster_.num_trees())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(model, "tree_count_"):
        return int(model.tree_count_)
    return 1


def _is_binary(truth: np.ndarray, estimate: np.ndarray) -> bool:
    values = set(np.unique(truth[np.isfinite(truth)]).tolist())
    return (
        bool(values)
        and values <= {0.0, 1.0}
        and len(values) == 2
        and float(np.nanmin(estimate)) >= 0.0
        and float(np.nanmax(estimate)) <= 1.0
    )


@router.post("/capabilities")
def diagnostics_capabilities(request: DiagnosticsBase) -> Dict[str, Any]:
    """Report which diagnostics tabs apply to the selected fit."""
    wf_id, wf_fit = _resolve(request)
    info = _model_info(wf_fit)
    with_test, test_data = _outputs_with_test_rows(request.workflow_id, wf_id, wf_fit)
    outputs, pooled, pooled_scope = _scoped_outputs(
        wf_id, wf_fit, with_test, request.group_val, test_data
    )
    supports_rules = info["model_type"] in RULE_MODEL_TYPES
    return {
        "model_id": wf_id,
        "pooled": pooled,
        "pooled_scope": pooled_scope,
        **info,
        "has_influence": all(col in outputs.columns for col in INFLUENCE_COLUMNS),
        "supports_rules": supports_rules,
        "n_trees": _n_trees(wf_fit, info["model_type"]) if supports_rules else 0,
        "splits": sorted(
            str(s) for s in outputs.get("split", pd.Series(dtype=str)).dropna().unique()
        ),
    }


@router.post("/influence")
def diagnostics_influence(request: InfluenceRequest) -> Dict[str, Any]:
    """Leverage, Cook's distance and studentized residuals with outlier flags."""
    from py_parsnip import influence_outliers

    wf_id, wf_fit = _resolve(request)
    outputs = _outputs(wf_fit).reset_index(drop=True)
    if not all(col in outputs.columns for col in INFLUENCE_COLUMNS):
        raise HTTPException(
            status_code=400,
            detail=(
                "Influence diagnostics are only reported by linear_reg and glm fits "
                f"(this fit is {_model_info(wf_fit)['model_type']})."
            ),
        )
    try:
        flagged = influence_outliers(
            outputs,
            cooks_threshold=request.cooks_threshold,
            resid_threshold=request.resid_threshold,
            leverage_threshold=request.leverage_threshold,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Flags use the fitted model's own thresholds; a group of a pooled fit then
    # keeps its rows of that model.
    scoped, pooled, pooled_scope = _scoped_outputs(wf_id, wf_fit, outputs, request.group_val)
    flagged = flagged[flagged.index.isin(scoped.index)]
    train = scoped[scoped["split"] == "train"] if "split" in scoped.columns else scoped
    keep = [
        c
        for c in ("actuals", "fitted", "residuals", "group", *INFLUENCE_COLUMNS)
        if c in train.columns
    ]
    points = train[keep].copy()
    points.insert(0, "row", np.arange(len(points)))
    flagged_rows = set(flagged.index.tolist())
    points["flagged"] = [idx in flagged_rows for idx in train.index]
    flag_cols = [c for c in ("flag_cooks", "flag_resid", "flag_leverage") if c in flagged.columns]
    table = flagged[keep + flag_cols].copy()
    position = {idx: pos for pos, idx in enumerate(train.index)}
    table.insert(0, "row", [position[i] for i in flagged.index])
    table = table.sort_values("cooks_d", ascending=False)
    return {
        "model_id": wf_id,
        "pooled": pooled,
        "pooled_scope": pooled_scope,
        "n": int(len(train)),
        "n_flagged": int(len(flagged)),
        "thresholds": {
            "cooks": request.cooks_threshold,
            "resid": request.resid_threshold,
            "leverage": request.leverage_threshold,
        },
        "points": _records(points),
        "flagged": _records(table, limit=500),
    }


@router.post("/curves")
def diagnostics_curves(request: CurvesRequest) -> Dict[str, Any]:
    """Auditor-style evaluation curves from py_yardstick.curves."""
    from py_yardstick import curves

    if request.split not in ("train", "test", "all"):
        raise HTTPException(status_code=400, detail="split must be 'train', 'test' or 'all'")
    wf_id, wf_fit = _resolve(request)
    with_test, test_data = _outputs_with_test_rows(request.workflow_id, wf_id, wf_fit)
    outputs, pooled, pooled_scope = _scoped_outputs(
        wf_id, wf_fit, with_test, request.group_val, test_data
    )
    if request.split != "all" and "split" in outputs.columns:
        outputs = outputs[outputs["split"] == request.split]
    frame = outputs[["actuals", "fitted"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"Not enough '{request.split}' rows with actuals and fitted values.",
        )
    n_total = int(len(frame))
    if n_total > MAX_INPUT_ROWS:
        frame = frame.sample(n=MAX_INPUT_ROWS, random_state=0).sort_index()
    truth = frame["actuals"].to_numpy(dtype=float)
    estimate = frame["fitted"].to_numpy(dtype=float)
    residuals = truth - estimate
    binary = _is_binary(truth, estimate)

    result: Dict[str, Any] = {
        "model_id": wf_id,
        "pooled": pooled,
        "pooled_scope": pooled_scope,
        "split": request.split,
        "n": n_total,
        "n_used": int(len(frame)),
        "mode": "binary" if binary else "regression",
        "curves": {},
        "errors": {},
    }

    def _add(name: str, build) -> None:
        try:
            out = build()
            result["curves"][name] = {"points": _records(out), "attrs": _attrs(out)}
        except Exception as exc:  # noqa: BLE001 - reported per curve, never hidden
            result["errors"][name] = str(exc) or type(exc).__name__

    if binary:
        labels = truth.astype(int)
        _add("pr", lambda: curves.pr_curve(labels, estimate))
        try:
            auprc = curves.auprc(labels, estimate)
            result["auprc"] = _finite(auprc["value"].iloc[0])
        except Exception as exc:  # noqa: BLE001
            result["errors"]["auprc"] = str(exc)
        _add("gain", lambda: curves.gain_curve(labels, estimate))
        _add("lift", lambda: curves.lift_curve(labels, estimate))
    else:
        _add("rec", lambda: curves.rec_curve(truth, estimate, error=request.rec_error))
        _add("rroc", lambda: curves.rroc_curve(truth, estimate))
        _add(
            "halfnormal",
            lambda: curves.halfnormal(residuals, n_sim=request.n_sim, seed=request.seed),
        )
        _add("gain", lambda: curves.gain_curve(truth, estimate))
        _add("lift", lambda: curves.lift_curve(truth, estimate))
        _add("ecdf", lambda: curves.ecdf_residuals(residuals))
        try:
            trend = curves.trend_score(residuals, estimate=estimate)
            result["trend_score"] = _records(trend)
        except Exception as exc:  # noqa: BLE001
            result["errors"]["trend"] = str(exc)
    return result


@router.post("/rules")
def diagnostics_rules(request: RulesRequest) -> Dict[str, Any]:
    """Readable leaf rules and the predictors a tree model actually splits on."""
    from py_interpret import active_predictors, extract_rules

    wf_id, wf_fit = _resolve(request)
    info = _model_info(wf_fit)
    if info["model_type"] not in RULE_MODEL_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Rule extraction applies to decision_tree, rand_forest, extra_trees, "
                f"bag_tree, boost_tree and rule_fit fits (this fit is {info['model_type']})."
            ),
        )
    tree = 0 if info["model_type"] in SINGLE_TREE_TYPES else request.tree
    try:
        rules = extract_rules(wf_fit, tree=tree)
        active_tree = active_predictors(wf_fit, tree=tree)
        active_all = active_predictors(wf_fit)
    except (ValueError, IndexError, TypeError, NotImplementedError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sort_col = "support" if "support" in rules.columns else None
    ordered = rules.sort_values(sort_col, ascending=False) if sort_col else rules
    if "value" in ordered.columns:
        ordered = ordered.assign(
            value=[
                v if not isinstance(v, (list, tuple, np.ndarray)) else str(list(v))
                for v in ordered["value"]
            ]
        )
    return {
        "model_id": wf_id,
        # The rules of a pooled fit are the same for every group.
        "pooled": bool(request.group_val) and _split_composite_key(wf_id)[1] is None,
        **info,
        "tree": tree,
        "n_trees": _n_trees(wf_fit, info["model_type"]),
        "n_rules": int(len(rules)),
        "rules": _records(ordered.head(request.max_rules), limit=request.max_rules),
        "active_predictors_tree": list(active_tree),
        "active_predictors": list(active_all),
    }
