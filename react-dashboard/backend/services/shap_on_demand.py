"""SHAP values computed after a run, from the fit and test rows it saved.

Two entry points. ``compute_model_shap`` explains one model of a finished run
on request ("Compute SHAP for this model") with the step the run itself uses,
and saves the rows into the run's result file. ``nested_group_rows`` is the
older, unsaved path for a group of a nested fit:

A nested run explains only its first ``NESTED_SHAP_MAX_GROUPS`` groups per
workflow while it runs, to keep runs with many series fast. Any other group
is explained here from the run's persisted fitted workflow
("<wflow_id>__<group>") and test data, with the same sample the executor
draws: the first 50 of that group's rows within a 100-row seed-42 sample of
the test set. Results are cached per job, model and group.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import settings
from api.validation import validate_path_within_directory
from services import shap_availability
from services.shap_availability import (
    failure_for_model,
    is_ungrouped_shap_row,
    run_groups,
    select_group_rows,
)

logger = logging.getLogger(__name__)

# Same sample sizes as services/executor/result_serialize.py.
_RUN_SAMPLE = 100
_GROUP_SAMPLE = 50
_GROUP_BACKGROUND = 30

_cache: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
_cache_lock = threading.Lock()


class OnDemandShapError(RuntimeError):
    """The group's SHAP values cannot be computed; the message says why."""


def is_nested_run(model_rows: List[Dict[str, Any]]) -> bool:
    """True when the model's stored SHAP rows are per-group rows of a nested fit."""
    return any(not is_ungrouped_shap_row(r) for r in model_rows)


def _load_fitted(job_id: str) -> Optional[dict]:
    import joblib

    path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    return joblib.load(path) if path.exists() else None


def _load_test_data(job_id: str) -> Optional[pd.DataFrame]:
    path = settings.RESULTS_DIR / f"{job_id}_testdata.parquet"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    return pd.read_parquet(path) if path.exists() else None


def _group_column(results: Dict[str, Any], test: pd.DataFrame, group: str) -> Optional[str]:
    metadata = results.get("metadata") or {}
    column = metadata.get("group_column") if isinstance(metadata, dict) else None
    if column and column in test.columns:
        return str(column)
    # Runs saved before the column was recorded: the one test column that
    # holds this group as a value.
    matches = [
        c
        for c in test.columns
        if test[c].dtype == object or str(test[c].dtype) in ("category", "string")
        if (test[c].astype(str) == group).any()
    ]
    return matches[0] if len(matches) == 1 else None


def _date_column(results: Dict[str, Any], test: pd.DataFrame) -> Optional[str]:
    metadata = results.get("metadata") or {}
    column = metadata.get("date_column") if isinstance(metadata, dict) else None
    if column and column in test.columns:
        return str(column)
    for c in test.columns:
        if pd.api.types.is_datetime64_any_dtype(test[c]):
            return str(c)
    return None


def nested_group_rows(
    job_id: str,
    results: Dict[str, Any],
    model_rows: List[Dict[str, Any]],
    group: str,
) -> List[Dict[str, Any]]:
    """Explain ``group`` of a nested run with the model behind ``model_rows``.

    Raises OnDemandShapError when the fitted workflow, the test data or the
    group's test rows are missing, or the explainer fails.
    """
    wf_id = next(
        (str(r.get("wflow_id") or r.get("model_id")) for r in model_rows if r.get("wflow_id")),
        None,
    )
    if wf_id is None:
        raise OnDemandShapError("the stored SHAP rows do not name their workflow")
    key = (job_id, wf_id, str(group))
    with _cache_lock:
        if key in _cache:
            return _cache[key]

    reason = shap_availability.shap_unavailable_reason()
    if reason:
        raise OnDemandShapError(reason)
    from services.executor.result_serialize import _tag_explained_rows, explain_workflow_rows

    fitted = _load_fitted(job_id)
    wf_fit = (fitted or {}).get(f"{wf_id}__{group}")
    if wf_fit is None or getattr(wf_fit, "fit", None) is None:
        raise OnDemandShapError(f"the run saved no fitted model for group '{group}'")
    test = _load_test_data(job_id)
    if test is None or len(test) == 0:
        raise OnDemandShapError("the run saved no test data")
    group_column = _group_column(results, test, str(group))
    if group_column is None:
        raise OnDemandShapError("the run's group column is not in its test data")

    sample = test.sample(n=_RUN_SAMPLE, random_state=42) if len(test) > _RUN_SAMPLE else test
    group_rows = sample[sample[group_column].astype(str) == str(group)]
    if len(group_rows) == 0:
        raise OnDemandShapError(
            f"the run's {len(sample)}-row SHAP sample of the test set has no rows of '{group}'"
        )
    group_rows = group_rows.head(min(_GROUP_SAMPLE, len(group_rows)))
    try:
        shap_df, explained = explain_workflow_rows(
            wf_fit,
            group_rows,
            context=test[test[group_column].astype(str) == str(group)],
            background_size=_GROUP_BACKGROUND,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the user as the reason
        raise OnDemandShapError(str(exc)) from exc
    shap_df = _tag_explained_rows(shap_df, explained, None, _date_column(results, test))
    shap_df["wflow_id"] = wf_id
    shap_df["model_id"] = wf_id
    shap_df["group"] = str(group)
    if "date" in shap_df.columns:
        shap_df["date"] = shap_df["date"].map(
            lambda v: v.isoformat() if hasattr(v, "isoformat") else v
        )
    rows = shap_df.to_dict("records")
    logger.info("Computed SHAP on demand for %s/%s: %d rows", wf_id, group, len(rows))
    with _cache_lock:
        _cache[key] = rows
    return rows


# ---------------------------------------------------------------------------
# Compute SHAP for one model of a finished run, on request
# ---------------------------------------------------------------------------

STATE_READY = "ready"  # the run holds SHAP values for this model
STATE_COMPUTABLE = "computable"  # none yet; they can be computed now
STATE_UNAVAILABLE = "unavailable"  # this server cannot compute SHAP at all
STATE_UNSUPPORTED = "unsupported"  # SHAP cannot explain this kind of model
STATE_MISSING = "missing"  # the run kept no fit or no test rows
STATE_FAILED = "failed"  # the computation was tried and did not finish
STATE_BUSY = "busy"  # another computation is running; nothing was queued

BUSY_MESSAGE = (
    "Another SHAP computation is running on this server. Wait for it to finish, then try again."
)

_INSTEAD = "Use Relationships or the Importance view instead."
UNAVAILABLE_MESSAGE = f"SHAP is not available on this server. {_INSTEAD}"
SHAP_INSTALL_DETAIL = (
    "For the server's administrator: install the shap package with "
    "pip install shap==0.48.0 (the [interpret] extra), then restart the server."
)
SHAP_ENGINE_DETAIL = (
    "For the server's administrator: the shap package is installed but the SHAP "
    "engine could not be loaded. The server log has the cause."
)
COMPUTABLE_MESSAGE = (
    "SHAP values were not computed when this run was made. Computing them now "
    "explains up to 100 of the run's test rows and can take a minute or two."
)
NO_FIT_MESSAGE = (
    "This run did not keep the fitted model, so SHAP values cannot be computed "
    "for it now. Run the workflow again to keep it."
)
NO_TEST_ROWS_MESSAGE = "This run has no test rows to explain, so SHAP values cannot be computed."
NEEDS_GROUP_MESSAGE = (
    "This model was fitted separately for each group. Choose a group under "
    "Selected Model, then compute its SHAP values."
)
FAILED_MESSAGE = f"SHAP values could not be computed for this model. {_INSTEAD}"

# One SHAP computation at a time: a kernel explainer uses every core it finds.
_compute_lock = threading.Lock()


class ShapRefusal(Exception):
    """SHAP values are not there and cannot be computed; ``state`` says which way."""

    def __init__(self, state: str, message: str, admin_detail: Optional[str] = None):
        super().__init__(message)
        self.state = state
        self.message = message
        self.admin_detail = admin_detail

    def as_dict(self) -> Dict[str, Any]:
        return {"state": self.state, "message": self.message, "admin_detail": self.admin_detail}


def workflow_id_of(model_id: str) -> str:
    """Workflow id of a model entry (``"<wflow_id> | <group>"`` names a group's entry)."""
    return str(model_id).split(" | ")[0].strip()


def model_shap_rows(results: Dict[str, Any], model_id: Optional[str]) -> List[Dict[str, Any]]:
    """The run's stored SHAP rows of one model: exact id first, then a contained id."""
    rows = results.get("shap_values") or []
    if not model_id:
        return list(rows)
    exact = [r for r in rows if r.get("model_id") == model_id or r.get("wflow_id") == model_id]
    if exact:
        return exact
    return [
        r
        for r in rows
        if (model_id in str(r.get("model_id", "")))
        or (model_id in str(r.get("wflow_id", "")))
        or (str(r.get("model_id", "")) in model_id)
        or (str(r.get("wflow_id", "")) in model_id)
    ]


def _unavailable() -> Optional[ShapRefusal]:
    """Why this server cannot compute SHAP, as a refusal, or None when it can."""
    reason = shap_availability.shap_unavailable_reason()
    if reason is None:
        return None
    if reason == shap_availability.SHAP_NOT_INSTALLED_REASON:
        return ShapRefusal(STATE_UNAVAILABLE, UNAVAILABLE_MESSAGE, SHAP_INSTALL_DETAIL)
    logger.warning("SHAP engine unavailable: %s", reason)
    return ShapRefusal(STATE_UNAVAILABLE, UNAVAILABLE_MESSAGE, SHAP_ENGINE_DETAIL)


def _missing_fit(results: Optional[Dict[str, Any]], wf_id: str, group: Optional[str]):
    """The refusal for a model whose fit is not in the saved file.

    When the run recorded that it could not save this fit, that is the reason
    given; otherwise the run simply kept no fit.
    """
    from services.fit_store import fit_save_failure

    reason = fit_save_failure(results, wf_id, group)
    if reason:
        return ShapRefusal(STATE_MISSING, f"{reason} SHAP values cannot be computed for it.")
    return ShapRefusal(STATE_MISSING, NO_FIT_MESSAGE)


def _stored_fit(
    job_id: str,
    wf_id: str,
    group: Optional[str],
    results: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, bool]:
    """The run's saved fit for a model: ``(wf_fit, nested)``.

    ``nested`` is True when the model was fitted once per group (keys
    ``"<wflow_id>__<group>"``); such a model needs ``group``. A nested run also
    keeps one group's fit under the bare ``"<wflow_id>"`` key (other routes
    read the workflow's spec from it), so that key never decides the mode:
    explaining every group with it would explain them all with one group's
    model. ``results`` lets
    a refusal name a fit the run could not save.
    """
    try:
        fitted = _load_fitted(job_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is a missing fit
        logger.warning("Could not load the fitted models of %s: %s", job_id, exc)
        fitted = None
    if not isinstance(fitted, dict) or not fitted:
        raise _missing_fit(results, wf_id, group)
    prefix = f"{wf_id}__"
    nested = any(str(key).startswith(prefix) for key in fitted)
    if nested and not group:
        raise ShapRefusal(STATE_UNSUPPORTED, NEEDS_GROUP_MESSAGE)
    wf_fit = fitted.get(f"{prefix}{group}") if nested else fitted.get(wf_id)
    if wf_fit is None or getattr(wf_fit, "fit", None) is None:
        raise _missing_fit(results, wf_id, group)
    return wf_fit, nested


def unsupported_reason(wf_fit: Any) -> Optional[str]:
    """Why SHAP cannot explain this fit, in plain words, or None when it can.

    The same two refusals ``ShapEngine.explain`` raises, decided without the
    shap package: a raw-path fit (time series, survival) and a PyMC fit. A
    hybrid fit (``arima_boost`` and the like) is explained by its own route.
    """
    model_fit = getattr(wf_fit, "fit", None)
    spec = getattr(model_fit, "spec", None)
    model_type = str(getattr(spec, "model_type", "") or "this kind of")
    try:
        from py_interpret.hybrid_shap import is_hybrid_fit
        from py_sensitivity.ts_utils import is_raw_path_fit

        if is_hybrid_fit(model_fit):
            return None
        raw_path = is_raw_path_fit(model_fit)
    except Exception as exc:  # noqa: BLE001 - undecided here; the engine decides on compute
        logger.warning("Could not classify the fit for SHAP: %s", exc)
        return None
    if raw_path:
        return (
            f"SHAP cannot explain a {model_type} model: it forecasts from the series "
            f"itself, not from a table of input columns. {_INSTEAD}"
        )
    engine = str(getattr(spec, "engine", "") or "")
    fit_data = getattr(model_fit, "fit_data", None)
    model_obj = fit_data.get("model") if isinstance(fit_data, dict) else None
    if engine.startswith("pymc") or (type(model_obj).__module__ or "").startswith("pymc"):
        return (
            f"SHAP cannot explain a Bayesian {model_type} model. Its coefficient "
            "table already gives each input's effect with a credible interval."
        )
    return None


def _has_rows(results: Dict[str, Any], model_id: str, group: Optional[str]) -> bool:
    """True when the SHAP views have rows to show for this model and group."""
    model_rows = model_shap_rows(results, model_id)
    if select_group_rows(model_rows, group, run_groups(results) if group else None).rows:
        return True
    # A group of a nested run the run itself did not explain is explained when
    # it is first shown (nested_group_rows), as long as this server has shap.
    return bool(
        group
        and is_nested_run(model_rows)
        and not failure_for_model(results, model_id, group)
        and shap_availability.shap_unavailable_reason() is None
    )


def shap_state(
    job_id: str, results: Dict[str, Any], model_id: str, group: Optional[str]
) -> Dict[str, Any]:
    """Whether a model has SHAP values, can get them now, or why it cannot."""
    if _has_rows(results, model_id, group):
        return {"state": STATE_READY, "message": "", "admin_detail": None}
    unavailable = _unavailable()
    try:
        wf_fit, _ = _stored_fit(job_id, workflow_id_of(model_id), group, results)
    except ShapRefusal as refusal:
        # No fit to judge: a server without shap says that, not "run it again".
        if unavailable is not None and refusal.state == STATE_MISSING:
            return unavailable.as_dict()
        return refusal.as_dict()
    reason = unsupported_reason(wf_fit)
    if reason:
        return {"state": STATE_UNSUPPORTED, "message": reason, "admin_detail": None}
    if unavailable is not None:
        return unavailable.as_dict()
    try:
        test = _load_test_data(job_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is missing test rows
        logger.warning("Could not load the test rows of %s: %s", job_id, exc)
        test = None
    if test is None or len(test) == 0:
        return {"state": STATE_MISSING, "message": NO_TEST_ROWS_MESSAGE, "admin_detail": None}
    return {"state": STATE_COMPUTABLE, "message": COMPUTABLE_MESSAGE, "admin_detail": None}


def _json_rows(shap_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """SHAP rows as plain JSON values: ISO dates, None for a missing value."""
    rows: List[Dict[str, Any]] = []
    for record in shap_df.to_dict("records"):
        row: Dict[str, Any] = {}
        for key, value in record.items():
            if hasattr(value, "isoformat"):
                value = None if pd.isna(value) else value.isoformat()
            elif hasattr(value, "item") and not isinstance(value, (str, bytes)):
                value = value.item()
            if isinstance(value, float) and value != value:
                value = None
            row[str(key)] = value
        rows.append(row)
    return rows


def _save_rows(job_id: str, wf_id: str, group: Optional[str], rows: List[Dict[str, Any]]) -> None:
    """Put a model's (or one nested group's) SHAP rows into the run's result file.

    Rows already stored for the same model (and group) are replaced. The file
    is rewritten beside itself and swapped in, so a reader never sees half of
    it; every in-process cache of the run is then dropped.
    """
    path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    with open(path, "r") as handle:
        stored = json.load(handle)

    def _replaced(row: Dict[str, Any]) -> bool:
        if wf_id not in (row.get("wflow_id"), row.get("model_id")):
            return False
        return group is None or str(row.get("group")) == str(group)

    stored["shap_values"] = [
        r for r in (stored.get("shap_values") or []) if not _replaced(r)
    ] + rows
    metadata = stored.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        stored["metadata"] = metadata
    status = metadata.get("shap_status")
    status = dict(status) if isinstance(status, dict) else {"requested": False}
    target = wf_id if group is None else f"{wf_id}/{group}"
    failures = status.get("failures")
    status["failures"] = {
        k: v for k, v in (failures.items() if isinstance(failures, dict) else []) if k != target
    }
    status["generated"] = True
    status["reason"] = None
    earlier = status.get("computed_on_request")
    status["computed_on_request"] = sorted(
        {*(earlier if isinstance(earlier, list) else []), target}
    )
    metadata["shap_status"] = status

    try:
        import orjson

        payload = orjson.dumps(stored, option=orjson.OPT_SERIALIZE_NUMPY)
    except ImportError:
        payload = json.dumps(stored).encode("utf-8")
    temporary = path.with_name(f"{path.name}.shap-tmp")
    with open(temporary, "wb") as handle:
        handle.write(payload)
    os.replace(temporary, path)

    from api.routes import results as results_routes

    results_routes._forget_job_in_memory(job_id)


def compute_model_shap(
    job_id: str, results: Dict[str, Any], model_id: str, group: Optional[str]
) -> Dict[str, Any]:
    """Explain one model of a finished run now and save the rows with the run.

    A model fitted once (standard or global) is explained on the run's SHAP
    sample of the test rows with ``explain_fit_rows``, the step the run itself
    uses. A model fitted per group is explained for ``group`` only, on that
    group's rows of the sample. Raises ``ShapRefusal`` when it cannot be done.
    """
    wf_id = workflow_id_of(model_id)
    # One computation at a time, and a second request is refused, not queued: a
    # queued request would hold a worker thread of the shared executor for as
    # long as the first one runs, and repeated requests could use them all up.
    if not _compute_lock.acquire(blocking=False):
        raise ShapRefusal(STATE_BUSY, BUSY_MESSAGE)
    try:
        unavailable = _unavailable()
        wf_fit, nested = _stored_fit(job_id, wf_id, group, results)
        reason = unsupported_reason(wf_fit)
        if reason:
            raise ShapRefusal(STATE_UNSUPPORTED, reason)
        if unavailable is not None:
            raise unavailable
        try:
            test = _load_test_data(job_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load the test rows of %s: %s", job_id, exc)
            test = None
        if test is None or len(test) == 0:
            raise ShapRefusal(STATE_MISSING, NO_TEST_ROWS_MESSAGE)

        from services.executor.result_serialize import (
            _tag_explained_rows,
            explain_fit_rows,
            explain_workflow_rows,
            shap_run_sample,
        )

        sample = shap_run_sample(test)
        date_column = _date_column(results, test)
        try:
            if nested:
                group_column = _group_column(results, test, str(group))
                group_rows = (
                    sample[sample[group_column].astype(str) == str(group)]
                    if group_column is not None
                    else sample.iloc[0:0]
                )
                if len(group_rows) == 0:
                    raise ShapRefusal(
                        STATE_MISSING,
                        f"The {len(sample)} test rows this run explains hold none of "
                        f"{group}, so there is nothing to compute SHAP values on.",
                    )
                group_rows = group_rows.head(min(_GROUP_SAMPLE, len(group_rows)))
                shap_df, explained = explain_workflow_rows(
                    wf_fit,
                    group_rows,
                    context=test[test[group_column].astype(str) == str(group)],
                    background_size=_GROUP_BACKGROUND,
                )
                shap_df = _tag_explained_rows(shap_df, explained, None, date_column)
                shap_df["wflow_id"] = wf_id
                shap_df["model_id"] = wf_id
                shap_df["group"] = str(group)
            else:
                metadata = results.get("metadata") or {}
                run_group_column = metadata.get("group_column")
                shap_df = explain_fit_rows(
                    wf_id,
                    wf_fit,
                    sample,
                    run_group_column if run_group_column in sample.columns else None,
                    date_column,
                    context=test,
                )
        except ShapRefusal:
            raise
        except NotImplementedError as exc:
            logger.info("SHAP does not support %s of %s: %s", wf_id, job_id, exc)
            raise ShapRefusal(
                STATE_UNSUPPORTED, f"SHAP cannot explain this kind of model. {_INSTEAD}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - the cause goes to the log, not the user
            logger.exception("SHAP on request failed for %s of %s", wf_id, job_id)
            raise ShapRefusal(STATE_FAILED, FAILED_MESSAGE) from exc

        rows = _json_rows(shap_df)
        if not rows:
            raise ShapRefusal(STATE_FAILED, FAILED_MESSAGE)
        _save_rows(job_id, wf_id, str(group) if nested else None, rows)
        logger.info("Computed SHAP on request for %s of %s: %d rows", wf_id, job_id, len(rows))
        return {
            "model_id": wf_id,
            "group": str(group) if nested else None,
            "n_rows": len(rows),
            "n_observations": len({r.get("observation_id") for r in rows}),
        }
    finally:
        _compute_lock.release()
