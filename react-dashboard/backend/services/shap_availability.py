"""Why SHAP values cannot be computed on this server, in words a user can act on.

One source for the executor (which records the reason on the run) and the
interpret/results routes (which report it when a run has no SHAP values).
"""

from __future__ import annotations

import importlib.util
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

SHAP_NOT_INSTALLED_REASON = (
    "SHAP values were not computed: the shap package is not installed on this "
    "server. Install it with pip install shap==0.48.0 (the [interpret] extra) "
    "and re-run the workflow."
)

SHAP_NOT_REQUESTED_REASON = (
    "SHAP was not requested for this run. Re-run the workflow with SHAP enabled."
)

NO_TEST_ROWS_REASON = "SHAP values were not computed: the run has no test rows to explain."

NO_SHAP_SAVED_REASON = "No SHAP values were saved for this run."

# A nested fit computes SHAP for at most this many groups per workflow while
# it runs, to keep a run with many series fast. The SHAP routes explain any
# other group when it is first selected (services/shap_on_demand.py).
NESTED_SHAP_MAX_GROUPS = 3


def shap_unavailable_reason() -> Optional[str]:
    """Return why this server cannot compute SHAP values, or None when it can."""
    if importlib.util.find_spec("shap") is None:
        return SHAP_NOT_INSTALLED_REASON
    try:
        from py_interpret.shap_engine import ShapEngine  # noqa: F401
    except Exception as exc:  # ImportError or a broken transitive import
        return (
            "SHAP values were not computed: the SHAP engine (py_interpret.shap_engine) "
            f"could not be imported on this server ({exc})."
        )
    return None


def describe_missing_shap(results: Dict[str, Any]) -> str:
    """Explain why a persisted run carries no SHAP values.

    Order: the reason the executor recorded, then "not requested", then (for
    runs saved before the status existed) this server's own reason, then the
    first per-model failure, then a plain statement that nothing was saved.
    """
    metadata = results.get("metadata") or {}
    status = metadata.get("shap_status") if isinstance(metadata, dict) else None
    if isinstance(status, dict):
        reason = status.get("reason")
        if reason:
            return str(reason)
        if status.get("requested") is False:
            return SHAP_NOT_REQUESTED_REASON
    else:
        server_reason = shap_unavailable_reason()
        if server_reason:
            return server_reason
    failures = status.get("failures") if isinstance(status, dict) else None
    if isinstance(failures, dict) and failures:
        key, message = next(iter(failures.items()))
        return f"SHAP failed for {key}: {message}"
    return NO_SHAP_SAVED_REASON


def failure_for_model(
    results: Dict[str, Any],
    model_id: Optional[str],
    group: Optional[str] = None,
) -> Optional[str]:
    """Return the recorded SHAP failure message for ``model_id``, if any.

    With ``group``, a failure recorded for that group ("<wflow>/<group>") wins;
    then a failure of the whole model; another group's failure is not reported.
    Without ``group``, any failure of the model is returned.
    """
    if not model_id:
        return None
    metadata = results.get("metadata") or {}
    status = metadata.get("shap_status") if isinstance(metadata, dict) else None
    failures = status.get("failures") if isinstance(status, dict) else None
    if not isinstance(failures, dict):
        return None
    ids = {model_id, model_id.split(" | ")[0].strip()}
    model_wide = None
    any_group = None
    for key, message in failures.items():
        wf_key, _, failed_group = str(key).partition("/")
        if wf_key not in ids:
            continue
        if not failed_group:
            model_wide = model_wide or str(message)
        elif group is not None and failed_group == str(group):
            return str(message)
        else:
            any_group = any_group or str(message)
    if model_wide:
        return model_wide
    return None if group is not None else any_group


def is_ungrouped_shap_row(row: Dict[str, Any]) -> bool:
    """True for SHAP rows of a pooled model: no group, or a "global"/"-" label."""
    group = row.get("group")
    if group is None:
        return True
    if isinstance(group, float) and group != group:  # NaN
        return True
    return str(group).strip().lower() in ("", "global", "-")


# Field the executor writes on each pooled SHAP row: the panel group of the
# explained test row. Distinct from "group", which marks a nested fit's own rows.
ROW_GROUP_FIELD = "row_group"

# Treatment-coded dummy of a formula factor, e.g. "country[T.Denmark]".
_TREATMENT_DUMMY = re.compile(r"^(?P<column>.+)\[T\.(?P<level>.+)\]$")

# Which explained rows a pooled selection holds.
POOLED_SCOPE_GROUP = "group"  # only the selected group's test rows
POOLED_SCOPE_ALL_GROUPS = "all_groups"  # every group's rows (row groups unknown)


class GroupShapRows(NamedTuple):
    """SHAP rows chosen for one model and group."""

    rows: List[Dict[str, Any]]
    # True when the rows come from the pooled model (one fit on every group).
    pooled: bool
    # POOLED_SCOPE_GROUP / POOLED_SCOPE_ALL_GROUPS for pooled rows, else None.
    pooled_scope: Optional[str]
    # Number of pooled rows' observations before the group filter (0 when not pooled).
    pooled_observations: int


def _numeric(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _observations_from_dummies(
    pooled: List[Dict[str, Any]],
    group: str,
    known_groups: Optional[Set[str]],
) -> Optional[Set[Any]]:
    """Observations of ``group`` read from the pooled model's group dummies.

    Runs saved before the executor recorded each row's group carry the group
    only as a treatment-coded dummy ("country[T.Denmark]" = 1). The base level
    has every dummy of that column at 0, which is only trusted when every
    dummy level is a known group of the run. Returns None when the group's
    rows cannot be identified.
    """
    values: Dict[Any, Dict[str, Optional[float]]] = defaultdict(dict)
    for row in pooled:
        values[row.get("observation_id")][str(row.get("variable"))] = _numeric(
            row.get("feature_value")
        )
    levels_by_column: Dict[str, Set[str]] = defaultdict(set)
    for observation in values.values():
        for variable in observation:
            match = _TREATMENT_DUMMY.match(variable)
            if match:
                levels_by_column[match["column"]].add(match["level"])
    if not levels_by_column:
        return None

    named = [column for column, levels in levels_by_column.items() if group in levels]
    if len(named) == 1:
        dummy = f"{named[0]}[T.{group}]"
        return {obs for obs, vals in values.items() if vals.get(dummy) == 1.0}
    if named or not known_groups or group not in known_groups:
        return None
    group_columns = [
        column for column, levels in levels_by_column.items() if levels <= known_groups
    ]
    if len(group_columns) != 1:
        return None
    column = group_columns[0]
    dummies = [f"{column}[T.{level}]" for level in levels_by_column[column]]
    return {obs for obs, vals in values.items() if all(vals.get(dummy) == 0.0 for dummy in dummies)}


def select_group_rows(
    rows: Iterable[Dict[str, Any]],
    group: Optional[str],
    known_groups: Optional[Iterable[str]] = None,
) -> GroupShapRows:
    """SHAP rows of one model for ``group``.

    The group's own rows when it has any (nested fits). Otherwise the model's
    ungrouped rows, i.e. the pooled model fitted on every group, restricted to
    the explained test rows of ``group``: by the row group the executor
    recorded, else by the group's formula dummy. When neither identifies the
    group's rows, every pooled row is returned with scope "all_groups".
    Without ``group`` the rows are returned unchanged.
    """
    rows = list(rows)
    if not group:
        return GroupShapRows(rows, False, None, 0)
    own = [r for r in rows if r.get("group") == group]
    if own:
        return GroupShapRows(own, False, None, 0)
    pooled = [r for r in rows if is_ungrouped_shap_row(r)]
    if not pooled:
        return GroupShapRows([], False, None, 0)
    n_pooled = len({r.get("observation_id") for r in pooled})

    if any(ROW_GROUP_FIELD in r for r in pooled):
        selected = [r for r in pooled if str(r.get(ROW_GROUP_FIELD)) == str(group)]
        return GroupShapRows(selected, True, POOLED_SCOPE_GROUP, n_pooled)

    known = {str(g) for g in known_groups} if known_groups is not None else None
    observations = _observations_from_dummies(pooled, str(group), known)
    if observations is None:
        return GroupShapRows(pooled, True, POOLED_SCOPE_ALL_GROUPS, n_pooled)
    selected = [r for r in pooled if r.get("observation_id") in observations]
    return GroupShapRows(selected, True, POOLED_SCOPE_GROUP, n_pooled)


def rows_for_group(
    rows: Iterable[Dict[str, Any]],
    group: Optional[str],
    known_groups: Optional[Iterable[str]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """SHAP rows of one model for ``group`` and whether they are pooled rows."""
    picked = select_group_rows(rows, group, known_groups)
    return picked.rows, picked.pooled


def run_groups(results: Dict[str, Any]) -> Set[str]:
    """Panel groups of a persisted run (from its outputs, then its stats)."""
    groups: Set[str] = set()
    for key in ("outputs", "stats", "model_stats"):
        for row in results.get(key) or []:
            if not isinstance(row, dict):
                continue
            group = row.get("group")
            if group is None or (isinstance(group, float) and group != group):
                continue
            text = str(group).strip()
            if text and text.lower() not in ("global", "-", "none", "nan"):
                groups.add(text)
        if groups:
            break
    return groups


def missing_rows_detail(
    results: Dict[str, Any],
    model_rows: List[Dict[str, Any]],
    model_id: Optional[str],
    group: Optional[str],
    on_demand_error: Optional[str] = None,
) -> str:
    """Explain why ``model_id`` (and ``group``) has no SHAP rows in a run that has some.

    ``on_demand_error`` is why explaining a nested group after the run failed.
    """
    detail = f"No SHAP values found for model '{model_id}'"
    if group:
        detail += f" and group '{group}'"
    detail += "."
    failure = failure_for_model(results, model_id, group)
    if failure:
        return f"{detail} SHAP failed for this model: {failure}"
    if group:
        picked = select_group_rows(model_rows, group, run_groups(results))
        if picked.pooled and not picked.rows:
            return (
                f"{detail} This group is fitted by the pooled model. SHAP explained a "
                f"random sample of {picked.pooled_observations} test rows across all "
                f"groups, and none of them belong to '{group}'."
            )
    groups_with_rows = sorted(
        {str(r.get("group")) for r in model_rows if not is_ungrouped_shap_row(r)}
    )
    if group and groups_with_rows and on_demand_error:
        return (
            f"{detail} The run explained groups {groups_with_rows} while it ran, and "
            f"explaining '{group}' now failed: {on_demand_error}"
        )
    if group and groups_with_rows:
        return (
            f"{detail} SHAP values were saved for groups {groups_with_rows}: a nested fit "
            f"computes SHAP for at most {NESTED_SHAP_MAX_GROUPS} groups per model."
        )
    models = sorted(
        {
            str(r.get("model_id") or r.get("wflow_id"))
            for r in results.get("shap_values") or []
            if r.get("model_id") or r.get("wflow_id")
        }
    )
    if models:
        detail += f" Models with SHAP values: {models}."
    return detail
