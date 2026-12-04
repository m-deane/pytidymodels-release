"""Pairwise significance (Diebold-Mariano) on a run's test-split predictions.

Two models of one job are compared on the rows of the holdout window both
were scored on. The rows are the ``split == "test"`` rows of the job's
``outputs`` (``actuals`` and ``fitted`` per ``model_id``, plus ``group`` on a
nested run and ``date`` when the run has a date column). The statistic and the
p-value come from ``py_yardstick.dm_test`` (two-sided, Harvey-Leybourne-Newbold
correction); nothing is computed here beyond pairing the rows.

A test that cannot be computed is refused with ``SignificanceRefusal`` (an HTTP
status and a message for the user) instead of returning a number.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ALPHA = 0.05
LOSSES = ("squared", "absolute")
LOSS_LABELS = {"squared": "mean squared error", "absolute": "mean absolute error"}
MIN_PAIRS = 3

# The long-run variance sums h autocovariances of n pairs, so one test costs
# about n * h operations. Above this the route refuses; lowering h always helps.
MAX_PAIR_LAG_WORK = 20_000_000


class SignificanceRefusal(Exception):
    """The test cannot be computed for this request."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _model_key(row: Dict[str, Any]) -> Optional[str]:
    key = row.get("model_id") or row.get("wflow_id")
    return str(key) if key else None


def _group_key(row: Dict[str, Any]) -> Optional[str]:
    group = row.get("group")
    return None if group is None or group == "" else str(group)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _test_rows(results: Dict[str, Any]) -> Dict[str, Dict[Optional[str], List[Dict[str, Any]]]]:
    """``{model_id: {group: [scored test rows]}}``, in stored row order.

    A row is scored when both its actual and its prediction are finite numbers.
    """
    by_model: Dict[str, Dict[Optional[str], List[Dict[str, Any]]]] = {}
    for row in results.get("outputs") or []:
        if not isinstance(row, dict) or row.get("split") != "test":
            continue
        key = _model_key(row)
        if key is None or not _is_number(row.get("actuals")) or not _is_number(row.get("fitted")):
            continue
        by_model.setdefault(key, {}).setdefault(_group_key(row), []).append(row)
    return by_model


def _model_types(results: Dict[str, Any]) -> Dict[str, str]:
    """``{model_id: model type}`` from the stats rows, then the outputs rows."""
    types: Dict[str, str] = {}
    for source in (results.get("stats") or [], results.get("outputs") or []):
        for row in source:
            if not isinstance(row, dict):
                continue
            key = _model_key(row)
            model = row.get("model")
            if key and key not in types and isinstance(model, str) and model:
                types[key] = model
    return types


def forecast_kind(model_type: Optional[str]) -> str:
    """How a model type produces its test predictions.

    ``"window"``: a raw-path engine (one with ``fit_raw``), which forecasts the
    whole test window from the end of training, so its errors overlap.
    ``"row"``: a standard-path engine, which predicts each test row from that
    row's observed predictors. ``"unknown"``: the type is not in the registry.
    """
    if not model_type:
        return "unknown"
    import py_parsnip  # noqa: F401  (registers the engines)
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    engines = [cls for (mtype, _), cls in ENGINE_REGISTRY.items() if mtype == model_type]
    if not engines:
        return "unknown"
    return "window" if any(hasattr(cls, "fit_raw") for cls in engines) else "row"


def _default_h(kinds: Tuple[str, str], n_pairs: int) -> int:
    """1 for every pair.

    A model that forecasts the whole test window from the end of training has
    overlapping errors, and h equal to the window would describe that, but the
    test needs at least 2h pairs, so that default was always refused. h = 1 is
    returned instead, with ``overlap_note`` saying the p-value may be too small.
    """
    return 1


def _overlap_note(window_model: str, h: int, n_pairs: int) -> str:
    return (
        f"{window_model} forecasts the whole test window from the end of training, so its "
        f"errors overlap. At h = {h} the test treats them as close to independent and the "
        f"p-value may be too small; a larger h (up to {max(1, n_pairs // 2)} for these "
        f"{n_pairs} pairs) gives a more conservative test."
    )


def significance_options(results: Dict[str, Any]) -> Dict[str, Any]:
    """The models and groups a significance test can be asked for."""
    by_model = _test_rows(results)
    types = _model_types(results)
    groups = sorted({g for per_group in by_model.values() for g in per_group if g is not None})
    models = []
    for model_id, per_group in by_model.items():
        model_type = types.get(model_id)
        models.append(
            {
                "model_id": model_id,
                "model_type": model_type,
                "forecast_kind": forecast_kind(model_type),
                "n_test": {
                    (g if g is not None else ""): len(rows) for g, rows in per_group.items()
                },
            }
        )
    return {"models": models, "groups": groups, "group_required": len(groups) > 1}


def _resolve_group(
    by_model: Dict[str, Dict[Optional[str], List[Dict[str, Any]]]], group: Optional[str]
) -> Optional[str]:
    groups = sorted({g for per_group in by_model.values() for g in per_group if g is not None})
    group = group or None
    if not groups:
        if group is not None:
            raise SignificanceRefusal(
                422, f"This run has no groups, so the test cannot be limited to group '{group}'."
            )
        return None
    if group is None:
        if len(groups) == 1:
            return groups[0]
        raise SignificanceRefusal(
            422,
            "This run has one model per group. Choose a group: the test is run within one "
            f"group and never pools them. Groups: {', '.join(groups)}.",
        )
    if group not in groups:
        raise SignificanceRefusal(404, f"Group '{group}' has no test predictions in this run.")
    return group


def _frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [r.get("date") for r in rows],
            "actual": [float(r["actuals"]) for r in rows],
            "pred": [float(r["fitted"]) for r in rows],
        }
    )


def _pair(a: pd.DataFrame, b: pd.DataFrame, model_a: str, model_b: str) -> Tuple[pd.DataFrame, str]:
    """Pair the two models' test rows; refuse when they are not the same rows."""
    dated = a["date"].notna().all() and b["date"].notna().all()
    if dated and not a["date"].duplicated().any() and not b["date"].duplicated().any():
        only_a = set(a["date"]) - set(b["date"])
        only_b = set(b["date"]) - set(a["date"])
        if only_a or only_b:
            raise SignificanceRefusal(
                422,
                "The two models were scored on different test rows "
                f"({model_a}: {len(a)} predictions, {model_b}: {len(b)}; "
                f"{len(only_a) + len(only_b)} dates are not shared), so their errors cannot be "
                "paired.",
            )
        merged = a.merge(b, on="date", suffixes=("_a", "_b"))
        merged["_order"] = pd.to_datetime(merged["date"], errors="coerce")
        if merged["_order"].notna().all():
            merged = merged.sort_values("_order", kind="stable")
        paired_on = "date"
    else:
        if len(a) != len(b):
            raise SignificanceRefusal(
                422,
                "The two models were scored on different test rows "
                f"({model_a}: {len(a)} predictions, {model_b}: {len(b)}) and the rows have no "
                "unique date to pair them on.",
            )
        merged = pd.DataFrame(
            {
                "actual_a": a["actual"].to_numpy(),
                "pred_a": a["pred"].to_numpy(),
                "actual_b": b["actual"].to_numpy(),
                "pred_b": b["pred"].to_numpy(),
            }
        )
        paired_on = "row order"
    if not np.allclose(
        merged["actual_a"].to_numpy(), merged["actual_b"].to_numpy(), rtol=1e-9, atol=1e-12
    ):
        raise SignificanceRefusal(
            422,
            "The two models were scored against different actual values on the test rows "
            "(different rows or a different outcome), so their errors cannot be paired.",
        )
    return merged.reset_index(drop=True), paired_on


def _reading(
    model_a: str, model_b: str, lower: Optional[str], p_value: float, n: int, loss: str
) -> str:
    where = f"on these {n} test predictions"
    if p_value >= ALPHA or lower is None:
        lead = f"No significant difference at 5% (p = {p_value:.3f}) {where}."
        if lower is None:
            return lead
        return f"{lead} {lower} has the lower {LOSS_LABELS[loss]}, but the gap could be chance."
    other = model_b if lower == model_a else model_a
    return (
        f"{lower} is significantly more accurate than {other} at 5% "
        f"(p = {p_value:.3f}) {where}."
    )


def diebold_mariano(
    results: Dict[str, Any],
    model_a: str,
    model_b: str,
    group: Optional[str] = None,
    h: Optional[int] = None,
    loss: str = "squared",
) -> Dict[str, Any]:
    """Diebold-Mariano test of two models' test-split errors within one group."""
    from py_yardstick import dm_test

    if loss not in LOSSES:
        raise SignificanceRefusal(400, f"loss must be 'squared' or 'absolute'; got '{loss}'.")
    if h is not None and h < 1:
        raise SignificanceRefusal(400, f"h must be a whole number of 1 or more; got {h}.")
    if model_a == model_b:
        raise SignificanceRefusal(400, "Choose two different models to compare.")

    by_model = _test_rows(results)
    if not by_model:
        raise SignificanceRefusal(
            422, "This run has no test-split predictions, so there is nothing to test."
        )
    for model_id in (model_a, model_b):
        if model_id not in by_model:
            raise SignificanceRefusal(
                404, f"Model '{model_id}' has no test predictions in this run."
            )
    group = _resolve_group(by_model, group)
    scope = f" in group '{group}'" if group is not None else ""
    frames = []
    for model_id in (model_a, model_b):
        rows = by_model[model_id].get(group)
        if not rows:
            raise SignificanceRefusal(422, f"Model '{model_id}' has no test predictions{scope}.")
        frames.append(_frame(rows))

    merged, paired_on = _pair(frames[0], frames[1], model_a, model_b)
    n = len(merged)
    types = _model_types(results)
    kinds = (forecast_kind(types.get(model_a)), forecast_kind(types.get(model_b)))
    default_h = _default_h(kinds, n)
    h = default_h if h is None else int(h)

    window_model = (model_a if kinds[0] == "window" else model_b) if "window" in kinds else None

    needed = max(MIN_PAIRS, 2 * h)
    if n < needed:
        raise SignificanceRefusal(
            422,
            f"Not enough test rows for this h: h = {h} needs at least {needed} paired test "
            f"predictions and this pair has {n}{scope}. Lower h or use a longer test window.",
        )
    if n * h > MAX_PAIR_LAG_WORK:
        raise SignificanceRefusal(
            422,
            f"h = {h} on {n} paired test predictions{scope} is too much work for one request "
            f"(pairs x h = {n * h:,}, limit {MAX_PAIR_LAG_WORK:,}). Lower h to "
            f"{max(1, MAX_PAIR_LAG_WORK // n)} or less.",
        )
    if np.array_equal(merged["pred_a"].to_numpy(), merged["pred_b"].to_numpy()):
        raise SignificanceRefusal(
            422,
            f"The two models made identical predictions on all {n} test rows{scope}, so there "
            "is no difference to test.",
        )

    e_a = (merged["actual_a"] - merged["pred_a"]).to_numpy(dtype=float)
    e_b = (merged["actual_b"] - merged["pred_b"]).to_numpy(dtype=float)
    table = dm_test(e_a, e_b, h=h, loss=loss, hln=True, alternative="two-sided")
    values = dict(zip(table["metric"], table["value"]))
    statistic = float(values["dm_statistic"])
    p_value = float(values["p_value"])
    if not (math.isfinite(statistic) and math.isfinite(p_value)):
        raise SignificanceRefusal(
            422,
            f"The test statistic is undefined at h = {h}: the variance estimate of the loss "
            f"difference over these {n} test rows is not positive. Try a smaller h.",
        )

    loss_a = e_a**2 if loss == "squared" else np.abs(e_a)
    loss_b = e_b**2 if loss == "squared" else np.abs(e_b)
    mean_a, mean_b = float(loss_a.mean()), float(loss_b.mean())
    lower = model_a if mean_a < mean_b else model_b if mean_b < mean_a else None
    return {
        "model_a": model_a,
        "model_b": model_b,
        "group": group,
        "h": h,
        "default_h": default_h,
        "forecast_kinds": {model_a: kinds[0], model_b: kinds[1]},
        "overlap_note": (
            _overlap_note(window_model, h, n) if window_model and 2 * h < n else None
        ),
        "loss": loss,
        "hln": True,
        "alternative": "two-sided",
        "alpha": ALPHA,
        "statistic": statistic,
        "p_value": p_value,
        "n": int(values["n"]),
        "mean_loss_a": mean_a,
        "mean_loss_b": mean_b,
        "mean_loss_diff": float(values["mean_loss_diff"]),
        "lower_loss_model": lower,
        "significant": bool(p_value < ALPHA),
        "paired_on": paired_on,
        "split": "test",
        "reading": _reading(model_a, model_b, lower, p_value, n, loss),
    }


# ---------------------------------------------------------------------------
# All pairs at once, with the p-values adjusted for the number of tests
# ---------------------------------------------------------------------------

# 12 models are 66 pairs. More than that is a table nobody reads, and each pair
# is a test of its own, so the matrix is refused above this many models.
MAX_MATRIX_MODELS = 12


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the order given.

    The k-th smallest of m p-values is multiplied by ``m - k + 1``, capped at
    1, and made non-decreasing in the sorted order, so a pair is significant at
    5% after adjustment exactly when its adjusted value is below 0.05.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p_values[index])))
        adjusted[index] = running
    return adjusted


def diebold_mariano_matrix(
    results: Dict[str, Any],
    group: Optional[str] = None,
    h: Optional[int] = None,
    loss: str = "squared",
) -> Dict[str, Any]:
    """Diebold-Mariano test of every pair of models, Holm-adjusted.

    Each pair goes through ``diebold_mariano`` unchanged, so every rule that
    refuses one pair refuses it here too: that pair is returned with its reason
    and no number. The Holm adjustment counts only the pairs that produced a
    p-value. A request that no pair could answer (a bad ``loss`` or ``h``, a
    missing or unknown group, too many models, too much work) is refused whole.
    """
    if loss not in LOSSES:
        raise SignificanceRefusal(400, f"loss must be 'squared' or 'absolute'; got '{loss}'.")
    if h is not None and h < 1:
        raise SignificanceRefusal(400, f"h must be a whole number of 1 or more; got {h}.")

    by_model = _test_rows(results)
    if not by_model:
        raise SignificanceRefusal(
            422, "This run has no test-split predictions, so there is nothing to test."
        )
    group = _resolve_group(by_model, group)
    scope = f" in group '{group}'" if group is not None else ""
    models = [model_id for model_id, per_group in by_model.items() if per_group.get(group)]
    if len(models) < 2:
        raise SignificanceRefusal(
            422,
            f"Comparing every pair needs at least two models with test predictions{scope}; "
            f"this run has {len(models)}.",
        )
    if len(models) > MAX_MATRIX_MODELS:
        raise SignificanceRefusal(
            422,
            f"This run has {len(models)} models with test predictions{scope}. The all-pairs "
            f"table covers at most {MAX_MATRIX_MODELS} models; compare two models at a time "
            "instead.",
        )

    horizon = 1 if h is None else int(h)
    pair_ids = [(a, b) for i, a in enumerate(models) for b in models[i + 1 :]]
    work = sum(
        min(len(by_model[a][group]), len(by_model[b][group])) * horizon for a, b in pair_ids
    )
    if work > MAX_PAIR_LAG_WORK:
        raise SignificanceRefusal(
            422,
            f"h = {horizon} on all {len(pair_ids)} pairs{scope} is too much work for one "
            f"request (pairs x rows x h = {work:,}, limit {MAX_PAIR_LAG_WORK:,}). Lower h, or "
            "compare two models at a time.",
        )

    pairs: List[Dict[str, Any]] = []
    for model_a, model_b in pair_ids:
        try:
            one = diebold_mariano(results, model_a, model_b, group=group, h=horizon, loss=loss)
        except SignificanceRefusal as refusal:
            pairs.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "status": "refused",
                    "reason": refusal.detail,
                }
            )
            continue
        pairs.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "status": "tested",
                "statistic": one["statistic"],
                "p_value": one["p_value"],
                "n": one["n"],
                "lower_loss_model": one["lower_loss_model"],
                "overlap_note": one["overlap_note"],
            }
        )

    tested = [pair for pair in pairs if pair["status"] == "tested"]
    for pair, adjusted in zip(tested, holm_adjust([pair["p_value"] for pair in tested])):
        pair["p_adjusted"] = adjusted
        pair["significant"] = bool(adjusted < ALPHA)
    return {
        "group": group,
        "h": horizon,
        "loss": loss,
        "alpha": ALPHA,
        "adjustment": "holm",
        "hln": True,
        "alternative": "two-sided",
        "split": "test",
        "models": models,
        "pairs": pairs,
        "n_tested": len(tested),
        "n_refused": len(pairs) - len(tested),
    }
