"""Multi-response Derringer-Suich optimisation over several fitted workflows."""

from __future__ import annotations

import warnings as _warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from py_optimize.engines import refuse_non_scalar
from py_optimize.constraints import (
    assert_known_columns,
    parse_constraints,
    parse_path_constraints,
    path_violation,
)
from py_optimize.optimize import (
    _external_path_scorer,
    _reported_point,
    _resolve_group,
    optimize_inputs,
)
from py_optimize.predict import (
    NO_SIGNS_WARNING,
    assert_decision_allowed,
    assert_not_time_series,
    bounds_range_warnings,
    is_nested,
    point_frame,
    predict_row,
    prediction_path,
    score_horizon,
)
from py_optimize.result import OptimizeResult, python_scalar
from py_optimize.search import FEASIBLE_ATOL, _run_de, improvement_of, require_count, require_seed
from py_optimize.signs import build_sign_check, resolve_expected_signs
from py_optimize.space import (
    DecisionVar,
    decode_path,
    encode_path,
    expand_path_vars,
    parse_decision_vars,
    project_vector,
    search_bounds,
)
from py_recipes.selection import derringer_desirability

_HORIZON_REDUCERS = ("sum", "mean", "last")
_SCORERS = ("predict", "forecast")
_SPEC_KEYS = frozenset({"goal", "low", "high", "target", "exponent", "scale"})


def optimize_desirability(
    fits: Dict[str, Any],
    desirabilities: Dict[str, Dict[str, Any]],
    baseline: Any = None,
    decision_vars: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
    constraints: Any = None,
    fixed: Optional[Dict[str, Any]] = None,
    method: str = "auto",
    n_starts: int = 8,
    max_evals: int = 200,
    seed: Optional[int] = None,
    group: Any = None,
    expected_signs: Optional[Dict[str, Any]] = None,
    new_data: Any = None,
    reduce: str = "mean",
    scorer: Any = "predict",
    roll_forward: Any = False,
    history: Any = None,
) -> OptimizeResult:
    """Maximise the weighted geometric mean of one desirability ramp per fit.

    ``fits`` and ``desirabilities`` share response names. Each desirability
    spec has ``goal`` (``minimize``, ``maximize``, or ``target``), ``low``,
    ``high``, and an optional ``exponent`` (default 1; ``scale`` is accepted as
    an alias, the py_tune / desirability2 spelling, and a spec giving both with
    different values raises ``ValueError``). ``goal="target"`` also needs
    ``target`` strictly between ``low`` and ``high``. Keys outside
    ``goal/low/high/target/exponent/scale`` emit a ``UserWarning`` naming them,
    since a misspelt key would otherwise be ignored. ``weights`` default to 1. A
    response with desirability 0 makes the composite 0.

    The composite is not a linear function of the inputs, so ``method="auto"``
    uses the derivative-free search. ``predicted`` on the result is the
    composite desirability, not a single response.

    Omit ``new_data`` to score one baseline row, the same search as before;
    ``baseline`` is then required. Pass a horizon frame to reduce each response with ``score_horizon``
    (default ``reduce="mean"``) and maximise that same composite; ``new_data``
    replaces ``baseline``, so passing both raises ``ValueError``. Stored models
    are never refitted. ``OptimizeResult.path_table()`` reads the per-response
    step predictions of a horizon result.

    Parameters
    ----------
    group : hashable, optional
        Select one fitted group of every nested fit in ``fits`` (matched as in
        ``optimize_path``; a string equal to the key is accepted). A fit that is
        not nested is used unchanged, so a pooled response can sit beside a
        per-group one. A nested fit without ``group`` raises ``ValueError``
        (one composite over several groups would need one shared decision vector
        for groups that each have their own decision). ``group`` with no nested
        fit raises ``ValueError``, and so does a group missing from a nested fit.
    scorer : {"predict", "forecast"} or dict, default "predict"
        How each response is scored on a horizon (``new_data``). A string applies
        to every response; a ``{response: scorer}`` dict covers some, and the
        others use ``"predict"``. ``"forecast"`` calls the stored fit's
        ``forecast`` once per candidate path and is the way to score a raw-path
        time-series fit (``arima_reg`` and the like). Without ``new_data`` a
        forecast has no horizon, so it raises ``ValueError``.
    roll_forward : bool or dict, default False
        Roll the outcome lag forward through the horizon for a response, as in
        ``optimize_path``. A bool applies to every response, a ``{response: bool}``
        dict to some. A rolled response wins over its ``scorer``. Needs
        ``new_data``.
    history : DataFrame or dict, optional
        Trailing raw rows (outcome included) from before the horizon, for rolled
        responses: one frame for every rolled response, or ``{response: frame}``.
        Naming a response that is not rolled raises ``ValueError``.

    Raises
    ------
    ValueError
        For every undefined combination: a nested fit without ``group``; ``group``
        with no nested fit or an unfitted group; ``scorer="forecast"`` or
        ``roll_forward`` without ``new_data``; the default ``predict`` scorer on a
        raw-path time-series fit; a scorer, ``roll_forward`` or ``history`` dict
        naming a response that is not in ``fits``; an unknown scorer name.
        ``conf_level`` is not offered: a Derringer ramp scores a point value.

    See Also
    --------
    py_optimize : the Composition section lists which entry points combine with
        nested fits, horizons, time series and desirability.
    """
    if not isinstance(fits, dict) or not fits:
        raise ValueError("fits must be a non-empty dict of response name to fitted workflow")
    if not isinstance(desirabilities, dict) or not desirabilities:
        raise ValueError("desirabilities must be a non-empty dict of response name to spec")
    missing = sorted(set(fits) - set(desirabilities))
    extra = sorted(set(desirabilities) - set(fits))
    if missing or extra:
        raise ValueError(
            "fits and desirabilities must name the same responses; "
            f"missing specs for {missing or '[]'}, unknown specs {extra or '[]'}"
        )
    refuse_non_scalar(method)
    if method in ("linprog", "milp"):
        raise ValueError(
            "optimize_desirability maximises a composite of several responses. "
            "Use method='auto' or method='differential_evolution'."
        )

    specs = {name: _parse_spec(name, desirabilities[name]) for name in fits}
    used_weights = _weights(list(fits), weights)
    resolved, drops = _resolve_fits(fits, group)

    if decision_vars is None:
        raise ValueError("decision_vars is required")
    if new_data is not None and baseline is not None:
        raise ValueError(
            "baseline cannot be combined with new_data: the horizon frame replaces the "
            "baseline row. Omit baseline, or omit new_data to search one baseline row."
        )
    if new_data is None and baseline is None:
        raise ValueError("baseline is required when new_data is not given")
    scorers, rolls, histories = _scoring_plan(list(fits), scorer, roll_forward, history)
    if new_data is None and (any(v == "forecast" for v in scorers.values()) or any(rolls.values())):
        raise ValueError(
            "scorer='forecast' and roll_forward=True need new_data: a forecast/roll forward "
            "needs a horizon frame. Pass new_data=, or use the default predict scorer to "
            "search one baseline row."
        )

    names = [var.name for var in parse_decision_vars(decision_vars)]
    if new_data is not None:
        return _optimize_desirability_horizon(
            resolved,
            specs,
            used_weights,
            decision_vars,
            constraints,
            fixed,
            method,
            n_starts,
            max_evals,
            seed,
            expected_signs,
            new_data,
            reduce,
            drops,
            scorers,
            rolls,
            histories,
        )
    for one in resolved.values():
        assert_not_time_series(one)
        assert_decision_allowed(one, names)

    seen: Dict[Tuple[Any, ...], Dict[str, float]] = {}

    def score_fn(row: Dict[str, Any]) -> Tuple[float, float]:
        predictions = {
            name: predict_row(one, row, drop_columns=drops[name]) for name, one in resolved.items()
        }
        seen[tuple(row[column] for column in names)] = predictions
        value = _composite(predictions, specs, used_weights)
        return value, value

    search_method = "differential_evolution" if method == "auto" else method
    # The first response is only the carrier for bounds checks. score_fn
    # scores every response and reports the composite as the prediction.
    primary = next(iter(resolved.values()))
    result = optimize_inputs(
        primary,
        baseline,
        decision_vars,
        objective="maximize",
        constraints=constraints,
        fixed=fixed,
        method=search_method,
        n_starts=n_starts,
        max_evals=max_evals,
        seed=seed,
        group=None,
        expected_signs=expected_signs,
        _score_fn=score_fn,
    )
    result.history = _with_response_columns(result.history, names, list(fits), seen)
    best_key = tuple(result.best_inputs[column] for column in names)
    result.responses = {name: float(value) for name, value in seen[best_key].items()}
    scalar_vars = parse_decision_vars(decision_vars)
    for name, one in resolved.items():
        if one is not primary:
            result.warnings.extend(bounds_range_warnings(one, scalar_vars, label=name))
    scored = result.history["objective"] if "objective" in result.history else pd.Series([])
    scored = pd.to_numeric(scored, errors="coerce").dropna()
    if len(scored) and float(scored.max()) <= 0.0:
        result.warnings.append(
            "Every evaluated candidate scored a composite desirability of 0, so the "
            "returned inputs are not an optimum and a region scoring above 0 may still "
            "exist. Start from a baseline that scores above 0, or loosen the low/high "
            "limits."
        )
    return result


def _with_response_columns(
    history: pd.DataFrame,
    names: Sequence[str],
    responses: Sequence[str],
    seen: Dict[Tuple[Any, ...], Dict[str, float]],
) -> pd.DataFrame:
    """Add one ``pred_<response>`` column per fit, read from the scored candidates."""
    out = history.copy()
    keys = [tuple(record) for record in out[list(names)].itertuples(index=False, name=None)]
    for response in responses:
        out[f"pred_{response}"] = [seen.get(key, {}).get(response, np.nan) for key in keys]
    return out


def _parse_spec(name: str, spec: Any) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(
            f"desirability for {name!r} must be a dict with goal, low, and high; "
            f"got {type(spec).__name__}"
        )
    goal = spec.get("goal")
    if goal not in ("minimize", "maximize", "target"):
        raise ValueError(
            f"desirability for {name!r} goal must be 'minimize', 'maximize', or 'target', "
            f"got {goal!r}"
        )
    if "low" not in spec or "high" not in spec:
        raise ValueError(f"desirability for {name!r} needs both 'low' and 'high'")
    low = float(spec["low"])
    high = float(spec["high"])
    if high == low:
        raise ValueError(f"desirability for {name!r} needs low != high (got {low})")
    unknown = sorted(str(key) for key in set(spec) - _SPEC_KEYS)
    if unknown:
        _warnings.warn(
            f"desirability for {name!r} has unrecognised key(s) {unknown}, which are ignored. "
            f"Recognised keys: {sorted(_SPEC_KEYS)}.",
            UserWarning,
            stacklevel=3,
        )
    exponent = _spec_exponent(name, spec)
    if exponent <= 0:
        raise ValueError(f"desirability for {name!r} exponent must be positive, got {exponent}")
    target = spec.get("target")
    if goal == "target":
        if target is None:
            raise ValueError(f"desirability for {name!r} with goal='target' needs target=")
        target = float(target)
        if not low < target < high:
            raise ValueError(
                f"desirability for {name!r} needs low < target < high "
                f"(got low={low}, target={target}, high={high})"
            )
    return {
        "goal": goal,
        "low": low,
        "high": high,
        "exponent": exponent,
        "target": None if target is None else float(target),
    }


def _spec_exponent(name: str, spec: Dict[str, Any]) -> float:
    """``exponent`` with ``scale`` (the desirability2 spelling) as an alias."""
    if "scale" in spec and "exponent" in spec:
        if float(spec["scale"]) != float(spec["exponent"]):
            raise ValueError(
                f"desirability for {name!r} gives scale={spec['scale']!r} and "
                f"exponent={spec['exponent']!r}, which disagree. They are the same "
                "quantity: give one of them."
            )
    if "exponent" in spec:
        return float(spec["exponent"])
    if "scale" in spec:
        return float(spec["scale"])
    return 1.0


def _resolve_fits(fits: Dict[str, Any], group: Any) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """Resolve nested fits to one fitted group; return the fits and the columns to drop.

    A fit that is not nested is returned unchanged with nothing to drop.
    """
    nested = [name for name, one in fits.items() if is_nested(one)]
    if group is None:
        if nested:
            raise ValueError(
                f"optimize_desirability does not accept a nested fit without group= "
                f"(response {nested[0]!r}): one composite over several groups would need one "
                "shared decision vector for groups that each have their own decision. "
                "Pass group= to select one fitted group, or optimise one group's workflow. "
                "See the Composition section of the py_optimize docstring."
            )
        return dict(fits), {name: [] for name in fits}
    if not nested:
        raise ValueError(
            "group= was passed but the fit has no per-group models. "
            "Omit group for a single workflow fit."
        )
    resolved: Dict[str, Any] = {}
    drops: Dict[str, List[str]] = {}
    for name, one in fits.items():
        if not is_nested(one):
            resolved[name] = one
            drops[name] = []
            continue
        try:
            key = _resolve_group(one, group)
        except ValueError as exc:
            raise ValueError(f"response {name!r}: {exc}") from exc
        resolved[name] = one.group_fits[key]
        group_col = getattr(one, "group_col", None)
        drops[name] = [group_col] if group_col else []
    return resolved, drops


def _scoring_plan(
    names: List[str], scorer: Any, roll_forward: Any, history: Any
) -> Tuple[Dict[str, str], Dict[str, bool], Dict[str, Optional[pd.DataFrame]]]:
    """Per-response ``scorer``, ``roll_forward`` and ``history`` from scalars or dicts."""

    def spread(label: str, value: Any, default: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            unknown = sorted(str(key) for key in set(value) - set(names))
            if unknown:
                raise ValueError(
                    f"{label} names response(s) {unknown} that are not in fits "
                    f"(responses: {names})"
                )
            return {name: value.get(name, default) for name in names}
        return {name: value for name in names}

    scorers = spread("scorer", scorer, "predict")
    for value in scorers.values():
        if value not in _SCORERS:
            raise ValueError("scorer must be 'predict' or 'forecast', got " + repr(value))
    rolls = {
        name: bool(value) for name, value in spread("roll_forward", roll_forward, False).items()
    }
    histories: Dict[str, Optional[pd.DataFrame]] = {name: None for name in names}
    if history is not None:
        if isinstance(history, dict):
            unknown = sorted(str(key) for key in set(history) - set(names))
            if unknown:
                raise ValueError(
                    f"history names response(s) {unknown} that are not in fits "
                    f"(responses: {names})"
                )
            for name, frame in history.items():
                if not rolls[name]:
                    raise ValueError(
                        f"history= for response {name!r} is only used with "
                        "roll_forward=True for that response"
                    )
                histories[name] = frame
        else:
            if not any(rolls.values()):
                raise ValueError("history= is only used with roll_forward=True")
            for name in names:
                if rolls[name]:
                    histories[name] = history
    return scorers, rolls, histories


def _weights(names: List[str], weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    if weights is None:
        return {name: 1.0 for name in names}
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise ValueError(f"weights names responses that are not being optimised: {unknown}")
    used = {name: float(weights.get(name, 1.0)) for name in names}
    if any(value < 0 for value in used.values()):
        raise ValueError(f"desirability weights must be >= 0, got {used}")
    if sum(used.values()) <= 0:
        raise ValueError(f"desirability weights must sum to a positive number, got {used}")
    return used


def _composite(
    predictions: Dict[str, float],
    specs: Dict[str, Dict[str, Any]],
    weights: Dict[str, float],
) -> float:
    total = float(sum(weights.values()))
    log_sum = 0.0
    zero = False
    for name, spec in specs.items():
        ramp = derringer_desirability(
            pd.Series([float(predictions[name])]),
            spec["goal"],
            spec["low"],
            spec["high"],
            spec["exponent"],
            spec["target"],
        )
        score = float(ramp.iloc[0])
        weight = float(weights[name])
        if weight > 0.0 and score <= 0.0:
            zero = True
        log_sum += weight * float(np.log(max(score, 1e-12)))
    if zero:
        return 0.0
    return float(np.exp(log_sum / total))


def _optimize_desirability_horizon(
    fits: Dict[str, Any],
    specs: Dict[str, Dict[str, Any]],
    weights: Dict[str, float],
    decision_vars: Dict[str, Any],
    constraints: Any,
    fixed: Optional[Dict[str, Any]],
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    expected_signs: Optional[Dict[str, Any]],
    new_data: Any,
    reduce: str,
    drops: Dict[str, List[str]],
    scorers: Dict[str, str],
    rolls: Dict[str, bool],
    histories: Dict[str, Optional[pd.DataFrame]],
) -> OptimizeResult:
    """Search a shared decision path and maximise the reduced composite.

    ``fits`` holds one workflow per response (nested fits already resolved to a
    group). Each response is scored by ``predict`` or, through the same helper
    ``optimize_path`` uses, by ``forecast`` or a rolled lag.
    """
    refuse_non_scalar(method)
    if method not in ("auto", "differential_evolution"):
        raise ValueError(
            "method must be 'auto' or 'differential_evolution' for optimize_desirability, "
            f"got {method!r}."
        )
    if reduce not in _HORIZON_REDUCERS:
        allowed = ", ".join(_HORIZON_REDUCERS)
        raise ValueError(f"reduce must be one of {allowed}, got {reduce!r}")
    require_count("n_starts", n_starts)
    require_count("max_evals", max_evals)
    require_seed(seed)

    template = _horizon_frame(new_data)
    # Build every response's scorer first: it applies the raw-path refusal to the
    # default predict scorer and lets forecast / rolled responses through.
    external = {
        name: _external_path_scorer(
            one, template, reduce, scorers[name], rolls[name], None, histories[name]
        )
        for name, one in fits.items()
    }
    variables = expand_path_vars(decision_vars, horizon=len(template))
    names = list(dict.fromkeys(var.name for var in variables))
    for response, one in fits.items():
        assert_decision_allowed(one, names)
        rolled_lags = sorted(set(names) & set(getattr(external[response], "rolled_columns", ())))
        if rolled_lags:
            raise ValueError(
                f"{rolled_lags} are derived from the outcome and cannot be decision variables"
            )
    if fixed:
        overlap = sorted(set(fixed) & set(names))
        if overlap:
            raise ValueError(
                f"columns {overlap} are in both decision_vars and fixed; "
                "a column cannot be searched and held constant"
            )
    linear, callables, path_constraints = _split_horizon_constraints(constraints)
    known = list(template.columns) + names + list((fixed or {}).keys())
    assert_known_columns(linear, known)

    primary = next(iter(fits.values()))
    signs = resolve_expected_signs(primary, expected_signs)
    warnings: List[str] = []
    if not signs:
        warnings.append(NO_SIGNS_WARNING)
    log = _HorizonLog(variables, list(fits))
    for name, one in fits.items():
        warnings.extend(bounds_range_warnings(one, variables, label=name))

    def evaluate(vector: np.ndarray) -> float:
        projected = project_vector(np.asarray(vector, dtype=float), variables)
        frame = decode_path(projected, variables, new_data=template)
        if fixed:
            frame = frame.copy()
            for key, value in fixed.items():
                frame[key] = value
        viol = path_violation(frame, linear, callables, path_constraints)
        values = _path_values(frame, variables)
        try:
            predictions: Dict[str, float] = {}
            points: Dict[str, Optional[pd.DataFrame]] = {}
            for name, one in fits.items():
                predictions[name], points[name] = _score_response(
                    one, frame, external[name], reduce, drops[name]
                )
            value = _composite(predictions, specs, weights)
        except Exception as failure:
            log.errors.append((dict(values), failure))
            log.append(values, frame, np.nan, -np.inf, viol + 1.0)
            return 1e12 + float(viol)
        log.append(values, frame, value, value, viol, predictions, points)
        return float(-value + 1e6 * viol)

    origin = encode_path(template, variables)
    evaluate(origin)
    baseline_record = log.rows[0]
    if not np.isfinite(baseline_record["predicted"]):
        detail = ""
        if log.errors:
            _values, failure = log.errors[0]
            detail = f" {type(failure).__name__}: {failure}"
        raise ValueError(
            "predict() failed on the baseline path. new_data must include every "
            "column the fitted formula or recipe requires, other than decision_vars." + detail
        )
    baseline_predicted = float(baseline_record["predicted"])
    baseline_violation = float(baseline_record["violation"])
    if baseline_violation > FEASIBLE_ATOL:
        warnings.append(
            f"The baseline path violates the constraints (total violation "
            f"{baseline_violation:.4g}), so improvement is measured from an "
            "infeasible baseline."
        )

    bounds = search_bounds(variables)
    evaluate(np.array([lo for lo, _hi in bounds], dtype=float))
    evaluate(np.array([hi for _lo, hi in bounds], dtype=float))
    _polished, solver_success, de_warnings = _run_de(
        evaluate,
        variables,
        origin,
        int(n_starts),
        int(max_evals),
        None if seed is None else int(seed),
    )
    warnings.extend(de_warnings)
    record, used_infeasible = log.best()
    best_frame = log.frames[int(record["eval"])].reset_index(drop=True)
    best_inputs = {var.path_label: python_scalar(record[var.path_label]) for var in variables}
    predicted = float(record["predicted"])
    if log.errors:
        values, failure = log.errors[0]
        warnings.append(
            f"predict() failed on {len(log.errors)} candidate path(s), which were "
            f"recorded as infeasible. First failure at {values}: "
            f"{type(failure).__name__}: {str(failure)[:200]}"
        )
    if used_infeasible:
        warnings.append(
            "No feasible candidate was evaluated; the returned row is the least "
            "violating point and converged is False."
        )
    step0 = [var for var in variables if var.step in (None, 0)]
    baseline_values = {var.name: baseline_record[var.path_label] for var in step0}
    named_best = {var.name: best_inputs[var.path_label] for var in step0}
    scored = pd.to_numeric(log.frame()["objective"], errors="coerce").dropna()
    if len(scored) and float(scored.max()) <= 0.0:
        warnings.append(
            "Every evaluated candidate scored a composite desirability of 0, so the "
            "returned inputs are not an optimum and a region scoring above 0 may still "
            "exist. Start from a baseline that scores above 0, or loosen the low/high "
            "limits."
        )
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=predicted,
        baseline_predicted=baseline_predicted,
        improvement=improvement_of(predicted, baseline_predicted, "maximize", None),
        history=log.frame(),
        n_evals=len(log.rows),
        converged=bool((not used_infeasible) and solver_success),
        method="differential_evolution+polish",
        warnings=warnings,
        sign_check=build_sign_check(step0, baseline_values, named_best, signs),
        by_group=None,
        best_path=best_frame,
        solver_success=bool(solver_success),
        responses={name: float(record[f"pred_{name}"]) for name in fits},
        baseline_inputs={
            var.path_label: python_scalar(baseline_record[var.path_label]) for var in variables
        },
        path_predictions=_path_predictions(log.points[int(record["eval"])], list(fits)),
    )


def _score_response(
    fit: Any,
    frame: pd.DataFrame,
    external: Any,
    reduce: str,
    drop_columns: Sequence[str],
) -> Tuple[float, Optional[pd.DataFrame]]:
    """Reduced prediction of one response on a candidate path, and its step values."""
    if external is None:
        payload = frame.drop(columns=[c for c in drop_columns if c in frame.columns])
        points = point_frame(prediction_path(fit.predict(payload)))
        return float(score_horizon(points, reduce=reduce)), points
    scored = external(frame)
    prediction = getattr(scored, "frame", None)
    if isinstance(prediction, pd.DataFrame):
        points = point_frame(prediction)
        return float(score_horizon(points, reduce=reduce)), points
    return _reported_point(scored), None


def _path_predictions(
    points: Dict[str, Optional[pd.DataFrame]], responses: Sequence[str]
) -> Optional[pd.DataFrame]:
    """One ``.pred_<response>`` column per response, or None if a scorer kept no frame."""
    if any(points.get(name) is None for name in responses):
        return None
    return pd.DataFrame(
        {
            f".pred_{name}": points[name][".pred"].to_numpy(dtype=float)  # type: ignore[index]
            for name in responses
        }
    )


def _horizon_frame(new_data: Any) -> pd.DataFrame:
    """Copy a horizon frame, or reject one with no steps."""
    if isinstance(new_data, pd.DataFrame):
        frame = new_data.copy()
    else:
        try:
            frame = pd.DataFrame(new_data)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "new_data horizon must be a row frame with at least one step."
            ) from exc
    if len(frame) < 1:
        raise ValueError("new_data horizon must include at least one step; got a horizon of 0.")
    return frame.reset_index(drop=True)


def _split_horizon_constraints(
    constraints: Any,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Keep ramp and cumulative specs on the path; score the rest per row."""
    if constraints is None:
        linear, callables = parse_constraints(None)
        return linear, callables, []
    items = list(constraints) if isinstance(constraints, (list, tuple)) else [constraints]
    row_items: List[Any] = []
    path_items: List[Any] = []
    for item in items:
        if isinstance(item, dict) and item.get("type") in {"ramp", "cumulative"}:
            path_items.append(item)
        else:
            row_items.append(item)
    linear, callables = parse_constraints(row_items or None)
    return linear, callables, parse_path_constraints(path_items or None)


def _path_values(frame: pd.DataFrame, variables: Sequence[DecisionVar]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for var in variables:
        step = 0 if var.step is None else int(var.step)
        values[var.path_label] = python_scalar(frame.iloc[step][var.name])
    return values


class _HorizonLog:
    """Scored desirability paths, keyed by ``DecisionVar.path_label``."""

    def __init__(self, variables: Sequence[DecisionVar], responses: Sequence[str]) -> None:
        self.variables = list(variables)
        self.responses = list(responses)
        self.rows: List[Dict[str, Any]] = []
        self.frames: List[pd.DataFrame] = []
        self.points: List[Dict[str, Optional[pd.DataFrame]]] = []
        self.errors: List[Tuple[Dict[str, Any], Exception]] = []

    def append(
        self,
        values: Dict[str, Any],
        frame: pd.DataFrame,
        predicted: float,
        score: float,
        viol: float,
        responses: Optional[Dict[str, float]] = None,
        points: Optional[Dict[str, Optional[pd.DataFrame]]] = None,
    ) -> None:
        record: Dict[str, Any] = {
            "eval": len(self.rows),
            "feasible": bool(viol <= FEASIBLE_ATOL and np.isfinite(predicted)),
            "violation": float(viol),
            "predicted": float(predicted) if np.isfinite(predicted) else np.nan,
            "objective": float(score) if np.isfinite(score) else np.nan,
        }
        for name in self.responses:
            value = (responses or {}).get(name, np.nan)
            record[f"pred_{name}"] = float(value)
        for var in self.variables:
            record[var.path_label] = values.get(var.path_label)
        self.rows.append(record)
        self.frames.append(frame.copy())
        self.points.append(dict(points or {}))

    def frame(self) -> pd.DataFrame:
        if not self.rows:
            columns = ["eval", "feasible", "violation", "predicted", "objective"]
            columns.extend(f"pred_{name}" for name in self.responses)
            columns.extend(var.path_label for var in self.variables)
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(self.rows)

    def best(self) -> Tuple[Dict[str, Any], bool]:
        """Return ``(record, used_infeasible)`` for the best evaluated path."""
        feasible = [row for row in self.rows if row["feasible"] and np.isfinite(row["objective"])]
        pool = feasible or [row for row in self.rows if np.isfinite(row.get("predicted", np.nan))]
        if not pool:
            raise RuntimeError(
                "optimize_desirability could not evaluate any candidate path. "
                "Check that new_data contains every column predict() requires."
            )
        if feasible:
            pool.sort(key=lambda row: (-row["objective"], row["violation"], row["eval"]))
        else:
            pool.sort(key=lambda row: (row["violation"], -row["objective"], row["eval"]))
        return pool[0], not feasible
