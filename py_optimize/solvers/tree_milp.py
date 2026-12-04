"""MILP encoding of a fitted tree ensemble.

The formulation is Mišić's leaf encoding: one binary per leaf, exactly one
leaf per tree, and the decision vector lies in that leaf's box. The objective
uses the leaf values. The point returned to the caller is feasible for the
chosen cells, and ``predicted`` is ``fit.predict()`` of that point (recorded
by the caller). More than ``MAX_LEAVES`` leaves, or a solve that hits
``TIME_LIMIT_S``, raises ``ValueError``.

SciPy ``milp`` is the only solver. HistGradientBoosting is not encoded.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from py_hardhat import forge
from scipy.optimize import Bounds, LinearConstraint, milp

from py_optimize.constraints import LinearConstraint as UserLinear
from py_optimize.space import DecisionVar, snap_integer

MAX_LEAVES = 20_000
TIME_LIMIT_S = 30

_SKLEARN_MODELS = frozenset({"decision_tree", "rand_forest", "extra_trees", "bag_tree"})
_BOOST_ENGINES = frozenset({"xgboost", "lightgbm", "catboost"})
_SANITIZE = re.compile(r"[^\w]")
# HiGHS can return a point about 1e-7 outside a bound. Inset split faces by
# more than that so the returned point stays in the cell predict() uses.
_SPLIT_GAP = 1e-5


class _NotApplicable(ValueError):
    """The fit is outside ``tree_milp``. ``auto`` keeps the previous route."""


@dataclass
class _Leaf:
    lo: np.ndarray
    hi: np.ndarray
    value: float


def check_limits(n_leaves: int) -> None:
    """Raise when ``n_leaves`` is above the encoded-leaf cap."""
    if int(n_leaves) > MAX_LEAVES:
        raise ValueError(
            f"tree_milp refuses a fit with {int(n_leaves)} leaves; the limit is {MAX_LEAVES}"
        )


def solve_tree_milp(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[UserLinear],
    callables: Sequence[Any],
    objective: str,
    *,
    required: bool,
) -> Optional[Dict[str, Any]]:
    """Return a decision assignment, or ``None`` when ``auto`` should not use this engine.

    ``required=True`` (an explicit ``method='tree_milp'``) turns a scope miss
    into ``ValueError``. A leaf-cap or time-limit failure always raises.
    """
    try:
        return _assignment(fit, base, variables, linear, callables, objective)
    except _NotApplicable as exc:
        if required:
            raise ValueError(str(exc)) from exc
        return None


def _assignment(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[UserLinear],
    callables: Sequence[Any],
    objective: str,
) -> Dict[str, Any]:
    if objective == "target":
        raise _NotApplicable("tree_milp does not support objective='target'")
    if objective not in ("maximize", "minimize"):
        raise _NotApplicable(
            f"tree_milp does not support objective={objective!r}; use 'maximize' or 'minimize'"
        )
    if callables:
        raise _NotApplicable("tree_milp does not support a callable constraint")
    if any(var.name == "Intercept" for var in variables):
        raise _NotApplicable("Intercept is not a decision variable for tree_milp")
    if any(var.kind == "categorical" for var in variables):
        raise _NotApplicable("tree_milp does not support a categorical decision")
    _require_eligible(fit)

    names, trees = _encode(fit)
    _require_untransformed(fit, base, variables, names)
    check_limits(sum(len(group) for group in trees))
    baseline = _aligned_row(fit, base, names)
    lo, hi, integers = _global_bounds(names, baseline, variables)
    leaves = _clip_trees(trees, lo, hi, integers)
    if any(len(group) < 1 for group in leaves):
        raise ValueError("tree_milp found no feasible leaf inside the decision bounds")
    point = _solve(names, lo, hi, integers, leaves, linear, variables, base, objective)
    assignment: Dict[str, Any] = {}
    index = {name: i for i, name in enumerate(names)}
    for var in variables:
        value = float(point[index[var.name]])
        if var.kind == "integer":
            assignment[var.name] = snap_integer(value, var.low, var.high)
        else:
            assignment[var.name] = float(np.clip(value, float(var.low), float(var.high)))
    return assignment


def _require_eligible(fit: Any) -> None:
    spec = getattr(getattr(fit, "fit", None), "spec", None)
    model_type = getattr(spec, "model_type", None)
    engine = getattr(spec, "engine", None)
    mode = getattr(spec, "mode", "regression")
    if mode not in (None, "regression"):
        raise _NotApplicable(f"{model_type} mode {mode!r} is not an eligible tree_milp model")
    if model_type in _SKLEARN_MODELS:
        return
    if model_type == "boost_tree" and engine in _BOOST_ENGINES:
        return
    label = f"{model_type}/{engine}" if engine else str(model_type)
    raise _NotApplicable(f"{label} is not an eligible tree_milp model")


def _encode(fit: Any) -> Tuple[List[str], List[List[_Leaf]]]:
    model = fit.fit.fit_data["model"]
    engine = getattr(fit.fit.spec, "engine", None)
    model_type = fit.fit.spec.model_type
    if model_type in _SKLEARN_MODELS:
        names = [str(name) for name in (fit.fit.fit_data.get("feature_names") or [])]
        if not names:
            names = [str(name) for name in getattr(model, "feature_names_in_", [])]
        if not names:
            raise _NotApplicable("tree_milp could not read the sklearn feature names")
        return _encode_sklearn(model, names)
    if engine == "xgboost":
        return _encode_xgboost(model)
    if engine == "lightgbm":
        return _encode_lightgbm(model)
    if engine == "catboost":
        return _encode_catboost(model)
    raise _NotApplicable(f"{model_type}/{engine} is not an eligible tree_milp model")


def _encode_sklearn(model: Any, names: Sequence[str]) -> Tuple[List[str], List[List[_Leaf]]]:
    span = _open_span(len(names))
    if hasattr(model, "estimators_"):
        estimators = [est for est in list(model.estimators_) if hasattr(est, "tree_")]
        maps = getattr(model, "estimators_features_", None)
        weight = 1.0 / float(len(estimators) or 1)
        trees = []
        for index, estimator in enumerate(estimators):
            feature_map = None
            if maps is not None:
                feature_map = [int(slot) for slot in np.asarray(maps[index]).ravel()]
            trees.append(_sklearn_leaves(estimator.tree_, span[0], span[1], weight, feature_map))
        return list(names), trees
    return list(names), [_sklearn_leaves(model.tree_, span[0], span[1], 1.0, None)]


def _encode_xgboost(model: Any) -> Tuple[List[str], List[List[_Leaf]]]:
    booster = model.get_booster()
    names = [str(name) for name in (booster.feature_names or [])]
    if not names:
        raise _NotApplicable("tree_milp could not read the xgboost feature names")
    span = _open_span(len(names))
    trees: List[List[_Leaf]] = []
    for dumped in booster.get_dump(dump_format="json"):
        node = json.loads(dumped)
        trees.append(_xgboost_leaves(node, span[0], span[1], names))
    return names, trees


def _encode_lightgbm(model: Any) -> Tuple[List[str], List[List[_Leaf]]]:
    dumped = model.booster_.dump_model()
    names = [str(name) for name in dumped.get("feature_names") or []]
    if not names:
        raise _NotApplicable("tree_milp could not read the lightgbm feature names")
    span = _open_span(len(names))
    trees = [
        _lightgbm_leaves(info["tree_structure"], span[0], span[1]) for info in dumped["tree_info"]
    ]
    return names, trees


def _encode_catboost(model: Any) -> Tuple[List[str], List[List[_Leaf]]]:
    names = [str(name) for name in (getattr(model, "feature_names_", None) or [])]
    if not names:
        raise _NotApplicable("tree_milp could not read the catboost feature names")
    scale = float(model.get_scale_and_bias()[0])
    # Windows cannot reopen a NamedTemporaryFile that is still open.
    handle = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    try:
        handle.close()
        model.save_model(handle.name, format="json")
        with open(handle.name) as stored:
            raw = json.load(stored)
    finally:
        os.unlink(handle.name)
    span = _open_span(len(names))
    trees = [
        _catboost_leaves(tree, span[0], span[1], scale) for tree in raw.get("oblivious_trees") or []
    ]
    return names, trees


def _open_span(n_features: int) -> Tuple[np.ndarray, np.ndarray]:
    return np.full(n_features, -np.inf), np.full(n_features, np.inf)


def _sklearn_leaves(
    tree: Any,
    lo: np.ndarray,
    hi: np.ndarray,
    weight: float,
    feature_map: Optional[Sequence[int]],
) -> List[_Leaf]:
    found: List[_Leaf] = []

    def walk(node: int, box_lo: np.ndarray, box_hi: np.ndarray) -> None:
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left < 0:
            found.append(_Leaf(box_lo, box_hi, weight * float(np.ravel(tree.value[node])[0])))
            return
        local = int(tree.feature[node])
        feat = local if feature_map is None else int(feature_map[local])
        thr = float(tree.threshold[node])
        lo_left, hi_left = box_lo.copy(), box_hi.copy()
        lo_right, hi_right = box_lo.copy(), box_hi.copy()
        hi_left[feat] = min(hi_left[feat], thr)
        lo_right[feat] = max(lo_right[feat], float(np.nextafter(thr, np.inf)))
        walk(left, lo_left, hi_left)
        walk(right, lo_right, hi_right)

    walk(0, lo.copy(), hi.copy())
    return found


def _xgboost_leaves(
    node: Dict[str, Any], lo: np.ndarray, hi: np.ndarray, names: Sequence[str]
) -> List[_Leaf]:
    found: List[_Leaf] = []

    def walk(current: Dict[str, Any], box_lo: np.ndarray, box_hi: np.ndarray) -> None:
        if "leaf" in current:
            found.append(_Leaf(box_lo, box_hi, float(current["leaf"])))
            return
        children = {int(child["nodeid"]): child for child in current.get("children") or []}
        split = current["split"]
        feat = names.index(str(split)) if str(split) in names else int(split)
        thr = float(current["split_condition"])
        lo_yes, hi_yes = box_lo.copy(), box_hi.copy()
        lo_no, hi_no = box_lo.copy(), box_hi.copy()
        # ``yes`` is the branch ``feature < threshold``.
        hi_yes[feat] = min(hi_yes[feat], float(np.nextafter(thr, -np.inf)))
        lo_no[feat] = max(lo_no[feat], thr)
        walk(children[int(current["yes"])], lo_yes, hi_yes)
        walk(children[int(current["no"])], lo_no, hi_no)

    walk(node, lo.copy(), hi.copy())
    return found


def _lightgbm_leaves(node: Dict[str, Any], lo: np.ndarray, hi: np.ndarray) -> List[_Leaf]:
    found: List[_Leaf] = []

    def walk(current: Dict[str, Any], box_lo: np.ndarray, box_hi: np.ndarray) -> None:
        if "leaf_value" in current:
            found.append(_Leaf(box_lo, box_hi, float(current["leaf_value"])))
            return
        feat = int(current["split_feature"])
        thr = float(current["threshold"])
        decision = str(current.get("decision_type") or "<=")
        lo_left, hi_left = box_lo.copy(), box_hi.copy()
        lo_right, hi_right = box_lo.copy(), box_hi.copy()
        if decision == "<=":
            hi_left[feat] = min(hi_left[feat], thr)
            lo_right[feat] = max(lo_right[feat], float(np.nextafter(thr, np.inf)))
        else:
            hi_left[feat] = min(hi_left[feat], float(np.nextafter(thr, -np.inf)))
            lo_right[feat] = max(lo_right[feat], thr)
        walk(current["left_child"], lo_left, hi_left)
        walk(current["right_child"], lo_right, hi_right)

    walk(node, lo.copy(), hi.copy())
    return found


def _catboost_leaves(
    tree: Dict[str, Any], lo: np.ndarray, hi: np.ndarray, scale: float
) -> List[_Leaf]:
    splits = list(tree.get("splits") or [])
    found: List[_Leaf] = []
    for index, raw_value in enumerate(tree.get("leaf_values") or []):
        box_lo, box_hi = lo.copy(), hi.copy()
        feasible = True
        for bit, split in enumerate(splits):
            if str(split.get("split_type") or "FloatFeature") != "FloatFeature":
                raise _NotApplicable("tree_milp only encodes CatBoost float splits")
            feat = int(split["float_feature_index"])
            border = float(split["border"])
            if (index >> bit) & 1:
                box_lo[feat] = max(box_lo[feat], float(np.nextafter(border, np.inf)))
            else:
                box_hi[feat] = min(box_hi[feat], border)
            if box_lo[feat] > box_hi[feat]:
                feasible = False
                break
        if feasible:
            value = raw_value[0] if isinstance(raw_value, (list, tuple)) else raw_value
            found.append(_Leaf(box_lo, box_hi, scale * float(value)))
    return found


def _clip_trees(
    trees: Sequence[Sequence[_Leaf]],
    lo: np.ndarray,
    hi: np.ndarray,
    integers: Sequence[int],
) -> List[List[_Leaf]]:
    """Intersect each leaf with the decision bounds and drop empty cells."""
    clipped: List[List[_Leaf]] = []
    integer_set = set(integers)
    for group in trees:
        kept: List[_Leaf] = []
        for leaf in group:
            box_lo = np.maximum(leaf.lo, lo)
            box_hi = np.minimum(leaf.hi, hi)
            feasible = True
            for feat in range(box_lo.size):
                if abs(float(lo[feat]) - float(hi[feat])) <= 1e-12:
                    # A pinned input has no interior. Keep the leaf iff it contains it.
                    pinned = float(lo[feat])
                    raw_lo = float(leaf.lo[feat]) if np.isfinite(leaf.lo[feat]) else -np.inf
                    raw_hi = float(leaf.hi[feat]) if np.isfinite(leaf.hi[feat]) else np.inf
                    if pinned < raw_lo - 1e-9 or pinned > raw_hi + 1e-9:
                        feasible = False
                        break
                    box_lo[feat] = pinned
                    box_hi[feat] = pinned
                    continue
                if feat in integer_set:
                    box_lo[feat] = np.ceil(box_lo[feat])
                    box_hi[feat] = np.floor(box_hi[feat])
                    continue
                if np.isfinite(leaf.lo[feat]):
                    box_lo[feat] = max(float(box_lo[feat]), float(leaf.lo[feat]) + _SPLIT_GAP)
                if np.isfinite(leaf.hi[feat]):
                    box_hi[feat] = min(float(box_hi[feat]), float(leaf.hi[feat]) - _SPLIT_GAP)
            if not feasible:
                continue
            if np.any(~np.isfinite(box_lo)) or np.any(~np.isfinite(box_hi)):
                continue
            if np.any(box_lo > box_hi + 1e-12):
                continue
            kept.append(_Leaf(box_lo, box_hi, leaf.value))
        clipped.append(kept)
    return clipped


def _global_bounds(
    names: Sequence[str],
    baseline: np.ndarray,
    variables: Sequence[DecisionVar],
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    lo = baseline.astype(float).copy()
    hi = baseline.astype(float).copy()
    index = {name: i for i, name in enumerate(names)}
    integers: List[int] = []
    for var in variables:
        slot = index[var.name]
        lo[slot] = float(var.low)
        hi[slot] = float(var.high)
        if var.kind == "integer":
            integers.append(slot)
            lo[slot] = np.ceil(lo[slot])
            hi[slot] = np.floor(hi[slot])
    return lo, hi, integers


def _solve(
    names: Sequence[str],
    lo: np.ndarray,
    hi: np.ndarray,
    integers: Sequence[int],
    trees: Sequence[Sequence[_Leaf]],
    linear: Sequence[UserLinear],
    variables: Sequence[DecisionVar],
    base: Dict[str, Any],
    objective: str,
) -> np.ndarray:
    n_features = len(names)
    groups = [list(group) for group in trees]
    n_leaves = sum(len(group) for group in groups)
    n_vars = n_features + n_leaves
    sign = -1.0 if objective == "maximize" else 1.0
    cost = np.zeros(n_vars, dtype=float)
    var_lo = np.zeros(n_vars, dtype=float)
    var_hi = np.ones(n_vars, dtype=float)
    var_lo[:n_features] = lo
    var_hi[:n_features] = hi
    integrality = np.zeros(n_vars, dtype=int)
    for slot in integers:
        integrality[slot] = 1
    integrality[n_features:] = 1

    rows: List[np.ndarray] = []
    row_lo: List[float] = []
    row_hi: List[float] = []
    cursor = n_features
    for group in groups:
        choice = np.zeros(n_vars, dtype=float)
        choice[cursor : cursor + len(group)] = 1.0
        rows.append(choice)
        row_lo.append(1.0)
        row_hi.append(1.0)
        for feat in range(n_features):
            lower = np.zeros(n_vars, dtype=float)
            upper = np.zeros(n_vars, dtype=float)
            lower[feat] = 1.0
            upper[feat] = -1.0
            for offset, leaf in enumerate(group):
                lower[cursor + offset] = -float(leaf.lo[feat])
                upper[cursor + offset] = float(leaf.hi[feat])
            rows.append(lower)
            row_lo.append(0.0)
            row_hi.append(np.inf)
            rows.append(upper)
            row_lo.append(0.0)
            row_hi.append(np.inf)
        for offset, leaf in enumerate(group):
            cost[cursor + offset] = sign * float(leaf.value)
        cursor += len(group)

    for spec in linear:
        coef = np.zeros(n_vars, dtype=float)
        constant = 0.0
        for name, weight in spec.coef.items():
            if name in names and name in {var.name for var in variables}:
                coef[names.index(name)] += float(weight)
            else:
                if name not in base:
                    raise _NotApplicable(f"tree_milp cannot place {name!r} in the leaf encoding")
                constant += float(weight) * float(base[name])
        # lb <= coef·x + constant <= ub
        rows.append(coef)
        row_lo.append(-np.inf if spec.lb is None else float(spec.lb) - constant)
        row_hi.append(np.inf if spec.ub is None else float(spec.ub) - constant)

    result = milp(
        cost,
        integrality=integrality,
        bounds=Bounds(var_lo, var_hi),
        constraints=LinearConstraint(np.vstack(rows), row_lo, row_hi),
        options={"time_limit": float(TIME_LIMIT_S), "disp": False},
    )
    if not bool(getattr(result, "success", False)):
        message = str(getattr(result, "message", "") or "solver failed")
        if "time" in message.lower():
            raise ValueError(f"tree_milp did not finish within {TIME_LIMIT_S} seconds ({message})")
        raise ValueError(f"tree_milp could not solve the leaf encoding ({message})")
    point = np.asarray(result.x[:n_features], dtype=float)
    chosen = np.asarray(result.x[n_features:], dtype=float)
    box_lo = np.array(lo, dtype=float, copy=True)
    box_hi = np.array(hi, dtype=float, copy=True)
    offset = 0
    for group in groups:
        leaf = group[int(np.argmax(chosen[offset : offset + len(group)]))]
        box_lo = np.maximum(box_lo, leaf.lo)
        box_hi = np.minimum(box_hi, leaf.hi)
        offset += len(group)
    if np.all(np.isfinite(box_lo)) and np.all(np.isfinite(box_hi)) and np.all(box_lo <= box_hi):
        point = np.minimum(box_hi, np.maximum(box_lo, point))
    return point


def _require_untransformed(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    names: Sequence[str],
) -> None:
    """A decision column must move exactly one model feature, by the same amount."""
    origin = _aligned_row(fit, base, names)
    name_set = set(names)
    for var in variables:
        if var.name not in name_set:
            raise _NotApplicable(f"{var.name} is a transformed column, so tree_milp does not apply")
        if var.fixed:
            continue
        delta = 1.0 if var.kind == "integer" else 1e-3
        bumped = dict(base)
        current = float(base.get(var.name, origin[names.index(var.name)]))
        bumped[var.name] = current + delta
        try:
            moved = _aligned_row(fit, bumped, names)
        except Exception as exc:
            raise _NotApplicable(
                f"{var.name} is a transformed column, so tree_milp does not apply"
            ) from exc
        change = moved - origin
        touched = [names[i] for i, step in enumerate(change) if abs(float(step)) > 1e-8]
        own = float(change[names.index(var.name)])
        if touched != [var.name] or abs(own - delta) > 1e-6:
            raise _NotApplicable(f"{var.name} is a transformed column, so tree_milp does not apply")


def _aligned_row(fit: Any, row: Dict[str, Any], names: Sequence[str]) -> np.ndarray:
    frame = pd.DataFrame([row])
    pre = getattr(fit, "pre", None)
    if pre is not None and not isinstance(pre, str) and hasattr(pre, "bake"):
        frame = pre.bake(frame)
    predictors = forge(frame, fit.fit.blueprint).predictors.copy()
    if "Intercept" in predictors.columns and "Intercept" not in names:
        predictors = predictors.drop(columns=["Intercept"])
    sanitized = [_SANITIZE.sub("_", str(column)) for column in predictors.columns]
    if list(predictors.columns) != list(names) and sanitized != list(predictors.columns):
        predictors.columns = sanitized
    elif sanitized == list(names) and list(predictors.columns) != list(names):
        predictors.columns = sanitized
    missing = [name for name in names if name not in predictors.columns]
    if missing:
        raise _NotApplicable(f"{missing[0]} is a transformed column, so tree_milp does not apply")
    ordered = predictors.loc[:, list(names)]
    return np.asarray(ordered.iloc[0], dtype=float)
