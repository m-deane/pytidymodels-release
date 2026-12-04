"""
Public rule extraction for fitted tree models (lorax ``extract_rules`` /
``active_predictors`` analogue).

``extract_rules(fit, tree=0)`` returns one row per terminal node of one tree
(or one row per rule/linear term for ``rule_fit``) with the root-to-leaf path
written as a readable logical expression such as ``x1 > 0.25 & x3 <= 1.5``.
``active_predictors(fit)`` returns the predictors that are actually used in at
least one split (over every tree of an ensemble, or one tree via ``tree=``).

Supported fits (``ModelFit`` or ``WorkflowFit``):

* ``decision_tree`` (sklearn)
* ``rand_forest`` / ``extra_trees`` / ``bag_tree`` (sklearn; per-tree via ``tree=``)
* ``boost_tree`` with the ``xgboost``, ``lightgbm`` or ``catboost`` engine
  (parsed from the booster's own model dump)
* ``rule_fit`` (imodels; returns its fitted rule table)
* ``cubist_rules`` / ``C5_rules`` (return the engine's own fitted rule table)

Rule text uses the original (pre-sanitisation) predictor names. Names that are
not plain Python identifiers are wrapped in backticks so the rule text can be
evaluated directly with ``DataFrame.eval`` / ``DataFrame.query``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "extract_rules",
    "active_predictors",
    "num_trees",
    "rect_split_to_expr",
    "combine_rule_elements",
    "rule_expression",
    "num_ensemble_members",
]

_SKLEARN_SINGLE = {"decision_tree"}
_SKLEARN_ENSEMBLE = {"rand_forest", "extra_trees", "bag_tree"}
_BOOST_ENGINES = {"xgboost", "lightgbm", "catboost"}

_RULE_COLUMNS = ["tree", "rule_id", "rule", "value", "n", "support"]


# ---------------------------------------------------------------------------
# Fit resolution and name mapping
# ---------------------------------------------------------------------------


def _resolve_model_fit(fit):
    """Return the underlying parsnip ``ModelFit`` for a ModelFit or WorkflowFit."""
    from py_parsnip.model_spec import ModelFit

    if isinstance(fit, ModelFit):
        return fit
    inner = getattr(fit, "fit", None)
    if isinstance(inner, ModelFit):
        return inner
    if hasattr(fit, "group_fits") or hasattr(fit, "fits"):
        raise TypeError(
            "extract_rules/active_predictors take a single ModelFit or WorkflowFit; "
            "for a nested fit pass one group's fit (e.g. nested.group_fits[group])."
        )
    raise TypeError(
        "extract_rules/active_predictors expect a ModelFit or WorkflowFit, got "
        "{0}".format(type(fit).__name__)
    )


def _model_kind(mfit) -> str:
    """Classify the fit into one of the supported extraction paths."""
    model_type = mfit.spec.model_type
    engine = mfit.spec.engine
    if model_type in _SKLEARN_SINGLE and engine == "sklearn":
        return "sklearn_tree"
    if model_type in _SKLEARN_ENSEMBLE and engine == "sklearn":
        return "sklearn_ensemble"
    if model_type == "boost_tree" and engine in _BOOST_ENGINES:
        return engine
    if model_type == "rule_fit":
        return "rule_fit"
    if model_type in ("cubist_rules", "C5_rules"):
        return "rule_table"
    raise ValueError(
        "extract_rules/active_predictors support tree models only: decision_tree, "
        "rand_forest, extra_trees, bag_tree (sklearn engine), boost_tree (xgboost, "
        "lightgbm, catboost engines), rule_fit, cubist_rules and C5_rules. "
        "Got model_type={0!r}, "
        "engine={1!r}.".format(model_type, engine)
    )


def _training_columns(mfit) -> List[str]:
    """Column names exactly as the backend saw them."""
    names = mfit.fit_data.get("feature_names")
    if names is None:
        x_train = mfit.fit_data.get("X_train")
        if x_train is not None and hasattr(x_train, "columns"):
            names = x_train.columns
    if names is None:
        raise ValueError("The fit does not record its training feature names.")
    return [str(name) for name in names]


def _original_names(mfit, columns: Sequence[str]) -> List[str]:
    """Map backend column names back to the original (pre-sanitisation) names."""
    blueprint = getattr(mfit, "blueprint", None)
    order = getattr(blueprint, "column_order", None)
    if order is not None and len(order) == len(columns):
        return [str(name) for name in order]
    from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names

    if order is not None:
        lookup = {}
        for original in order:
            lookup.setdefault(sanitize_feature_names([str(original)])[0], str(original))
        return [lookup.get(col, col) for col in columns]
    return list(columns)


def _quote(name: str) -> str:
    if name.isidentifier():
        return name
    return "`{0}`".format(name.replace("`", ""))


def _number(value: float) -> str:
    return repr(float(value))


# ---------------------------------------------------------------------------
# Path -> readable rule text
# ---------------------------------------------------------------------------


class _Path:
    """Accumulates split conditions along a root-to-leaf path.

    Numeric conditions are merged per feature into the tightest lower/upper
    bound so ``x1 > 0 & x1 > 1`` is reported as ``x1 > 1``. Each bound keeps
    its own comparison operator (``<`` / ``<=`` / ``>`` / ``>=``) because the
    backends differ (sklearn/lightgbm/catboost send ``x <= t`` left, xgboost
    sends ``x < t`` left).
    """

    def __init__(self) -> None:
        self.order: List[str] = []
        self.lower: Dict[str, Tuple[float, str]] = {}
        self.upper: Dict[str, Tuple[float, str]] = {}
        self.sets: List[Tuple[str, str]] = []

    def copy(self) -> "_Path":
        other = _Path()
        other.order = list(self.order)
        other.lower = dict(self.lower)
        other.upper = dict(self.upper)
        other.sets = list(self.sets)
        return other

    def _touch(self, name: str) -> None:
        if name not in self.order:
            self.order.append(name)

    def add(self, name: str, op: str, threshold: float) -> "_Path":
        new = self.copy()
        new._touch(name)
        threshold = float(threshold)
        if op in (">", ">="):
            current = new.lower.get(name)
            if current is None or threshold > current[0] or (threshold == current[0] and op == ">"):
                new.lower[name] = (threshold, op)
        else:
            current = new.upper.get(name)
            if current is None or threshold < current[0] or (threshold == current[0] and op == "<"):
                new.upper[name] = (threshold, op)
        return new

    def add_text(self, name: str, text: str) -> "_Path":
        new = self.copy()
        new._touch(name)
        new.sets.append((name, text))
        return new

    def empty(self) -> bool:
        """True when the merged bounds describe an empty interval."""
        for name, (low, low_op) in self.lower.items():
            if name in self.upper:
                high, high_op = self.upper[name]
                if low > high:
                    return True
                if low == high and not (low_op == ">=" and high_op == "<="):
                    return True
        return False

    def text(self) -> str:
        parts: List[str] = []
        for name in self.order:
            label = _quote(name)
            if name in self.lower:
                value, op = self.lower[name]
                parts.append("{0} {1} {2}".format(label, op, _number(value)))
            if name in self.upper:
                value, op = self.upper[name]
                parts.append("{0} {1} {2}".format(label, op, _number(value)))
            for set_name, set_text in self.sets:
                if set_name == name:
                    parts.append(set_text)
        return " & ".join(parts) if parts else "TRUE"


def _rules_frame(rows: List[Dict[str, Any]], total: Optional[float]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=_RULE_COLUMNS)
    if total and total > 0:
        frame["support"] = frame["n"].astype(float) / float(total)
    else:
        frame["support"] = np.nan
    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# sklearn tree_ walker
# ---------------------------------------------------------------------------


def _sklearn_estimators(mfit) -> Tuple[List[Any], List[List[str]]]:
    """Return per-tree estimators and the feature names each tree indexes."""
    model = mfit.fit_data["model"]
    names = _original_names(mfit, _training_columns(mfit))
    if hasattr(model, "tree_"):
        return [model], [names]
    estimators = list(getattr(model, "estimators_", []))
    if not estimators:
        raise ValueError("The fitted ensemble has no trees.")
    subsets = getattr(model, "estimators_features_", None)
    tree_names: List[List[str]] = []
    for index, estimator in enumerate(estimators):
        if not hasattr(estimator, "tree_"):
            raise ValueError(
                "bag_tree base estimator {0} is not a decision tree; rule "
                "extraction needs tree base learners.".format(type(estimator).__name__)
            )
        if subsets is not None:
            tree_names.append([names[int(i)] for i in subsets[index]])
        else:
            tree_names.append(names)
    return estimators, tree_names


def _sklearn_leaf_value(estimator, tree, node: int, classification: bool):
    values = tree.value[node]
    if classification:
        classes = list(getattr(estimator, "classes_", []))
        best = int(np.argmax(values[0]))
        return classes[best] if classes else best
    flat = np.asarray(values).ravel()
    if flat.size == 1:
        return float(flat[0])
    return [float(v) for v in flat]


def _sklearn_rules(estimator, names: List[str], classification: bool, tree_index: int):
    tree = estimator.tree_
    rows: List[Dict[str, Any]] = []
    stack: List[Tuple[int, _Path]] = [(0, _Path())]
    while stack:
        node, path = stack.pop()
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left < 0 or right < 0:
            rows.append(
                {
                    "tree": tree_index,
                    "rule_id": int(node),
                    "rule": path.text(),
                    "value": _sklearn_leaf_value(estimator, tree, node, classification),
                    "n": int(tree.n_node_samples[node]),
                }
            )
            continue
        name = names[int(tree.feature[node])]
        threshold = float(tree.threshold[node])
        stack.append((right, path.add(name, ">", threshold)))
        stack.append((left, path.add(name, "<=", threshold)))
    rows.sort(key=lambda row: row["rule_id"])
    return rows, int(tree.n_node_samples[0])


def _sklearn_used(estimator, names: List[str]) -> set:
    feature = estimator.tree_.feature
    return {names[int(i)] for i in feature if int(i) >= 0}


# ---------------------------------------------------------------------------
# xgboost
# ---------------------------------------------------------------------------


def _xgb_mapping(mfit, booster) -> Dict[str, str]:
    """Booster feature name -> original (pre-sanitisation) predictor name."""
    columns = list(booster.feature_names or _training_columns(mfit))
    originals = _original_names(mfit, _training_columns(mfit))
    mapping = dict(zip(_training_columns(mfit), originals))
    for col in columns:
        mapping.setdefault(col, col)
    # Boosters trained without names report f0, f1, ...
    for index, original in enumerate(originals):
        mapping.setdefault("f{0}".format(index), original)
    return mapping


def _xgb_trees(mfit) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, str]]:
    """Trees from the booster's JSON model, with exact float32 split conditions.

    ``trees_to_dataframe`` reads the text dump, which rounds cut points to 8 significant
    digits and can move a training row across a split. The JSON model carries the cut
    points at full float32 precision.
    """
    model = mfit.fit_data["model"]
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    raw = json.loads(bytes(booster.save_raw("json")))
    gb = raw["learner"]["gradient_booster"]
    if "gbtree" in gb:  # dart wraps the tree booster one level deeper
        gb = gb["gbtree"]
    names = list(booster.feature_names or [])
    if not names:
        n_feat = int(raw["learner"]["learner_model_param"]["num_feature"])
        names = ["f{0}".format(i) for i in range(n_feat)]
    return gb["model"]["trees"], names, _xgb_mapping(mfit, booster)


def _xgb_tree_categories(tree: Dict[str, Any]) -> Dict[int, List[int]]:
    """Node id -> categories sent to the right child, for categorical splits."""
    out: Dict[int, List[int]] = {}
    nodes = tree.get("categories_nodes") or []
    starts = tree.get("categories_segments") or []
    sizes = tree.get("categories_sizes") or []
    flat = tree.get("categories") or []
    for node, start, size in zip(nodes, starts, sizes):
        out[int(node)] = [int(c) for c in flat[int(start) : int(start) + int(size)]]
    return out


def _xgb_tree_count(mfit) -> int:
    return len(_xgb_trees(mfit)[0])


def _xgb_rules(mfit, tree_index: int):
    trees, names, mapping = _xgb_trees(mfit)
    tree = trees[tree_index]
    left, right = tree["left_children"], tree["right_children"]
    cats = _xgb_tree_categories(tree)
    rows: List[Dict[str, Any]] = []
    stack: List[Tuple[int, _Path]] = [(0, _Path())]
    while stack:
        node, path = stack.pop()
        if left[node] == -1:
            rows.append(
                {
                    "tree": tree_index,
                    "rule_id": node,
                    "rule": path.text(),
                    "value": float(tree["split_conditions"][node]),
                    "n": float(tree["sum_hessian"][node]),
                }
            )
            continue
        raw_name = names[int(tree["split_indices"][node])]
        name = mapping.get(raw_name, raw_name)
        if node in cats:
            listed = ", ".join(str(c) for c in cats[node])
            stack.append(
                (left[node], path.add_text(name, "{0} not in [{1}]".format(_quote(name), listed)))
            )
            stack.append(
                (right[node], path.add_text(name, "{0} in [{1}]".format(_quote(name), listed)))
            )
            continue
        split = float(np.float32(tree["split_conditions"][node]))
        # xgboost sends x < split down the left ("yes") branch
        stack.append((right[node], path.add(name, ">=", split)))
        stack.append((left[node], path.add(name, "<", split)))
    rows.sort(key=lambda row: row["rule_id"])
    return rows, float(tree["sum_hessian"][0])


def _xgb_used(mfit, tree_index: Optional[int]) -> set:
    trees, names, mapping = _xgb_trees(mfit)
    selected = trees if tree_index is None else [trees[tree_index]]
    used = set()
    for tree in selected:
        for node, child in enumerate(tree["left_children"]):
            if child != -1:
                raw_name = names[int(tree["split_indices"][node])]
                used.add(mapping.get(raw_name, raw_name))
    return used


# ---------------------------------------------------------------------------
# lightgbm
# ---------------------------------------------------------------------------


def _lgb_dump(mfit) -> Tuple[Dict[str, Any], List[str]]:
    model = mfit.fit_data["model"]
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    originals = _original_names(mfit, _training_columns(mfit))
    if len(originals) != len(dump.get("feature_names", originals)):
        originals = [str(n) for n in dump["feature_names"]]
    return dump, originals


def _lgb_walk(node: Dict[str, Any], path: _Path, names, tree_index, rows) -> None:
    if "split_feature" not in node:
        rows.append(
            {
                "tree": tree_index,
                "rule_id": int(node.get("leaf_index", 0)),
                "rule": path.text(),
                "value": float(node.get("leaf_value", 0.0)),
                "n": int(node.get("leaf_count", 0)),
            }
        )
        return
    name = names[int(node["split_feature"])]
    decision = node.get("decision_type", "<=")
    if decision == "==":
        cats = str(node["threshold"]).replace("||", ", ")
        left = path.add_text(name, "{0} in [{1}]".format(_quote(name), cats))
        right = path.add_text(name, "{0} not in [{1}]".format(_quote(name), cats))
    else:
        threshold = float(node["threshold"])
        left = path.add(name, "<=", threshold)
        right = path.add(name, ">", threshold)
    _lgb_walk(node["left_child"], left, names, tree_index, rows)
    _lgb_walk(node["right_child"], right, names, tree_index, rows)


def _lgb_rules(mfit, tree_index: int):
    dump, names = _lgb_dump(mfit)
    info = dump["tree_info"][tree_index]
    structure = info["tree_structure"]
    rows: List[Dict[str, Any]] = []
    _lgb_walk(structure, _Path(), names, tree_index, rows)
    rows.sort(key=lambda row: row["rule_id"])
    total = structure.get("internal_count", structure.get("leaf_count"))
    return rows, total


def _lgb_used(mfit, tree_index: Optional[int]) -> set:
    dump, names = _lgb_dump(mfit)
    infos = dump["tree_info"]
    if tree_index is not None:
        infos = [infos[tree_index]]
    used: set = set()

    def visit(node):
        if "split_feature" in node:
            used.add(names[int(node["split_feature"])])
            visit(node["left_child"])
            visit(node["right_child"])

    for info in infos:
        visit(info["tree_structure"])
    return used


# ---------------------------------------------------------------------------
# catboost (oblivious trees, JSON export)
# ---------------------------------------------------------------------------


def _cat_json(mfit) -> Tuple[Dict[str, Any], Dict[int, str]]:
    model = mfit.fit_data["model"]
    handle, path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    try:
        model.save_model(path, format="json")
        with open(path, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    originals = _original_names(mfit, _training_columns(mfit))
    float_names: Dict[int, str] = {}
    for info in payload.get("features_info", {}).get("float_features", []):
        flat = int(info.get("flat_feature_index", info.get("feature_index", 0)))
        index = int(info.get("feature_index", flat))
        float_names[index] = originals[flat] if flat < len(originals) else str(flat)
    if "oblivious_trees" not in payload:
        raise ValueError(
            "CatBoost model export has no 'oblivious_trees'; only symmetric (oblivious) "
            "trees are supported by extract_rules."
        )
    return payload, float_names


def _cat_split(split: Dict[str, Any], float_names: Dict[int, str]) -> Tuple[str, float]:
    if split.get("split_type", "FloatFeature") != "FloatFeature":
        raise ValueError(
            "extract_rules supports CatBoost float-feature splits only; got split_type="
            "{0!r}.".format(split.get("split_type"))
        )
    index = int(split["float_feature_index"])
    return float_names.get(index, str(index)), float(split["border"])


def _cat_rules(mfit, tree_index: int):
    payload, float_names = _cat_json(mfit)
    tree = payload["oblivious_trees"][tree_index]
    splits = [_cat_split(s, float_names) for s in tree.get("splits", [])]
    leaf_values = list(tree["leaf_values"])
    weights = list(tree.get("leaf_weights", [np.nan] * (2 ** len(splits))))
    n_leaves = 2 ** len(splits)
    dim = max(1, len(leaf_values) // n_leaves)
    scale = 1.0
    scale_and_bias = payload.get("scale_and_bias")
    if scale_and_bias:
        scale = float(scale_and_bias[0])
    rows: List[Dict[str, Any]] = []
    for leaf in range(n_leaves):
        path = _Path()
        for depth, (name, border) in enumerate(splits):
            if (leaf >> depth) & 1:
                path = path.add(name, ">", border)
            else:
                path = path.add(name, "<=", border)
        if path.empty():
            continue
        raw = leaf_values[leaf * dim : (leaf + 1) * dim]
        value: Any = scale * float(raw[0]) if dim == 1 else [scale * float(v) for v in raw]
        rows.append(
            {
                "tree": tree_index,
                "rule_id": leaf,
                "rule": path.text(),
                "value": value,
                "n": float(weights[leaf]),
            }
        )
    total = float(np.nansum(weights)) if weights else None
    return rows, total


def _cat_used(mfit, tree_index: Optional[int]) -> set:
    payload, float_names = _cat_json(mfit)
    trees = payload["oblivious_trees"]
    if tree_index is not None:
        trees = [trees[tree_index]]
    return {_cat_split(s, float_names)[0] for t in trees for s in t.get("splits", [])}


# ---------------------------------------------------------------------------
# rule_fit
# ---------------------------------------------------------------------------


def _rule_fit_rules(mfit) -> pd.DataFrame:
    from py_parsnip.engines.imodels_rule_fit import ImodelsRuleFitEngine

    model = mfit.fit_data["model"]
    table = ImodelsRuleFitEngine()._extract_rules(model)
    if table is None or len(table) == 0:
        raise ValueError("The rule_fit model has no extractable rule table.")
    table = table.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "rule_id": np.arange(len(table), dtype=int),
            "rule": table["rule"].astype(str).values,
            "term_type": table["term_type"].values,
            "value": table["coefficient"].astype(float).values,
            "coefficient": table["coefficient"].astype(float).values,
            "support": table["support"].astype(float).values,
            "importance": table["importance"].astype(float).values,
        }
    )
    n_obs = mfit.fit_data.get("n_obs")
    if n_obs is None and mfit.fit_data.get("X_train") is not None:
        n_obs = len(mfit.fit_data["X_train"])
    out.insert(4, "n", np.round(out["support"].to_numpy() * float(n_obs)) if n_obs else np.nan)
    return out


def _mentions(text: str, name: str) -> bool:
    pattern = r"(?<![\w.]){0}(?![\w.(])".format(re.escape(name))
    return re.search(pattern, text) is not None


def _rule_fit_column_importance(mfit) -> pd.DataFrame:
    rules = _rule_fit_rules(mfit)
    rows = []
    for name in _original_names(mfit, _training_columns(mfit)):
        hit = rules["rule"].map(lambda t: _mentions(t, name))
        if hit.any():
            rows.append(
                {
                    "column": name,
                    "n_rules": int(hit.sum()),
                    "importance": float(rules.loc[hit, "importance"].sum()),
                }
            )
    out = pd.DataFrame(rows, columns=["column", "n_rules", "importance"])
    return out.sort_values("importance", ascending=False, kind="stable").reset_index(drop=True)


def _rule_fit_used(mfit) -> set:
    rules = _rule_fit_rules(mfit)
    names = _original_names(mfit, _training_columns(mfit))
    used = set()
    active = rules[rules["coefficient"] != 0]
    for text in active["rule"]:
        for name in names:
            pattern = r"(?<![\w.]){0}(?![\w.(])".format(re.escape(name))
            if re.search(pattern, text):
                used.add(name)
    return used


# ---------------------------------------------------------------------------
# cubist_rules / C5_rules
# ---------------------------------------------------------------------------


def _rule_table(mfit) -> pd.DataFrame:
    """The engine's fitted rule table (cubist_rules / C5_rules)."""
    rules = mfit.fit_data.get("rules") if isinstance(mfit.fit_data, dict) else None
    if not isinstance(rules, pd.DataFrame):
        raise ValueError(
            "The {0} model has no extractable rule table.".format(mfit.spec.model_type)
        )
    return rules.drop(columns=["terms"], errors="ignore").copy().reset_index(drop=True)


def _rule_table_used(mfit) -> set:
    """Predictors named in any rule condition (and, for Cubist, any linear term)."""
    rules = mfit.fit_data["rules"]
    names = [str(n) for n in mfit.fit_data.get("feature_names") or []]
    text = " ".join(str(r) for r in rules["rule"]) if "rule" in rules else ""
    used = set()
    for name in names:
        token = name if name.isidentifier() else "`{0}`".format(name)
        if re.search(r"(?<![\w`])" + re.escape(token) + r"(?![\w`])", text):
            used.add(name)
    if "terms" in rules:
        for terms in rules["terms"]:
            if isinstance(terms, dict):
                used |= {k for k, v in terms.items() if k != "(Intercept)" and v != 0}
    return used


# ---------------------------------------------------------------------------
# Raw fitted estimator adapter
# ---------------------------------------------------------------------------


class _RawSpec:
    """Minimal ``spec`` stand-in: the three attributes the helpers read."""

    def __init__(self, model_type: str, engine: str, mode: str) -> None:
        self.model_type = model_type
        self.engine = engine
        self.mode = mode


class _RawFit:
    """Duck-typed wrapper giving a raw fitted estimator the ``ModelFit`` shape.

    The helpers read ``spec.model_type`` / ``spec.engine`` / ``spec.mode``,
    ``fit_data["model"]`` / ``fit_data["feature_names"]`` and ``blueprint``
    (``None``: raw feature names are already the original names).
    """

    blueprint = None

    def __init__(self, model: Any, feature_names: Sequence[str], spec: _RawSpec) -> None:
        self.spec = spec
        self.fit_data = {"model": model, "feature_names": [str(n) for n in feature_names]}


def _raw_kind(model) -> Optional[Tuple[str, str, str]]:
    """(model_type, engine, mode) for a supported raw tree model, else None."""
    cls = type(model)
    module = cls.__module__.split(".")[0]
    name = cls.__name__
    classifier = hasattr(model, "classes_") or "Classifier" in name
    mode = "classification" if classifier else "regression"
    if module == "sklearn":
        if hasattr(model, "tree_"):
            return "decision_tree", "sklearn", mode
        if hasattr(model, "estimators_") and name.startswith(("RandomForest", "ExtraTrees")):
            return "rand_forest", "sklearn", mode
        if hasattr(model, "estimators_") and name.startswith("Bagging"):
            return "bag_tree", "sklearn", mode
    elif module == "xgboost" and name in (
        "XGBRegressor",
        "XGBClassifier",
        "XGBRFRegressor",
        "XGBRFClassifier",
        "Booster",
    ):
        return "boost_tree", "xgboost", mode
    elif module == "lightgbm" and name in ("LGBMRegressor", "LGBMClassifier", "Booster"):
        return "boost_tree", "lightgbm", mode
    elif module == "catboost" and name in ("CatBoostRegressor", "CatBoostClassifier"):
        return "boost_tree", "catboost", mode
    return None


def _raw_feature_names(model) -> Optional[List[str]]:
    for attr in ("feature_names_in_", "feature_name_", "feature_names_"):
        names = getattr(model, attr, None)
        if names is not None:
            return [str(n) for n in names]
    getter = getattr(model, "get_booster", None)
    booster = getter() if getter is not None else model
    names = getattr(booster, "feature_names", None)
    if names is None:
        # native lightgbm.Booster exposes feature_name() (callable), not feature_names
        names = getattr(booster, "feature_name", None)
    if callable(names):
        names = names()
    if not names:
        return None
    names = [str(n) for n in names]
    # lightgbm labels unnamed numpy input Column_0, Column_1, ...: those are not recorded names
    if all(re.fullmatch(r"Column_\d+", n) for n in names):
        return None
    return names


def _coerce_fit(fit, feature_names: Optional[Sequence[str]] = None):
    """ModelFit/WorkflowFit -> ModelFit (unchanged path); raw estimator -> adapter."""
    from py_parsnip.model_spec import ModelFit

    is_parsnip = (
        isinstance(fit, ModelFit)
        or isinstance(getattr(fit, "fit", None), ModelFit)
        or hasattr(fit, "group_fits")
        or hasattr(fit, "fits")
    )
    if is_parsnip:
        if feature_names is not None:
            raise ValueError(
                "feature_names applies to a raw fitted estimator only; a ModelFit or "
                "WorkflowFit records its own feature names."
            )
        return _resolve_model_fit(fit)
    kind = _raw_kind(fit)
    if kind is None:
        raise TypeError(
            "extract_rules/active_predictors/num_trees expect a ModelFit, a WorkflowFit or a "
            "raw fitted sklearn tree/forest/bagging, xgboost, lightgbm or catboost model, "
            "got {0}.{1}".format(type(fit).__module__, type(fit).__name__)
        )
    names = list(feature_names) if feature_names is not None else _raw_feature_names(fit)
    if not names:
        raise ValueError(
            "A raw {0} model does not record its feature names; pass feature_names=.".format(
                type(fit).__name__
            )
        )
    return _RawFit(fit, names, _RawSpec(*kind))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def num_trees(fit, feature_names: Optional[Sequence[str]] = None) -> int:
    """Number of trees (ensemble members) in a supported tree fit.

    ``fit`` may also be a raw fitted sklearn/xgboost/lightgbm/catboost tree model
    (``feature_names`` is then used if the estimator does not record them).
    ``rule_fit`` and the rule-table models count as a single member.
    """
    return _num_trees(_coerce_fit(fit, feature_names))


def _num_trees(mfit) -> int:
    kind = _model_kind(mfit)
    if kind in ("sklearn_tree", "sklearn_ensemble"):
        return len(_sklearn_estimators(mfit)[0])
    if kind == "xgboost":
        return _xgb_tree_count(mfit)
    if kind == "lightgbm":
        return len(_lgb_dump(mfit)[0]["tree_info"])
    if kind == "catboost":
        return len(_cat_json(mfit)[0]["oblivious_trees"])
    return 1


_OPERATORS = ("<", "<=", ">", ">=")


def rect_split_to_expr(name: str, op: str, value: float) -> str:
    """Write one rectangular split as an expression string.

    Analogue of ``rules::rect_split_to_expr``. Names that are not plain
    identifiers are wrapped in backticks, as in :func:`extract_rules`.

    Parameters
    ----------
    name : str
        Predictor name.
    op : {"<", "<=", ">", ">="}
        Comparison operator.
    value : float
        Split threshold.

    Returns
    -------
    str
        For example ``"x1 > 0.25"``.

    Raises
    ------
    ValueError
        If ``op`` is not one of the four supported operators.
    """
    if op not in _OPERATORS:
        raise ValueError("operator must be one of {0}, got {1!r}".format(_OPERATORS, op))
    return "{0} {1} {2}".format(_quote(str(name)), op, _number(value))


def combine_rule_elements(elements: Sequence[str]) -> str:
    """AND rule element strings into one path expression.

    Analogue of ``rules::combine_rule_elements``. ``"TRUE"`` elements are
    dropped; an empty result is ``"TRUE"``.

    Parameters
    ----------
    elements : sequence of str
        Expressions such as those from :func:`rect_split_to_expr`.

    Returns
    -------
    str
        Elements joined with `` & ``.
    """
    parts = [str(e) for e in elements if str(e) != "TRUE"]
    return " & ".join(parts) if parts else "TRUE"


def rule_expression(conditions: Sequence[Tuple[str, str, float]]) -> str:
    """Format ``(name, op, value)`` conditions as the text ``extract_rules`` prints.

    Uses the same merging as the rule text in :func:`extract_rules`: repeated
    bounds on one predictor collapse to the tightest lower and upper bound.

    Parameters
    ----------
    conditions : sequence of (str, str, float)
        Split conditions along one root-to-leaf path.

    Returns
    -------
    str
        For example ``"x1 > 1.0 & x3 <= 1.5"``; ``"TRUE"`` when empty.

    Raises
    ------
    ValueError
        If an operator is not one of ``<``, ``<=``, ``>``, ``>=``.
    """
    path = _Path()
    for name, op, value in conditions:
        if op not in _OPERATORS:
            raise ValueError("operator must be one of {0}, got {1!r}".format(_OPERATORS, op))
        path = path.add(str(name), op, value)
    return path.text()


def num_ensemble_members(fit, feature_names: Optional[Sequence[str]] = None) -> int:
    """Uniform ensemble-size accessor (``lorax::num_ensemble_members`` analogue).

    Counts trees for tree models and boosters (``rand_forest``, ``extra_trees``,
    ``bag_tree``, ``boost_tree``, ``decision_tree`` = 1), fitted members for
    ``BlendedStack`` and ``SimpleEnsemble``, and rules for rule models
    (``rule_fit`` rule terms, ``cubist_rules`` / ``C5_rules`` rule-table rows).
    Unlike :func:`num_trees`, which returns 1 for rule models.

    Parameters
    ----------
    fit : ModelFit, WorkflowFit, BlendedStack, SimpleEnsemble or raw estimator
        A fitted object.
    feature_names : sequence of str, optional
        Only for a raw estimator that does not record its feature names.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If the model type has no readable ensemble size.
    TypeError
        If ``fit`` is not a supported object.
    """
    cls = type(fit).__name__
    if cls == "SimpleEnsemble" and isinstance(getattr(fit, "models", None), dict):
        return len(fit.models)
    if cls == "BlendedStack" and isinstance(getattr(fit, "member_models", None), dict):
        if getattr(fit, "needs_fit_members", False) and not getattr(fit, "members_fitted", False):
            raise ValueError(
                "num_ensemble_members: the stack's members are not refit yet; call "
                "fit_members() first so the non-zero-weight members are known."
            )
        return len(fit.member_models)
    try:
        mfit = _coerce_fit(fit, feature_names)
        kind = _model_kind(mfit)
    except TypeError as exc:
        raise TypeError("num_ensemble_members: {0}".format(exc)) from None
    except ValueError as exc:
        raise ValueError(
            "num_ensemble_members does not support this model: {0}".format(exc)
        ) from None
    if kind == "rule_fit":
        table = _rule_fit_rules(mfit)
        return int((table["term_type"] == "rule").sum())
    if kind == "rule_table":
        return len(_rule_table(mfit))
    return _num_trees(mfit)


def _check_tree_index(tree: int, count: int) -> int:
    if isinstance(tree, bool) or not isinstance(tree, (int, np.integer)):
        raise TypeError("tree must be an integer index, got {0!r}".format(tree))
    tree = int(tree)
    if tree < 0:
        tree += count
    if tree < 0 or tree >= count:
        raise IndexError("tree={0} is out of range: the fit has {1} tree(s)".format(tree, count))
    return tree


def extract_rules(
    fit,
    tree: int = 0,
    feature_names: Optional[Sequence[str]] = None,
    unit: str = "rule",
) -> pd.DataFrame:
    """Extract one readable rule per terminal node of a fitted tree model.

    Args:
        fit: A ``ModelFit`` or ``WorkflowFit`` from ``decision_tree``,
            ``rand_forest``, ``extra_trees``, ``bag_tree`` (sklearn engine),
            ``boost_tree`` (``xgboost``/``lightgbm``/``catboost``) or
            ``rule_fit``.
        tree: Zero-based index of the ensemble member to extract (negative
            indices count from the end). Ignored for ``decision_tree`` (must be
            0) and ``rule_fit``.
        feature_names: Only for a raw fitted estimator (sklearn tree/forest/bagging,
            xgboost, lightgbm or catboost model) that does not record its feature
            names; rejected for a ``ModelFit`` / ``WorkflowFit``.
        unit: ``"rule"`` (default) returns one row per rule as described below.
            ``"column"`` (``rule_fit`` only, like ``tidy.xrf(unit="columns")``)
            reports importance per predictor: columns ``column``, ``n_rules``
            (terms mentioning the predictor) and ``importance`` (sum of those
            terms' importances; a rule using several predictors counts toward
            each), sorted by importance descending.

    Returns:
        DataFrame with columns:

        - ``tree``: the tree index
        - ``rule_id``: terminal node id within the tree
        - ``rule``: conjunction of split conditions, e.g. ``x1 > 0.5 & x3 <= 1.2``
          (``TRUE`` for a single-leaf tree); evaluable with ``DataFrame.eval``
        - ``value``: leaf prediction (regression mean / predicted class for
          sklearn trees; raw leaf score for boosters, already scaled for
          CatBoost; a list for multi-output leaves)
        - ``n``: training rows reaching the leaf (sklearn ``n_node_samples``,
          LightGBM ``leaf_count``, CatBoost ``leaf_weights``; for XGBoost this
          is the leaf ``Cover`` = hessian sum, equal to the row count for
          squared-error regression)
        - ``support``: ``n`` divided by the tree's root total

        For ``rule_fit`` the frame instead holds the fitted rule table:
        ``rule_id``, ``rule``, ``term_type``, ``value`` (= ``coefficient``),
        ``n``, ``coefficient``, ``support``, ``importance``.

    Raises:
        ValueError: if the fit is not a supported tree model. A raw-path
            time-series fit takes this path too: the message names its
            ``model_type``. Rule extraction walks trees, so it does not use
            the SHAP raw-path guard.
        TypeError: if ``fit`` is an unsupported raw object.
        IndexError: if ``tree`` is out of range.
    """
    if unit not in ("rule", "column"):
        raise ValueError("unit must be 'rule' or 'column', got {0!r}".format(unit))
    mfit = _coerce_fit(fit, feature_names)
    kind = _model_kind(mfit)
    if unit == "column":
        if kind != "rule_fit":
            raise ValueError(
                "unit='column' is only available for rule_fit fits, which carry a "
                "per-term importance; got {0!r}.".format(mfit.spec.model_type)
            )
        return _rule_fit_column_importance(mfit)
    if kind == "rule_fit":
        return _rule_fit_rules(mfit)
    if kind == "rule_table":
        return _rule_table(mfit)
    classification = mfit.spec.mode == "classification"
    if kind in ("sklearn_tree", "sklearn_ensemble"):
        estimators, names = _sklearn_estimators(mfit)
        index = _check_tree_index(tree, len(estimators))
        rows, total = _sklearn_rules(estimators[index], names[index], classification, index)
    elif kind == "xgboost":
        index = _check_tree_index(tree, _xgb_tree_count(mfit))
        rows, total = _xgb_rules(mfit, index)
    elif kind == "lightgbm":
        index = _check_tree_index(tree, len(_lgb_dump(mfit)[0]["tree_info"]))
        rows, total = _lgb_rules(mfit, index)
    else:
        index = _check_tree_index(tree, len(_cat_json(mfit)[0]["oblivious_trees"]))
        rows, total = _cat_rules(mfit, index)
    return _rules_frame(rows, total)


def active_predictors(
    fit,
    tree: Optional[int] = None,
    by_tree: bool = False,
    feature_names: Optional[Sequence[str]] = None,
):
    """Predictors actually used in at least one split.

    Args:
        fit: A supported tree ``ModelFit`` / ``WorkflowFit`` (see
            :func:`extract_rules`) or a raw fitted tree model.
        tree: ``None`` (default) for the union over every tree of the
            ensemble; an integer to restrict to one ensemble member.
        by_tree: When True, return ``{tree_index: sorted feature list}`` for every
            tree (``num_trees(fit)`` entries). Cannot be combined with ``tree``.
        feature_names: Only for a raw estimator without recorded feature names.

    Returns:
        Sorted list of original predictor names (or a dict of such lists when
        ``by_tree=True``). For ``rule_fit`` these are the predictors appearing in
        any term with a non-zero coefficient.

    Raises:
        ValueError: if both ``tree`` and ``by_tree`` are given, or if the fit
            is not a supported tree model (raw-path fits included; the message
            names ``model_type``).
    """
    if by_tree and tree is not None:
        raise ValueError(
            "tree and by_tree are mutually exclusive: got tree={0!r} and by_tree=True; "
            "pass one of them.".format(tree)
        )
    mfit = _coerce_fit(fit, feature_names)
    if by_tree:
        return {i: _active_predictors(mfit, i) for i in range(_num_trees(mfit))}
    return _active_predictors(mfit, tree)


def _active_predictors(mfit, tree: Optional[int]) -> List[str]:
    kind = _model_kind(mfit)
    if kind == "rule_fit":
        return sorted(_rule_fit_used(mfit))
    if kind == "rule_table":
        return sorted(_rule_table_used(mfit))
    if kind in ("sklearn_tree", "sklearn_ensemble"):
        estimators, names = _sklearn_estimators(mfit)
        if tree is not None:
            index = _check_tree_index(tree, len(estimators))
            estimators, names = [estimators[index]], [names[index]]
        used: set = set()
        for estimator, tree_names in zip(estimators, names):
            used |= _sklearn_used(estimator, tree_names)
        return sorted(used)
    if tree is not None:
        tree = _check_tree_index(tree, _num_trees(mfit))
    if kind == "xgboost":
        return sorted(_xgb_used(mfit, tree))
    if kind == "lightgbm":
        return sorted(_lgb_used(mfit, tree))
    return sorted(_cat_used(mfit, tree))
