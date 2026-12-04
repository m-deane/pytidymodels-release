"""Object parameters of the Feature Selection page.

Some selection steps take a Python object: an estimator, a cross-validation
splitter, or another selection step. The page cannot send an object, so it
sends a small JSON value that names an entry of a fixed allowlist kept here,
and the server builds the real object from it.

Nothing a client sends is ever imported, evaluated or used as a class or
module name. An id that is not in the allowlist, a setting the entry does not
declare, or a value outside its bounds is refused before any process starts.

Value formats (``params`` holds only the settings the user changed):

* estimator: ``{"estimator": "<id>", "params": {...}}``
* cv:        ``{"splitter": "<id>", "params": {...}}``
* step:      ``{"step": "<step name>", "params": {...}}``
* steps:     a list of step values
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

#: Most nested steps a ``steps`` parameter takes.
MAX_NESTED_STEPS = 6


class ObjectParamError(ValueError):
    """An object parameter value the allowlist does not permit."""


@dataclass(frozen=True)
class Setting:
    """One numeric setting of an allowlisted entry."""

    name: str
    kind: str  # "int" or "float"
    default: Optional[float]
    minimum: Optional[float] = None
    #: True when ``minimum`` itself is not allowed.
    exclusive_minimum: bool = False
    maximum: Optional[float] = None
    #: True when None is a valid value (for example an unlimited tree depth).
    nullable: bool = False
    description: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "default": self.default,
            "minimum": self.minimum,
            "exclusive_minimum": self.exclusive_minimum,
            "maximum": self.maximum,
            "nullable": self.nullable,
            "description": self.description,
        }

    def check(self, value: Any, owner: str) -> Any:
        label = "{0}.{1}".format(owner, self.name)
        if value is None:
            if self.nullable:
                return None
            raise ObjectParamError("{0} cannot be empty".format(label))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ObjectParamError("{0} must be a number".format(label))
        if self.kind == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ObjectParamError("{0} must be a whole number".format(label))
            value = int(value)
        else:
            value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ObjectParamError("{0} must be finite".format(label))
        if self.minimum is not None:
            below = value <= self.minimum if self.exclusive_minimum else value < self.minimum
            if below:
                raise ObjectParamError(
                    "{0} must be {1} {2}".format(
                        label, "above" if self.exclusive_minimum else "at least", self.minimum
                    )
                )
        if self.maximum is not None and value > self.maximum:
            raise ObjectParamError("{0} must be at most {1}".format(label, self.maximum))
        return value


@dataclass(frozen=True)
class Entry:
    """One allowlisted estimator or splitter."""

    id: str
    label: str
    #: Builds the object from validated settings. The import happens inside,
    #: from a module named in this file only.
    build: Callable[[Dict[str, Any]], Any]
    settings: Tuple[Setting, ...] = ()
    #: Source text of the object; ``{args}`` is every setting as ``name=value``
    #: and ``{<setting>}`` one setting's value.
    expr: str = ""

    def code(self, params: Dict[str, Any]) -> str:
        args = ", ".join("{0}={1!r}".format(s.name, params[s.name]) for s in self.settings)
        return self.expr.format(args=args, **params)

    def to_json(self) -> Dict[str, Any]:
        return {"id": self.id, "label": self.label, "params": [s.to_json() for s in self.settings]}

    def resolve(self, params: Any) -> Dict[str, Any]:
        """Validated settings, defaults filled in."""
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise ObjectParamError("{0}: params must be an object".format(self.id))
        known = {s.name: s for s in self.settings}
        unknown = sorted(set(params) - set(known))
        if unknown:
            raise ObjectParamError(
                "{0} has no setting named {1}".format(self.id, ", ".join(map(str, unknown)))
            )
        return {
            name: setting.check(params[name], self.id) if name in params else setting.default
            for name, setting in known.items()
        }


_N_ESTIMATORS = Setting("n_estimators", "int", 100, minimum=1, maximum=5000, description="Trees")
_SEED = Setting("random_state", "int", 42, minimum=0, maximum=2**32 - 1, description="Random seed")
_DEPTH_UNLIMITED = Setting(
    "max_depth", "int", None, minimum=1, nullable=True, description="Tree depth; empty = no limit"
)
_DEPTH_3 = Setting("max_depth", "int", 3, minimum=1, maximum=64, description="Tree depth")
_LEARNING_RATE = Setting(
    "learning_rate",
    "float",
    0.1,
    minimum=0.0,
    exclusive_minimum=True,
    maximum=1.0,
    description="Shrinkage per tree",
)


def _random_forest(p: Dict[str, Any]) -> Any:
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**p)


def _gradient_boosting(p: Dict[str, Any]) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(**p)


def _extra_trees(p: Dict[str, Any]) -> Any:
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(**p)


def _linear(p: Dict[str, Any]) -> Any:
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


def _ridge(p: Dict[str, Any]) -> Any:
    from sklearn.linear_model import Ridge

    return Ridge(**p)


def _lasso(p: Dict[str, Any]) -> Any:
    from sklearn.linear_model import Lasso

    return Lasso(**p)


def _xgboost(p: Dict[str, Any]) -> Any:
    from xgboost import XGBRegressor

    return XGBRegressor(**p)


def _lightgbm(p: Dict[str, Any]) -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(verbose=-1, **p)


def _linear_reg_spec(p: Dict[str, Any]) -> Any:
    from py_parsnip import linear_reg

    return linear_reg()


def _rand_forest_spec(p: Dict[str, Any]) -> Any:
    from py_parsnip import rand_forest

    return rand_forest(trees=p["trees"]).set_mode("regression")


def _decision_tree_spec(p: Dict[str, Any]) -> Any:
    from py_parsnip import decision_tree

    return decision_tree(tree_depth=p["tree_depth"]).set_mode("regression")


def _time_series_split(p: Dict[str, Any]) -> Any:
    from sklearn.model_selection import TimeSeriesSplit

    return TimeSeriesSplit(n_splits=p["n_splits"], gap=p["gap"])


def _k_fold(p: Dict[str, Any]) -> Any:
    from sklearn.model_selection import KFold

    return KFold(n_splits=p["n_splits"], shuffle=False)


_SKLEARN_REGRESSORS: Tuple[Entry, ...] = (
    Entry(
        "random_forest",
        "Random forest",
        _random_forest,
        (_N_ESTIMATORS, _DEPTH_UNLIMITED, _SEED),
        expr="RandomForestRegressor({args})",
    ),
    Entry(
        "gradient_boosting",
        "Gradient boosting",
        _gradient_boosting,
        (_N_ESTIMATORS, _DEPTH_3, _LEARNING_RATE, _SEED),
        expr="GradientBoostingRegressor({args})",
    ),
    Entry(
        "extra_trees",
        "Extra trees",
        _extra_trees,
        (_N_ESTIMATORS, _DEPTH_UNLIMITED, _SEED),
        expr="ExtraTreesRegressor({args})",
    ),
    Entry("linear", "Linear regression", _linear, expr="LinearRegression()"),
    Entry(
        "ridge",
        "Ridge",
        _ridge,
        (Setting("alpha", "float", 1.0, minimum=0.0, description="L2 penalty"),),
        expr="Ridge({args})",
    ),
    Entry(
        "lasso",
        "Lasso",
        _lasso,
        (
            Setting(
                "alpha",
                "float",
                1.0,
                minimum=0.0,
                exclusive_minimum=True,
                description="L1 penalty",
            ),
        ),
        expr="Lasso({args})",
    ),
)

_BOOSTED_TREES: Tuple[Entry, ...] = (
    Entry(
        "xgboost",
        "XGBoost",
        _xgboost,
        (_N_ESTIMATORS, _DEPTH_3, _LEARNING_RATE, _SEED),
        expr="XGBRegressor({args})",
    ),
    Entry(
        "lightgbm",
        "LightGBM",
        _lightgbm,
        (_N_ESTIMATORS, _DEPTH_3, _LEARNING_RATE, _SEED),
        expr="LGBMRegressor({args})",
    ),
)

_MODEL_SPECS: Tuple[Entry, ...] = (
    Entry("linear_reg", "Linear regression (model spec)", _linear_reg_spec, expr="linear_reg()"),
    Entry(
        "rand_forest",
        "Random forest (model spec)",
        _rand_forest_spec,
        (Setting("trees", "int", 100, minimum=1, maximum=5000, description="Trees"),),
        expr="rand_forest(trees={trees}).set_mode('regression')",
    ),
    Entry(
        "decision_tree",
        "Decision tree (model spec)",
        _decision_tree_spec,
        (Setting("tree_depth", "int", 5, minimum=1, maximum=64, description="Tree depth"),),
        expr="decision_tree(tree_depth={tree_depth}).set_mode('regression')",
    ),
)

_N_SPLITS = Setting("n_splits", "int", 5, minimum=2, maximum=50, description="Folds")

_SPLITTERS: Tuple[Entry, ...] = (
    Entry(
        "time_series_split",
        "Time-series split (forward chaining)",
        _time_series_split,
        (
            _N_SPLITS,
            Setting("gap", "int", 0, minimum=0, description="Rows left out between train and test"),
        ),
        expr="TimeSeriesSplit({args})",
    ),
    Entry("k_fold", "K-fold (unshuffled)", _k_fold, (_N_SPLITS,), expr="KFold({args})"),
)

#: Allowlists by family. An object parameter names one family.
FAMILIES: Dict[str, Tuple[Entry, ...]] = {
    # Any scikit-learn regressor.
    "regressor": _SKLEARN_REGRESSORS,
    # A boosted tree ensemble whose tree structure step_eix can read.
    "boosted_trees": _BOOSTED_TREES,
    # A parsnip model specification (step_select_genetic_algorithm refuses
    # a bare scikit-learn estimator).
    "model_spec": _MODEL_SPECS,
    "splitter": _SPLITTERS,
}


@dataclass(frozen=True)
class ObjectParam:
    """How one object parameter of a step is offered and built."""

    #: "estimator", "cv", "step" or "steps".
    kind: str
    #: Default value in the wire format; used when the request omits the parameter.
    default: Any
    #: estimator / cv: the allowlist family.
    family: Optional[str] = None
    #: estimator: fit on the candidate columns and the outcome before the step
    #: gets it (the step needs a fitted model).
    fitted: bool = False
    #: estimator, with ``fitted``: fit on plain arrays, for a step that
    #: predicts from arrays without column names.
    fit_on_arrays: bool = False
    #: step / steps: the nested steps this parameter accepts.
    steps: Tuple[str, ...] = ()
    #: steps: prepare each nested step on the data before the step gets it.
    prepared: bool = False
    description: str = ""
    #: Settings forced on a nested step, shown to the user in the description.
    nested_defaults: Dict[str, Any] = field(default_factory=dict)


def _entry(family: str, entry_id: Any, owner: str) -> Entry:
    for entry in FAMILIES[family]:
        if entry.id == entry_id:
            return entry
    allowed = ", ".join(e.id for e in FAMILIES[family])
    raise ObjectParamError(
        "{0}: {1!r} is not an allowed choice (allowed: {2})".format(owner, entry_id, allowed)
    )


def resolve_entry_value(spec: ObjectParam, value: Any, owner: str) -> Dict[str, Any]:
    """Validate an estimator or cv value; returns it with every setting filled in."""
    key = "estimator" if spec.kind == "estimator" else "splitter"
    if not isinstance(value, dict):
        raise ObjectParamError("{0} must be an object with '{1}' and 'params'".format(owner, key))
    extra = sorted(set(value) - {key, "params"})
    if extra:
        raise ObjectParamError("{0}: unknown field {1}".format(owner, ", ".join(map(str, extra))))
    entry_id = value.get(key)
    if not isinstance(entry_id, str):
        raise ObjectParamError("{0}: '{1}' must name an allowed choice".format(owner, key))
    entry = _entry(spec.family or "", entry_id, owner)
    return {key: entry.id, "params": entry.resolve(value.get("params"))}


def build_entry(spec: ObjectParam, resolved: Dict[str, Any]) -> Any:
    """The real object of a value that ``resolve_entry_value`` returned."""
    key = "estimator" if spec.kind == "estimator" else "splitter"
    entry = _entry(spec.family or "", resolved[key], key)
    return entry.build(dict(resolved["params"]))


def entry_code(spec: ObjectParam, resolved: Dict[str, Any]) -> str:
    """Source text of the object a resolved value builds."""
    key = "estimator" if spec.kind == "estimator" else "splitter"
    return _entry(spec.family or "", resolved[key], key).code(resolved["params"])


def options_json(spec: ObjectParam) -> List[Dict[str, Any]]:
    """The allowlisted entries of an estimator or cv parameter, for GET /steps."""
    return [entry.to_json() for entry in FAMILIES[spec.family or ""]]
