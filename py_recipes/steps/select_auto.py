"""Blend several column scores with Derringer desirability and keep the top ones.

``ScoreResult`` is the filtro-style object for one scorer. ``score_corr``,
``score_variance``, and ``score_mutual_info`` produce it. ``step_select_auto``
blends those results on the training rows only.

``scores`` may also name any score in the unified registry
(``py_recipes.filter_scores``: ``cor_pearson``, ``cor_spearman``, ``aov_pval``,
``roc_auc``, ``info_gain``, ``gain_ratio``, ``symmetrical_uncertainty``,
``imp_rf``, ``imp_rf_permutation`` ...). ``desirability`` gives a per-score
Derringer-Suich spec (goal, low/high, target, exponent, weight); the
per-score desirabilities are combined by a weighted geometric mean with the
zero-tolerance gate, matching ``WorkflowSetResults.desirability``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from py_recipes.selection.desirability import derringer_desirability

_SCORE_NAMES = ("corr", "variance", "mutual_info")


@dataclass
class ScoreResult:
    """One training-only column score.

    ``scores`` is indexed by column name and has a single numeric column
    named ``name``. ``direction`` is ``maximize`` for every scorer blended
    here. ``fallback`` is true when at least one column could not be scored
    and its value is missing.
    """

    name: str
    direction: str
    scores: pd.DataFrame
    fallback: bool


def _as_int(value, name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, str):
        raise ValueError("{0} must be a positive integer, got {1!r}".format(name, value))
    number = int(value)
    if number != value or number < 1:
        raise ValueError("{0} must be a positive integer, got {1!r}".format(name, value))
    return number


def score_corr(data: pd.DataFrame, columns: Sequence[str], outcome: str) -> ScoreResult:
    """Absolute Pearson correlation of each column with the outcome."""
    return _score_one(data, columns, outcome, "corr")


def score_variance(data: pd.DataFrame, columns: Sequence[str], outcome: str) -> ScoreResult:
    """Population variance of each column. The outcome selects the training rows."""
    return _score_one(data, columns, outcome, "variance")


def score_mutual_info(data: pd.DataFrame, columns: Sequence[str], outcome: str) -> ScoreResult:
    """Mutual information of each column with the outcome."""
    return _score_one(data, columns, outcome, "mutual_info")


def _score_one(data: pd.DataFrame, columns: Sequence[str], outcome: str, name: str) -> ScoreResult:
    if name not in _SCORE_NAMES:
        raise ValueError(
            "unknown score {0!r}. Choose from {1}.".format(name, ", ".join(_SCORE_NAMES))
        )
    y = pd.to_numeric(data[outcome], errors="coerce")
    column_scores = []
    for column in columns:
        x = pd.to_numeric(data[column], errors="coerce")
        pair = pd.DataFrame({"x": x, "y": y}).dropna()
        if name == "corr":
            if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
                value = np.nan
            else:
                value = abs(float(pair["x"].corr(pair["y"])))
        elif name == "variance":
            value = float(pair["x"].var(ddof=0)) if len(pair) else np.nan
        else:
            value = _mutual_info(pair)
        column_scores.append(value)
    frame = pd.DataFrame({name: column_scores}, index=list(columns))
    return ScoreResult(
        name=name,
        direction="maximize",
        scores=frame,
        fallback=bool(frame[name].isna().any()),
    )


def _known_score(name: str) -> bool:
    from py_recipes.filter_scores import FILTER_SCORES

    return name in _SCORE_NAMES or name in FILTER_SCORES


def _score_direction(name: str) -> str:
    if name in _SCORE_NAMES:
        return "maximize"
    from py_recipes.filter_scores import get_filter_score

    return get_filter_score(name).direction


def _score_frame(
    data: pd.DataFrame, columns: Sequence[str], outcome: str, names: Sequence[str]
) -> pd.DataFrame:
    """One row per column, one column per requested score. Training rows only.

    The legacy names (``corr``, ``variance``, ``mutual_info``) keep their
    original computation; every other name comes from the filter-score registry.
    """
    from py_recipes.filter_scores import compute_filter_scores

    registry = [name for name in names if name not in _SCORE_NAMES]
    registry_table = (
        compute_filter_scores(data, outcome, registry, columns=list(columns)) if registry else None
    )
    parts = []
    for name in names:
        if name in _SCORE_NAMES:
            parts.append(_score_one(data, columns, outcome, name).scores)
        else:
            parts.append(registry_table[[name]].set_axis(list(columns), axis=0))
    return pd.concat(parts, axis=1)


_GOALS = ("maximize", "minimize", "target", "constrain")
_SPEC_KEYS = {"goal", "low", "high", "target", "exponent", "scale", "weight", "importance"}


def _normalise_spec(name: str, spec: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate one per-score desirability spec and fill defaults.

    Keys: ``goal`` (``maximize`` / ``minimize`` / ``target`` / ``constrain``; default the
    score's registry direction), ``low`` / ``high`` (ramp bounds; default the
    observed training min / max), ``target`` (required for ``goal="target"``),
    ``exponent`` (alias ``scale``; default 1) and ``weight`` (alias
    ``importance``; default 1).
    """
    spec = dict(spec or {})
    unknown = sorted(set(spec) - _SPEC_KEYS)
    if unknown:
        raise ValueError(
            "desirability[{0!r}] has unknown key(s) {1}. Allowed: {2}".format(
                name, unknown, sorted(_SPEC_KEYS)
            )
        )
    if "exponent" in spec and "scale" in spec:
        raise ValueError("desirability[{0!r}]: give exponent or scale, not both".format(name))
    if "weight" in spec and "importance" in spec:
        raise ValueError("desirability[{0!r}]: give weight or importance, not both".format(name))
    goal = spec.get("goal", _score_direction(name))
    if goal not in _GOALS:
        raise ValueError(
            "desirability[{0!r}]['goal'] must be one of {1}, got {2!r}".format(name, _GOALS, goal)
        )
    exponent = float(spec.get("exponent", spec.get("scale", 1.0)))
    if not exponent > 0:
        raise ValueError("desirability[{0!r}]: exponent must be > 0".format(name))
    weight = float(spec.get("weight", spec.get("importance", 1.0)))
    if weight < 0:
        raise ValueError("desirability[{0!r}]: weight must be >= 0".format(name))
    low = spec.get("low")
    high = spec.get("high")
    target = spec.get("target")
    if goal != "constrain" and low is not None and high is not None and float(low) >= float(high):
        raise ValueError(
            "desirability[{0!r}] requires low < high (got low={1}, high={2})".format(
                name, low, high
            )
        )
    if goal == "target":
        if target is None:
            raise ValueError("desirability[{0!r}]: goal='target' requires 'target'".format(name))
        if low is not None and high is not None and not float(low) < float(target) < float(high):
            raise ValueError("desirability[{0!r}] requires low < target < high".format(name))
    elif target is not None:
        raise ValueError(
            "desirability[{0!r}]: 'target' is only used with goal='target'".format(name)
        )
    if goal == "constrain":
        if low is None and high is None:
            raise ValueError(
                "desirability[{0!r}]: goal='constrain' requires low or high".format(name)
            )
        if low is not None and high is not None and float(low) > float(high):
            raise ValueError("desirability[{0!r}]: constrain requires low <= high".format(name))
    return {
        "goal": goal,
        "low": None if low is None else float(low),
        "high": None if high is None else float(high),
        "target": None if target is None else float(target),
        "exponent": exponent,
        "weight": weight,
    }


def _desirability_table(
    score_table: pd.DataFrame, specs: Mapping[str, Mapping[str, Any]]
) -> pd.DataFrame:
    """Per-score desirability ``d_<score>`` columns plus the composite ``desirability``.

    The composite is the weighted geometric mean
    ``exp(sum(w * log d) / sum(w))`` over scores with ``w > 0``; any such
    score with ``d == 0`` (or a missing value) zeroes the composite.
    """
    out = pd.DataFrame(index=score_table.index)
    log_sum = pd.Series(0.0, index=score_table.index)
    zero = pd.Series(False, index=score_table.index)
    total_w = 0.0
    for name in score_table.columns:
        spec = specs[name]
        series = score_table[name].astype(float)
        finite = series.replace([np.inf, -np.inf], np.nan).dropna()
        if spec["goal"] == "constrain":
            # Window constraint: d = 1 inside the inclusive [low, high], else 0 (one side may be open).
            lo = -np.inf if spec["low"] is None else spec["low"]
            hi = np.inf if spec["high"] is None else spec["high"]
            d = ((series >= lo) & (series <= hi)).astype(float).where(series.notna(), 0.0)
            out["d_" + name] = d
            w = spec["weight"]
            if w != 0:
                total_w += w
                zero |= d <= 0
            continue
        low = (
            spec["low"]
            if spec["low"] is not None
            else (float(finite.min()) if len(finite) else np.nan)
        )
        high = (
            spec["high"]
            if spec["high"] is not None
            else (float(finite.max()) if len(finite) else np.nan)
        )
        if np.isnan(low) or np.isnan(high) or low >= high:
            # Degenerate observed range: every scored column is equally desirable.
            d = pd.Series(1.0, index=series.index)
            d[series.isna()] = 0.0
        else:
            target = spec["target"]
            if spec["goal"] == "target" and not low < target < high:
                raise ValueError(
                    "desirability[{0!r}]: target {1} must lie strictly inside the "
                    "ramp bounds ({2}, {3})".format(name, target, low, high)
                )
            d = derringer_desirability(
                series, spec["goal"], low, high, spec["exponent"], target=target
            )
        d = d.clip(lower=0.0, upper=1.0)
        out["d_" + name] = d
        w = spec["weight"]
        if w == 0:
            continue
        total_w += w
        zero |= d <= 0
        log_sum += w * np.log(d.where(d > 0, 1.0))
    if total_w <= 0:
        raise ValueError("desirability weights must sum to a positive number")
    composite = np.exp(log_sum / total_w)
    composite[zero] = 0.0
    out["desirability"] = composite
    return out


def _mutual_info(pair: pd.DataFrame) -> float:
    if len(pair) < 3 or pair["x"].nunique() < 2:
        return float("nan")

    values = mutual_info_regression(
        pair[["x"]].to_numpy(dtype=float),
        pair["y"].to_numpy(dtype=float),
        random_state=0,
    )
    return float(values[0])


def _blend(score_table: pd.DataFrame) -> pd.Series:
    """Geometric mean of per-score desirability. A zero on any score zeros the blend."""
    parts = []
    for name in score_table.columns:
        series = score_table[name]
        finite = series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(finite) == 0 or float(finite.min()) == float(finite.max()):
            desirability = pd.Series(1.0, index=series.index)
            desirability[series.isna()] = 0.0
        else:
            desirability = derringer_desirability(
                series, "maximize", float(finite.min()), float(finite.max()), 1.0
            )
        parts.append(desirability.clip(lower=0.0))
    stacked = pd.concat(parts, axis=1)
    # A single NaN (mapped to 0) zeros the geometric mean.
    product = stacked.prod(axis=1)
    return product ** (1.0 / stacked.shape[1])


@dataclass
class StepSelectAuto:
    """Keep the columns whose blended training scores rank highest.

    ``scores`` names the training-only scores to blend (``corr``,
    ``variance``, ``mutual_info``, or any ``py_recipes.filter_scores`` registry
    name). ``top_n`` keeps that many columns. ``prop_terms`` keeps that
    fraction (at least one) when ``top_n`` is unset. Both fields accept
    ``tune()``.

    ``desirability`` maps score names to Derringer-Suich specs
    (``goal`` / ``low`` / ``high`` / ``target`` / ``exponent`` (``scale``) /
    ``weight`` (``importance``)); its keys are blended together with any extra
    ``scores``. Unspecified bounds default to the observed training range, so
    ``desirability=None`` reproduces the original equal-weight blend.
    ``desirability_`` exposes the per-score and composite values after prep.
    """

    scores: Optional[List[str]] = None
    prop_terms: Optional[float] = None
    top_n: Optional[int] = None
    outcome: Optional[str] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    is_supervised: bool = True
    desirability: Optional[Dict[str, Dict[str, Any]]] = None

    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _blend: pd.Series = field(default=None, init=False, repr=False)
    _desirability_table: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.desirability is not None:
            if not isinstance(self.desirability, Mapping) or not self.desirability:
                raise ValueError("desirability must be a non-empty dict of score -> spec")
            names = list(self.desirability)
            for name in self.scores or []:
                if name not in names:
                    names.append(name)
            self.scores = names
        elif self.scores is None:
            self.scores = ["corr"]
        else:
            self.scores = list(self.scores)
        if not self.scores:
            raise ValueError("step_select_auto requires at least one score")
        unknown = [name for name in self.scores if not _known_score(name)]
        if unknown:
            from py_recipes.filter_scores import FILTER_SCORES

            raise ValueError(
                "unknown score(s) {0}. Choose from {1}.".format(
                    unknown, ", ".join(list(_SCORE_NAMES) + list(FILTER_SCORES))
                )
            )
        if len(set(self.scores)) != len(self.scores):
            raise ValueError("duplicate score names in {0}".format(self.scores))
        self._specs = {
            name: _normalise_spec(name, (self.desirability or {}).get(name)) for name in self.scores
        }
        if sum(spec["weight"] for spec in self._specs.values()) <= 0:
            raise ValueError("desirability weights must sum to a positive number")
        if self.prop_terms is not None and not _is_tune(self.prop_terms):
            if not isinstance(self.prop_terms, (int, float)) or isinstance(self.prop_terms, bool):
                raise ValueError("prop_terms must be in (0, 1], got {0!r}".format(self.prop_terms))
            if not 0 < float(self.prop_terms) <= 1:
                raise ValueError("prop_terms must be in (0, 1], got {0!r}".format(self.prop_terms))
        if self.top_n is not None and not _is_tune(self.top_n):
            _as_int(self.top_n, "top_n")

    @property
    def desirability_(self) -> pd.DataFrame:
        """Per-predictor raw scores, ``d_<score>`` values and the composite.

        One row per scored predictor (column ``variable``), sorted by
        descending ``desirability``; ``selected`` marks the kept predictors.
        """
        if not self._is_prepared:
            raise ValueError("Step has not been prepared yet. Call prep() first.")
        if self._desirability_table is None:
            return pd.DataFrame(columns=["variable", "desirability", "selected"])
        table = self._desirability_table.copy()
        table["selected"] = table.index.isin(self._selected_features)
        table = table.sort_values("desirability", ascending=False, kind="mergesort")
        return table.rename_axis("variable").reset_index()

    @property
    def selected_features_(self) -> List[str]:
        if not self._is_prepared:
            raise ValueError("Step has not been prepared yet. Call prep() first.")
        return list(self._selected_features)

    def prep(self, data: pd.DataFrame, training: bool = True):
        if self.skip or not training:
            return self
        if _is_tune(self.top_n) or _is_tune(self.prop_terms):
            raise ValueError(
                "step_select_auto received an unresolved tune() value. "
                "Resolve prop_terms and top_n before prep."
            )
        outcome = self.outcome or _outcome_name(data, self.columns, "step_select_auto")
        if outcome is None or outcome not in data.columns:
            raise ValueError("step_select_auto could not find the outcome column")
        from py_recipes.selectors import resolve_step_columns

        columns = [
            column
            for column in resolve_step_columns(self.columns, data)
            if column != outcome and pd.api.types.is_numeric_dtype(data[column])
        ]
        prepared = replace(self)
        prepared.outcome = outcome
        if not columns:
            warnings.warn("step_select_auto: no numeric predictors; step is a no-op", UserWarning)
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared

        table = _score_frame(data, columns, outcome, self.scores)
        if self.desirability is None:
            # Original equal-weight blend over the observed ranges (unchanged order).
            blend = _blend(table).sort_values(ascending=False)
            detail = _desirability_table(table, self._specs)
        else:
            detail = _desirability_table(table, self._specs)
            blend = detail["desirability"].sort_values(ascending=False, kind="mergesort")
        keep_n = len(columns)
        if self.top_n is not None:
            keep_n = min(len(columns), _as_int(self.top_n, "top_n"))
        elif self.prop_terms is not None:
            keep_n = max(1, int(np.ceil(float(self.prop_terms) * len(columns))))
        prepared._selected_features = list(blend.index[:keep_n])
        prepared._blend = blend
        prepared._desirability_table = pd.concat([table, detail], axis=1)
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        if self.skip or not self._is_prepared:
            return data.copy()
        selected = set(self._selected_features)
        candidates = set(self._blend.index) if self._blend is not None else selected
        keep = [
            column
            for column in data.columns
            if column == self.outcome or column in selected or column not in candidates
        ]
        return data.loc[:, keep].copy()


def _is_tune(value) -> bool:
    return type(value).__name__ == "TuneParameter"


_CONVENTIONAL_OUTCOME_NAMES = ("y", "target", "outcome")


def _outcome_name(data: pd.DataFrame, columns=None, step_name: str = "step") -> Optional[str]:
    """Outcome column for a supervised selection step.

    Order: the ``_recipe_outcome`` the recipe stamped, then
    ``data.attrs["outcome"]``. Only when neither is present (a standalone
    ``prep`` outside a recipe) is a conventional name (``y`` / ``target`` /
    ``outcome``) guessed, and only when the guess is unambiguous: exactly one
    of those names is a column and the step was not explicitly told to treat
    it as a predictor (``columns=`` naming it). Otherwise ``ValueError`` is
    raised so a predictor named ``y`` is never silently used as the outcome.
    Returns ``None`` when no candidate exists at all.
    """
    recipe_outcome = getattr(data, "_recipe_outcome", None)
    if isinstance(recipe_outcome, str) and recipe_outcome in data.columns:
        return recipe_outcome
    stamped = data.attrs.get("outcome") if hasattr(data, "attrs") else None
    if isinstance(stamped, str) and stamped in data.columns:
        return stamped
    found = [name for name in _CONVENTIONAL_OUTCOME_NAMES if name in data.columns]
    if not found:
        return None
    if len(found) > 1:
        raise ValueError(
            f"{step_name}: no outcome was stamped by a recipe and several "
            f"conventional outcome names are columns ({found}); pass outcome= "
            "to say which one is the outcome."
        )
    if isinstance(columns, str):
        named = {columns}
    elif isinstance(columns, (list, tuple, set)):
        named = {c for c in columns if isinstance(c, str)}
    else:
        named = set()
    if found[0] in named:
        raise ValueError(
            f"{step_name}: column {found[0]!r} is named in columns= as a "
            "predictor, so it cannot also be guessed as the outcome; pass "
            "outcome= explicitly."
        )
    return found[0]
