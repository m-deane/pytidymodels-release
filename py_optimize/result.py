"""Result of a prescriptive optimisation run."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SIGN_CHECK_COLUMNS = [
    "variable",
    "baseline",
    "recommended",
    "expected_sign",
    "direction",
    "contradicts",
]


def empty_sign_check() -> pd.DataFrame:
    """Empty sign-check frame with the stable column set."""
    return pd.DataFrame(columns=SIGN_CHECK_COLUMNS)


def python_scalar(value: Any) -> Any:
    """Convert a numpy scalar to a builtin so results JSON-encode cleanly."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


_PATH_LABEL = re.compile(r"^(?P<name>.*)\[t=\d+\]$")


def _finite_or_none(value: float) -> Optional[float]:
    """NaN is not valid JSON; the stacked nested top line reports ``None``."""
    number = float(value)
    return number if np.isfinite(number) else None


def _close(left: Any, right: Any) -> bool:
    try:
        return bool(np.isclose(float(left), float(right), rtol=1e-5, atol=1e-8, equal_nan=True))
    except (TypeError, ValueError):
        return bool(left == right)


def _row_is_best(row: pd.Series, best_inputs: Dict[str, Any], predicted: float) -> bool:
    """True when this augmented row is the returned recommendation."""
    if ".pred" not in row.index or not _close(row[".pred"], predicted):
        return False
    if best_inputs and all(isinstance(value, dict) for value in best_inputs.values()):
        group = row["group"] if "group" in row.index else None
        if not isinstance(group, str):
            return False
        chosen = best_inputs.get(group) or {}
        return all(_close(row[key], value) for key, value in chosen.items() if key in row.index)
    return all(
        _close(row[key], value)
        for key, value in best_inputs.items()
        if key in row.index and not isinstance(value, dict)
    )


_SHARED_LABEL = re.compile(r"^(?P<name>.*)\[\d+:(?P<group>.*)\]$")


def _best_position(frame: pd.DataFrame, chosen: Dict[str, Any], predicted: Any) -> int:
    """Position in ``frame`` of the row that holds ``chosen``.

    The first row whose ``chosen`` columns all match (and whose ``.pred`` matches
    ``predicted`` when that is a finite number). When no row matches exactly, the
    row nearest to ``chosen``, then nearest to ``predicted``.
    """
    columns = [name for name in chosen if name in frame.columns]
    use_pred = (
        predicted is not None
        and ".pred" in frame.columns
        and isinstance(predicted, (int, float, np.integer, np.floating))
        and np.isfinite(float(predicted))
    )
    distance = np.zeros(len(frame))
    for name in columns:
        distance += [_gap(value, chosen[name]) for value in frame[name]]
    gap = np.zeros(len(frame))
    if use_pred:
        gap = np.array([_gap(value, predicted) for value in frame[".pred"]])
    exact = np.flatnonzero((distance == 0.0) & (gap == 0.0))
    if len(exact):
        return int(exact[0])
    order = np.lexsort((gap, distance))
    return int(order[0])


def _gap(left: Any, right: Any) -> float:
    """0 when the two values match, else their distance (1 for unordered values)."""
    if _close(left, right):
        return 0.0
    try:
        gap = abs(float(left) - float(right))
    except (TypeError, ValueError):
        return 1.0
    return gap if np.isfinite(gap) else np.inf


@dataclass
class OptimizeResult:
    """Best decision-variable assignment and the search that produced it.

    ``improvement`` is the gain in the objective (higher is better) relative
    to the baseline row. ``history`` has one row per scored candidate;
    ``n_evals`` is its length. The exact linear program logs only the
    baseline and the solution, and the slope probes it uses to check that the
    prediction is affine call ``predict()`` without being logged.
    ``sign_check`` is empty when no expected signs were supplied. ``by_group``
    is a tidy frame when a nested fit was optimised for every group, and holds
    each group's own values. ``best_path`` is the horizon-length decision frame
    from ``optimize_path``; scalar searches leave it unset.

    ``converged`` is true when the returned point is feasible and the
    objective criterion is met. For ``objective="target"`` that means the
    prediction is within ``py_optimize.search.TARGET_TOLERANCE`` of the
    target. For every other objective it means the solver reported success
    (or the search was a finite enumeration, a monotone bound or an exact
    linear program). ``solver_success`` is the solver's own flag, which can
    be false on a run that did reach its target. ``responses`` is set by
    ``optimize_desirability`` only: each response's prediction at
    ``best_inputs`` (reduced over the horizon on a path search).

    A stacked nested result has no meaningful top line: ``predicted``,
    ``baseline_predicted`` and ``improvement`` are NaN, because a mean of
    per-group outcomes mixes units. Read ``by_group``.

    ``baseline_inputs`` holds the decision-variable values of the baseline,
    keyed exactly as ``best_inputs`` (path labels such as ``x[t=0]`` on a
    path search, ``{group: {variable: value}}`` on a stacked or shared
    result). It is None on a hand-built or unpickled result.

    ``path_table()`` is the long, step-indexed reader for a horizon search
    (``optimize_path``, or ``optimize_desirability`` with ``new_data``). It
    returns one row per horizon step with ``.step``, the horizon frame's date
    columns, each decision variable's chosen value, and the per-step prediction:
    ``.pred`` for ``optimize_path``, or one ``.pred_<response>`` column per
    response for ``optimize_desirability`` (the composite is a reduction over
    the horizon, so it has no per-step column). The predictions are the ones
    that produced ``predicted`` / ``responses``, kept from the search rather than
    scored again. ``best_path`` (wide decision frame), ``history`` (``x[t=k]``
    columns) and ``best_inputs`` keep their shapes. ``path_predictions`` is the
    stored per-step prediction frame behind ``path_table()``; it is not part of
    ``to_dict()``.

    Methods: ``to_dict`` (JSON payload), ``tidy`` (baseline against
    recommended, one row per decision variable), ``glance`` (one-row run
    summary), ``augment`` (one row per candidate in ``history``).
    """

    best_inputs: Dict[str, Any]
    predicted: float
    baseline_predicted: float
    improvement: float
    history: pd.DataFrame
    n_evals: int
    converged: bool
    method: str
    warnings: List[str]
    sign_check: pd.DataFrame
    by_group: Optional[pd.DataFrame] = None
    best_path: Optional[pd.DataFrame] = None
    solver_success: bool = True
    responses: Optional[Dict[str, float]] = None
    baseline_inputs: Optional[Dict[str, Any]] = None
    path_predictions: Optional[pd.DataFrame] = None

    def path_table(self) -> pd.DataFrame:
        """Long, step-indexed table of the best path and what each step predicts.

        Columns, in order: ``.step`` (0 to horizon - 1); every datetime column of
        the horizon frame (``best_path``); the decision variables, in the order
        they were given; then ``.pred`` (``optimize_path``) or ``.pred_<response>``
        per response (``optimize_desirability``). Context and ``fixed`` columns are
        not included. The prediction columns are the per-step values of the winning
        candidate under the scorer that produced ``predicted`` (``predict``,
        ``forecast`` or ``roll_forward``), so ``score_horizon(table, reduce)``
        equals ``predicted`` (``responses[name]`` for a desirability response).

        Returns
        -------
        pandas.DataFrame
            One row per horizon step.

        Raises
        ------
        ValueError
            When the result has no horizon path (``optimize_inputs``, a scalar
            ``optimize_desirability`` or a stacked nested result), or the scorer
            kept no per-step prediction frame.
        """
        if self.best_path is None:
            raise ValueError(
                "path_table() needs a horizon search: best_path is not set on this result. "
                "Run optimize_path, or optimize_desirability with new_data=."
            )
        if self.path_predictions is None:
            raise ValueError(
                "path_table() has no per-step predictions: the scorer that produced this "
                "result returned a number without its prediction frame."
            )
        path = self.best_path.reset_index(drop=True)
        names: List[str] = []
        for label in self.best_inputs:
            match = _PATH_LABEL.match(str(label))
            name = match.group("name") if match else str(label)
            if name not in names:
                names.append(name)
        dates = [c for c in path.columns if pd.api.types.is_datetime64_any_dtype(path[c])]
        decisions = [c for c in names if c in path.columns and c not in dates]
        predictions = self.path_predictions.reset_index(drop=True)
        if len(predictions) != len(path):
            raise ValueError(
                f"path_table() found {len(predictions)} prediction rows for a "
                f"{len(path)}-step path"
            )
        table = pd.concat(
            [pd.DataFrame({".step": range(len(path))}), path[dates + decisions], predictions],
            axis=1,
        )
        return table

    def tidy(self) -> pd.DataFrame:
        """Baseline against recommended values, one row per decision variable.

        Returns
        -------
        pandas.DataFrame
            Columns ``variable``, ``baseline``, ``recommended``, one row per
            ``best_inputs`` key. When ``best_inputs`` is per-group (a stacked
            nested or shared-budget result) a leading ``group`` column is
            added. ``baseline`` is NaN when ``baseline_inputs`` is None.

        Examples
        --------
        >>> result.tidy()  # doctest: +SKIP
        """
        baseline = self.baseline_inputs or {}
        per_group = bool(self.best_inputs) and all(
            isinstance(val, dict) for val in self.best_inputs.values()
        )
        rows: List[Dict[str, Any]] = []
        if per_group:
            for group, chosen in self.best_inputs.items():
                base = baseline.get(group) or {}
                for name, value in chosen.items():
                    rows.append(
                        {
                            "group": group,
                            "variable": name,
                            "baseline": base.get(name, np.nan),
                            "recommended": value,
                        }
                    )
            return pd.DataFrame(rows, columns=["group", "variable", "baseline", "recommended"])
        for name, value in self.best_inputs.items():
            rows.append(
                {
                    "variable": name,
                    "baseline": baseline.get(name, np.nan),
                    "recommended": value,
                }
            )
        return pd.DataFrame(rows, columns=["variable", "baseline", "recommended"])

    def glance(self) -> pd.DataFrame:
        """One-row summary of the run.

        Returns
        -------
        pandas.DataFrame
            One row with ``method``, ``predicted``, ``baseline_predicted``,
            ``improvement``, ``n_evals``, ``converged``, ``solver_success``
            and ``n_warnings`` (``len(warnings)``). A stacked result keeps NaN
            in the three top-line columns.

        Examples
        --------
        >>> result.glance()  # doctest: +SKIP
        """
        return pd.DataFrame(
            [
                {
                    "method": self.method,
                    "predicted": self.predicted,
                    "baseline_predicted": self.baseline_predicted,
                    "improvement": self.improvement,
                    "n_evals": self.n_evals,
                    "converged": self.converged,
                    "solver_success": self.solver_success,
                    "n_warnings": len(self.warnings),
                }
            ]
        )

    def augment(self) -> pd.DataFrame:
        """One row per candidate in ``history``.

        A leading ``group`` column is included only when ``history`` has one.
        Then ``.eval``, the decision columns in history order, ``.pred``,
        ``.objective``, ``.violation``, ``.feasible``, any remaining history
        columns, and ``.best``. ``.best`` is true on exactly one row: the first
        row whose decision values and ``.pred`` match ``best_inputs`` and
        ``predicted``.

        A stacked nested result has one ``.best`` row per group: the first row of
        that group matching its ``best_inputs`` and its ``by_group`` prediction.
        A shared-budget result has one ``.best`` row: the first joint candidate
        whose ``<variable>[<index>:<group>]`` columns match ``best_inputs`` for
        every group. Their top-line ``predicted`` is NaN and is not used.
        """
        history = self.history.reset_index(drop=True)
        meta = ("eval", "feasible", "violation", "predicted", "objective")
        rename = {
            "eval": ".eval",
            "predicted": ".pred",
            "objective": ".objective",
            "violation": ".violation",
            "feasible": ".feasible",
        }
        names = list(history.columns)
        leading = ["group"] if "group" in names else []
        decisions = [name for name in names if name not in meta and name not in leading]
        rest = [
            name
            for name in names
            if name not in meta and name not in decisions and name not in leading
        ]
        frame = history.rename(columns=rename)
        ordered = (
            leading
            + [".eval", *decisions, ".pred", ".objective", ".violation", ".feasible"]
            + [rename.get(name, name) for name in rest]
        )
        frame = frame.loc[:, [column for column in ordered if column in frame.columns]].copy()
        per_group = bool(self.best_inputs) and all(
            isinstance(value, dict) for value in self.best_inputs.values()
        )
        if per_group and len(frame):
            frame[".best"] = self._per_group_best(frame)
            return frame
        best = []
        marked = False
        for _, row in frame.iterrows():
            hit = (not marked) and _row_is_best(row, self.best_inputs, self.predicted)
            if hit:
                marked = True
            best.append(hit)
        if not marked and len(frame):
            distance = np.abs(
                pd.to_numeric(frame[".pred"], errors="coerce").to_numpy() - self.predicted
            )
            if np.isfinite(distance).any():
                nearest = int(np.nanargmin(distance))
                best = [index == nearest for index in range(len(frame))]
        frame[".best"] = best
        return frame

    def _per_group_best(self, frame: pd.DataFrame) -> List[bool]:
        """``.best`` flags when ``best_inputs`` is ``{group: {variable: value}}``."""
        best = np.zeros(len(frame), dtype=bool)
        if "group" in frame.columns:
            predicted: Dict[Any, float] = {}
            if self.by_group is not None and {"group", "predicted"} <= set(self.by_group.columns):
                predicted = dict(zip(self.by_group["group"], self.by_group["predicted"]))
            for group, chosen in self.best_inputs.items():
                rows = np.flatnonzero((frame["group"] == group).to_numpy())
                if len(rows):
                    part = frame.iloc[rows]
                    best[rows[_best_position(part, chosen, predicted.get(group))]] = True
            return best.tolist()
        chosen: Dict[str, Any] = {}
        for column in frame.columns:
            match = _SHARED_LABEL.match(str(column))
            if not match:
                continue
            for group, values in self.best_inputs.items():
                if str(group) == match.group("group") and match.group("name") in values:
                    chosen[column] = values[match.group("name")]
        best[_best_position(frame, chosen, None)] = True
        return best.tolist()

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly view used by the dashboard route and MCP tool."""
        payload: Dict[str, Any] = {
            "best_inputs": {key: python_scalar(val) for key, val in self.best_inputs.items()},
            "predicted": _finite_or_none(self.predicted),
            "baseline_predicted": _finite_or_none(self.baseline_predicted),
            "improvement": _finite_or_none(self.improvement),
            "history": self.history.to_dict(orient="records"),
            "n_evals": self.n_evals,
            "converged": self.converged,
            "solver_success": self.solver_success,
            "method": self.method,
            "warnings": list(self.warnings),
            "sign_check": self.sign_check.to_dict(orient="records"),
            "by_group": None if self.by_group is None else self.by_group.to_dict(orient="records"),
        }
        if self.responses is not None:
            payload["responses"] = {key: float(val) for key, val in self.responses.items()}
        if self.best_path is not None:
            payload["best_path"] = self.best_path.to_dict(orient="records")
        return payload
