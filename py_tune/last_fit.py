"""Final fit on an analysis set, scored on the assessment set.

``last_fit()`` matches ``tune::last_fit``: one unfitted workflow (or a model
specification plus a formula or recipe) is fit on the analysis rows of a
single ``rsplit`` and judged on the assessment rows. The result carries
those assessment metrics and predictions, the fitted workflow, and a notes
table. Warnings raised while fitting are recorded there, and one ``event``
row always records the analysis and assessment sizes.

Unresolved ``tune()`` parameters are rejected. Finalize them with
``finalize_workflow()`` before calling ``last_fit()``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional
import warnings

import numpy as np
import pandas as pd

from py_parsnip import ModelFit, ModelSpec
from py_rsample import InitialValidationSplit, RSplit, Split, ValidationSet, testing
from py_workflows import Workflow, WorkflowFit, workflow

from .tune import (
    TuneParameter,
    _fit_single_fold,
    _fold_outcome,
    _recipe_steps,
    _split_member_indices,
    _step_field_items,
)

LAST_FIT_ID = "train/test split"
LAST_FIT_CONFIG = "pre0_mod0_post0"


@dataclass(frozen=True)
class LastFitControl:
    """Controls for :func:`last_fit`.

    ``event_level`` is accepted for parity with ``control_last_fit``
    (``"first"`` or ``"second"``). Regression metrics do not use it.
    ``allow_par`` is stored and ignored: a last fit is one split.
    """

    verbose: bool = False
    event_level: str = "first"
    allow_par: bool = False


def control_last_fit(
    verbose: bool = False,
    event_level: str = "first",
    allow_par: bool = False,
) -> LastFitControl:
    """Build a :class:`LastFitControl`.

    Args:
        verbose: Print the last-fit event after the assessment set is scored.
        event_level: ``"first"`` or ``"second"``. Reserved for class metrics.
        allow_par: Accepted and ignored. ``last_fit()`` scores one split.
    """
    if event_level not in ("first", "second"):
        raise ValueError("event_level must be 'first' or 'second'.")
    if allow_par:
        warnings.warn(
            "control_last_fit(allow_par=True) has no effect; last_fit() scores one split.",
            UserWarning,
            stacklevel=2,
        )
    return LastFitControl(
        verbose=bool(verbose),
        event_level=event_level,
        allow_par=bool(allow_par),
    )


@dataclass
class LastFitResults:
    """One-split result of :func:`last_fit`.

    Attributes:
        metrics: Assessment-set metrics (``metric``, ``value``, ``.resample``,
            ``.config``). ``.resample`` is ``"train/test split"``.
        predictions: Assessment-set predictions, including the outcome column,
            ``id``, ``.row`` (position in the split's original data), and
            ``.config`` ``pre0_mod0_post0``.
        workflow: Workflow fitted on the analysis set only.
        split: The ``RSplit`` that was fit.
        notes: Event log with columns ``location``, ``type``, and ``note``.
            One ``event`` row records ``analysis_n`` and ``assessment_n``.
            Warnings captured during the fit are ``type="warning"``.
        id: Resample id, always ``"train/test split"``.
        config: Parameter config id, ``pre0_mod0_post0`` when nothing was tuned.
        analysis_n: Rows in the analysis set.
        assessment_n: Rows in the assessment set.
    """

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    workflow: Any
    split: Any
    notes: pd.DataFrame
    id: str = LAST_FIT_ID
    config: str = LAST_FIT_CONFIG
    analysis_n: int = 0
    assessment_n: int = 0

    def collect_metrics(self) -> pd.DataFrame:
        """Return a copy of the assessment-set metrics."""
        return self.metrics.copy()

    def collect_predictions(self) -> pd.DataFrame:
        """Return a copy of the assessment-set predictions."""
        return self.predictions.copy()

    def collect_notes(self) -> pd.DataFrame:
        """Return a copy of the fit event log."""
        return self.notes.copy()

    def extract_workflow(self) -> Any:
        """Return the workflow fitted on the analysis set."""
        if self.workflow is None:
            raise ValueError("last_fit() did not produce a fitted workflow.")
        return self.workflow

    def __repr__(self) -> str:
        return (
            "LastFitResults\n"
            f"  id: {self.id}\n"
            f"  split: analysis={self.analysis_n}, assessment={self.assessment_n}\n"
            f"  metrics: {len(self.metrics)} rows\n"
            f"  predictions: {len(self.predictions)} rows\n"
            f"  notes: {len(self.notes)} events\n"
            "  workflow: fitted on the analysis set"
        )


def last_fit(
    object: Any,
    *args: Any,
    split: Any = None,
    preprocessor: Any = None,
    metrics: Any = None,
    control: Optional[Any] = None,
    add_validation_set: bool = False,
) -> LastFitResults:
    """Fit on the analysis set and evaluate on the assessment set.

    Calling forms:

    * ``last_fit(workflow, split)``
    * ``last_fit(model_spec, preprocessor, split)`` where ``preprocessor`` is
      a formula string or a recipe
    * ``last_fit(model_spec, split, preprocessor=formula)``

    ``split`` is one ``RSplit`` (``initial_split`` / ``initial_time_split``)
    or an ``InitialValidationSplit``. A resampling object with more than one
    split is rejected; use ``fit_resamples()`` for that.

    The workflow is fit only on the analysis rows. Metrics and predictions
    come from the assessment rows. Lag, rolling, and other history steps
    still see the analysis rows when the assessment set is baked, because the
    fitted workflow keeps that history.

    On an ``InitialValidationSplit``, ``add_validation_set=False`` drops the
    validation rows before the fit, so they are neither analysis nor
    assessment. ``add_validation_set=True`` puts training and validation rows
    in the analysis set, in that order, and still scores only the test rows.
    A two-way split ignores the flag. ``validation_set()`` has already dropped
    the test rows, so it cannot be combined with ``add_validation_set=True``.

    Args:
        object: Unfitted workflow, or a parsnip model specification.
        split: Single analysis/assessment split, or a three-way validation split.
        preprocessor: Formula or recipe. Required when ``object`` is a model
            specification, and rejected when ``object`` is already a workflow.
        metrics: A ``metric_set``, a list of metric callables, or ``None`` for
            RMSE, MAE, and R-squared.
        control: A :class:`LastFitControl` from :func:`control_last_fit`.
        add_validation_set: Include the validation rows in the analysis set
            when ``split`` is an ``InitialValidationSplit``.

    Returns:
        :class:`LastFitResults` for the assessment set.

    Raises:
        ValueError: Unresolved ``tune()`` parameters, or a fitted object.
        TypeError: The object or split is the wrong kind.
        RuntimeError: The analysis fit or assessment predict failed.
    """
    ctrl = _as_control(control)
    split, preprocessor = _bind_split_and_preprocessor(args, split, preprocessor)
    rsplit = _coerce_split(split, add_validation_set=add_validation_set)
    wf = _as_workflow(object, preprocessor)
    unresolved = _unresolved_tune_labels(wf)
    if unresolved:
        raise ValueError(
            "last_fit() cannot run while tune() parameters are unresolved "
            f"({', '.join(unresolved)}). Finalize them with finalize_workflow() first."
        )

    analysis_n = len(rsplit.analysis())
    assessment_n = len(rsplit.assessment())
    inner = getattr(rsplit, "split", None)
    split_id = getattr(inner, "id", None) or LAST_FIT_ID

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics_df, predictions_df, error_msg, wf_fit = _fit_single_fold(
            wf,
            rsplit,
            0,
            metrics,
            True,
            n_folds=1,
            resample_label=LAST_FIT_ID,
            config_name=LAST_FIT_CONFIG,
            return_fit=True,
            parent_rows=False,
        )

    notes_rows = [
        {"location": "last_fit", "type": "warning", "note": str(item.message)} for item in caught
    ]
    for item in caught:
        warnings.warn(str(item.message), item.category, stacklevel=2)

    if error_msg:
        notes_rows.append({"location": "last_fit", "type": "error", "note": error_msg})
        raise RuntimeError(error_msg)

    event = (
        f"event=last_fit; analysis_n={analysis_n}; "
        f"assessment_n={assessment_n}; split_id={split_id}"
    )
    notes_rows.append({"location": "last_fit", "type": "event", "note": event})
    if ctrl.verbose:
        print(event)

    outcome = _fold_outcome(wf, wf_fit)
    predictions_df = _attach_assessment_columns(predictions_df, rsplit, outcome)
    notes = pd.DataFrame(notes_rows, columns=["location", "type", "note"])
    return LastFitResults(
        metrics=metrics_df.copy(),
        predictions=predictions_df,
        workflow=wf_fit,
        split=rsplit,
        notes=notes,
        id=LAST_FIT_ID,
        config=LAST_FIT_CONFIG,
        analysis_n=analysis_n,
        assessment_n=assessment_n,
    )


def _as_control(control: Optional[Any]) -> LastFitControl:
    if control is None:
        return control_last_fit()
    if isinstance(control, LastFitControl):
        return control
    if isinstance(control, dict):
        unknown = set(control) - {"verbose", "event_level", "allow_par"}
        if unknown:
            raise TypeError(f"Unknown control_last_fit keys: {sorted(unknown)}")
        return control_last_fit(**control)
    raise TypeError("control must be a control_last_fit() result or None.")


def _bind_split_and_preprocessor(args, split, preprocessor):
    if len(args) > 2:
        raise TypeError(
            "last_fit() takes at most a preprocessor and a split after the model or workflow."
        )
    positional = list(args)
    if len(positional) == 2:
        first, second = positional
        if split is not None or preprocessor is not None:
            raise TypeError("last_fit() received the split or preprocessor twice.")
        if _is_preprocessor(first):
            return second, first
        if _looks_like_split(first) and _is_preprocessor(second):
            return first, second
        raise TypeError(
            "Pass last_fit(workflow, split) or last_fit(model_spec, preprocessor, split)."
        )
    if len(positional) == 1:
        only = positional[0]
        if _is_preprocessor(only) and not _looks_like_split(only):
            if preprocessor is not None:
                raise TypeError("last_fit() received the preprocessor twice.")
            preprocessor = only
        else:
            if split is not None:
                raise TypeError("last_fit() received the split twice.")
            split = only
    if split is None:
        raise TypeError(
            "last_fit() is missing the split "
            "(an rsplit from initial_split() or initial_time_split())."
        )
    return split, preprocessor


def _looks_like_split(obj: Any) -> bool:
    if isinstance(obj, (RSplit, Split)):
        return True
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], (RSplit, Split)):
        return True
    splits = getattr(obj, "splits", None)
    return isinstance(splits, (list, tuple))


def _is_preprocessor(obj: Any) -> bool:
    if isinstance(obj, str):
        return True
    return hasattr(obj, "steps") and hasattr(obj, "prep")


def _coerce_split(split: Any, add_validation_set: bool = False) -> RSplit:
    if isinstance(split, InitialValidationSplit):
        return _rsplit_from_validation(split, add_validation_set)
    if add_validation_set and isinstance(split, ValidationSet):
        raise TypeError(
            "add_validation_set=True applies to an InitialValidationSplit "
            "from initial_validation_split() or initial_validation_time_split(). "
            "validation_set() has already dropped the test rows."
        )
    if isinstance(split, RSplit):
        return split
    if isinstance(split, Split):
        return RSplit(split)
    splits = getattr(split, "splits", None)
    if isinstance(splits, (list, tuple)):
        if len(splits) != 1:
            raise ValueError(
                "last_fit() expects one rsplit (from initial_split or initial_time_split), "
                f"not a resampling object with {len(splits)} splits. "
                "Use fit_resamples() to score every split."
            )
        return _coerce_split(splits[0], add_validation_set=add_validation_set)
    if isinstance(split, (list, tuple)) and split and isinstance(split[0], (RSplit, Split)):
        if len(split) != 1:
            raise ValueError(
                "last_fit() expects one rsplit, "
                f"not {len(split)} splits. Use fit_resamples() to score every split."
            )
        return _coerce_split(split[0], add_validation_set=add_validation_set)
    raise TypeError(
        "last_fit() split must be an RSplit from initial_split() or initial_time_split(), "
        "or an InitialValidationSplit, "
        f"got {type(split).__name__}."
    )


def _rsplit_from_validation(split: InitialValidationSplit, add_validation_set: bool) -> RSplit:
    """Turn a three-way split into the rsplit ``tune::last_fit`` scores.

    Matches ``prepare_validation_split``: ``out_id`` is the complement of
    ``in_id``. ``make_splits`` sorts indices, which would put interleaved
    validation rows back into time order, so this builds the ``Split``
    directly and keeps ``c(train_id, val_id)`` order.
    """
    train_id = np.asarray(split.train_id, dtype=int)
    val_id = np.asarray(split.val_id, dtype=int)
    test_id = np.asarray(split.test_id, dtype=int)
    if add_validation_set:
        frame = split.data
        in_id = np.concatenate([train_id, val_id]) if len(val_id) else train_id.copy()
        out_id = np.sort(test_id)
    else:
        frame, in_id, out_id = _drop_validation_rows(split.data, train_id, val_id, test_id)
    _reject_overlapping_roles(in_id, out_id)
    return RSplit(
        Split(
            data=frame,
            in_id=np.asarray(in_id, dtype=int),
            out_id=np.asarray(out_id, dtype=int),
            id=split.id,
        )
    )


def _drop_validation_rows(data, train_id, val_id, test_id):
    """Remove validation rows and remap train/test positions into that frame."""
    n = len(data)
    keep = np.ones(n, dtype=bool)
    if len(val_id):
        keep[np.asarray(val_id, dtype=int)] = False
    kept = np.flatnonzero(keep)
    locator = np.empty(n, dtype=int)
    locator[kept] = np.arange(len(kept))
    frame = data.iloc[kept].reset_index(drop=True)
    train_pos = locator[np.asarray(train_id, dtype=int)]
    test_pos = np.sort(locator[np.asarray(test_id, dtype=int)])
    return frame, train_pos, test_pos


def _reject_overlapping_roles(in_id, out_id) -> None:
    shared = set(np.asarray(in_id, dtype=int).tolist()) & set(
        np.asarray(out_id, dtype=int).tolist()
    )
    if shared:
        raise ValueError(
            "last_fit() refused a validation split whose analysis rows overlap the test rows."
        )


def _as_workflow(object: Any, preprocessor: Any) -> Workflow:
    if isinstance(object, (WorkflowFit, ModelFit)):
        raise ValueError(
            "last_fit() takes an unfitted model specification or workflow. "
            "The object is already fitted."
        )
    if isinstance(object, Workflow):
        if preprocessor is not None:
            raise ValueError(
                "Do not pass preprocessor when object is a workflow; "
                "the workflow already owns its formula or recipe."
            )
        if object.spec is None:
            raise ValueError("Workflow must have a model specification before last_fit().")
        return object
    if isinstance(object, ModelSpec):
        if preprocessor is None:
            raise ValueError(
                "A model specification needs a formula string or recipe preprocessor. "
                "Example: last_fit(linear_reg(), 'y ~ x', split)."
            )
        built = workflow()
        if isinstance(preprocessor, str):
            built = built.add_formula(preprocessor)
        elif hasattr(preprocessor, "prep") and hasattr(preprocessor, "add_step"):
            built = built.add_recipe(preprocessor)
        else:
            raise TypeError(
                "preprocessor must be a formula string or a recipe, "
                f"got {type(preprocessor).__name__}."
            )
        return built.add_model(object)
    raise TypeError(
        "The first argument to last_fit() must be a model specification or an unfitted "
        f"workflow, got {type(object).__name__}."
    )


def _unresolved_tune_labels(wf: Workflow) -> list:
    labels = []
    spec = getattr(wf, "spec", None)
    args = getattr(spec, "args", None)
    if isinstance(args, Mapping):
        pairs = list(args.items())
    elif isinstance(args, (list, tuple)):
        pairs = list(args)
    else:
        pairs = []
    for name, value in pairs:
        if isinstance(value, TuneParameter):
            labels.append(str(value.id or name))
    for index, step in enumerate(_recipe_steps(wf)):
        for name, value in _step_field_items(step):
            if isinstance(value, TuneParameter):
                labels.append(str(value.id or f"recipe_{index}_{name}"))
    return labels


def _attach_assessment_columns(predictions: pd.DataFrame, split: RSplit, outcome: Optional[str]):
    if predictions is None or predictions.empty:
        return predictions if isinstance(predictions, pd.DataFrame) else pd.DataFrame()
    frame = predictions.copy()
    frame["id"] = LAST_FIT_ID
    if ".row" not in frame.columns:
        return _order_prediction_columns(frame, outcome)
    positions = []
    for label in frame[".row"].tolist():
        try:
            positions.append(int(label))
        except (TypeError, ValueError):
            return _order_prediction_columns(frame, outcome)
    assess = testing(split)
    if (
        outcome
        and outcome in assess.columns
        and outcome not in frame.columns
        and all(0 <= pos < len(assess) for pos in positions)
    ):
        frame[outcome] = assess.iloc[positions][outcome].to_numpy()
    _, out_id = _split_member_indices(split)
    if out_id is not None:
        source = np.asarray(out_id)
        mapped = []
        for pos in positions:
            if 0 <= pos < len(source):
                mapped.append(int(source[pos]))
            else:
                mapped.append(pos)
        frame[".row"] = mapped
    return _order_prediction_columns(frame, outcome)


def _order_prediction_columns(frame: pd.DataFrame, outcome: Optional[str]) -> pd.DataFrame:
    preferred = [
        col
        for col in (".pred", outcome, "id", ".row", ".resample", ".config")
        if col and col in frame.columns
    ]
    rest = [col for col in frame.columns if col not in preferred]
    return frame.loc[:, preferred + rest]
