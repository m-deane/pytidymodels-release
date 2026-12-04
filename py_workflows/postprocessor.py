"""Adjustments applied to a workflow's prediction frame.

``bound_prediction`` (R ``probably::bound_prediction`` /
``tailor::adjust_numeric_range``) truncates numeric ``.pred``. ``clip`` is
the older range adjustment: it delegates ``.pred`` to ``bound_prediction``
and still truncates the other numeric prediction columns. Then round, then
threshold. A ``calibrate`` method is configured here and fit later, on
predictions from rows the model did not train on. ``buffer`` marks an
equivocal band around ``threshold``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from py_parsnip.utils.outcome_labels import label_token

Clip = Tuple[Optional[float], Optional[float]]
_INTERVAL_COLUMNS = (".pred", ".pred_lower", ".pred_upper", "lower", "upper")


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _is_missing_scalar(value: Any) -> bool:
    """True for None, NaN, and pd.NA. Sequences are not missing scalars."""
    if isinstance(value, (str, bytes, list, tuple, dict, set, np.ndarray, pd.Series)):
        return False
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, (np.ndarray, pd.Series)):
        return False
    return bool(missing)


def _bound(value: Any, name: str) -> Optional[float]:
    """One clip/bound side. None and NA leave that side open (R ``NA``)."""
    if _is_missing_scalar(value):
        return None
    return _real(value, name)


def _parse_limit_pair(pair: Sequence[Optional[float]], label: str) -> Clip:
    if isinstance(pair, (str, bytes)) or len(pair) != 2:
        raise ValueError("{} must be a pair (lower, upper); either bound may be None".format(label))
    lower = _bound(pair[0], "{} lower bound".format(label))
    upper = _bound(pair[1], "{} upper bound".format(label))
    if lower is None and upper is None:
        raise ValueError("{} needs at least one finite bound".format(label))
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("postprocessor {} lower bound must be <= upper bound".format(label))
    return (lower, upper)


def _truncate_numeric(
    values: pd.Series, lower: Optional[float], upper: Optional[float]
) -> pd.Series:
    """R ``ifelse`` clamp. NA stays NA. None leaves that side open."""
    array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, copy=True)
    if lower is not None:
        array = np.where(array < lower, lower, array)
    if upper is not None:
        array = np.where(array > upper, upper, array)
    return pd.Series(array, index=values.index, name=values.name)


_CALIBRATE_METHODS = ("logistic", "isotonic", "beta", "linear")


@dataclass(frozen=True)
class Postprocessor:
    """Bound, clip, round, threshold, or calibrate prediction columns.

    ``bound_prediction`` truncates ``.pred`` only (R ``probably::bound_prediction``).
    ``clip`` is the legacy range adjustment and may be set as well.
    ``round_digits`` is the ``round`` argument of ``Workflow.add_postprocessor``.
    ``calibrate`` is fit during ``Workflow.fit`` on a held-out split.
    ``buffer`` is the half-width of the equivocal zone around ``threshold``.
    """

    clip: Optional[Clip] = None
    round_digits: Optional[int] = None
    threshold: Optional[float] = None
    positive_class: Any = 1
    negative_class: Any = 0
    calibrate: Optional[str] = None
    calibration_prop: Optional[float] = None
    buffer: Optional[float] = None
    equivocal_class: str = "equivocal"
    bound_prediction: Optional[Clip] = None

    @classmethod
    def build(
        cls,
        clip: Optional[Sequence[Optional[float]]] = None,
        round_digits: Optional[int] = None,
        threshold: Optional[float] = None,
        positive_class: Any = 1,
        negative_class: Any = 0,
        calibrate: Optional[str] = None,
        calibration_prop: Optional[float] = None,
        buffer: Optional[float] = None,
        equivocal_class: str = "equivocal",
        bound_prediction: Optional[Sequence[Optional[float]]] = None,
    ) -> "Postprocessor":
        if (
            clip is None
            and bound_prediction is None
            and round_digits is None
            and threshold is None
            and calibrate is None
            and buffer is None
            and calibration_prop is None
        ):
            raise ValueError(
                "add_postprocessor needs clip, bound_prediction, round, threshold, or calibrate"
            )

        parsed_clip: Optional[Clip] = None
        if clip is not None:
            parsed_clip = _parse_limit_pair(clip, "clip")

        parsed_bound: Optional[Clip] = None
        if bound_prediction is not None:
            parsed_bound = _parse_limit_pair(bound_prediction, "bound_prediction")

        parsed_round: Optional[int] = None
        if round_digits is not None:
            if isinstance(round_digits, bool) or not isinstance(round_digits, int):
                raise ValueError("round must be an integer")
            if round_digits < 0:
                raise ValueError("round must be >= 0")
            parsed_round = round_digits

        parsed_threshold: Optional[float] = None
        if threshold is not None:
            parsed_threshold = _real(threshold, "threshold")

        parsed_calibrate: Optional[str] = None
        if calibrate is not None:
            if not isinstance(calibrate, str) or calibrate not in _CALIBRATE_METHODS:
                raise ValueError(
                    "calibrate must be one of {}; got {!r}".format(
                        ", ".join(_CALIBRATE_METHODS), calibrate
                    )
                )
            parsed_calibrate = calibrate

        parsed_prop: Optional[float] = None
        if calibration_prop is not None:
            if parsed_calibrate is None:
                raise ValueError("calibration_prop requires calibrate")
            if isinstance(calibration_prop, bool) or not isinstance(calibration_prop, (int, float)):
                raise ValueError("calibration_prop must be a number between 0 and 1")
            parsed_prop = float(calibration_prop)
            if not 0.0 < parsed_prop < 1.0:
                raise ValueError("calibration_prop must be between 0 and 1")

        parsed_buffer: Optional[float] = None
        if buffer is not None:
            if parsed_threshold is None:
                raise ValueError("buffer requires threshold")
            parsed_buffer = _real(buffer, "buffer")
            if parsed_buffer < 0:
                raise ValueError("buffer must be >= 0")

        if not isinstance(equivocal_class, str) or equivocal_class == "":
            raise ValueError("equivocal_class must be a non-empty string")

        return cls(
            clip=parsed_clip,
            round_digits=parsed_round,
            threshold=parsed_threshold,
            positive_class=positive_class,
            negative_class=negative_class,
            calibrate=parsed_calibrate,
            calibration_prop=parsed_prop,
            buffer=parsed_buffer,
            equivocal_class=equivocal_class,
            bound_prediction=parsed_bound,
        )

    def describe(self) -> str:
        parts = []
        if self.bound_prediction is not None:
            parts.append("bound_prediction={}".format(self.bound_prediction))
        if self.clip is not None:
            parts.append("clip={}".format(self.clip))
        if self.round_digits is not None:
            parts.append("round={}".format(self.round_digits))
        if self.calibrate is not None:
            parts.append("calibrate={}".format(self.calibrate))
        if self.calibration_prop is not None:
            parts.append("calibration_prop={}".format(self.calibration_prop))
        if self.threshold is not None:
            parts.append("threshold={}".format(self.threshold))
        if self.buffer is not None:
            parts.append("buffer={}".format(self.buffer))
        return ", ".join(parts)


def _prediction_columns(frame: pd.DataFrame) -> list:
    columns = []
    for col in frame.columns:
        if col == ".pred_class":
            continue
        if col in _INTERVAL_COLUMNS or (isinstance(col, str) and col.startswith(".pred_")):
            if pd.api.types.is_numeric_dtype(frame[col]):
                columns.append(col)
    return columns


def _probability_columns(frame: pd.DataFrame) -> list:
    skipped = {".pred_class", ".pred_lower", ".pred_upper"}
    columns = []
    for col in frame.columns:
        if not isinstance(col, str) or not col.startswith(".pred_") or col in skipped:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            columns.append(col)
    return columns


def _classes_from_scores(
    scores: pd.Series, post: Postprocessor, positive: Any, negative: Any
) -> np.ndarray:
    """Map scores to class labels, including the equivocal band."""
    above = scores >= post.threshold
    labels = np.where(above, positive, negative).astype(object)
    if post.buffer is None:
        return labels
    zone = (scores - post.threshold).abs() <= post.buffer
    return np.where(zone.to_numpy(), post.equivocal_class, labels)


def _apply_threshold(frame: pd.DataFrame, post: Postprocessor) -> None:
    if ".pred" in frame.columns and pd.api.types.is_numeric_dtype(frame[".pred"]):
        frame[".pred_class"] = _classes_from_scores(
            frame[".pred"], post, post.positive_class, post.negative_class
        )
        return

    columns = _probability_columns(frame)
    if not columns:
        raise ValueError(
            "threshold postprocessor needs a numeric .pred column or "
            ".pred_<class> probability columns"
        )

    token = label_token(post.positive_class)
    named = ".pred_{}".format(token)
    if named in columns:
        positive = named
    elif len(columns) == 1:
        positive = columns[0]
    else:
        positive = columns[-1]

    others = [col for col in columns if col != positive]
    if len(others) == 1:
        negative = others[0][len(".pred_") :]
    else:
        negative = post.negative_class
    positive_label = positive[len(".pred_") :]
    frame[".pred_class"] = _classes_from_scores(frame[positive], post, positive_label, negative)


def _limit_argument(value: Any, name: str) -> Optional[float]:
    """One ``bound_prediction`` limit. None and NA are open; ±Inf is kept."""
    if isinstance(value, (list, tuple, dict, set, np.ndarray, pd.Series)):
        raise ValueError("{} must be a single number".format(name))
    return _bound(value, name)


def bound_prediction(
    x: pd.DataFrame,
    lower_limit: Any = -np.inf,
    upper_limit: Any = np.inf,
) -> pd.DataFrame:
    """Truncate numeric ``.pred`` to ``[lower_limit, upper_limit]``.

    R ``probably::bound_prediction`` (and ``tailor::adjust_numeric_range``,
    which calls it). ``None``, ``NA``, and ``NaN`` leave that side open, the
    same as omitting the limit. Only ``.pred`` changes. The input frame is
    not modified.

    Raises:
        ValueError: If ``x`` is not a data frame, ``.pred`` is missing or not
            numeric, or a limit is not a single number.
    """
    if not isinstance(x, pd.DataFrame):
        raise ValueError("x should be a data frame")
    if ".pred" not in x.columns:
        raise ValueError("The argument x should have a column named .pred.")
    pred = x[".pred"]
    if not pd.api.types.is_numeric_dtype(pred) or pd.api.types.is_bool_dtype(pred):
        raise ValueError("Column .pred should be numeric.")

    lower = _limit_argument(lower_limit, "lower_limit")
    upper = _limit_argument(upper_limit, "upper_limit")
    out = x.copy()
    out[".pred"] = _truncate_numeric(pred, lower, upper)
    return out


def apply_postprocessor(frame: pd.DataFrame, post: Optional[Postprocessor]) -> pd.DataFrame:
    """Return ``frame`` with bound, clip, round, and threshold applied.

    ``bound_prediction`` runs first and owns ``.pred``. ``clip`` then truncates
    the other numeric prediction columns. When ``clip`` is set without
    ``bound_prediction``, ``.pred`` is still clamped by ``bound_prediction``
    (clip delegates). Round and threshold follow.

    ``post is None`` returns the same object. A postprocessor copies the frame
    and leaves the input unchanged.
    """
    if post is None:
        return frame
    if not isinstance(post, Postprocessor):
        raise TypeError("post must be a Postprocessor or None, got {}".format(type(post)))

    out = frame.copy()
    columns = _prediction_columns(out)
    pred_boundable = ".pred" in columns and not pd.api.types.is_bool_dtype(out[".pred"])
    delegated_pred = False
    if post.bound_prediction is not None and pred_boundable:
        lower, upper = post.bound_prediction
        out = bound_prediction(out, lower_limit=lower, upper_limit=upper)
        delegated_pred = True
    if post.clip is not None:
        lower, upper = post.clip
        if not delegated_pred and pred_boundable:
            out = bound_prediction(out, lower_limit=lower, upper_limit=upper)
            delegated_pred = True
        for col in columns:
            if col == ".pred" and delegated_pred:
                continue
            out[col] = out[col].clip(lower=lower, upper=upper)
    if post.round_digits is not None:
        for col in columns:
            out[col] = out[col].round(post.round_digits)
    if post.threshold is not None:
        _apply_threshold(out, post)
    return out


def stamp_evaluation_predictions(model_fit: Any, post: Optional[Postprocessor]) -> None:
    """Write postprocessed holdout predictions back onto ``model_fit``.

    ``ModelFit.evaluate`` stores raw engine scores. Resampling metrics already
    go through ``WorkflowFit.predict``. Holdout metrics read
    ``evaluation_data['test_predictions']``, so the same adjustment has to
    land there.
    """
    if post is None or model_fit is None:
        return
    evaluation = getattr(model_fit, "evaluation_data", None)
    if not isinstance(evaluation, dict):
        return
    predictions = evaluation.get("test_predictions")
    if not isinstance(predictions, pd.DataFrame):
        return
    evaluation["test_predictions"] = apply_postprocessor(predictions, post)
