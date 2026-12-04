"""Probability and regression calibrators fit on out-of-sample predictions.

A calibrator is trained on predictions for rows the model did not see.
``calibration_prop`` takes the time-ordered tail. ``data_calibration`` is an
explicit held-out frame. Neither path refits the model on those rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression

from py_parsnip.utils.outcome_labels import label_token

_METHODS = ("logistic", "isotonic", "beta", "linear")
_PROBABILITY_METHODS = ("logistic", "isotonic", "beta")
_CLIP = 1e-6


@dataclass
class Calibrator:
    """Fitted map from a model score to a calibrated prediction.

    ``training_inputs`` are the out-of-sample scores the calibrator was fit
    on (the positive-class probability, or ``.pred`` for linear calibration).
    ``calibration_index`` is the index of those rows.
    """

    method: str
    model: Any
    source_column: str
    calibration_rows: int
    training_inputs: np.ndarray
    calibration_index: Any = None

    def apply_values(self, values: np.ndarray) -> np.ndarray:
        scores = np.asarray(values, dtype=float)
        if self.method == "isotonic":
            adjusted = np.asarray(self.model.predict(scores), dtype=float)
        elif self.method == "linear":
            adjusted = np.asarray(self.model.predict(scores.reshape(-1, 1)), dtype=float).ravel()
        elif self.method == "logistic":
            clipped = np.clip(scores, _CLIP, 1.0 - _CLIP)
            adjusted = self.model.predict_proba(clipped.reshape(-1, 1))[:, 1]
        elif self.method == "beta":
            adjusted = self.model.predict_proba(_beta_features(scores))[:, 1]
        else:
            raise ValueError("unknown calibrator method {!r}".format(self.method))
        if self.method in _PROBABILITY_METHODS:
            adjusted = np.clip(np.asarray(adjusted, dtype=float), 0.0, 1.0)
        return adjusted


def split_calibration_tail(data: pd.DataFrame, prop: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``data`` into a training head and a calibration tail.

    When a datetime column is present the frame is sorted ascending on the
    first such column (stable mergesort) and the tail is the last ``prop``
    fraction. Otherwise row order is treated as time order.
    """
    if isinstance(prop, bool) or not isinstance(prop, (int, float)):
        raise ValueError("calibration_prop must be a number between 0 and 1")
    prop = float(prop)
    if not 0.0 < prop < 1.0:
        raise ValueError("calibration_prop must be between 0 and 1")
    if len(data) < 2:
        raise ValueError("calibration_prop needs at least two rows")

    ordered = data
    for column in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[column]):
            ordered = data.sort_values(column, kind="mergesort")
            break

    n_cal = int(round(len(ordered) * prop))
    n_train = len(ordered) - n_cal
    if n_train < 1 or n_cal < 1:
        raise ValueError(
            "calibration_prop={} leaves {} training rows and {} calibration rows; "
            "both sides need at least one".format(prop, n_train, n_cal)
        )
    return ordered.iloc[:n_train].copy(), ordered.iloc[n_train:].copy()


def resolve_calibration_frames(
    data: pd.DataFrame,
    data_calibration: Optional[pd.DataFrame],
    calibration_prop: Optional[float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, calibration)`` for a calibrate postprocessor.

    Exactly one of ``data_calibration`` and ``calibration_prop`` must be set.
    """
    if data_calibration is not None and calibration_prop is not None:
        raise ValueError("pass data_calibration or calibration_prop, not both")
    if data_calibration is None and calibration_prop is None:
        raise ValueError(
            "calibrate requires data_calibration= or calibration_prop= so the "
            "calibrator is fit on rows the model did not train on"
        )
    if calibration_prop is not None:
        return split_calibration_tail(data, calibration_prop)
    if not isinstance(data_calibration, pd.DataFrame):
        raise TypeError("data_calibration must be a pandas DataFrame")
    if len(data_calibration) < 1:
        raise ValueError("data_calibration is empty")
    _reject_identical_overlap(data, data_calibration)
    return data, data_calibration


def estimate_calibrator(
    method: str,
    predictions: pd.DataFrame,
    outcomes: np.ndarray,
    positive_class: Any = 1,
) -> Calibrator:
    """Fit a calibrator on out-of-sample predictions and their outcomes."""
    if method not in _METHODS:
        raise ValueError(
            "calibrate must be one of {}; got {!r}".format(", ".join(_METHODS), method)
        )
    if len(predictions) != len(outcomes):
        raise ValueError(
            "calibrator saw {} predictions for {} calibration rows".format(
                len(predictions), len(outcomes)
            )
        )
    source = _source_column(predictions, positive_class, method)
    scores = np.asarray(predictions[source], dtype=float).ravel()
    if np.isnan(scores).any():
        raise ValueError("calibration predictions contain NaN; cannot fit a calibrator")

    if method == "linear":
        target = np.asarray(outcomes, dtype=float).ravel()
        model = _fit_linear(scores, target)
    else:
        target = _binary_outcomes(outcomes, source, positive_class)
        if len(np.unique(target)) < 2:
            raise ValueError("calibration split needs both outcome classes")
        if method == "logistic":
            model = _fit_logistic(scores, target)
        elif method == "isotonic":
            model = _fit_isotonic(scores, target)
        else:
            model = _fit_beta(scores, target)

    return Calibrator(
        method=method,
        model=model,
        source_column=source,
        calibration_rows=int(len(outcomes)),
        training_inputs=scores.copy(),
    )


def cal_apply(calibrator: Calibrator, frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with the calibrator's source column adjusted.

    Probability methods clip to ``[0, 1]``. A single complementary
    ``.pred_<class>`` column is set to ``1 - p``.
    """
    if not isinstance(calibrator, Calibrator):
        raise TypeError("calibrator must be a Calibrator, got {}".format(type(calibrator)))
    out = frame.copy()
    column = calibrator.source_column
    if column not in out.columns:
        if calibrator.method == "linear" and ".pred" in out.columns:
            column = ".pred"
        else:
            return out
    adjusted = calibrator.apply_values(out[column].to_numpy(dtype=float))
    out[column] = adjusted
    if calibrator.method in _PROBABILITY_METHODS:
        others = [name for name in _probability_columns(out) if name != column]
        if len(others) == 1:
            out[others[0]] = 1.0 - adjusted
    return out


def _reject_identical_overlap(train: pd.DataFrame, calibration: pd.DataFrame) -> None:
    overlap = train.index.intersection(calibration.index)
    if len(overlap) == 0:
        return
    shared = [column for column in train.columns if column in calibration.columns]
    if not shared:
        return
    left = train.loc[overlap, shared].sort_index()
    right = calibration.loc[overlap, shared].sort_index()
    if len(overlap) == len(calibration) and left.reset_index(drop=True).equals(
        right.reset_index(drop=True)
    ):
        raise ValueError(
            "data_calibration overlaps the training rows; a calibrator must be "
            "fit on rows the model did not train on"
        )


def _source_column(frame: pd.DataFrame, positive_class: Any, method: str) -> str:
    if method == "linear":
        if ".pred" not in frame.columns:
            raise ValueError("linear calibration needs a numeric .pred column")
        return ".pred"
    named = ".pred_{}".format(label_token(positive_class))
    if named in frame.columns and pd.api.types.is_numeric_dtype(frame[named]):
        return named
    columns = _probability_columns(frame)
    if columns:
        return columns[-1]
    if ".pred" in frame.columns and pd.api.types.is_numeric_dtype(frame[".pred"]):
        return ".pred"
    raise ValueError(
        "probability calibration needs .pred_<class> columns or a numeric .pred column"
    )


def _probability_columns(frame: pd.DataFrame) -> list:
    skipped = {".pred_class", ".pred_lower", ".pred_upper"}
    columns = []
    for column in frame.columns:
        if not isinstance(column, str) or not column.startswith(".pred_") or column in skipped:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(column)
    return columns


def _binary_outcomes(outcomes: np.ndarray, source: str, positive_class: Any) -> np.ndarray:
    if source == ".pred":
        token = label_token(positive_class)
    else:
        token = source[len(".pred_") :]
    values = np.asarray(outcomes).ravel()
    return np.array([1.0 if label_token(value) == token else 0.0 for value in values], dtype=float)


def _beta_features(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), _CLIP, 1.0 - _CLIP)
    return np.column_stack([np.log(clipped), np.log(1.0 - clipped)])


def _fit_logistic(scores: np.ndarray, target: np.ndarray) -> Any:
    clipped = np.clip(scores, _CLIP, 1.0 - _CLIP)
    model = LogisticRegression()
    model.fit(clipped.reshape(-1, 1), target)
    return model


def _fit_isotonic(scores: np.ndarray, target: np.ndarray) -> Any:
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(scores, target)
    return model


def _fit_beta(scores: np.ndarray, target: np.ndarray) -> Any:
    model = LogisticRegression()
    model.fit(_beta_features(scores), target)
    return model


def _fit_linear(scores: np.ndarray, target: np.ndarray) -> Any:
    model = LinearRegression()
    model.fit(scores.reshape(-1, 1), target)
    return model
