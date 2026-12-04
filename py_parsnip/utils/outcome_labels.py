"""Shared helpers for classification outcomes and prediction frames."""

from typing import Any

import numpy as np
import pandas as pd


def collapse_outcome(y: Any) -> Any:
    """Collapse a molded outcome, including one-hot columns, to a 1-d label series.

    Regression callers should keep using a single outcome column. This helper is
    for classification, where formulas often expand a factor into dummy columns.
    """
    if isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[1] > 1:
        return pd.Series(y.argmax(axis=1))

    if not isinstance(y, pd.DataFrame):
        return y

    if y.shape[1] == 1:
        return y.iloc[:, 0]

    class_labels = []
    for col in y.columns:
        text = str(col)
        if "[" in text and "]" in text:
            class_labels.append(text.split("[")[1].split("]")[0])
        else:
            class_labels.append(col)
    return pd.Series(
        [class_labels[i] for i in y.values.argmax(axis=1)],
        index=y.index,
    )


def as_indexed_series(y: Any, index: Any) -> pd.Series:
    """Return ``y`` as a Series aligned to ``index`` (needed for ``.iloc`` splits)."""
    collapsed = collapse_outcome(y)
    if isinstance(collapsed, pd.Series):
        return collapsed
    return pd.Series(np.asarray(collapsed).ravel(), index=index)


def label_token(value: Any) -> str:
    """Stable column suffix for a class label (``1.0`` -> ``1``)."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def classification_frame(model: Any, X: Any, pred_type: str, model_name: str) -> pd.DataFrame:
    """``.pred_class`` or ``.pred_<class>`` from a fitted sklearn-style classifier."""
    index = X.index if isinstance(X, pd.DataFrame) else None
    if pred_type == "class":
        pred = np.asarray(model.predict(X))
        if pred.ndim > 1 and pred.shape[1] == 1:
            pred = pred.ravel()
        return pd.DataFrame({".pred_class": pred}, index=index)
    if pred_type == "prob":
        probs = np.asarray(model.predict_proba(X))
        classes = list(model.classes_)
        columns = [".pred_{}".format(label_token(cls)) for cls in classes]
        return pd.DataFrame(probs, columns=columns, index=index)
    raise ValueError(
        "{} in classification mode supports type='class' or 'prob', got {!r}".format(
            model_name, pred_type
        )
    )
