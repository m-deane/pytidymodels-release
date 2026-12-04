"""Turn a dashboard postprocessor payload into ``add_postprocessor`` arguments."""

from typing import Any, Dict, Optional

import pandas as pd

from py_workflows.postprocessor import Postprocessor, apply_postprocessor


def class_label(value: Any) -> Any:
    """Keep integer-looking labels as ints so they match a 0/1 outcome."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("class label must be text or a number")
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number) if number.is_integer() else number
    text = str(value).strip()
    if text == "":
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return int(number)
    return number


def postprocessor_kwargs(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return kwargs for ``Workflow.add_postprocessor``, or None when unset.

    Raises ``ValueError`` when a bound, round, or threshold is present and invalid.
    """
    if not raw:
        return None
    clip_lower = raw.get("clip_lower")
    clip_upper = raw.get("clip_upper")
    round_digits = raw.get("round")
    threshold = raw.get("threshold")
    calibrate = raw.get("calibrate") or None
    calibration_prop = raw.get("calibration_prop")
    buffer = raw.get("buffer")
    if (
        clip_lower is None
        and clip_upper is None
        and round_digits is None
        and threshold is None
        and calibrate is None
        and calibration_prop is None
        and buffer is None
    ):
        return None

    clip = None
    if clip_lower is not None or clip_upper is not None:
        clip = (clip_lower, clip_upper)

    kwargs: Dict[str, Any] = {
        "clip": clip,
        "round": round_digits,
        "threshold": threshold,
        "calibrate": calibrate,
        "calibration_prop": calibration_prop,
        "buffer": buffer,
    }
    positive = class_label(raw.get("positive_class"))
    negative = class_label(raw.get("negative_class"))
    if positive is not None:
        kwargs["positive_class"] = positive
    if negative is not None:
        kwargs["negative_class"] = negative

    Postprocessor.build(
        clip=clip,
        round_digits=round_digits,
        threshold=threshold,
        positive_class=kwargs.get("positive_class", 1),
        negative_class=kwargs.get("negative_class", 0),
        calibrate=calibrate,
        calibration_prop=calibration_prop,
        buffer=buffer,
    )
    return kwargs


def _built_postprocessor(raw: Optional[Dict[str, Any]]) -> Optional[Postprocessor]:
    kwargs = postprocessor_kwargs(raw)
    if kwargs is None:
        return None
    return Postprocessor.build(
        clip=kwargs.get("clip"),
        round_digits=kwargs.get("round"),
        threshold=kwargs.get("threshold"),
        positive_class=kwargs.get("positive_class", 1),
        negative_class=kwargs.get("negative_class", 0),
        calibrate=kwargs.get("calibrate"),
        calibration_prop=kwargs.get("calibration_prop"),
        buffer=kwargs.get("buffer"),
    )


def _adjust_prediction_column(frame: pd.DataFrame, column: str, post: Postprocessor) -> None:
    """Clip, round, and threshold one displayed prediction column in place."""
    if column not in frame.columns:
        return
    numeric = pd.to_numeric(frame[column], errors="coerce")
    mask = numeric.notna()
    if not bool(mask.any()):
        return
    adjusted = apply_postprocessor(pd.DataFrame({".pred": numeric[mask].to_numpy()}), post)
    frame.loc[mask, column] = adjusted[".pred"].to_numpy()
    if ".pred_class" not in adjusted.columns:
        return
    if "pred_class" not in frame.columns:
        frame["pred_class"] = pd.NA
    frame.loc[mask, "pred_class"] = adjusted[".pred_class"].to_numpy()


def adjust_output_records(records: Any, raw: Optional[Dict[str, Any]]) -> Any:
    """Apply the postprocessor to displayed ``fitted`` and ``forecast`` columns.

    ``predict()`` already adjusts test predictions. Training rows come from
    ``extract_outputs()``, which is not on that path, so the table the dashboard
    shows would otherwise keep the raw fitted values.
    """
    post = _built_postprocessor(raw)
    if post is None or records is None:
        return records
    as_frame = isinstance(records, pd.DataFrame)
    frame = records.copy() if as_frame else pd.DataFrame(records)
    if frame.empty:
        return records
    for column in ("fitted", "forecast"):
        _adjust_prediction_column(frame, column, post)
    if "actuals" in frame.columns and "fitted" in frame.columns:
        frame["residuals"] = pd.to_numeric(frame["actuals"], errors="coerce") - pd.to_numeric(
            frame["fitted"], errors="coerce"
        )
    if as_frame:
        return frame
    return frame.to_dict("records")
