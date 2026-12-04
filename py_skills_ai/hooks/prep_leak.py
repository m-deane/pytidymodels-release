"""Refuse a prep that would see rows past the training slice, before any fit."""

_SCALE_STEPS = frozenset({"normalize", "center", "scale"})


def check(event):
    """Return allow and a reason. Full-frame prep and a non-positive lag are refused."""
    if not isinstance(event, dict):
        return {"allow": False, "reason": "event must be a mapping"}
    if event.get("prep") == "full":
        return {
            "allow": False,
            "reason": "prep on the full frame, including rows past the training slice, is refused",
        }
    if "prep_rows" in event or "train_rows" in event:
        prep_rows = event.get("prep_rows")
        train_rows = event.get("train_rows")
        if (
            isinstance(prep_rows, bool)
            or isinstance(train_rows, bool)
            or not isinstance(prep_rows, int)
            or not isinstance(train_rows, int)
        ):
            return {"allow": False, "reason": "prep_rows and train_rows must be integers"}
        if prep_rows > train_rows:
            return {"allow": False, "reason": "prep rows include rows past the training slice"}
    step = str(event.get("step", "")).strip().lower()
    outcome = event.get("outcome")
    columns = event.get("columns") or []
    if isinstance(columns, str):
        columns = [columns]
    if step in _SCALE_STEPS and outcome is not None and outcome in columns:
        return {
            "allow": False,
            "reason": f"{outcome} is the outcome and cannot be scaled with the predictors",
        }
    if step == "lag":
        lags = event.get("lags")
        if isinstance(lags, int) and not isinstance(lags, bool):
            lags = [lags]
        if not isinstance(lags, (list, tuple)) or not lags:
            return {"allow": False, "reason": "a lag step names lags"}
        for lag in lags:
            if isinstance(lag, bool) or not isinstance(lag, int) or lag <= 0:
                return {
                    "allow": False,
                    "reason": (
                        "a lag must be a positive integer; zero or a negative lag "
                        "reads the current row or a later one"
                    ),
                }
    return {"allow": True, "reason": "prep stays on the training rows"}
