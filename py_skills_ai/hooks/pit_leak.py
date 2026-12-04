"""Point-in-time checks for a dated series and for vintage revisions."""

import pandas as pd

from py_backtest import create_vintage_data

_SHUFFLED_SPLITS = frozenset({"random", "vfold", "kfold", "shuffle", "shuffled", "boot"})
_DATED_TRUE = frozenset({"true", "yes", "1"})
_RANDOM_REASON = "a random fold on a dated series uses the future as if it were the past"


def _is_dated(value):
    if value is True:
        return True
    if isinstance(value, str) and value.strip().lower() in _DATED_TRUE:
        return True
    return type(value) is int and value == 1


def _stamp(value):
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp):
        return None
    return stamp


def _later(left, right):
    """True when left is strictly after right. 'bad' or 'mixed' when it cannot be ordered."""
    lhs = _stamp(left)
    rhs = _stamp(right)
    if lhs is None or rhs is None:
        return "bad"
    lhs_aware = lhs.tzinfo is not None
    rhs_aware = rhs.tzinfo is not None
    if lhs_aware != rhs_aware:
        return "mixed"
    if lhs_aware:
        lhs = lhs.tz_convert("UTC")
        rhs = rhs.tz_convert("UTC")
    return bool(lhs > rhs)


def _names(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def check(event):
    """Return allow and a reason. A future revision used as a predictor is refused."""
    if not isinstance(event, dict):
        return {"allow": False, "reason": "event must be a mapping"}
    split = str(event.get("split", "")).strip().lower()
    if split in _SHUFFLED_SPLITS and _is_dated(event.get("dated")):
        if split == "random":
            return {"allow": False, "reason": _RANDOM_REASON}
        return {
            "allow": False,
            "reason": f"a {split} fold on a dated series uses the future as if it were the past",
        }
    reserved = {
        event.get("outcome"),
        event.get("date_column"),
        event.get("as_of_col"),
        event.get("group_col"),
    }
    reserved.discard(None)
    reserved.discard("")
    for name in _names(event.get("known_in_advance")):
        if name in reserved:
            return {"allow": False, "reason": f"{name} cannot be known in advance"}
    if event.get("data_vintage") is not None and event.get("observation_date") is not None:
        order = _later(event.get("data_vintage"), event.get("observation_date"))
        if order == "bad":
            return {"allow": False, "reason": "data_vintage or observation_date is not a date"}
        if order == "mixed":
            return {
                "allow": False,
                "reason": (
                    "data_vintage and observation_date must both be timezone-aware "
                    "or both be naive"
                ),
            }
        if order is True:
            return {"allow": False, "reason": "data_vintage is after observation_date"}
    as_of = event.get("as_of")
    revision = event.get("revision_date")
    if as_of is not None and revision is not None:
        order = _later(revision, as_of)
        if order == "bad":
            return {"allow": False, "reason": "revision_date or as_of is not a date"}
        if order == "mixed":
            return {
                "allow": False,
                "reason": "revision_date and as_of must both be timezone-aware or both be naive",
            }
        if order is True:
            return {
                "allow": False,
                "reason": "a revision dated after the as-of date cannot be a predictor",
            }
        return {"allow": True, "reason": "the revision is visible at the as-of date"}
    return {"allow": True, "reason": "no future revision was offered"}


def blank_after_as_of(frame, as_of, date_column="date", value_column="y"):
    """Build an in-memory vintage and blank revisions published after as_of.

    Every column except the observation date and ``as_of_date`` is blanked on
    rows whose vintage date is after ``as_of``. ``value_column`` is still the
    column that receives synthetic revision noise. This function does not fit.
    """
    vintage = create_vintage_data(
        frame,
        date_column=date_column,
        n_revisions=2,
        seed=1,
        noise_cols=[value_column],
    )
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None and getattr(vintage["as_of_date"].dt, "tz", None) is None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    later = vintage["as_of_date"] > cutoff
    keep = {date_column, "as_of_date"}
    blank_cols = [column for column in vintage.columns if column not in keep]
    if blank_cols and bool(later.any()):
        vintage.loc[later, blank_cols] = pd.NA
    return vintage
