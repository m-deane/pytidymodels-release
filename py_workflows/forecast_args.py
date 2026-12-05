"""Resolve modeltime-style forecast arguments onto WorkflowFit.forecast.

``horizon`` stays the primary name. ``h`` is an alias. ``conf_interval`` is a
coverage in (0, 1), the same quantity as ``conf_level``. ``alpha`` is the
two-sided tail, so coverage is ``1 - alpha``. A horizon phrase such as
``"1 year"`` is a pandas ``DateOffset`` window counted at the inferred
frequency of the training dates.
"""

from __future__ import annotations

import numbers
import re
from typing import Optional, Union

import pandas as pd

_HORIZON_PHRASE = re.compile(
    r"^\s*(\d+)\s+(day|days|week|weeks|month|months|quarter|quarters|year|years)\s*$",
    re.IGNORECASE,
)

_DATE_OFFSET_UNITS = {
    "day": "days",
    "days": "days",
    "week": "weeks",
    "weeks": "weeks",
    "month": "months",
    "months": "months",
    "year": "years",
    "years": "years",
}

_PROTECTED_FORECAST_COLUMNS = (".pred", "date", ".key")


class ForecastHistoryGapError(ValueError):
    """Supplied future rows do not continue the history a recipe reads.

    A recipe with lag, window or difference steps bakes each future row from
    the rows before it: the fitted history, then the earlier future rows. That
    only lines up when the future rows start one period after the history ends
    and step one period at a time. Otherwise a lag would read a value from the
    wrong date.

    Attributes:
        history_end: Last date of the fitted history.
        expected_start: The date the first future row must have.
        supplied_start: The date the first future row has.
        row: Position of the first row whose date is not the expected one.
        expected: The date that row must have.
        supplied: The date that row has.
        freq: Frequency inferred from the training dates.
    """

    def __init__(self, history_end, expected_start, supplied_start, row, expected, supplied, freq):
        self.history_end = history_end
        self.expected_start = expected_start
        self.supplied_start = supplied_start
        self.row = row
        self.expected = expected
        self.supplied = supplied
        self.freq = freq
        if row == 0:
            where = "new_data starts at {0}".format(_day(supplied))
        else:
            where = "row {0} of new_data is {1}, where {2} was expected".format(
                row, _day(supplied), _day(expected)
            )
        super().__init__(
            "new_data must continue the fitted history: the recipe builds lag or "
            "window features from earlier rows, and the history ends at {0}, so the "
            "future rows must start at {1} and step one period ({2}) at a time. "
            "{3}.".format(_day(history_end), _day(expected_start), freq, where)
        )


def _day(value) -> str:
    """A timestamp as an ISO date, with the time only when it is not midnight."""
    stamp = pd.Timestamp(value)
    if stamp == stamp.normalize():
        return stamp.date().isoformat()
    return stamp.isoformat()


def infer_forecast_frequency(dates):
    """The step between ``dates``, for laying out future dates.

    ``pd.infer_freq`` first. It finds nothing when one row is missing, which
    is the rule on trading days (exchange holidays), so two fallbacks follow:

    - midnight dates that are all weekdays, one business day apart at the
      mode and never more than a week apart, step one business day (``"B"``);
    - otherwise, when every gap is a whole multiple of the most common gap,
      that gap as an offset (whole days as ``7D``).

    Returns a frequency string or offset, or ``None`` when neither holds
    (fewer than three distinct dates, or calendar steps of unequal length
    with a gap, such as monthly data missing a month).
    """
    if dates is None:
        return None
    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)))
    except (TypeError, ValueError):
        return None
    stamps = stamps.dropna().unique().sort_values()
    if len(stamps) < 3:
        return None
    try:
        freq = pd.infer_freq(stamps)
    except (TypeError, ValueError):
        freq = None
    if freq:
        return freq
    gaps = pd.Series(stamps[1:] - stamps[:-1])
    modal = gaps.mode().iloc[0]
    if modal <= pd.Timedelta(0):
        return None
    midnight = bool((stamps == stamps.normalize()).all())
    if (
        midnight
        and bool((stamps.day_of_week < 5).all())
        and modal == pd.Timedelta(days=1)
        and gaps.max() <= pd.Timedelta(days=7)
    ):
        return "B"
    if bool((gaps % modal == pd.Timedelta(0)).all()):
        if modal % pd.Timedelta(days=1) == pd.Timedelta(0):
            # Whole days read as "7D", not "168h".
            return pd.tseries.frequencies.to_offset("{0}D".format(modal.days))
        return pd.tseries.frequencies.to_offset(modal)
    return None


def _phrase_steps(phrase: str, dates) -> int:
    """Count steps from the last training timestamp through ``phrase``."""
    if _HORIZON_PHRASE.match(phrase) is None:
        raise ValueError(
            "unsupported horizon {0!r}. Use a positive integer or a phrase "
            "such as '1 year'.".format(phrase)
        )
    if dates is None:
        raise ValueError("horizon phrase {0!r} requires a date column".format(phrase))
    try:
        series = pd.to_datetime(pd.Series(dates))
    except (TypeError, ValueError) as exc:
        raise ValueError("horizon phrase {0!r} requires a date column".format(phrase)) from exc
    series = series.dropna()
    if len(series) == 0:
        raise ValueError("horizon phrase {0!r} requires a date column".format(phrase))
    freq = infer_forecast_frequency(series)
    if freq is None:
        raise ValueError("horizon phrase {0!r} has no inferred date frequency".format(phrase))
    match = _HORIZON_PHRASE.match(phrase)
    count = int(match.group(1))
    unit = match.group(2).lower()
    if unit in ("quarter", "quarters"):
        offset = pd.DateOffset(months=3 * count)
    else:
        offset = pd.DateOffset(**{_DATE_OFFSET_UNITS[unit]: count})
    last = series.iloc[-1]
    end = last + offset
    tz = getattr(last, "tz", None)
    try:
        if tz is not None:
            window = pd.date_range(start=last, end=end, freq=freq, tz=tz)
        else:
            window = pd.date_range(start=last, end=end, freq=freq)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "horizon phrase {0!r} could not be counted at frequency {1}".format(phrase, freq)
        ) from exc
    return len(window[1:])


def _as_steps(value, dates):
    if isinstance(value, str):
        return _phrase_steps(value, dates)
    return value


def resolve_horizon(
    horizon: Optional[Union[int, str]],
    h: Optional[Union[int, str]],
    new_data: Optional[pd.DataFrame],
    infer_from_new_data: bool = True,
    dates=None,
) -> int:
    """Return a positive integer horizon.

    ``h`` is accepted as an alias of ``horizon``. When both are set they must
    agree. A phrase is counted from ``dates`` with a ``DateOffset`` window at
    the frequency ``infer_forecast_frequency`` reports; the start timestamp is dropped.
    A single-series ``new_data`` frame can supply the horizon when
    ``infer_from_new_data`` is true and neither argument was passed.
    """
    horizon_steps = _as_steps(horizon, dates)
    h_steps = _as_steps(h, dates)
    if h_steps is not None and horizon_steps is not None and int(h_steps) != int(horizon_steps):
        raise ValueError("horizon and h disagree: horizon={0}, h={1}".format(horizon, h))
    resolved = horizon_steps if horizon_steps is not None else h_steps
    if resolved is None and infer_from_new_data and new_data is not None:
        resolved = len(new_data)
    if resolved is None:
        raise ValueError(
            "horizon must be > 0, got None. Pass horizon= (or h=) or new_data= "
            "with one row per step."
        )
    if isinstance(resolved, bool) or not isinstance(resolved, numbers.Real):
        raise ValueError("horizon must be > 0, got {0!r}".format(resolved))
    if int(resolved) != resolved:
        raise ValueError("horizon must be > 0, got {0!r}".format(resolved))
    resolved = int(resolved)
    if resolved <= 0:
        raise ValueError("horizon must be > 0, got {0}".format(resolved))
    return resolved


def _as_coverage(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            "{0} must be a number in (0, 1), got {1!r}. "
            "Pass a fraction like 0.95 for a 95% interval.".format(name, value)
        )
    value = float(value)
    if not (0.0 < value < 1.0):
        raise ValueError(
            "{0} must be a fraction in (0, 1) exclusive, got {1}. "
            "Use a fraction like 0.95 for a 95% interval, not a percentage like 95.".format(
                name, value
            )
        )
    return value


def resolve_conf_level(
    conf_level: Optional[float],
    conf_interval: Optional[float],
    alpha: Optional[float],
) -> Optional[float]:
    """Return one coverage in (0, 1), or None when no interval was requested.

    ``conf_level`` and ``conf_interval`` are coverages. ``alpha`` is the tail,
    so its coverage is ``1 - alpha``. Disagreeing values raise ``ValueError``.
    """
    named = []
    if conf_level is not None:
        named.append(("conf_level", _as_coverage("conf_level", conf_level)))
    if conf_interval is not None:
        named.append(("conf_interval", _as_coverage("conf_interval", conf_interval)))
    if alpha is not None:
        tail = _as_coverage("alpha", alpha)
        named.append(("alpha", 1.0 - tail))
    if not named:
        return None
    coverages = [item[1] for item in named]
    if max(coverages) - min(coverages) > 1e-9:
        detail = ", ".join("{0}={1}".format(name, value) for name, value in named)
        raise ValueError(
            "conf_level, conf_interval, and alpha must describe the same coverage "
            "(alpha is 1 - coverage). Got {0}.".format(detail)
        )
    return coverages[0]


def prepend_actuals(
    forecast: pd.DataFrame,
    actual_data: Optional[pd.DataFrame],
    outcome_col: Optional[str],
) -> pd.DataFrame:
    """Stack reference rows ahead of the forecast and label them with ``.key``.

    Actual rows are labeled ``actual``. Forecast rows are labeled
    ``prediction``. The outcome column is copied to ``.pred`` when the
    reference frame does not already have that column. Omitting
    ``actual_data`` leaves the forecast frame unchanged, including its columns.
    """
    if actual_data is None:
        return forecast
    actual = actual_data.copy()
    if ".pred" not in actual.columns and outcome_col and outcome_col in actual.columns:
        actual[".pred"] = actual[outcome_col]
    actual[".key"] = "actual"
    labeled = forecast.copy()
    labeled[".key"] = "prediction"
    combined = pd.concat([actual, labeled], ignore_index=True)
    if ".key" in combined.columns:
        ordered = [".key"] + [col for col in combined.columns if col != ".key"]
        combined = combined[ordered]
    return combined


def attach_kept_columns(
    frame: pd.DataFrame,
    source: Optional[pd.DataFrame],
    mask: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Copy ``source`` columns onto ``frame`` rows, skipping names already present.

    ``.pred``, ``date``, and ``.key`` are never overwritten. ``mask`` selects
    the rows that receive values (forecast rows or actual rows). Lengths that
    do not match are left unchanged.
    """
    if source is None:
        return frame
    if mask is None:
        target_index = frame.index
        if len(frame) != len(source):
            return frame
    else:
        selected = mask.fillna(False).astype(bool)
        target_index = frame.index[selected.to_numpy()]
        if len(target_index) != len(source):
            return frame
    values = source.reset_index(drop=True)
    out = frame
    copied = False
    for col in values.columns:
        if col in _PROTECTED_FORECAST_COLUMNS or col in out.columns:
            continue
        if not copied:
            out = frame.copy()
            copied = True
        out.loc[target_index, col] = values[col].to_numpy()
    return out


def arrange_forecast_index(frame: pd.DataFrame, arrange_index: bool = False) -> pd.DataFrame:
    """Sort by ``.key`` (actual, then prediction) and ``date`` when requested.

    The default leaves row order alone. With no ``.key`` column, sort by
    ``date`` only.
    """
    if not arrange_index:
        return frame
    out = frame
    if ".key" in out.columns:
        order = {"actual": 0, "prediction": 1}
        rank = out[".key"].map(order)
        out = out.assign(_forecast_key_rank=rank.fillna(2))
        sort_cols = ["_forecast_key_rank"]
        if "date" in out.columns:
            sort_cols.append("date")
        out = out.sort_values(sort_cols, kind="mergesort").drop(columns="_forecast_key_rank")
    elif "date" in out.columns:
        out = out.sort_values(["date"], kind="mergesort")
    else:
        return frame
    return out.reset_index(drop=True)
