"""
Carry / term-structure-adjusted divergence.

This module provides a DIAGNOSTIC tool that nets the expected cost-of-carry
out of raw divergence, so the residual reflects genuine fundamental mispricing
rather than mechanical contango or backwardation.

This is NOT a trading signal and NOT an execution tool.  It is an analysis
verb: given a DivergencePanel and a carry rate, it returns a new
DivergencePanel whose ``divergence`` column has been adjusted for the
cost-of-carry implied by the forward term structure, with the carry component
retained in an ``expected_carry`` column for auditability.

Model and assumptions
----------------------
The carry term is a **simple-interest** (linear, non-compounding) accrual over
the horizon, expressed in months::

    expected_carry = carry_rate * (relative_horizon / 12) * forward_value

This is the algebraic simplification of the more verbose
``carry_rate * (days_to_target / day_count) * forward_value`` form: when the
horizon is measured in months and ``days_to_target = relative_horizon *
(day_count / 12)``, the ``day_count`` factor cancels exactly.  The ``day_count``
parameter is therefore retained for API/interface familiarity and for a future
``horizon_unit='days'`` extension, **but it has no effect on the result in the
currently supported** ``horizon_unit='months'`` **mode**.  Quant users should
be aware that Act/360 vs Act/365 conventions do not change the output here; the
effective convention is "30/360-equivalent months" (each month is 1/12 of a
year regardless of ``day_count``).

The model assumes (a) a single flat annualised carry rate over the whole
horizon (no term structure of carry unless supplied per target via
``carry_rates``), (b) carry accrues linearly rather than compounding, and (c)
``forward_value`` is the correct base on which to accrue carry.  These are
standard simplifying assumptions for a first-pass carry screen; they are not a
full cost-of-carry curve model.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING

import pandas as pd

from py_signals.exceptions import ConfigurationError
from py_signals.utils.validation import _apply_as_of

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel

_SUPPORTED_HORIZON_UNITS = frozenset({"months"})


def carry_adjusted_divergence(
    panel: DivergencePanel,
    *,
    carry_rate: float,
    day_count: int = 365,
    horizon_unit: str = "months",
    carry_rates: pd.Series | dict[str, float] | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> DivergencePanel:
    """
    Net expected cost-of-carry out of raw divergence.

    Uses a simple-interest (linear, non-compounding) carry model.  In the
    supported ``horizon_unit='months'`` mode the expected carry over the
    horizon to each target period is::

        expected_carry = carry_rate * (relative_horizon / 12) * forward_value

    This is exactly equivalent to the longer day-count form
    ``carry_rate * (days_to_target / day_count) * forward_value`` with
    ``days_to_target = relative_horizon * (day_count / 12)``; the ``day_count``
    factor cancels.  See the module docstring for the full assumption set.

    The carry-adjusted divergence is::

        adjusted_divergence = divergence - expected_carry

    A positive ``carry_rate`` means it is costly to carry the commodity
    (contango). Netting out a positive expected carry lowers the divergence
    (fair value minus forward) by ``expected_carry``: a positive divergence
    moves towards zero, and a negative divergence, such as a spot-equivalent
    fair value against a contango forward, becomes more negative. A negative
    ``carry_rate`` raises it.

    Parameters
    ----------
    panel : DivergencePanel
        Input panel.  Must contain the standard columns ``divergence``,
        ``forward_value``, ``relative_horizon`` and (when ``carry_rates`` is
        supplied) ``target_period``.
    carry_rate : float
        Annualised net cost-of-carry (e.g. ``0.05`` = 5 %/yr).  May be zero or
        negative (backwardation markets).  Must be a finite real number;
        ``bool`` is rejected.  Used as the rate for any target period not
        covered by ``carry_rates``.
    day_count : int, default 365
        Day-count convention.  **Has no effect in** ``horizon_unit='months'``
        **mode** (it cancels algebraically — see the module docstring).
        Retained for interface stability and future ``horizon_unit`` support.
        Must be a positive integer; ``bool`` is rejected.
    horizon_unit : str, default ``'months'``
        Unit in which ``relative_horizon`` is expressed.  Currently only
        ``'months'`` is supported.
    carry_rates : pd.Series or dict[str, float] or None, default None
        Optional per-target-period carry rate override.  If supplied, the value
        for each ``target_period`` replaces the scalar ``carry_rate`` for that
        target.  Keys / index values must match the ``target_period`` strings
        in the panel.  Target periods absent from the mapping fall back to the
        scalar ``carry_rate``.  All supplied override values must be finite
        real numbers.  If **none** of the supplied keys match any
        ``target_period`` in the panel, a :class:`ConfigurationError` is raised
        (this almost always indicates a key-format mismatch rather than an
        intentional full fallback).
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    DivergencePanel
        A **new** DivergencePanel (input is not modified) with two changes:

        * ``divergence`` replaced by the carry-adjusted value.
        * ``expected_carry`` column added, containing the carry term that was
          subtracted.

        Rows whose ``forward_value`` is NaN produce a NaN ``expected_carry``
        and consequently a NaN adjusted ``divergence`` (carry cannot be netted
        against an unknown forward).  This NaN propagation is intentional and
        left to the caller to handle.

    Raises
    ------
    ConfigurationError
        If ``carry_rate`` is not a finite non-bool real number; if
        ``day_count`` is not a positive non-bool integer; if ``horizon_unit``
        is not ``'months'``; if required columns are absent from ``panel``; if
        any value in ``carry_rates`` is non-finite; or if ``carry_rates`` is
        supplied but none of its keys match a ``target_period`` in ``panel``.

    Notes
    -----
    Edge cases:

    * **Empty panel** — returns an empty panel with the ``expected_carry``
      column present.
    * **NaN ``forward_value``** — propagates to NaN ``expected_carry`` and NaN
      adjusted ``divergence`` (documented above).
    * **NaN ``divergence``** — propagates to NaN adjusted ``divergence``.
    * **Zero or negative ``relative_horizon``** — accepted; carry scales
      linearly and may be zero or negative accordingly.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> from py_signals.core.divergence_panel import DivergencePanel
    >>> from py_signals.analysis.carry import carry_adjusted_divergence
    >>> df = pd.DataFrame({
    ...     "observation_date": pd.to_datetime(["2025-01-15", "2025-01-15"]),
    ...     "target_period":    ["2025-03", "2025-06"],
    ...     "relative_horizon": [2, 5],
    ...     "fundamental_value":[50.0, 52.0],
    ...     "forward_value":    [48.0, 46.0],
    ...     "divergence":       [2.0, 6.0],
    ...     "data_vintage":     pd.to_datetime(["2025-01-10", "2025-01-10"]),
    ...     "settlement_value": [np.nan, np.nan],
    ... })
    >>> panel = DivergencePanel.from_dataframe(df)
    >>> adjusted = carry_adjusted_divergence(panel, carry_rate=0.05)
    >>> out = adjusted.to_dataframe()
    >>> float(round(out.loc[0, "expected_carry"], 4))  # 0.05 * (2/12) * 48
    0.4
    """
    panel = _apply_as_of(panel, as_of)
    # ------------------------------------------------------------------ #
    # Lazy import to keep core deps out of module-level namespace          #
    # ------------------------------------------------------------------ #
    from py_signals.core.divergence_panel import DivergencePanel  # noqa: PLC0415

    # ------------------------------------------------------------------ #
    # Input validation (fail-fast)                                         #
    # ------------------------------------------------------------------ #
    # Reject bool explicitly: bool is a subclass of int/float (and a Real), so
    # True would otherwise silently become carry_rate=1.0 (100 %/yr) or
    # day_count=1. numbers.Real accepts python and numpy ints/floats while
    # rejecting complex and np.bool_.
    if isinstance(carry_rate, bool) or not isinstance(carry_rate, numbers.Real):
        raise ConfigurationError(
            f"carry_rate must be a real number; got "
            f"{type(carry_rate).__name__} {carry_rate!r}.",
            parameter="carry_rate",
        )
    if not math.isfinite(float(carry_rate)):
        raise ConfigurationError(
            f"carry_rate must be a finite number; got {carry_rate!r}.",
            parameter="carry_rate",
        )

    if isinstance(day_count, bool) or not isinstance(day_count, numbers.Integral):
        raise ConfigurationError(
            f"day_count must be an integer; got {type(day_count).__name__} "
            f"{day_count!r}.",
            parameter="day_count",
        )
    if day_count <= 0:
        raise ConfigurationError(
            f"day_count must be a positive integer; got {day_count!r}.",
            parameter="day_count",
        )

    if horizon_unit not in _SUPPORTED_HORIZON_UNITS:
        raise ConfigurationError(
            f"horizon_unit {horizon_unit!r} is not supported. "
            f"Supported values: {sorted(_SUPPORTED_HORIZON_UNITS)}.",
            parameter="horizon_unit",
        )

    required = {"divergence", "forward_value", "relative_horizon"}
    if carry_rates is not None:
        required = required | {"target_period"}
    missing = required - set(panel._data.columns)
    if missing:
        raise ConfigurationError(
            "Panel is missing required columns for carry adjustment: "
            f"{sorted(missing)}.",
            parameter="panel",
        )

    # ------------------------------------------------------------------ #
    # Build per-row carry rate array                                       #
    # ------------------------------------------------------------------ #
    df = panel.to_dataframe()  # returns a copy — immutability preserved

    if carry_rates is not None:
        # Normalise to a dict for O(1) lookup.
        if isinstance(carry_rates, pd.Series):
            rate_map: dict[str, float] = carry_rates.to_dict()
        else:
            rate_map = dict(carry_rates)

        # Validate every supplied override value is a finite real number.
        for key, value in rate_map.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ConfigurationError(
                    f"carry_rates[{key!r}] must be a real number; got "
                    f"{type(value).__name__} {value!r}.",
                    parameter="carry_rates",
                )
            if not math.isfinite(float(value)):
                raise ConfigurationError(
                    f"carry_rates[{key!r}] must be finite; got {value!r}.",
                    parameter="carry_rates",
                )

        # Guard against a silent total-fallback caused by a key-format
        # mismatch: if the user supplied overrides but NONE of the keys match
        # any target period in the panel, that is almost certainly an error.
        if len(rate_map) > 0:
            panel_targets = set(df["target_period"].astype(str).unique())
            override_keys = {str(k) for k in rate_map}
            if override_keys.isdisjoint(panel_targets):
                raise ConfigurationError(
                    "None of the carry_rates keys match any target_period in "
                    "the panel; every row would silently fall back to the "
                    f"scalar carry_rate. Override keys: {sorted(override_keys)}; "
                    f"panel target periods: {sorted(panel_targets)}.",
                    parameter="carry_rates",
                )

        # Normalise lookup keys to str to match the panel's str target_period.
        str_rate_map = {str(k): float(v) for k, v in rate_map.items()}
        row_rates = (
            df["target_period"]
            .astype(str)
            .map(lambda tp: str_rate_map.get(tp, float(carry_rate)))
            .astype(float)
        )
    else:
        row_rates = pd.Series(float(carry_rate), index=df.index, dtype=float)

    # ------------------------------------------------------------------ #
    # Compute expected carry                                               #
    # ------------------------------------------------------------------ #
    # Simple-interest monthly carry: r * (relative_horizon / 12) * F.
    # Computed via the day-count form for clarity; day_count cancels exactly
    # (see module docstring), so the result is identical for any positive
    # day_count.
    days_per_month: float = day_count / 12.0
    days_to_target: pd.Series = df["relative_horizon"].astype(float) * days_per_month

    expected_carry: pd.Series = (
        row_rates * (days_to_target / day_count) * df["forward_value"].astype(float)
    )

    # ------------------------------------------------------------------ #
    # Build adjusted panel                                                 #
    # ------------------------------------------------------------------ #
    df["expected_carry"] = expected_carry.to_numpy(dtype=float)
    df["divergence"] = df["divergence"].astype(float) - df["expected_carry"]

    # validate=False: we have already validated; skip redundant checks.
    adjusted = DivergencePanel(data=df, validate=False)
    adjusted._alignment_report = getattr(panel, "_alignment_report", None)
    return adjusted
