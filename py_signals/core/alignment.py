"""
Alignment module for combining VintagedForecast with ForwardCurve.

This module provides the align() function that merges fundamental forecasts
with forward curve prices while maintaining vintage discipline.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pandas as pd

from py_signals.exceptions import AlignmentError, VintageIntegrityError
from py_signals.utils.horizon import date_ordinal, period_ordinal
from py_signals.utils.validation import (
    _validate_vintage_integrity,
    warn_unsafe_divergence,
)

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel
    from py_signals.core.forward_curve import ForwardCurve
    from py_signals.core.settlements import Settlements
    from py_signals.core.vintaged_forecast import VintagedForecast

# Product types for which forward values can cross zero — percentage/log divergence
# is ill-defined.  When compute_divergence is 'percentage' or 'log' and either
# fundamentals or forwards carries one of these product types, align() auto-steers
# the method to 'simple' and emits a UserWarning.
_ZERO_CROSSING_PRODUCT_TYPES: frozenset[str] = frozenset({"spread", "margin"})


def align(
    fundamentals: VintagedForecast,
    forwards: ForwardCurve,
    settlements: Settlements | None = None,
    *,
    match_on: list[str] | None = None,
    vintage_lag_days: int = 0,
    how: str = "inner",
    validate: bool = True,
    compute_divergence: str | bool = "simple",
    allow_look_ahead: bool = False,
) -> DivergencePanel:
    """
    Align fundamental forecasts with forward curve prices.

    This function merges VintagedForecast data with ForwardCurve data, optionally
    including Settlements, to create a DivergencePanel for analysis. It enforces
    vintage discipline and computes relative horizons for each observation.

    Parameters
    ----------
    fundamentals : VintagedForecast
        Fundamental model forecasts with vintage tracking
    forwards : ForwardCurve
        Forward curve prices
    settlements : Settlements, optional
        Settlement prices for completed periods. If provided, settlement values
        are merged on ``target_period``, then **cleared on pre-settlement
        rows** (``relative_horizon > 0``). A settlements table that already
        contains a period that has not yet been observed at M+0 cannot mark
        those earlier rows complete or leak the outcome into PIT analysis.
        Settlements built with ``group_col=`` are merged on
        ``(group, target_period)``; ungrouped settlements apply to every group.
    match_on : list[str], default ["observation_date", "target_period"]
        Columns to join on. Must include at least "observation_date" and
        "target_period". When both inputs carry a ``group`` column (built with
        ``group_col=``) the default also includes ``"group"``, so forecasts match
        forwards within each series, and an explicit ``match_on`` must include it.
    vintage_lag_days : int, default 0
        Additional vintage lag to apply (in days). If > 0, rows are kept only
        when ``data_vintage <= observation_date - vintage_lag_days`` (day
        granularity). The original ``data_vintage`` values are never rewritten.
    how : str, default "inner"
        Join type: "inner", "left", or "outer"
        - "inner": Only rows with matches in both datasets
        - "left": All fundamental rows, matching forward rows
        - "outer": All rows from both datasets
    validate : bool, default True
        Whether to perform vintage integrity check after merge. When False,
        skips the check that data_vintage <= observation_date. Consistent with
        VintagedForecast.from_dataframe(validate=False). Emits a
        :class:`UserWarning` unless ``allow_look_ahead=True``.
    allow_look_ahead : bool, default False
        Acknowledge that ``validate=False`` can admit look-ahead. Suppresses
        the warning when True.
    compute_divergence : str or bool, default "simple"
        If a string, auto-compute the divergence column using that method
        (``"simple"``, ``"percentage"``, or ``"log"``). Pass ``False`` to skip
        and leave the divergence column as ``NaN`` (legacy behaviour).

        **Product-type auto-steering**: if either ``fundamentals`` or ``forwards``
        has ``product_type`` in ``{'spread', 'margin'}`` and
        ``compute_divergence`` is ``'percentage'`` or ``'log'``, the method is
        automatically changed to ``'simple'`` and a :class:`UserWarning` is
        emitted.  Forward values for spread/margin products can cross zero,
        making percentage and log divergence ill-defined.

    Returns
    -------
    DivergencePanel
        Aligned panel with columns:
        - observation_date: datetime
        - target_period: str
        - relative_horizon: int
        - fundamental_value: float
        - forward_value: float
        - data_vintage: datetime
        - settlement_value: float (if settlements provided and available)
        - group: object (only when the inputs were built with ``group_col=``)

        ``relative_horizon`` counts months for monthly target periods and
        quarters for quarterly ones (``"2025Q1"``). The panel's
        ``alignment_report`` records the row counts and drops of this call.

    Raises
    ------
    AlignmentError
        If no matching rows are found after alignment, if required columns
        are missing from match_on, if only one of ``fundamentals`` / ``forwards``
        is grouped (or ``match_on`` omits ``group`` on grouped inputs), or if the
        target periods mix monthly and quarterly cadences
    VintageIntegrityError
        If vintage discipline is violated after alignment (data_vintage > observation_date)

    Examples
    --------
    >>> fundamentals = VintagedForecast.from_dataframe(df_fund, ...)
    >>> forwards = ForwardCurve.from_dataframe(df_fwd, ...)
    >>> panel = align(fundamentals, forwards)
    >>> print(panel.summary())

    With settlements:
    >>> settlements = Settlements.from_dataframe(df_settle, ...)
    >>> panel = align(fundamentals, forwards, settlements)

    Conservative vintage lag:
    >>> panel = align(fundamentals, forwards, vintage_lag_days=1)

    Left join to keep all fundamental forecasts:
    >>> panel = align(fundamentals, forwards, how="left")

    Notes
    -----
    The function performs the following steps:
    1. Extracts DataFrames from input objects
    2. Renames columns to standardized names
    3. Merges on specified columns (vintage lag filtering happens post-merge)
    4. Merges on specified columns
    5. Computes relative_horizon for each row
    6. Optionally merges settlement values
    7. Validates vintage integrity
    8. Returns DivergencePanel instance with ``alignment_report`` set
    """
    # Import here to avoid circular dependency
    from py_signals.core.divergence_panel import DivergencePanel

    # Validate match_on parameter
    required_match_cols = {"observation_date", "target_period"}
    if match_on is not None and not required_match_cols.issubset(set(match_on)):
        raise AlignmentError(
            f"match_on must include {sorted(required_match_cols)}, " f"got: {match_on}",
            details={"match_on": match_on, "required": list(required_match_cols)},
        )

    # Validate how parameter
    valid_how = {"inner", "left", "outer"}
    if how not in valid_how:
        raise AlignmentError(
            f"Invalid join type '{how}'. Must be one of: {sorted(valid_how)}",
            details={"how": how, "valid": list(valid_how)},
        )

    if not validate and not allow_look_ahead:
        warnings.warn(
            "align(validate=False) skips vintage integrity checks and can "
            "admit look-ahead. Pass allow_look_ahead=True to acknowledge.",
            UserWarning,
            stacklevel=2,
        )

    # Step 1: Extract DataFrames
    df_fund = fundamentals.to_dataframe()
    df_fwd = forwards.to_dataframe()

    # Group dimension: both inputs grouped, or neither. A one-sided group would
    # either fan rows out or silently ignore the key.
    fund_grouped = bool(getattr(fundamentals, "is_grouped", False))
    fwd_grouped = bool(getattr(forwards, "is_grouped", False))
    if fund_grouped != fwd_grouped:
        side = "fundamentals" if fund_grouped else "forwards"
        other = "forwards" if fund_grouped else "fundamentals"
        raise AlignmentError(
            f"Only {side} is grouped (built with group_col=); {other} is not. Build both "
            "with the same group_col= so the group key can be matched.",
            details={
                "group_in_fundamentals": fund_grouped,
                "group_in_forwards": fwd_grouped,
            },
        )
    grouped = fund_grouped
    if match_on is None:
        match_on = ["observation_date", "target_period"] + (
            ["group"] if grouped else []
        )
    elif grouped and "group" not in match_on:
        raise AlignmentError(
            f"fundamentals and forwards are grouped, so match_on must include 'group', "
            f"got: {match_on}",
            details={"match_on": match_on, "group_key": "group"},
        )
    elif not grouped and "group" in match_on:
        raise AlignmentError(
            f"match_on includes 'group' but the inputs have no group column "
            f"(build them with group_col=), got: {match_on}",
            details={"match_on": match_on, "group_key": "group"},
        )

    # Step 2: Rename columns to standard names
    # For fundamentals: keep observation_date, target_period, data_vintage
    # Rename value -> fundamental_value
    fund_cols = {
        "observation_date": "observation_date",
        "target_period": "target_period",
        "value": "fundamental_value",
        "data_vintage": "data_vintage",
    }

    # Group key, when present, is carried through and used to match
    if grouped:
        fund_cols["group"] = "group"

    # Check if model_vintage exists and preserve it
    if "model_vintage" in df_fund.columns:
        fund_cols["model_vintage"] = "model_vintage"

    # Check if forecast_timestamp exists and preserve it
    if "forecast_timestamp" in df_fund.columns:
        fund_cols["forecast_timestamp"] = "forecast_timestamp"

    df_fund_renamed = df_fund[list(fund_cols.keys())].copy()
    df_fund_renamed.columns = [fund_cols[col] for col in df_fund_renamed.columns]

    # For forwards: we need to get the actual column names from ForwardCurve
    # ForwardCurve stores column names as private attributes
    fwd_obs_col = forwards._observation_date_col
    fwd_target_col = forwards._target_period_col
    fwd_value_col = forwards._value_col

    fwd_cols = [fwd_obs_col, fwd_target_col, fwd_value_col] + (
        ["group"] if grouped else []
    )
    df_fwd_renamed = df_fwd[fwd_cols].copy()
    df_fwd_renamed.columns = ["observation_date", "target_period", "forward_value"] + (
        ["group"] if grouped else []
    )

    # Step 3: Check for duplicate merge keys before merging (S2.1)
    fund_dups = df_fund_renamed.duplicated(subset=match_on).sum()
    fwd_dups = df_fwd_renamed.duplicated(subset=match_on).sum()
    if fund_dups > 0 or fwd_dups > 0:
        raise AlignmentError(
            f"Duplicate rows found on merge keys {match_on}: "
            f"{fund_dups} in fundamentals, {fwd_dups} in forwards. "
            f"Deduplicate before aligning.",
            details={
                "fundamental_duplicates": int(fund_dups),
                "forward_duplicates": int(fwd_dups),
            },
        )

    # Merge on specified columns
    try:
        merged = pd.merge(
            df_fund_renamed,
            df_fwd_renamed,
            on=match_on,
            how=how,
            suffixes=("_fund", "_fwd"),
        )
    except Exception as e:
        raise AlignmentError(
            f"Failed to merge fundamentals and forwards: {e}",
            details={
                "match_on": match_on,
                "how": how,
                "fund_shape": df_fund_renamed.shape,
                "fwd_shape": df_fwd_renamed.shape,
            },
        ) from e

    # Check if merge produced any rows
    if len(merged) == 0:
        raise AlignmentError(
            "No matching rows found after alignment. "
            "Check that observation_date and target_period values overlap.",
            details={
                "fund_date_range": (
                    df_fund_renamed["observation_date"].min(),
                    df_fund_renamed["observation_date"].max(),
                ),
                "fwd_date_range": (
                    df_fwd_renamed["observation_date"].min(),
                    df_fwd_renamed["observation_date"].max(),
                ),
                "fund_periods": df_fund_renamed["target_period"].nunique(),
                "fwd_periods": df_fwd_renamed["target_period"].nunique(),
                "how": how,
            },
        )

    # Step 5: Compute relative_horizon using the format-aware period parser.
    # utils.horizon.period_ordinal handles "YYYY-MM", "Mon-YY"/"Mon-YYYY", "YYYYMM"
    # and quarterly "YYYYQn" consistently with the rest of the library — a plain
    # pd.to_datetime(period + "-01") would silently mis-parse non-ISO formats
    # (e.g. "Mar-25" -> 2001-03-25). The horizon counts months for monthly target
    # periods and quarters for quarterly ones.
    periods = merged["target_period"].astype(str).str.strip()
    try:
        ord_map: dict[str, tuple[str, int]] = {
            p: period_ordinal(p) for p in periods.unique()
        }
    except ValueError as e:
        raise AlignmentError(
            f"Failed to parse target_period for horizon computation: {e}",
            details={"sample_values": merged["target_period"].head(5).tolist()},
        ) from e
    cadences = {c for c, _ in ord_map.values()}
    if len(cadences) > 1:
        raise AlignmentError(
            "target_period mixes monthly and quarterly periods "
            f"(cadences {sorted(cadences)}); align one cadence at a time.",
            details={"cadences": sorted(cadences)},
        )
    cadence = next(iter(cadences))

    obs_ordinal = date_ordinal(
        merged["observation_date"].dt.year, merged["observation_date"].dt.month, cadence
    )
    tgt_ordinal = periods.map({p: o for p, (_, o) in ord_map.items()})
    merged["relative_horizon"] = (tgt_ordinal - obs_ordinal).astype(int)

    # The join is on exact (observation_date, target_period[, group]) keys, so
    # forward rows at M+0 (the delivery month itself) vanish silently when the
    # fair values stop at M+1. Without M+0 rows no cohort can reach settlement.
    dropped_m0 = 0
    if how in ("inner", "left"):
        key_cols = ["observation_date", "target_period"] + (
            ["group"] if grouped else []
        )
        fwd_keys = df_fwd_renamed[key_cols].copy()
        fwd_periods = fwd_keys["target_period"].astype(str).str.strip()

        def _safe_ordinal(p: str) -> float:
            # Best-effort: a forward-only row with an unparsable period (or one of
            # another cadence) is not joined, so it must not abort an otherwise
            # valid alignment.
            try:
                c, o = period_ordinal(p)
            except ValueError:
                return float("nan")
            return o if c == cadence else float("nan")

        fwd_ym = fwd_periods.map(_safe_ordinal)
        fwd_obs = fwd_keys["observation_date"]
        fwd_h = fwd_ym - date_ordinal(fwd_obs.dt.year, fwd_obs.dt.month, cadence)
        m0_keys = fwd_keys[fwd_h == 0]
        if len(m0_keys):
            kept = merged.loc[merged["relative_horizon"] == 0, key_cols]
            dropped = len(
                m0_keys.merge(kept, how="left", indicator=True).query(
                    "_merge == 'left_only'"
                )
            )
            dropped_m0 = int(dropped)
            if dropped:
                warnings.warn(
                    f"align() dropped {dropped} forward-curve rows at M+0 because the "
                    "fundamental forecasts have no matching rows; with no M+0 "
                    "observations no cohort can complete.",
                    UserWarning,
                    stacklevel=2,
                )

    # Step 6: Optionally merge settlement values
    cleared_premature = 0
    if settlements is not None:
        df_settle = settlements.to_dataframe()

        # Grouped settlements need grouped panels, and merge within group.
        settle_grouped = bool(getattr(settlements, "is_grouped", False))
        if settle_grouped and not grouped:
            raise AlignmentError(
                "Settlements are grouped but fundamentals and forwards "
                "are not. Build all three with the same group_col=.",
                details={"group_in_settlements": True, "group_in_panel": False},
            )
        settle_keys = (
            ["group", "settlement_period"] if settle_grouped else ["settlement_period"]
        )
        if grouped and not settle_grouped and "group" in df_settle.columns:
            # An undeclared extra column must not collide with the panel's group key.
            df_settle = df_settle.drop(columns="group")

        # Guard against settlement fan-out: a left-merge on a settlement_period
        # that appears more than once would silently multiply panel rows.
        if "settlement_period" in df_settle.columns:
            settle_dups = int(df_settle.duplicated(subset=settle_keys).sum())
            if settle_dups > 0:
                raise AlignmentError(
                    f"Duplicate settlement_period rows found: {settle_dups}. "
                    "Settlements must have at most one row per period; "
                    "deduplicate before aligning to avoid panel row fan-out.",
                    details={"settlement_duplicates": settle_dups},
                )

        # Merge settlement values on target_period
        # Only settled periods will have non-null settlement_value
        merged = pd.merge(
            merged,
            df_settle,
            left_on=["group", "target_period"] if settle_grouped else "target_period",
            right_on=settle_keys,
            how="left",
        )

        # Rename settlement value column and drop settlement_period
        if "settlement_period" in merged.columns:
            merged = merged.drop(columns=["settlement_period"])

        # Rename 'value' from settlements to 'settlement_value'
        if "value" in merged.columns:
            merged = merged.rename(columns={"value": "settlement_value"})

        # PIT gate: do not attach a known settlement to observations taken
        # before the delivery month (horizon > 0). Completeness is then
        # "has an M+0 / post-settlement row with settlement_value", not
        # "the settlements table already lists this period".
        if "settlement_value" in merged.columns:
            n_settle_matched = int(merged["settlement_value"].notna().sum())
            premature = merged["relative_horizon"] > 0
            cleared_premature = int(
                (premature & merged["settlement_value"].notna()).sum()
            )
            merged.loc[premature, "settlement_value"] = pd.NA
            if n_settle_matched and not (merged["relative_horizon"] <= 0).any():
                warnings.warn(
                    f"settlements matched {n_settle_matched} rows but no "
                    "relative_horizon<=0 rows exist; no cohort can be complete "
                    "(add delivery-month observations)",
                    UserWarning,
                    stacklevel=2,
                )
    else:
        # Add settlement_value column filled with NaN if settlements not provided
        merged["settlement_value"] = pd.NA

    # Step 6b: Compute divergence column
    # -- product_type auto-steering --
    # If either input is a spread/margin product and the requested method is
    # 'percentage' or 'log' (ill-defined when forward can cross zero), silently
    # promote to 'simple' and emit a UserWarning so the caller is informed.
    if compute_divergence and isinstance(compute_divergence, str):
        _pt_fund = getattr(fundamentals, "product_type", "outright")
        _pt_fwd = getattr(forwards, "product_type", "outright")
        _non_outright = (
            _pt_fund in _ZERO_CROSSING_PRODUCT_TYPES
            or _pt_fwd in _ZERO_CROSSING_PRODUCT_TYPES
        )
        if _non_outright and compute_divergence in ("percentage", "log"):
            _pt_label = (
                _pt_fund if _pt_fund in _ZERO_CROSSING_PRODUCT_TYPES else _pt_fwd
            )
            warnings.warn(
                f"compute_divergence='{compute_divergence}' is ill-defined for "
                f"product_type='{_pt_label}' products (forward value can cross zero). "
                "Auto-steering to method='simple'. Use compute_divergence='simple' "
                "explicitly to suppress this warning.",
                UserWarning,
                stacklevel=2,
            )
            compute_divergence = "simple"

    if compute_divergence and isinstance(compute_divergence, str):
        valid_methods = {"simple", "percentage", "log"}
        if compute_divergence not in valid_methods:
            from py_signals.exceptions import ConfigurationError

            raise ConfigurationError(
                f"Invalid compute_divergence method '{compute_divergence}'. "
                f"Must be one of {sorted(valid_methods)} or False.",
                parameter="compute_divergence",
            )
        fund = merged["fundamental_value"]
        fwd = merged["forward_value"]
        if compute_divergence == "simple":
            merged["divergence"] = fund - fwd
        elif compute_divergence == "percentage":
            import numpy as _np

            warn_unsafe_divergence("percentage", fund, fwd)
            with _np.errstate(divide="ignore", invalid="ignore"):
                merged["divergence"] = (fund - fwd) / fwd * 100
            merged["divergence"] = merged["divergence"].replace(
                [_np.inf, -_np.inf], _np.nan
            )
        elif compute_divergence == "log":
            import numpy as _np

            warn_unsafe_divergence("log", fund, fwd)
            with _np.errstate(divide="ignore", invalid="ignore"):
                merged["divergence"] = _np.log(fund / fwd)
            merged["divergence"] = merged["divergence"].replace(
                [_np.inf, -_np.inf], _np.nan
            )
    else:
        # Legacy behaviour: leave divergence as NaN for user to compute later
        merged["divergence"] = pd.NA

    # Step 7: Validate vintage integrity on rows with fundamental forecasts
    if validate:
        fund_rows = merged[merged["fundamental_value"].notna()]
        if len(fund_rows) > 0:
            is_valid, violations = _validate_vintage_integrity(
                fund_rows,
                observation_date_col="observation_date",
                vintage_col="data_vintage",
                raise_on_violation=False,
            )

            if not is_valid:
                violation_sample = violations[:5] if len(violations) > 5 else violations
                violation_details = [
                    f"  Row {v['index']}: observation_date={v['observation_date']}, "
                    f"data_vintage={v['vintage']}"
                    for v in violation_sample
                ]

                error_msg = (
                    f"Vintage integrity violated after alignment: {len(violations)} "
                    f"row(s) among fundamental forecasts.\n"
                    + "\n".join(violation_details)
                )

                if len(violations) > 5:
                    error_msg += f"\n  ... and {len(violations) - 5} more violations"

                raise VintageIntegrityError(error_msg, violations=violations)

    # Step 7b: Apply conservative vintage lag filter without mutating data_vintage
    rows_before_lag = len(merged)
    if vintage_lag_days > 0:
        obs_norm = merged["observation_date"].dt.normalize()
        vintage_norm = merged["data_vintage"].dt.normalize()
        cutoff = obs_norm - pd.Timedelta(days=vintage_lag_days)
        lag_mask = merged["fundamental_value"].isna() | (vintage_norm <= cutoff)
        merged = merged.loc[lag_mask].copy()

        if len(merged) == 0:
            raise AlignmentError(
                f"No rows remain after vintage_lag_days={vintage_lag_days} filter. "
                "All aligned rows had data_vintage more recent than the "
                "conservative cutoff (observation_date - lag).",
                details={"vintage_lag_days": vintage_lag_days},
            )

    # Step 8: Create and return DivergencePanel
    # The DivergencePanel constructor will perform final validation
    panel = DivergencePanel(merged, validate=True)
    panel._alignment_report = {
        "fundamental_rows": int(len(df_fund)),
        "forward_rows": int(len(df_fwd)),
        "panel_rows": int(panel.n_rows),
        "dropped_m0_forward_rows": dropped_m0,
        "dropped_vintage_lag_rows": int(rows_before_lag - len(merged)),
        "cleared_premature_settlements": cleared_premature,
    }
    return panel
