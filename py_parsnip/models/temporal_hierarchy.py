"""Bounded temporal hierarchy forecast.

This is not a port of modeltime's thief reconciler. It forecasts one series
at two seasonal levels (the series itself and one non-overlapping aggregate)
with seasonal naive, then either returns the base forecast (bottom-up) or
the average of the base forecast and the disaggregated aggregate forecast.
"""

from typing import Literal

from py_parsnip.model_spec import ModelSpec

_METHODS = ("bottom_up", "average")


def temporal_hierarchy(
    seasonal_period: int = 12,
    agg_period: int = 3,
    method: Literal["bottom_up", "average"] = "bottom_up",
    engine: str = "parsnip",
) -> ModelSpec:
    """Create a two-level temporal hierarchy specification.

    ``agg_period`` must be at least 2 and must divide ``seasonal_period``.
    ``method="bottom_up"`` returns the seasonal-naive forecast of the base
    series. ``method="average"`` averages that forecast with the aggregate
    seasonal-naive forecast spread evenly across each block.
    """
    if int(seasonal_period) < 2:
        raise ValueError("seasonal_period must be >= 2, got {0}".format(seasonal_period))
    if int(agg_period) < 2:
        raise ValueError("agg_period must be >= 2, got {0}".format(agg_period))
    if int(agg_period) >= int(seasonal_period):
        raise ValueError(
            "agg_period ({0}) must be smaller than seasonal_period ({1})".format(
                agg_period, seasonal_period
            )
        )
    if int(seasonal_period) % int(agg_period) != 0:
        raise ValueError(
            "agg_period ({0}) must divide seasonal_period ({1})".format(agg_period, seasonal_period)
        )
    if method not in _METHODS:
        raise ValueError("method must be one of {0}, got {1!r}".format(_METHODS, method))

    return ModelSpec(
        model_type="temporal_hierarchy",
        engine=engine,
        mode="regression",
        args={
            "seasonal_period": int(seasonal_period),
            "agg_period": int(agg_period),
            "method": method,
        },
    )
