"""
Prophet regression model specification

Prophet is Facebook's time series forecasting model that handles:
- Trend changes
- Multiple seasonality (daily, weekly, yearly)
- Holiday effects
- Missing data

Parameters (tidymodels naming):
- growth: Trend type ('linear' or 'logistic')
- changepoint_prior_scale: Flexibility of trend changes
- seasonality_prior_scale: Flexibility of seasonality
- seasonality_mode: How components combine ('additive' or 'multiplicative')
- n_changepoints: Number of potential changepoints
- changepoint_range: Proportion of history for changepoints
- seasonality_yearly: Toggle yearly seasonality ('auto', True, False)
- seasonality_weekly: Toggle weekly seasonality ('auto', True, False)
- seasonality_daily: Toggle daily seasonality ('auto', True, False)

Note: Prophet requires data with 'ds' (datetime) and 'y' (value) columns.
"""

from typing import Literal, Optional, Union
from py_parsnip.model_spec import ModelSpec


def prophet_reg(
    growth: Literal["linear", "logistic"] = "linear",
    changepoint_prior_scale: Optional[float] = None,
    seasonality_prior_scale: Optional[float] = None,
    seasonality_mode: Literal["additive", "multiplicative"] = "additive",
    n_changepoints: Optional[int] = None,
    changepoint_range: Optional[float] = None,
    seasonality_yearly: Union[Literal["auto"], bool] = "auto",
    seasonality_weekly: Union[Literal["auto"], bool] = "auto",
    seasonality_daily: Union[Literal["auto"], bool] = "auto",
    cap: Optional[float] = None,
    floor: Optional[float] = None,
    engine: str = "prophet",
) -> ModelSpec:
    """
    Create a Prophet regression model specification.

    Prophet is designed for forecasting time series data with strong
    seasonal patterns and several seasons of historical data.

    Args:
        growth: Trend model ('linear' or 'logistic')
        changepoint_prior_scale: Controls flexibility of automatic changepoint selection
            - Larger values = more flexible trend
            - Default None -> resolved at fit time to a conservative,
              frequency/length-aware value (short/coarse series get a tighter
              prior; long daily series keep Prophet's tuned 0.05). Pass a float
              to override.
        seasonality_prior_scale: Controls flexibility of seasonality
            - Larger values = more flexible seasonality
            - Default None -> resolved at fit time (short/coarse series get a
              tighter prior; long series keep Prophet's 10.0). Pass a float to
              override.
        seasonality_mode: How seasonality components are combined
            - 'additive': y = trend + seasonality + holidays + error
            - 'multiplicative': y = trend * (1 + seasonality) * (1 + holidays) + error
        n_changepoints: Number of potential changepoints for trend
            - Default None -> resolved at fit time to a count scaled to the
              series length/frequency (Prophet's default is 25). Pass an int to
              override.
        changepoint_range: Proportion of history in which trend changepoints are allowed
            - Default None -> resolved at fit time (short series pull changepoints
              back to the first 70%; longer series keep Prophet's 0.8). Pass a
              float to override.
        seasonality_yearly: Toggles yearly seasonality component
            - 'auto': Prophet decides based on data (default)
            - True: Force yearly seasonality on
            - False: Turn yearly seasonality off
        seasonality_weekly: Toggles weekly seasonality component
            - 'auto': Prophet decides based on data (default)
            - True: Force weekly seasonality on
            - False: Turn weekly seasonality off
        seasonality_daily: Toggles daily seasonality component
            - 'auto': Prophet decides based on data (default)
            - True: Force daily seasonality on
            - False: Turn daily seasonality off
        cap: Carrying capacity for logistic growth (upper bound).
            Required when growth='logistic'. Applied as a constant to all rows.
        floor: Floor value for logistic growth (lower bound).
            Optional even when growth='logistic'. Applied as a constant to all rows.
        engine: Computational engine (default "prophet")

    Returns:
        ModelSpec for Prophet regression

    Examples:
        >>> # Basic Prophet model
        >>> spec = prophet_reg()

        >>> # More flexible trend
        >>> spec = prophet_reg(changepoint_prior_scale=0.1)

        >>> # Multiplicative seasonality (good for exponential growth)
        >>> spec = prophet_reg(seasonality_mode='multiplicative')

        >>> # Logistic growth with cap and floor
        >>> spec = prophet_reg(growth='logistic', cap=1000.0, floor=0.0)

        >>> # Turn off yearly seasonality (useful for short time series or hybrid models)
        >>> spec = prophet_reg(seasonality_yearly=False)

        >>> # Turn off all seasonality (useful for hybrid models)
        >>> spec = prophet_reg(
        ...     seasonality_yearly=False,
        ...     seasonality_weekly=False,
        ...     seasonality_daily=False
        ... )

    Note:
        Prophet expects data with specific column names:
        - 'ds': datetime column
        - 'y': value column
        Use formula like "sales ~ date" where 'date' is datetime.

        For hybrid models (e.g., prophet_boost), you may want to turn off
        seasonality components so the boosting model can capture them instead.
    """
    # Overfit-prone trend/seasonality flexibility knobs default to None (the "auto,
    # resolve me" sentinel). When left unset they are OMITTED from args so the central
    # frequency-adaptive resolver (py_parsnip.utils.default_params) fills a conservative,
    # frequency/length-aware default at FIT time; the resolved value is then passed
    # straight to Prophet(**args). Explicit user values flow through untouched.
    args = {
        "growth": growth,
        "seasonality_mode": seasonality_mode,
        "yearly_seasonality": seasonality_yearly,
        "weekly_seasonality": seasonality_weekly,
        "daily_seasonality": seasonality_daily,
    }
    if changepoint_prior_scale is not None:
        args["changepoint_prior_scale"] = changepoint_prior_scale  # type: ignore[assignment]
    if seasonality_prior_scale is not None:
        args["seasonality_prior_scale"] = seasonality_prior_scale  # type: ignore[assignment]
    if n_changepoints is not None:
        args["n_changepoints"] = n_changepoints  # type: ignore[assignment]
    if changepoint_range is not None:
        args["changepoint_range"] = changepoint_range  # type: ignore[assignment]

    # cap and floor are stored in args but NOT passed to Prophet constructor
    # (they are applied to the DataFrame, not to Prophet's __init__)
    if cap is not None:
        args["cap"] = cap  # type: ignore[assignment]
    if floor is not None:
        args["floor"] = floor  # type: ignore[assignment]

    return ModelSpec(
        model_type="prophet_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
