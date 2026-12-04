"""TBATS regression model specification."""

from typing import Optional, List
from py_parsnip.model_spec import ModelSpec


def tbats_reg(
    seasonal_period: Optional[List[int]] = None,
    use_arma_errors: bool = True,
    use_box_cox: Optional[bool] = None,
    use_trend: Optional[bool] = None,
    use_damped_trend: Optional[bool] = None,
    engine: str = "statsforecast",
) -> ModelSpec:
    """
    Create a TBATS regression model specification.

    TBATS (Trigonometric seasonality, Box-Cox transformation, ARMA errors,
    Trend and Seasonal components) handles complex seasonal patterns
    including multiple seasonalities.

    Parameters
    ----------
    seasonal_period : list of int, optional
        Seasonal periods. Can handle multiple seasonalities.
    use_arma_errors : bool, default=True
        Whether to use ARMA errors.
    use_box_cox : bool, optional
        Whether to use Box-Cox transformation. None = auto.
    use_trend : bool, optional
        Whether to include trend. None = auto.
    use_damped_trend : bool, optional
        Whether to dampen the trend. None = auto.
    engine : str, default="statsforecast"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for TBATS regression.
    """
    if isinstance(seasonal_period, int):
        seasonal_period = [seasonal_period]

    args = {
        "seasonal_period": seasonal_period,
        "use_arma_errors": use_arma_errors,
        "use_box_cox": use_box_cox,
        "use_trend": use_trend,
        "use_damped_trend": use_damped_trend,
    }

    return ModelSpec(
        model_type="tbats_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
