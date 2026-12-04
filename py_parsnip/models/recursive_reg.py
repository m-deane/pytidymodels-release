"""
recursive_reg(): Recursive forecasting for time series

This model wraps any sklearn-compatible regression model for multi-step
time series forecasting using the recursive strategy via skforecast.

The recursive strategy uses a model trained on lagged values to predict
one step ahead, then uses that prediction as input for the next prediction.

Key Parameters:
    base_model: ModelSpec - The base regression model (rand_forest, linear_reg, etc.)
    lags: int or list - Number of lags to use as features
        - If int: uses lags 1 through n
        - If list: uses specific lag indices
    differentiation: int - Order of differencing (default None)
    engine: str - Engine to use (default "skforecast")

Example:
    >>> from py_parsnip import recursive_reg, rand_forest
    >>> spec = recursive_reg(
    ...     base_model=rand_forest(trees=100),
    ...     lags=7,  # Use past 7 time steps
    ...     engine="skforecast"
    ... )
"""

from typing import Union, List, Optional
from py_parsnip.model_spec import ModelSpec


def recursive_reg(
    base_model: ModelSpec,
    lags: Optional[Union[int, List[int]]] = None,
    differentiation: Optional[int] = None,
    steps: Optional[int] = None,
    series_col: Optional[str] = None,
    engine: str = "skforecast",
) -> ModelSpec:
    """
    Create recursive forecasting model specification.

    Wraps any sklearn-compatible model for multi-step time series forecasting
    using lagged features and recursive prediction.

    Args:
        base_model: Base regression model (rand_forest, linear_reg, etc.)
        lags: Number of lags or list of specific lag indices
            - If int: uses lags 1 through n (e.g., 7 uses [1,2,3,4,5,6,7])
            - If list: uses specific lags (e.g., [1, 7, 14])
            - Default None -> resolved at fit time to ~one seasonal cycle of the
              data frequency (7 daily, 4 weekly, 12 monthly, etc.) so the lag
              feature count tracks the data budget. Pass an int or list to
              override. This default applies to ``engine="skforecast"`` only:
              ``"skforecast_direct"`` and ``"skforecast_multiseries"`` use a single lag
              (``lags=1``) when ``lags`` is left unset, so pass ``lags`` explicitly
              with those engines.
        differentiation: Order of differencing to apply (None, 1, or 2)
        steps: Horizon the direct engine (``skforecast_direct``) trains. Ignored
            by the recursive engine.
        series_col: Panel id column for ``engine="skforecast_multiseries"``. With
            that engine, predictors named in the formula are used as exogenous
            variables and ``new_data`` must carry their future values, with
            ``series_col``, at predict time. Predicting a series id that was not
            in the training data raises ``ValueError``.
        engine: ``"skforecast"`` (recursive), ``"skforecast_direct"``, or
            ``"skforecast_multiseries"``.

    Returns:
        ModelSpec configured for recursive forecasting

    Examples:
        >>> # Random Forest with 7 lags
        >>> spec = recursive_reg(
        ...     base_model=rand_forest(trees=100),
        ...     lags=7
        ... )

        >>> # Linear regression with specific lags
        >>> spec = recursive_reg(
        ...     base_model=linear_reg(),
        ...     lags=[1, 7, 14, 28]  # Weekly patterns
        ... )

        >>> # With differencing
        >>> spec = recursive_reg(
        ...     base_model=rand_forest(trees=50),
        ...     lags=14,
        ...     differentiation=1  # Make series stationary
        ... )
    """
    if not isinstance(base_model, ModelSpec):
        raise TypeError(f"base_model must be a ModelSpec, got {type(base_model)}")

    # lags=None is the "auto, resolve me" sentinel (filled by the central
    # frequency-adaptive resolver at fit time); only validate explicit user values.
    if lags is not None:
        if isinstance(lags, int) and lags < 1:
            raise ValueError(f"lags must be >= 1, got {lags}")

        if isinstance(lags, list) and len(lags) == 0:
            raise ValueError("lags list cannot be empty")

    if differentiation is not None and differentiation not in [1, 2]:
        raise ValueError(f"differentiation must be None, 1, or 2, got {differentiation}")

    # lags is OMITTED from args when unset so the resolver fills a conservative,
    # frequency-aware value (~one seasonal cycle) at FIT time. Explicit user values
    # flow through untouched.
    args = {
        "base_model": base_model,
        "differentiation": differentiation,
    }
    if lags is not None:
        args["lags"] = lags  # type: ignore[assignment]
    if steps is not None:
        steps = int(steps)
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        args["steps"] = steps
    if series_col:
        args["series_col"] = series_col  # type: ignore[assignment]

    return ModelSpec(
        model_type="recursive_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
