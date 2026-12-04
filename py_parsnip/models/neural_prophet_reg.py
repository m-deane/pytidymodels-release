"""
NeuralProphet regression model specification

NeuralProphet is a PyTorch-based neural network forecasting model that combines:
- Prophet's decomposable time series model
- AR-Net (autoregressive neural network)
- Deep learning architectures
- GPU acceleration

Key features:
- Trend and seasonality decomposition
- Autoregressive (AR) components via neural networks
- Support for exogenous regressors
- Quantile prediction intervals
- GPU acceleration via PyTorch

Parameters:
- Growth & Trend: growth, changepoints_range, n_changepoints, trend_reg
- Seasonality: yearly_seasonality, weekly_seasonality, daily_seasonality, seasonality_mode, seasonality_reg
- AR-Net: n_lags, ar_reg, num_hidden_layers, d_hidden
- Training: epochs, learning_rate, batch_size, loss_func
- Uncertainty: quantiles
- System: device, random_seed

Note: Requires neuralprophet package (pip install neuralprophet)
"""

from typing import Optional, Literal, List, Union
from py_parsnip.model_spec import ModelSpec


def neural_prophet_reg(
    # Growth & Trend
    growth: Literal["linear", "discontinuous", "off"] = "linear",
    n_changepoints: Optional[int] = None,
    changepoints_range: float = 0.8,
    trend_reg: Optional[float] = None,
    # Seasonality
    yearly_seasonality: Union[Literal["auto"], bool, int] = "auto",
    weekly_seasonality: Union[Literal["auto"], bool, int] = "auto",
    daily_seasonality: Union[Literal["auto"], bool, int] = "auto",
    seasonality_mode: Literal["additive", "multiplicative"] = "additive",
    seasonality_reg: Optional[float] = None,
    # AR-Net (autoregressive neural network)
    n_lags: int = 0,
    ar_reg: Optional[float] = None,
    num_hidden_layers: int = 0,
    d_hidden: Optional[int] = None,
    # Training
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    loss_func: Literal["Huber", "MSE", "MAE"] = "Huber",
    # Uncertainty
    quantiles: Optional[List[float]] = None,
    # System
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto",
    random_seed: Optional[int] = None,
    engine: str = "neuralprophet",
) -> ModelSpec:
    """
    Create a NeuralProphet regression model specification.

    NeuralProphet combines Prophet's decomposable model with neural network
    autoregression (AR-Net) for improved forecasting accuracy.

    Args:
        growth: Trend type
            - 'linear': Linear trend (default)
            - 'discontinuous': Allows discontinuous changes at changepoints
            - 'off': No trend component
        n_changepoints: Number of potential trend changepoints
            - Default None (auto — resolved at fit time by the frequency/length policy; each
              changepoint adds trend flexibility that overfits short/low-frequency histories,
              so the count is scaled down hard for short and monthly/quarterly/yearly series
              and allowed to grow only for long daily data).
        changepoints_range: Proportion of history for changepoints (default 0.8)
        trend_reg: L1 sparsity prior on changepoint magnitudes (shrinks unused changepoints
            toward zero — the natural complement to allowing changepoints)
            - Default None (auto — resolved at fit time; applied strongly on
              short/low-frequency series for a smooth trend, lightly on long daily, replacing
              NeuralProphet's unregularized 0.0).

        yearly_seasonality: Yearly seasonality component
            - 'auto': Automatically detected (default)
            - True/False: Force on/off
            - int: Number of Fourier terms
        weekly_seasonality: Weekly seasonality component (same options as yearly)
        daily_seasonality: Daily seasonality component (same options as yearly)
        seasonality_mode: How seasonality combines with trend
            - 'additive': y = trend + seasonality (default)
            - 'multiplicative': y = trend * seasonality
        seasonality_reg: L1-style penalty on Fourier seasonal coefficients
            - Default None (auto — resolved at fit time; short and quarterly/yearly series
              cannot support rich seasonal harmonics so they are regularized harder to avoid
              fitting spurious cycles, while long high-frequency series get only light
              shrinkage, replacing NeuralProphet's unregularized 0.0).

        n_lags: Number of autoregressive lags for AR-Net (default 0, disabled)
            - Set > 0 to enable AR-Net autoregression
            - Typical values: 7, 14, 30 for daily data
        ar_reg: Regularization for AR coefficients (default 0.0)
        num_hidden_layers: Number of hidden layers in AR-Net (default 0)
            - 0: Linear AR model
            - 1+: Deep AR-Net
        d_hidden: Size of hidden layers (default None, auto-determined)

        epochs: Training epochs
            - Default None (auto — resolved at fit time by the frequency/length policy; fewer
              SGD passes act as implicit regularization for the small-n / low-frequency case
              since this engine path has no built-in early stopping, so the count is trimmed
              on short/monthly/yearly and kept higher only for long higher-frequency series).
        learning_rate: Learning rate (default None — NeuralProphet's built-in LR range-finder
            picks a data-appropriate rate, more robust than a fixed value)
        batch_size: Batch size (default None, auto-determined)
        loss_func: Loss function
            - 'Huber': Huber loss, robust to outliers (default)
            - 'MSE': Mean squared error
            - 'MAE': Mean absolute error

        quantiles: Quantiles for prediction intervals (default None)
            - Example: [0.05, 0.5, 0.95] for 90% interval
        device: Computation device
            - 'auto': Automatically select GPU/CPU (default)
            - 'cpu': Force CPU
            - 'cuda': Force NVIDIA GPU
            - 'mps': Force Apple Silicon GPU
        random_seed: Random seed for reproducibility (default None)
        engine: Computational engine (default "neuralprophet")

    Returns:
        ModelSpec for NeuralProphet regression

    Examples:
        >>> # Basic NeuralProphet model
        >>> spec = neural_prophet_reg()

        >>> # Enable AR-Net with 7 lags
        >>> spec = neural_prophet_reg(n_lags=7)

        >>> # Deep AR-Net with 2 hidden layers
        >>> spec = neural_prophet_reg(n_lags=14, num_hidden_layers=2, d_hidden=64)

        >>> # Prediction intervals
        >>> spec = neural_prophet_reg(quantiles=[0.05, 0.5, 0.95])

        >>> # Force GPU acceleration
        >>> spec = neural_prophet_reg(device='cuda')

        >>> # Turn off trend for pure AR model
        >>> spec = neural_prophet_reg(growth='off', n_lags=30)

    Note:
        NeuralProphet expects data with:
        - 'ds': datetime column
        - 'y': target value column
        - Additional columns as regressors (optional)

        For time series with strong autocorrelation, enable AR-Net (n_lags > 0).
        For datasets with complex patterns, use deep AR-Net (num_hidden_layers > 0).
    """
    # Parameter validation
    valid_growth = ("linear", "discontinuous", "off")
    if growth not in valid_growth:
        raise ValueError(f"growth must be one of {valid_growth}, got '{growth}'")

    valid_seasonality_mode = ("additive", "multiplicative")
    if seasonality_mode not in valid_seasonality_mode:
        raise ValueError(
            f"seasonality_mode must be one of {valid_seasonality_mode}, got '{seasonality_mode}'"
        )

    if n_lags < 0:
        raise ValueError(f"n_lags must be >= 0, got {n_lags}")

    valid_loss_func = ("Huber", "MSE", "MAE", "SmoothL1Loss")
    if loss_func not in valid_loss_func:
        raise ValueError(f"loss_func must be one of {valid_loss_func}, got '{loss_func}'")

    args = {
        # Growth & Trend
        "growth": growth,
        "n_changepoints": n_changepoints,
        "changepoints_range": changepoints_range,
        "trend_reg": trend_reg,
        # Seasonality
        "yearly_seasonality": yearly_seasonality,
        "weekly_seasonality": weekly_seasonality,
        "daily_seasonality": daily_seasonality,
        "seasonality_mode": seasonality_mode,
        "seasonality_reg": seasonality_reg,
        # AR-Net
        "n_lags": n_lags,
        "ar_reg": ar_reg,
        "num_hidden_layers": num_hidden_layers,
        "d_hidden": d_hidden,
        # Training
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "loss_func": loss_func,
        # Uncertainty
        "quantiles": quantiles,
        # System
        "device": device,
        "random_seed": random_seed,
    }

    # Remove None values. None / absent == "auto, resolve me": for the overfit-relevant
    # params (n_changepoints, trend_reg, seasonality_reg, epochs) the central
    # frequency/length resolver (resolve_default_params, invoked once per fit inside
    # ModelSpec.fit) fills a conservative value at fit time; for the remaining params (e.g.
    # learning_rate) NeuralProphet's own defaults apply. Any explicit non-None value supplied
    # here is an OVERRIDE and flows through to the engine unchanged.
    args = {k: v for k, v in args.items() if v is not None}

    return ModelSpec(
        model_type="neural_prophet_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
