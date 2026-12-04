"""Neural forecasting specification backed by Nixtla's ``neuralforecast``.

``neural_forecast_reg`` wraps the deep-learning forecasters in Nixtla's
``neuralforecast`` library. Unlike the classical state-space models in this
package (``arima_reg``, ``exp_smoothing``, ``adam_reg``), these models are
**window-to-window neural networks**: they learn a direct mapping from a
fixed-length lookback window of length ``input_size`` onto the whole
``horizon``-step forecast vector at once, trained by stochastic gradient
descent over sampled windows. There is no recursion over latent states and
no one-step-ahead likelihood.

Two consequences follow, and both are visible in the API:

* The forecast horizon is a **structural** property of the network, fixed at
  construction. Asking for more than ``horizon`` steps is an error, not a
  longer recursion.
* There are **no interpretable coefficients**. ``extract_outputs()`` therefore
  returns a deliberately sparse ``coefficients`` table listing the
  hyperparameters of record rather than fabricating coefficient-like numbers
  for a 2-million-parameter network (see the engine docstring).

Prediction intervals come from the network's own **quantile-loss** outputs
(``MQLoss``), not from a Normal approximation around a point forecast: the
model is trained to emit the requested quantiles directly.

Currently one engine is supported:

``nhits``
    N-HiTS (Neural Hierarchical Interpolation for Time Series). A stack of
    MLP blocks with multi-rate input pooling and hierarchical interpolation
    of the output, which makes long-horizon forecasting much cheaper than a
    fully-parameterised output layer.

.. note::
   The React dashboard lists ``neural_forecast_reg``. The ``neural`` extra
   (``torch`` + ``pytorch-lightning`` + ``ray``, ~1.4 GB CPU-only) is **not**
   installed on the HuggingFace ``cpu-basic`` Space image. Selecting the model
   there raises ``ImportError`` at fit time until that extra is installed.
   Do not add the extra to the Space Dockerfile.

Install the optional dependency with ``pip install "py-tidymodels[neural]"``.
"""

from typing import Any, Dict, Optional, Sequence

from py_parsnip.model_spec import ModelSpec

#: Engines registered for this model type.
_SUPPORTED_ENGINES = ("nhits",)

#: Default interval levels (percent) the quantile loss is trained to emit.
#: ``predict_raw(type="conf_int", alpha=a)`` resolves to level ``100 * (1 - a)``
#: and requires that level to be present here (or in a user-supplied list),
#: because a level the network was never trained on cannot be produced after
#: the fact without inventing numbers.
DEFAULT_LEVELS = (80, 90, 95, 99)


def _resolve_levels(levels: Optional[Sequence[int]]) -> list:
    if levels is None:
        return list(DEFAULT_LEVELS)
    if isinstance(levels, (int, float)):
        levels = [levels]  # type: ignore[list-item]
    resolved = []
    for value in levels:
        level = float(value)
        if not (0.0 < level < 100.0):
            raise ValueError(
                f"neural_forecast_reg levels must be percentages in (0, 100), got {value!r}"
            )
        resolved.append(int(round(level)))
    if not resolved:
        raise ValueError("neural_forecast_reg levels must not be empty")
    return sorted(set(resolved))


def neural_forecast_reg(
    horizon: int = 12,
    input_size: Optional[int] = None,
    max_steps: int = 200,
    learn_rate: float = 1e-3,
    n_pool_kernel_size: Optional[Sequence[int]] = None,
    n_freq_downsample: Optional[Sequence[int]] = None,
    scaler_type: str = "standard",
    levels: Optional[Sequence[int]] = None,
    random_seed: int = 1,
    engine: str = "nhits",
) -> ModelSpec:
    """Create a neural forecasting specification (Nixtla ``neuralforecast``).

    This is a **raw-path time series model** (like ``arima_reg`` /
    ``prophet_reg``): it requires a date column and is fitted through
    ``fit_raw``/``predict_raw``, not the standard mold/forge path.

    Args:
        horizon: Forecast horizon the network is built for. This is
            structural: the model emits exactly ``horizon`` future steps, so
            requesting more out-of-sample steps at predict time raises a
            ``ValueError`` rather than silently recursing. Default 12.
        input_size: Length of the lookback window fed to the network. ``None``
            (default) uses ``3 * horizon``, the ``neuralforecast`` convention.
        max_steps: Number of SGD training steps. Default 200 (the library
            default is 1000); raise it for real work, lower it for smoke
            tests.
        learn_rate: Adam learning rate. Default 1e-3.
        n_pool_kernel_size: Per-stack input pooling kernel sizes, e.g.
            ``[2, 2, 1]``. Larger kernels make a stack attend to
            lower-frequency structure. ``None`` leaves the engine default.
        n_freq_downsample: Per-stack output interpolation rates, e.g.
            ``[4, 2, 1]``. ``None`` leaves the engine default.
        scaler_type: Per-window normalisation applied inside the model.
            One of ``"identity"``, ``"standard"``, ``"robust"``,
            ``"minmax"``, ``"boxcox"``, ``"revin"``. Default ``"standard"``.
        levels: Interval levels (percent) the quantile loss is trained to
            emit. Default ``(80, 90, 95, 99)``. A ``conf_int`` prediction with
            ``alpha=a`` resolves to level ``100 * (1 - a)`` and requires that
            level to have been trained.
        random_seed: Seed for weight initialisation and window sampling.
            Neural fits are stochastic; fix this for reproducibility.
        engine: Computational engine. Currently only ``"nhits"``.

    Returns:
        ModelSpec for the neural forecaster.

    Notes:
        Formula predictors are passed to the network as **historic**
        exogenous features (``hist_exog_list``), not future exogenous
        features, so forecasting does not require future predictor values.

        Further ``neuralforecast`` model settings are passed through
        ``set_engine``/``set_args``: ``n_blocks``, ``mlp_units``,
        ``stack_types``, ``dropout_prob_theta``, ``activation``,
        ``batch_size``, ``windows_batch_size``, ``val_check_steps``,
        ``early_stop_patience_steps``, ``start_padding_enabled``,
        ``step_size``, ``accelerator``, ``freq`` (pandas offset alias,
        otherwise inferred from the date column).

    Examples:
        >>> from py_parsnip import neural_forecast_reg
        >>> spec = neural_forecast_reg(horizon=7, input_size=28, max_steps=50)
        >>> spec = neural_forecast_reg(
        ...     horizon=12, n_pool_kernel_size=[4, 2, 1], n_freq_downsample=[8, 4, 1]
        ... ).set_engine("nhits", n_blocks=[1, 1, 1])
    """
    if engine not in _SUPPORTED_ENGINES:
        raise ValueError(
            f"neural_forecast_reg engine must be one of {list(_SUPPORTED_ENGINES)}, got {engine!r}"
        )

    if int(horizon) < 1:
        raise ValueError(f"neural_forecast_reg horizon must be >= 1, got {horizon!r}")
    horizon = int(horizon)

    if input_size is None:
        resolved_input_size = 3 * horizon
    else:
        if int(input_size) < 1:
            raise ValueError(f"neural_forecast_reg input_size must be >= 1, got {input_size!r}")
        resolved_input_size = int(input_size)

    if int(max_steps) < 1:
        raise ValueError(f"neural_forecast_reg max_steps must be >= 1, got {max_steps!r}")

    if float(learn_rate) <= 0:
        raise ValueError(f"neural_forecast_reg learn_rate must be > 0, got {learn_rate!r}")

    args: Dict[str, Any] = {
        "horizon": horizon,
        "input_size": resolved_input_size,
        "max_steps": int(max_steps),
        "learn_rate": float(learn_rate),
        "scaler_type": scaler_type,
        "levels": _resolve_levels(levels),
        "random_seed": int(random_seed),
    }

    if n_pool_kernel_size is not None:
        args["n_pool_kernel_size"] = [int(v) for v in n_pool_kernel_size]
    if n_freq_downsample is not None:
        args["n_freq_downsample"] = [int(v) for v in n_freq_downsample]

    return ModelSpec(
        model_type="neural_forecast_reg",
        engine=engine,
        mode="regression",
        args=args,
    )
