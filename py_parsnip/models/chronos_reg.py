"""Chronos-2 forecasting specification (R ``brulee::brulee_chronos()``).

``chronos_reg`` is a pretrained time-series model. Fit ingests historical
context and does not train. The computational engine is ``brulee_chronos``,
the Python counterpart of ``brulee::brulee_chronos()`` (parsnip
``tabular_chronos()`` with engine ``"brulee"``).

The ``chronos`` extra is required at fit time::

    pip install "py-tidymodels[chronos]"

Importing this function and constructing a spec does not import
``chronos-forecasting``. Fitting without the extra raises ``ImportError``.

Weights are not downloaded unless ``allow_download=True``. That matches
non-interactive ``brulee_chronos()``, which errors when the checkpoint is
not already cached. The default checkpoint is ``amazon/chronos-2`` (about
500MB). The smallest Chronos-2 checkpoint is ``autogluon/chronos-2-small``.

This model is library-only. It is not registered in the React dashboard.
"""

from typing import Optional, Sequence

from py_parsnip.model_spec import ModelSpec

#: Engine name. Matches the R function this gap ports.
ENGINE_BRULEE_CHRONOS = "brulee_chronos"

#: Hugging Face repo used by ``brulee_chronos()`` when ``model_id`` is omitted.
DEFAULT_MODEL_ID = "amazon/chronos-2"

#: Smallest Chronos-2 checkpoint (28M). Opt-in tests use this, not Bolt/T5:
#: those families are different pipelines and this engine loads Chronos-2 only.
SMALLEST_CHRONOS2_CHECKPOINT = "autogluon/chronos-2-small"

#: Quantile levels Chronos-2 was trained on (21 levels). Requested levels must
#: be a subset, as in ``brulee_chronos()``.
CHRONOS2_QUANTILE_LEVELS = (
    0.01,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.99,
)

#: R default ``quantile_levels = (1:9) / 10``.
DEFAULT_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_SUPPORTED_ENGINES = (ENGINE_BRULEE_CHRONOS,)
_DEVICES = ("cpu", "cuda", "mps")


def _quantile_levels(levels: Optional[Sequence[float]]) -> list:
    """Validate levels against the Chronos-2 trained grid. Preserve order."""
    if levels is None:
        return [float(level) for level in DEFAULT_QUANTILE_LEVELS]
    if isinstance(levels, (int, float)) and not isinstance(levels, bool):
        levels = [levels]
    if isinstance(levels, (str, bytes)) or not hasattr(levels, "__iter__"):
        raise ValueError(
            "chronos_reg quantile_levels must be a sequence of probabilities, " f"got {levels!r}"
        )
    allowed = {round(float(level), 10) for level in CHRONOS2_QUANTILE_LEVELS}
    resolved = []
    for value in levels:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"chronos_reg quantile level must be a number, got {value!r}")
        level = float(value)
        if round(level, 10) not in allowed:
            raise ValueError(
                "chronos_reg quantile_levels must be a subset of the Chronos-2 "
                f"trained quantiles {list(CHRONOS2_QUANTILE_LEVELS)}, got {value!r}"
            )
        resolved.append(level)
    if not resolved:
        raise ValueError("chronos_reg quantile_levels must not be empty")
    if len({round(level, 10) for level in resolved}) != len(resolved):
        raise ValueError(f"chronos_reg quantile_levels must be unique, got {resolved}")
    return resolved


def chronos_reg(
    prediction_length: Optional[int] = None,
    quantile_levels: Optional[Sequence[float]] = None,
    model_id: str = DEFAULT_MODEL_ID,
    revision: Optional[str] = None,
    device: Optional[str] = None,
    cache_dir: Optional[str] = None,
    id_column: Optional[str] = None,
    allow_download: bool = False,
    engine: str = ENGINE_BRULEE_CHRONOS,
) -> ModelSpec:
    """Create a Chronos-2 forecasting specification.

    This is a raw-path time series model (like ``arima_reg``). ``fit`` requires
    a datetime column or a ``DatetimeIndex``; that column orders each series
    and is not a covariate. ``brulee_chronos()`` can omit the timestamp and use
    row order. Pass a date column here.

    No gradient update is run. The historical series is the context the
    pretrained network forecasts from.

    Args:
        prediction_length: Future steps the model is asked to produce. ``None``
            (default, R ``NULL``) uses the checkpoint's maximum. A later
            ``new_data`` window may be shorter and must not be longer.
        quantile_levels: Probabilities in the Chronos-2 trained grid. Default
            ``(0.1, 0.2, ..., 0.9)``, matching ``(1:9)/10``. ``.pred`` is the
            median (the 0.5 quantile), which is the Chronos point forecast.
        model_id: Hugging Face repository. Default ``"amazon/chronos-2"``.
        revision: Commit, tag, or branch. ``None`` uses the pipeline default.
            R pins a SHA via ``chronos2_default_revision()``; pass that SHA
            here to lock the same weights.
        device: ``"cpu"``, ``"cuda"``, ``"mps"``, or ``None`` (auto).
        cache_dir: Directory for cached weights. ``None`` uses the Hugging
            Face default.
        id_column: Column that distinguishes series. ``None`` treats every row
            as one series (R's omitted id). Several series are stacked in long
            format, which ``brulee_chronos()`` allows. Parsnip's
            ``tabular_chronos()`` wrapper rejects more than one series; this
            engine does not.
        allow_download: When ``False`` (default), fit loads cached weights
            only and raises ``FileNotFoundError`` if they are missing. Set
            ``True`` to download on first use.
        engine: Must be ``"brulee_chronos"``.

    Returns:
        ModelSpec for the Chronos-2 forecaster.

    Further arguments (``batch_size``, ``context_length``, ``cross_learning``)
    are read from ``set_engine`` / ``set_args`` at predict time.
    """
    if engine not in _SUPPORTED_ENGINES:
        raise ValueError(
            f"chronos_reg engine must be one of {list(_SUPPORTED_ENGINES)}, got {engine!r}"
        )
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"chronos_reg model_id must be a non-empty string, got {model_id!r}")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError(
            f"chronos_reg revision must be a non-empty string or None, got {revision!r}"
        )
    if device is not None and device not in _DEVICES:
        raise ValueError(
            f"chronos_reg device must be one of {list(_DEVICES)} or None, got {device!r}"
        )
    if cache_dir is not None and (not isinstance(cache_dir, str) or not cache_dir.strip()):
        raise ValueError(
            f"chronos_reg cache_dir must be a non-empty string or None, got {cache_dir!r}"
        )
    if id_column is not None and (not isinstance(id_column, str) or not id_column.strip()):
        raise ValueError(
            f"chronos_reg id_column must be a non-empty string or None, got {id_column!r}"
        )
    if not isinstance(allow_download, bool):
        raise ValueError(
            f"chronos_reg allow_download must be True or False, got {allow_download!r}"
        )
    if prediction_length is not None:
        if isinstance(prediction_length, bool) or not isinstance(prediction_length, (int, float)):
            raise ValueError(
                "chronos_reg prediction_length must be an integer >= 1 or None, "
                f"got {prediction_length!r}"
            )
        if int(prediction_length) < 1:
            raise ValueError(
                f"chronos_reg prediction_length must be >= 1, got {prediction_length!r}"
            )
        prediction_length = int(prediction_length)

    return ModelSpec(
        model_type="chronos_reg",
        engine=engine,
        mode="regression",
        args={
            "prediction_length": prediction_length,
            "quantile_levels": _quantile_levels(quantile_levels),
            "model_id": model_id.strip(),
            "revision": None if revision is None else revision.strip(),
            "device": device,
            "cache_dir": None if cache_dir is None else cache_dir.strip(),
            "id_column": None if id_column is None else id_column.strip(),
            "allow_download": allow_download,
        },
    )
