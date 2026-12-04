"""TIME_SERIES_MODEL_TYPES covers every raw-path TS engine; survival_reg is not TS."""

import py_parsnip  # noqa: F401  (registers engines)
from py_parsnip.engine_registry import ENGINE_REGISTRY
from py_sensitivity.ts_utils import (
    NON_TS_RAW_MODEL_TYPES,
    TIME_SERIES_MODEL_TYPES,
    is_time_series_fit,
)


class _Spec:
    def __init__(self, model_type, engine):
        self.model_type = model_type
        self.engine = engine


class _Fit:
    def __init__(self, model_type, engine):
        self.spec = _Spec(model_type, engine)


def _raw_model_types():
    return {mt for (mt, _), cls in ENGINE_REGISTRY.items() if hasattr(cls, "fit_raw")}


def test_every_raw_path_ts_model_type_is_listed():
    raw = _raw_model_types()
    assert len(raw) >= 30
    assert raw - NON_TS_RAW_MODEL_TYPES <= TIME_SERIES_MODEL_TYPES


def test_survival_reg_is_not_time_series():
    assert "survival_reg" in NON_TS_RAW_MODEL_TYPES
    assert "survival_reg" not in TIME_SERIES_MODEL_TYPES
    assert is_time_series_fit(_Fit("survival_reg", "lifelines")) is False


def test_dynamic_reg_and_garch_reg_are_time_series():
    for mt, eng in [("dynamic_reg", "pymc"), ("garch_reg", "arch")]:
        assert mt in TIME_SERIES_MODEL_TYPES
    assert is_time_series_fit(_Fit("arima_reg", "statsmodels")) is True
    assert is_time_series_fit(None) is False


def test_is_raw_path_fit_covers_survival_and_ts():
    from py_sensitivity.ts_utils import is_raw_path_fit

    assert is_raw_path_fit(_Fit("survival_reg", "lifelines")) is True
    assert is_raw_path_fit(_Fit("arima_reg", "statsmodels")) is True
    assert is_raw_path_fit(_Fit("linear_reg", "sklearn")) is False
    assert is_raw_path_fit(None) is False
    # every fit_raw engine is raw-path, TS or not
    for mt, eng in {k for k in ENGINE_REGISTRY if hasattr(ENGINE_REGISTRY[k], "fit_raw")}:
        assert is_raw_path_fit(_Fit(mt, eng)) is True, (mt, eng)
