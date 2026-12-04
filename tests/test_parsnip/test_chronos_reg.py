"""chronos_reg / brulee_chronos (models-38).

Always-on tests never import a fitted Chronos network and never touch the
network. The golden fixture ``brulee_chronos_univariate_horizon`` drives a
fake pipeline whose point forecast is ``100 + step`` and whose quantile
``q`` is ``point + (q - 0.5) * 20``. That is the R contract: ``.pred`` is
the median, the returned horizon is ``nrow(new_data)``, and a longer window
is an error.

The opt-in test loads ``autogluon/chronos-2-small`` only when that extra
and its weights are already cached, with the Hugging Face hub forced offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import augment, chronos_reg, glance
from py_parsnip.engine_registry import ENGINE_REGISTRY
from py_parsnip.engines import chronos_brulee
from py_parsnip.models.chronos_reg import (
    CHRONOS2_QUANTILE_LEVELS,
    DEFAULT_MODEL_ID,
    DEFAULT_QUANTILE_LEVELS,
    SMALLEST_CHRONOS2_CHECKPOINT,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "brulee_chronos_univariate.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class _RecordingPipeline:
    """Stand-in for ``Chronos2Pipeline`` with the fixture's closed form."""

    def __init__(self):
        self.calls = []
        self.model_prediction_length = 64
        self.quantiles = list(CHRONOS2_QUANTILE_LEVELS)

    def predict_df(
        self,
        df,
        future_df=None,
        prediction_length=None,
        quantile_levels=None,
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
        **kwargs,
    ):
        self.calls.append(
            {
                "df": df.copy(),
                "future_df": None if future_df is None else future_df.copy(),
                "prediction_length": prediction_length,
                "quantile_levels": list(quantile_levels),
                "target": target,
                "kwargs": dict(kwargs),
            }
        )
        levels = [float(level) for level in quantile_levels]
        pieces = []
        for item, _group in df.groupby(id_column, sort=False):
            index = np.arange(int(prediction_length), dtype=float)
            point = 100.0 + index
            if future_df is not None and "x" in future_df.columns:
                future_x = future_df.loc[future_df[id_column] == item, "x"].to_numpy(dtype=float)
                shift = np.zeros(int(prediction_length))
                take = min(len(future_x), int(prediction_length))
                shift[:take] = np.nan_to_num(future_x[:take], nan=0.0)
                point = point + shift
            row = {
                id_column: item,
                timestamp_column: pd.date_range(
                    "2001-01-01", periods=int(prediction_length), freq="D"
                ),
                "target_name": target,
                "predictions": point,
            }
            for level in levels:
                row[str(level)] = point + (level - 0.5) * 20.0
            pieces.append(pd.DataFrame(row))
        return pd.concat(pieces, ignore_index=True)


def _install_fake(monkeypatch):
    pipeline = _RecordingPipeline()

    def _load(*_args, **_kwargs):
        return pipeline

    monkeypatch.setattr(chronos_brulee, "_load_pipeline", _load)
    return pipeline


def _frame(values, column="y", start="2020-01-01", extra=None):
    frame = pd.DataFrame(
        {
            "date": pd.date_range(start, periods=len(values), freq="D"),
            column: values,
        }
    )
    if extra:
        frame = frame.assign(**extra)
    return frame


def test_spec_construction_matches_brulee_defaults():
    spec = chronos_reg()
    assert spec.model_type == "chronos_reg"
    assert spec.engine == "brulee_chronos"
    assert spec.mode == "regression"
    assert spec.args["model_id"] == DEFAULT_MODEL_ID == "amazon/chronos-2"
    assert spec.args["quantile_levels"] == [float(level) for level in DEFAULT_QUANTILE_LEVELS]
    assert spec.args["prediction_length"] is None
    assert spec.args["allow_download"] is False
    assert spec.args["id_column"] is None
    assert ("chronos_reg", "brulee_chronos") in ENGINE_REGISTRY


def test_spec_rejects_a_quantile_outside_the_trained_grid():
    with pytest.raises(ValueError, match="trained quantiles"):
        chronos_reg(quantile_levels=[0.1, 0.12, 0.9])


def test_spec_rejects_unknown_engine_and_bad_horizon():
    with pytest.raises(ValueError, match="engine"):
        chronos_reg(engine="bolt")
    with pytest.raises(ValueError, match="prediction_length"):
        chronos_reg(prediction_length=0)


def test_missing_extra_raises_install_hint(monkeypatch):
    monkeypatch.setattr(chronos_brulee, "_Chronos2Pipeline", None)
    spec = chronos_reg(prediction_length=2)
    data = _frame([1.0, 2.0, 3.0])
    with pytest.raises(ImportError, match=r"py-tidymodels\[chronos\]"):
        spec.fit(data, formula="y ~ 1")


def test_allow_download_false_is_local_files_only():
    kwargs = chronos_brulee._pretrained_kwargs(
        revision=None, device="cpu", cache_dir=None, allow_download=False
    )
    assert kwargs["local_files_only"] is True
    assert "revision" not in kwargs
    downloading = chronos_brulee._pretrained_kwargs(
        revision="abc", device="cpu", cache_dir="/tmp/chronos", allow_download=True
    )
    assert "local_files_only" not in downloading
    assert downloading["revision"] == "abc"
    assert downloading["cache_dir"] == "/tmp/chronos"


def test_chronos_import_is_guarded():
    source = Path(chronos_brulee.__file__).read_text(encoding="utf-8")
    assert "except ImportError" in source
    assert "py-tidymodels[chronos]" in source
    assert (
        "chronos-forecasting"
        not in Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("pyproject.toml")
        .read_text(encoding="utf-8")
        .split("[project.optional-dependencies]", 1)[0]
    )


def test_golden_fixture_brulee_chronos_univariate_horizon(monkeypatch):
    """Named fixture: median point forecast, truncated to nrow(new_data)."""
    pipeline = _install_fake(monkeypatch)
    horizon = int(FIXTURE["prediction_length"])
    levels = FIXTURE["quantile_levels"]
    spec = chronos_reg(prediction_length=horizon, quantile_levels=levels, allow_download=False)
    context = _frame(FIXTURE["context_y"])
    fit = spec.fit(context, formula="y ~ 1")

    assert fit.fit_data["pretrained"] is True
    assert fit.fit_data["trained"] is False
    assert np.isnan(fit.fit_data["fitted"]).all()
    assert pipeline.calls == []

    new_data = _frame([0.0] * int(FIXTURE["new_data_rows"]), start="2020-01-06")
    numeric = fit.predict(new_data, type="numeric")
    quantile = fit.predict(new_data, type="quantile")

    assert list(numeric.columns) == [".pred"]
    assert numeric[".pred"].tolist() == FIXTURE["expected_numeric"][".pred"]
    assert list(quantile.columns) == list(FIXTURE["expected_quantile"])
    for column, expected in FIXTURE["expected_quantile"].items():
        assert quantile[column].tolist() == expected
    assert quantile[".pred"].tolist() == quantile[".pred_q50"].tolist()

    call = pipeline.calls[0]
    assert call["prediction_length"] == horizon
    assert call["quantile_levels"] == levels
    assert call["target"] == "y"
    assert "date" not in call["df"].columns
    assert call["df"]["y"].tolist() == FIXTURE["context_y"]
    assert call["future_df"] is None
    assert call["kwargs"]["validate_inputs"] is False

    outputs, coefficients, stats = fit.extract_outputs()
    assert len(outputs) == len(FIXTURE["context_y"])
    assert np.isnan(outputs["fitted"]).all()
    assert set(coefficients["term"]) == {"prediction_length", "n_series", "n_obs"}
    assert (
        float(coefficients.loc[coefficients["term"] == "prediction_length", "estimate"].iloc[0])
        == horizon
    )
    assert stats.loc[stats["metric"] == "n_obs", "value"].iloc[0] == len(FIXTURE["context_y"])

    too_long = _frame([0.0] * int(FIXTURE["too_long_rows"]), start="2020-01-06")
    with pytest.raises(ValueError, match="prediction length"):
        fit.predict(too_long, type="numeric")


def test_glance_and_insample_augment_do_not_forecast_the_context(monkeypatch):
    """Chronos has no in-sample reconstruction.

    ``augment()`` on the training frame must not call ``predict``. A context
    longer than ``prediction_length`` would raise; a shorter one would return
    a horizon forecast labelled as fitted values. Both stay missing.
    ``glance()`` still reports ``n_obs``. A future window is still a forecast,
    and a window past the horizon still raises.
    """
    pipeline = _install_fake(monkeypatch)
    for n_context, horizon in ((5, 4), (3, 4)):
        pipeline.calls.clear()
        context = _frame([float(value) for value in range(1, n_context + 1)])
        before = context.copy()
        fit = chronos_reg(
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            allow_download=False,
        ).fit(context, formula="y ~ 1")
        table = fit.augment()
        assert len(table) == n_context
        assert table[".pred"].isna().all()
        assert table[".resid"].isna().all()
        assert ".pred_lower" not in table.columns
        assert ".pred_upper" not in table.columns
        pd.testing.assert_frame_equal(context, before)
        assert pipeline.calls == []
        summary = glance(fit)
        assert summary.equals(fit.glance())
        assert len(summary) == 1
        assert float(summary.loc[0, "n_obs"]) == n_context

    context = _frame(FIXTURE["context_y"])
    fit = chronos_reg(
        prediction_length=int(FIXTURE["prediction_length"]),
        quantile_levels=FIXTURE["quantile_levels"],
        allow_download=False,
    ).fit(context, formula="y ~ 1")
    new_data = _frame([0.0] * int(FIXTURE["new_data_rows"]), start="2020-01-06")
    scored = augment(fit, new_data)
    assert scored[".pred"].tolist() == FIXTURE["expected_numeric"][".pred"]
    assert scored[".resid"].tolist() == pytest.approx(
        [actual - pred for actual, pred in zip(new_data["y"], scored[".pred"])]
    )
    too_long = _frame([0.0] * int(FIXTURE["too_long_rows"]), start="2020-01-06")
    with pytest.raises(ValueError, match="prediction length"):
        fit.augment(too_long)


def test_future_covariate_is_forwarded_and_padded(monkeypatch):
    pipeline = _install_fake(monkeypatch)
    data = _frame([1.0, 2.0, 3.0, 4.0], extra={"x": [0.5, 0.5, 0.5, 0.5]})
    fit = chronos_reg(prediction_length=4, quantile_levels=[0.5]).fit(data, formula="y ~ x")
    new_data = _frame([0.0, 0.0, 0.0], start="2020-01-05", extra={"x": [10.0, 20.0, 30.0]})
    pred = fit.predict(new_data, type="numeric")
    assert pred[".pred"].tolist() == [110.0, 121.0, 132.0]
    future = pipeline.calls[0]["future_df"]
    assert future["x"].tolist()[:3] == [10.0, 20.0, 30.0]
    assert np.isnan(future["x"].iloc[3])


def test_multi_series_emits_id_in_context_order(monkeypatch):
    _install_fake(monkeypatch)
    dates = pd.date_range("2020-01-01", periods=4, freq="D")
    data = pd.DataFrame(
        {
            "date": list(dates) + list(dates),
            "store": ["b", "b", "b", "b", "a", "a", "a", "a"],
            "y": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    fit = chronos_reg(prediction_length=3, id_column="store", quantile_levels=[0.5]).fit(
        data, formula="y ~ 1"
    )
    # First-seen order is b then a. new_data lists a first; predict still emits b then a.
    future_dates = pd.date_range("2020-01-05", periods=2, freq="D")
    new_data = pd.DataFrame(
        {
            "date": list(future_dates) + list(future_dates),
            "store": ["a", "a", "b", "b"],
            "y": [0, 0, 0, 0],
        }
    )
    pred = fit.predict(new_data, type="numeric")
    assert pred["store"].tolist() == ["b", "b", "a", "a"]
    assert pred[".pred"].tolist() == [100.0, 101.0, 100.0, 101.0]
    assert fit.fit_data["item_ids"] == ["b", "a"]


def test_opt_in_smallest_chronos2_checkpoint(monkeypatch):
    """Real Chronos-2 weights. Skipped unless the extra and the cache exist."""
    pytest.importorskip("chronos")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    data = _frame([float(value) for value in range(16)])
    future = _frame([0.0, 0.0], start="2020-01-17")
    spec = chronos_reg(
        prediction_length=2,
        model_id=SMALLEST_CHRONOS2_CHECKPOINT,
        device="cpu",
        allow_download=False,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    try:
        fit = spec.fit(data, formula="y ~ 1")
        pred = fit.predict(future, type="quantile")
    except (ImportError, FileNotFoundError, OSError) as exc:
        pytest.skip(f"Chronos-2 weights unavailable offline: {exc}")
    assert len(pred) == 2
    assert np.isfinite(pred[".pred"]).all()
    assert np.isfinite(pred[".pred_q50"]).all()
    assert pred[".pred"].tolist() == pytest.approx(pred[".pred_q50"].tolist())
