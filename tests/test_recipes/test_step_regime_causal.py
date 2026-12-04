"""Point-in-time regime labels ignore rows that have not arrived yet."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps import step_regime_causal as regime_causal_mod
from py_recipes.steps.step_regime_causal import StepDetectRegimeCausal


def _prepared_with_labels(labels):
    """A prepared step whose bake path we can exercise without ruptures."""
    step = StepDetectRegimeCausal(columns=["y"])
    step._selected_columns = ["y"]
    step._labels = {"y": list(labels)}
    step._is_prepared = True
    return step


def _bake(frame: pd.DataFrame, **kwargs) -> pd.DataFrame:
    pytest.importorskip("ruptures")
    from py_recipes import recipe

    kwargs.setdefault("columns", ["y"])
    kwargs.setdefault("n_bkps", 1)
    kwargs.setdefault("min_size", 5)
    kwargs.setdefault("model", "l2")
    return recipe().step_detect_regime_causal(**kwargs).prep(frame).bake(frame)


def test_bake_of_future_rows_uses_last_training_label_not_prefix():
    # Training changed regime halfway through. predict() / bake(new_data)
    # receives a later window, not a prefix of that training frame.
    train_labels = ["regime_1"] * 30 + ["regime_2"] * 30
    step = _prepared_with_labels(train_labels)
    train = pd.DataFrame({"y": np.arange(60, dtype=float)})
    future = pd.DataFrame({"y": np.arange(60, 70, dtype=float)})

    baked_train = step.bake(train)["regime_y"].tolist()
    baked_future = step.bake(future)["regime_y"].tolist()
    baked_combined = step.bake(pd.concat([train, future], ignore_index=True))["regime_y"].tolist()

    assert baked_train == train_labels
    assert baked_future == ["regime_2"] * 10
    assert baked_future != train_labels[:10]
    assert baked_combined == train_labels + ["regime_2"] * 10


def test_appended_future_does_not_change_prefix_labels():
    prefix = pd.DataFrame({"y": np.ones(30)})
    extended = pd.DataFrame({"y": np.concatenate([np.ones(30), np.ones(30) + 100.0])})

    prefix_labels = _bake(prefix)["regime_y"].tolist()
    extended_labels = _bake(extended)["regime_y"].tolist()
    assert len(prefix) == 30
    assert len(extended) == 60
    assert extended_labels[:30] == prefix_labels
    assert any(label != prefix_labels[-1] for label in extended_labels[30:])


def test_bake_past_training_repeats_last_label():
    """Bake must not refit ruptures on rows that arrived after prep."""
    pytest.importorskip("ruptures")
    from py_recipes import recipe

    train = pd.DataFrame({"y": np.ones(30)})
    later = pd.DataFrame({"y": np.concatenate([np.ones(30), np.ones(30) + 100.0])})
    prepared = (
        recipe()
        .step_detect_regime_causal(columns=["y"], n_bkps=1, min_size=5, model="l2")
        .prep(train)
    )
    train_labels = prepared.bake(train)["regime_y"].tolist()
    later_labels = prepared.bake(later)["regime_y"].tolist()

    assert later_labels[:30] == train_labels
    assert later_labels[30:] == [train_labels[-1]] * 30
    # A fresh prep on the longer frame does see the jump (the lookahead the
    # stored labels are not allowed to take).
    refit_tail = _bake(later)["regime_y"].iloc[30:].tolist()
    assert any(label != train_labels[-1] for label in refit_tail)


def test_date_column_does_not_change_labels():
    """date_column is accepted for parity; labels still follow frame order."""
    y = np.concatenate([np.ones(20), np.ones(20) + 100.0])
    reverse_dates = pd.date_range("2020-01-01", periods=40, freq="D")[::-1]
    dated = pd.DataFrame({"date": reverse_dates, "y": y})
    plain = pd.DataFrame({"y": y})

    baked_dated = _bake(dated, date_column="date")
    plain_labels = _bake(plain)["regime_y"].tolist()
    assert baked_dated["date"].tolist() == reverse_dates.tolist()
    assert baked_dated["regime_y"].tolist() == plain_labels


def test_flat_series_with_n_bkps_stays_one_regime():
    """Binseg still emits n_bkps splits on a flat window; zero-gain splits are dropped."""
    frame = pd.DataFrame({"y": np.ones(40)})
    labels = _bake(frame)["regime_y"]
    assert (labels == "regime_1").all()


def test_bake_before_prep_raises():
    step = StepDetectRegimeCausal(columns=["y"])
    with pytest.raises(ValueError, match="prepped"):
        step.bake(pd.DataFrame({"y": np.ones(8)}))


def test_non_numeric_column_falls_back_to_regime_1():
    frame = pd.DataFrame({"y": ["a"] * 16})
    with pytest.warns(UserWarning, match="Regime detection failed"):
        baked = _bake(frame)
    assert baked["regime_y"].tolist() == ["regime_1"] * 16


def test_custom_prefix():
    frame = pd.DataFrame({"y": np.concatenate([np.ones(16), np.ones(16) + 50.0])})
    baked = _bake(frame, prefix="rg_")
    assert "rg_y" in baked.columns
    assert "regime_y" not in baked.columns


def test_prep_raises_when_ruptures_missing(monkeypatch):
    monkeypatch.setattr(regime_causal_mod, "rpt", None)
    step = StepDetectRegimeCausal(columns=["y"], n_bkps=1, min_size=5)
    with pytest.raises(ImportError, match="ruptures"):
        step.prep(pd.DataFrame({"y": np.ones(12)}))
