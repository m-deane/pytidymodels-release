"""Recursive roll-forward scoring (W2-B).

A lagged-outcome fit is scored one stored ``predict`` per horizon step.
Outcome lags are filled from history, then from earlier predictions. They
are not decision variables, and the stored fit is never refit.
"""

import numpy as np
import pandas as pd
import pytest

import py_optimize
from py_optimize import optimize_path
from py_optimize.roll_forward import make_roll_forward_score_fn


class PreparedStepLag:
    """Stand-in for a prepared lag step that targets the outcome."""

    def __init__(self, columns):
        self.columns = list(columns)


class _Preprocessor:
    def __init__(self, columns):
        self.prepared_steps = [PreparedStepLag(columns)]


class _StoredModel:
    """Object stored on ``fit.fit``. Roll-forward must not call or replace it."""

    def __init__(self):
        self.fit_calls = 0
        self.last_fit_calls = 0

    def fit(self, *args, **kwargs):
        self.fit_calls += 1

    def last_fit(self, *args, **kwargs):
        self.last_fit_calls += 1


class LaggedPromoFit:
    """Mock recipe fit: ``pred = promo + 0.5 * sales_lag1 + 0.1 * sales_lag2``."""

    def __init__(self):
        self.formula = "sales ~ promo + sales_lag1"
        self.pre = _Preprocessor(["sales"])
        self.fit = _StoredModel()
        self.predict_calls = 0
        self.last_fit_calls = 0
        self.refit_calls = 0
        self.update_calls = 0
        self.frames = []

    def predict(self, frame):
        self.predict_calls += 1
        self.frames.append(frame.copy())
        row = frame.iloc[0]
        value = (
            float(row["promo"]) + 0.5 * float(row["sales_lag1"]) + 0.1 * float(row["sales_lag2"])
        )
        return pd.DataFrame({".pred": [value]})

    def last_fit(self, *args, **kwargs):
        self.last_fit_calls += 1

    def refit(self, *args, **kwargs):
        self.refit_calls += 1

    def update(self, *args, **kwargs):
        self.update_calls += 1


def _new_data(horizon, lag1=10.0, lag2=4.0):
    """Horizon template. Only step 0 carries lag history; later lags are decoys."""
    return pd.DataFrame(
        {
            "promo": [0.0] * horizon,
            "sales_lag1": [lag1] + [0.0] * (horizon - 1),
            "sales_lag2": [lag2] + [0.0] * (horizon - 1),
            "sales": [float("nan")] * horizon,
        }
    )


def _assert_predict_rows(frames, expected):
    assert len(frames) == len(expected)
    for frame, (promo, lag1, lag2) in zip(frames, expected):
        assert len(frame) == 1
        assert float(frame["promo"].iloc[0]) == pytest.approx(promo)
        assert float(frame["sales_lag1"].iloc[0]) == pytest.approx(lag1)
        assert float(frame["sales_lag2"].iloc[0]) == pytest.approx(lag2)


def test_promo_path_changes_rolled_forward_total():
    """Two promo paths with the same lag history roll forward to different sums.

    History is ``sales_lag1=10``, ``sales_lag2=4``. After each prediction,
    lag 2 takes the previous lag 1 and lag 1 takes that prediction.
    ``promo = [1, 1, 1]`` is 6.4 + 5.2 + 4.24. ``promo = [3, 3, 3]`` is
    8.4 + 8.2 + 7.94.
    """
    assert "make_roll_forward_score_fn" not in py_optimize.__all__
    fit = LaggedPromoFit()
    score_fn = make_roll_forward_score_fn(
        fit,
        _new_data(3),
        reduce="sum",
        decision_names=["promo"],
    )
    low_score, low_reported = score_fn(pd.DataFrame({"promo": [1.0, 1.0, 1.0]}))
    _assert_predict_rows(
        fit.frames,
        [
            (1.0, 10.0, 4.0),
            (1.0, 6.4, 10.0),
            (1.0, 5.2, 6.4),
        ],
    )
    high_score, high_reported = score_fn(pd.DataFrame({"promo": [3.0, 3.0, 3.0]}))
    assert low_score == pytest.approx(15.84)
    assert low_reported == pytest.approx(15.84)
    assert high_score == pytest.approx(24.54)
    assert high_reported == pytest.approx(24.54)
    assert low_score != pytest.approx(high_score)


def test_optimize_path_roll_forward_minimize_picks_low_promo():
    """roll_forward=True must wrap the reduced total the same way as predict."""
    fit = LaggedPromoFit()
    result = optimize_path(
        fit,
        _new_data(3),
        decision_vars={"promo": (1.0, 3.0)},
        objective="minimize",
        reduce="sum",
        roll_forward=True,
        seed=0,
        n_starts=4,
        max_evals=80,
    )
    promos = np.asarray(result.best_path["promo"], dtype=float)
    assert promos == pytest.approx([1.0, 1.0, 1.0], abs=1e-2)
    assert result.predicted == pytest.approx(15.84, abs=1e-2)


def test_outcome_lag_as_lever_still_raises():
    """``sales_lag1`` stays forbidden, with the existing outcome-lag message."""
    fit = LaggedPromoFit()
    with pytest.raises(
        ValueError,
        match="'sales_lag1' is derived from the outcome and cannot be a decision variable",
    ):
        make_roll_forward_score_fn(
            fit,
            _new_data(2),
            decision_names=["sales_lag1"],
        )


def test_roll_forward_predict_call_budget():
    """One stored predict per step per candidate, and no hidden baseline path.

    The documented caller allowance for also scoring the baseline path is
    ``+ H`` calls. This helper does not spend that allowance itself.
    """
    horizon = 4
    n_evals = 3
    fit = LaggedPromoFit()
    score_fn = make_roll_forward_score_fn(
        fit,
        _new_data(horizon),
        reduce="sum",
        decision_names=["promo"],
    )
    assert fit.predict_calls == 0
    for index in range(n_evals):
        path = pd.DataFrame({"promo": [float(index + 1)] * horizon})
        score_fn(path)
    assert fit.predict_calls == n_evals * horizon
    assert fit.predict_calls <= n_evals * horizon + horizon
    assert all(len(frame) == 1 for frame in fit.frames)


def test_roll_forward_does_not_refit():
    """Scoring calls ``predict`` only and leaves the stored fit object in place."""
    fit = LaggedPromoFit()
    stored = fit.fit
    score_fn = make_roll_forward_score_fn(
        fit,
        _new_data(3),
        decision_names=["promo"],
    )
    assert fit.fit is stored
    score, reported = score_fn(pd.DataFrame({"promo": [1.0, 1.0, 1.0]}))
    assert fit.fit is stored
    assert stored.fit_calls == 0
    assert stored.last_fit_calls == 0
    assert fit.last_fit_calls == 0
    assert fit.refit_calls == 0
    assert fit.update_calls == 0
    assert fit.predict_calls == 3
    assert score == pytest.approx(reported)
    assert score == pytest.approx(15.84)


def test_optimize_path_roll_forward_minimize_lowers_promo():
    """``roll_forward=True`` still applies ``objective="minimize"``.

    The stored prediction rises with promo. The lower bound is 0. Treating
    the rolled-forward sum as higher-is-better selects 3.
    """
    fit = LaggedPromoFit()
    stored = fit.fit
    result = optimize_path(
        fit,
        _new_data(2),
        decision_vars={"promo": (0.0, 3.0)},
        objective="minimize",
        roll_forward=True,
        reduce="sum",
        seed=0,
        n_starts=3,
        max_evals=24,
    )
    assert result.best_path is not None
    assert result.best_path["promo"].tolist() == pytest.approx([0.0, 0.0], abs=1e-2)
    assert fit.fit is stored
    assert fit.refit_calls == 0
    assert stored.fit_calls == 0


def test_broken_transitive_import_is_not_masked_as_not_available(monkeypatch):
    import importlib

    import py_optimize.optimize as opt

    real = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "py_optimize.roll_forward":
            raise ImportError("numpy broke")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(opt.importlib, "import_module", broken)
    assert opt._load_optional_helper("py_optimize.no_such_module_xyz", "f") is None
    with pytest.raises(ImportError, match="numpy broke"):
        opt._load_optional_helper("py_optimize.roll_forward", "make_roll_forward_score_fn")
