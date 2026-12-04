"""Regression tests for R-02: train-requiring metrics (mase/rmsse) in metric_set.

Before the fix, a metric_set containing mase/rmsse crashed in every evaluate
path because:
  * mase()/rmsse() raise ValueError when ``train`` is None, and
  * metric_set re-raises ValueError immediately,
so callers (tune/workflowsets/dashboard) received a silent empty metrics frame
or a hard crash.

The fix tags train-requiring metrics and lets metric_set:
  * thread the fold's training-outcome series via each metric's own param name
    when a ``train`` series is supplied, and
  * SKIP the metric with a RuntimeWarning (never crash the whole set) when no
    ``train`` series is available.
"""

import warnings

import numpy as np
import pandas as pd

from py_yardstick.metrics import metric_set, rmse, mae, mase, rmsse


def _data():
    train = pd.Series([10, 12, 11, 13, 12, 14, 13, 15, 14, 16], dtype=float)
    truth = pd.Series([15.0, 16.0, 17.0])
    estimate = pd.Series([15.5, 15.8, 16.9])
    return train, truth, estimate


class TestMetricSetTagging:
    def test_mase_and_rmsse_are_tagged(self):
        assert getattr(mase, "requires_train", False) is True
        assert getattr(rmsse, "requires_train", False) is True
        # plain metrics are not tagged
        assert getattr(rmse, "requires_train", False) is False
        assert getattr(mae, "requires_train", False) is False

    def test_metric_set_exposes_requires_train(self):
        assert metric_set(rmse, mae).requires_train is False
        assert metric_set(rmse, mae, mase).requires_train is True


class TestMetricSetWithTrain:
    def test_train_threaded_to_mase_and_rmsse(self):
        train, truth, estimate = _data()
        ms = metric_set(rmse, mae, mase, rmsse)
        out = ms(truth, estimate, train=train, m=1)

        assert not out.empty
        names = set(out["metric"].values)
        # All four metrics present and non-NaN
        assert {"rmse", "mae", "mase", "rmsse"} <= names
        assert out["value"].notna().all()

    def test_train_passed_to_plain_set_does_not_raise(self):
        # Passing train to a set with no train-requiring metric must not TypeError
        train, truth, estimate = _data()
        ms = metric_set(rmse, mae)
        out = ms(truth, estimate, train=train)
        assert set(out["metric"].values) == {"rmse", "mae"}


class TestMetricSetWithoutTrain:
    def test_mase_skipped_with_warning_not_crash(self):
        """The key R-02 regression: no train -> skip+warn, never empty/crash."""
        _, truth, estimate = _data()
        ms = metric_set(rmse, mae, mase, rmsse)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = ms(truth, estimate)
            messages = [str(w.message) for w in caught]

        # rmse/mae still computed, mase/rmsse skipped — frame NOT empty
        assert not out.empty
        names = set(out["metric"].values)
        assert {"rmse", "mae"} <= names
        assert "mase" not in names
        assert "rmsse" not in names

        # Clear warnings emitted for the skipped metrics
        assert any("mase" in m for m in messages)
        assert any("rmsse" in m for m in messages)

    def test_calling_mase_directly_still_raises(self):
        # The standalone contract is unchanged: direct call without train errors.
        _, truth, estimate = _data()
        try:
            mase(truth, estimate)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("mase() should raise ValueError without train")


class TestTrainNaNHandling:
    def test_nan_in_train_series_dropped(self):
        # Fold training outcomes can carry NaN (lag/diff warm-up); must not
        # poison the naive scaling factor.
        train = pd.Series([np.nan, np.nan, 10, 12, 11, 13, 12, 14], dtype=float)
        truth = pd.Series([15.0, 16.0, 17.0])
        estimate = pd.Series([15.5, 15.8, 16.9])
        out = metric_set(mase)(truth, estimate, train=train)
        assert not out.empty
        assert out["metric"].iloc[0] == "mase"
        assert np.isfinite(out["value"].iloc[0])
