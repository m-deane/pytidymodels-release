"""Regression tests for the StepCleanAnomalies anti-leakage rewrite (#6, 2026-06-23).

Before the fix, ``bake()`` re-ran ``tk.anomalize`` on whatever batch it was
handed, so a row's cleaned value depended on the OTHER rows in that batch and on
thresholds re-derived from (possibly test) data — train/test leakage, and not
point-in-time safe. The fix freezes the anomaly model on the training frame in
``prep()`` and only applies fixed bounds in ``bake()``.

The key property below — *baking the same focal rows in two different-context
batches yields identical focal output* — held FALSE under the old per-batch
implementation and holds TRUE now.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.recipe import Recipe


def _train(n=80, seed=0):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.RandomState(seed)
    val = 100.0 + 5.0 * np.sin(np.arange(n) * 2 * np.pi / 7) + rng.normal(0, 1.0, n)
    df = pd.DataFrame({"date": dates, "value": val, "y": np.arange(n)})
    df.attrs["_recipe_outcome"] = "y"
    return df, dates


def _prepped():
    train, dates = _train()
    rec = Recipe("y ~ value").step_clean_anomalies(date_column="date", value_columns=["value"])
    return rec.prep(train), dates


class TestCleanAnomaliesFrozenModel:
    def test_bake_is_batch_independent(self):
        """A focal row's cleaned value must not depend on other rows in the batch."""
        prepped, dates = _prepped()
        future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=40, freq="D")
        focal_val = 100.0

        batch_a = pd.DataFrame(
            {
                "date": future,
                "value": [focal_val] + list(100.0 + np.zeros(39)),
                "y": np.arange(40),
            }
        )
        batch_b = batch_a.copy()
        # A wildly different *other* row would shift any per-batch decomposition
        batch_b.loc[20, "value"] = 99999.0

        out_a = prepped.bake(batch_a)
        out_b = prepped.bake(batch_b)

        assert out_a["value"].iloc[0] == out_b["value"].iloc[0]

    def test_in_sample_still_reduces_spike(self):
        """Parity with prior behaviour: a training spike is winsorized down."""
        train, dates = _train()
        train.loc[40, "value"] = 5000.0  # inject a clear anomaly
        rec = Recipe("y ~ value").step_clean_anomalies(date_column="date", value_columns=["value"])
        prepped = rec.prep(train)
        out = prepped.bake(train)
        assert out["value"].max() < 5000.0
        assert out.shape[0] == train.shape[0]

    def test_out_of_sample_spike_is_cleaned(self):
        """The frozen model still flags/winsorizes an OOS spike."""
        prepped, dates = _prepped()
        future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=10, freq="D")
        vals = np.full(10, 100.0)
        vals[5] = 5000.0
        batch = pd.DataFrame({"date": future, "value": vals, "y": np.arange(10)})
        out = prepped.bake(batch)
        assert out["value"].iloc[5] < 5000.0  # spike pulled back to the frozen band

    def test_normal_oos_values_pass_through(self):
        """OOS values that follow the learned seasonal pattern are left in place."""
        n = 80
        prepped, dates = _prepped()
        future_idx = np.arange(n, n + 5)
        future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=5, freq="D")
        # noiseless continuation of the training seasonal signal -> in-band
        in_band = 100.0 + 5.0 * np.sin(future_idx * 2 * np.pi / 7)
        batch = pd.DataFrame({"date": future, "value": in_band, "y": np.arange(5)})
        out = prepped.bake(batch)
        # in-band values are not winsorized to a far-off bound
        assert np.allclose(out["value"].to_numpy(), in_band, atol=2.0)

    def _clean_step(self, prepped):
        steps = getattr(prepped, "steps", [])
        return next(s for s in steps if hasattr(s, "_frozen_models"))

    def test_frozen_model_stored_in_prep(self):
        """prep() must learn and store a per-column model (not defer to bake)."""
        prepped, _ = _prepped()
        step = self._clean_step(prepped)
        assert "value" in step._frozen_models
        assert "bounds_by_ordinal" in step._frozen_models["value"]
        assert len(step._frozen_models["value"]["bounds_by_ordinal"]) > 0
