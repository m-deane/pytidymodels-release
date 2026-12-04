"""Regression tests: history-aware baking must not neuter apply_at_inference.

Bug: ``bake_with_history()`` (py_workflows/history_bake.py) prepends training
history via ``pd.concat([train, test], ...)`` before delegating to the
recipe's ``bake()``. A column present in ``train`` but genuinely absent from
``test`` (e.g. an unknown future covariate) used to be silently resurrected
by pandas' outer-join column union -- NaN-filled for the test rows but very
much "present" as a column. Each history-aware step's own
``missing = [c for c in self.columns if c not in data.columns]`` check
(F-021 / apply_at_inference sec 4.4) therefore never fired for EITHER value
of ``apply_at_inference``: the strict default never raised, and the graceful
``apply_at_inference=False`` path never took its NaN-fill branch either.

What actually happened instead: ordinary shift()/rolling() propagated real
values from the tail of the training window into the first 1-2 OOS rows per
group, then NaN afterward -- and those NaN-derived predictor rows were then
silently dropped by hardhat's forge(), producing a truncated
prediction/forecast DataFrame with no exception and no explanation.

The fix drops any column that's present in the training-history slice but
absent from the new/OOS slice from the history slice too, before the concat,
so it stays genuinely absent from the combined frame -- restoring both the
strict ValueError and the graceful uniform NaN-fill contracts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import Workflow
from py_workflows.history_bake import bake_with_history


def _panel_with_unknown_future_covariate(n=20, seed=0):
    rng = np.random.RandomState(seed)
    frames = []
    for store in ("A", "B"):
        frames.append(
            pd.DataFrame(
                {
                    "store_id": store,
                    "date": pd.date_range("2024-01-01", periods=n, freq="D"),
                    "sales": np.linspace(100, 130, n) + rng.normal(0, 1, n),
                    # A covariate that is genuinely unknown for future dates --
                    # entirely absent from prediction-time new_data.
                    "promo_flag": rng.randint(0, 2, n).astype(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestBakeWithHistoryMissingCovariate:
    """Unit-level coverage directly on ``bake_with_history()``."""

    def test_apply_at_inference_true_raises_not_silently_truncates(self):
        train = _panel_with_unknown_future_covariate()
        rec = Recipe(formula="sales ~ .").step_lag(["promo_flag"], lags=[1], group_by="store_id")
        prepared = rec.prep(train)

        new_data = pd.DataFrame(
            {
                "store_id": ["A"] * 5 + ["B"] * 5,
                "date": list(pd.date_range("2024-01-21", periods=5, freq="D")) * 2,
            }
        )

        with pytest.raises(ValueError, match="not found in data at bake time"):
            bake_with_history(prepared, new_data, train)

    def test_apply_at_inference_false_uniform_nan_no_history_leakage(self):
        train = _panel_with_unknown_future_covariate()
        rec = (
            Recipe(formula="sales ~ .")
            .step_lag(["promo_flag"], lags=[1], group_by="store_id", apply_at_inference=False)
            .step_rolling(
                ["promo_flag"],
                window=3,
                stats=["mean"],
                group_by="store_id",
                apply_at_inference=False,
            )
        )
        prepared = rec.prep(train)

        new_data = pd.DataFrame(
            {
                "store_id": ["A"] * 5 + ["B"] * 5,
                "date": list(pd.date_range("2024-01-21", periods=5, freq="D")) * 2,
            }
        )

        baked = bake_with_history(prepared, new_data, train)

        # Full OOS row count preserved -- graceful degradation, not truncation.
        assert len(baked) == len(new_data)
        # Every row must be NaN -- no leaked historical values on the leading
        # row(s) of each group (the pre-fix bug: row 0 of each group got a
        # real training-tail value while the rest were NaN).
        assert baked["promo_flag_lag_1"].isna().all()
        assert baked["promo_flag_rolling_3_mean"].isna().all()

    def test_history_still_prepended_for_genuinely_present_covariate(self):
        """Non-regression: a column present in BOTH train and test must still
        get real history-derived values on the leading OOS rows (the feature
        bake_with_history exists for) -- the fix must only withhold history
        for columns truly absent from the OOS frame."""
        train = pd.DataFrame({"y": list(range(15)), "x": list(range(15))})
        test = pd.DataFrame({"y": [15, 16, 17], "x": [15, 16, 17]})
        rec = Recipe(formula="y ~ x").step_rolling(["x"], window=[3], stats=["mean"])
        prepared = rec.prep(train)

        baked = bake_with_history(prepared, test, train)

        assert len(baked) == len(test)
        roll_col = [c for c in baked.columns if "rolling" in c][0]
        assert baked[roll_col].notna().all()


class TestWorkflowFitPredictMissingCovariate:
    """End-to-end: WorkflowFit.predict() must surface the same contract."""

    def test_predict_raises_for_genuinely_missing_covariate(self):
        train = _panel_with_unknown_future_covariate()
        rec = (
            Recipe(formula="sales ~ .")
            .step_lag(["promo_flag"], lags=[1], group_by="store_id")
            .step_rolling(["promo_flag"], window=3, stats=["mean"], group_by="store_id")
            .step_rm(["promo_flag", "date", "store_id"])
        )
        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        with pytest.warns(UserWarning):
            fit = wf.fit(train)

        new_data = pd.DataFrame(
            {
                "store_id": ["A"] * 5 + ["B"] * 5,
                "date": list(pd.date_range("2024-01-21", periods=5, freq="D")) * 2,
            }
        )

        with pytest.raises(ValueError, match="not found in data at bake time"):
            fit.predict(new_data)
