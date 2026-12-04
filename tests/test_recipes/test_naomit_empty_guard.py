"""
Tests for the step_naomit empty-bake guard (G2).

When step_naomit removes every row (or drops below min_rows), the baked frame is silently
empty/degenerate — a common time-series CV corruption where lag/rolling warm-up consumes a small
assessment fold. The guard must surface this via a UserWarning (or ValueError with
error_on_empty=True) instead of failing silently.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.naomit import StepNaOmit


class TestNaOmitEmptyGuardUnit:
    def test_empty_bake_warns(self):
        df = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
        prepped = StepNaOmit().prep(df)
        with pytest.warns(UserWarning, match="removed all 3 rows"):
            out = prepped.bake(df)
        assert len(out) == 0

    def test_empty_bake_message_explains_warmup(self):
        df = pd.DataFrame({"x": [np.nan, np.nan]})
        prepped = StepNaOmit().prep(df)
        with pytest.warns(UserWarning, match="EMPTY"):
            prepped.bake(df)

    def test_error_on_empty_raises(self):
        df = pd.DataFrame({"x": [np.nan, np.nan]})
        prepped = StepNaOmit(error_on_empty=True).prep(df)
        with pytest.raises(ValueError, match="EMPTY"):
            prepped.bake(df)

    def test_min_rows_warns_when_below(self):
        # 5 rows, 3 NaN -> 2 survive, below min_rows=5
        df = pd.DataFrame({"x": [1.0, np.nan, np.nan, np.nan, 2.0]})
        prepped = StepNaOmit(min_rows=5).prep(df)
        with pytest.warns(UserWarning, match="min_rows=5"):
            out = prepped.bake(df)
        assert len(out) == 2

    def test_min_rows_no_warning_when_above(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0]})
        prepped = StepNaOmit(min_rows=3).prep(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning becomes an error
            out = prepped.bake(df)
        assert len(out) == 5

    def test_no_warning_on_normal_removal(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, 5.0]})
        prepped = StepNaOmit().prep(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = prepped.bake(df)
        assert len(out) == 4

    def test_already_empty_input_no_warning(self):
        df = pd.DataFrame({"x": pd.Series([], dtype=float)})
        prepped = StepNaOmit().prep(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = prepped.bake(df)
        assert len(out) == 0

    def test_inf_rows_counted_toward_empty(self):
        df = pd.DataFrame({"x": [np.inf, -np.inf]})
        prepped = StepNaOmit().prep(df)
        with pytest.warns(UserWarning, match="removed all 2 rows"):
            out = prepped.bake(df)
        assert len(out) == 0


class TestNaOmitRecipeWrapper:
    # Note: Recipe.prep() bakes each step internally to produce juiced training data,
    # so the guard fires at prep() time — even earlier than an explicit bake(). The
    # context managers below wrap prep() for that reason.
    def test_wrapper_threads_error_on_empty(self):
        df = pd.DataFrame({"x": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="EMPTY"):
            recipe().step_naomit(error_on_empty=True).prep(df)

    def test_wrapper_threads_min_rows(self):
        df = pd.DataFrame({"x": [1.0, np.nan, np.nan, np.nan]})
        with pytest.warns(UserWarning, match="min_rows=3"):
            recipe().step_naomit(min_rows=3).prep(df)

    def test_wrapper_default_is_backward_compatible(self):
        # Default (no guard params): normal removal must not warn.
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        prepped = recipe().step_naomit().prep(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = prepped.bake(df)
        assert len(out) == 2


class TestNaOmitLagWarmupScenario:
    def test_lag_warmup_empties_small_fold_warns(self):
        # G2: lag warm-up consumes a short slice -> empty bake -> warn (not silent).
        df = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
        rec = recipe().step_lag(["y"], lags=[1, 2, 3]).step_naomit()
        with pytest.warns(UserWarning, match="EMPTY|removed all"):
            prepped = rec.prep(df)
            out = prepped.bake(df)
        assert len(out) == 0

    def test_lag_warmup_full_panel_no_warning(self):
        # Enough rows that warm-up leaves a usable frame -> no warning.
        df = pd.DataFrame({"y": np.arange(40, dtype=float)})
        prepped = recipe().step_lag(["y"], lags=[1, 7]).step_naomit().prep(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = prepped.bake(df)
        assert len(out) > 0
