"""Discriminating guards for the time-series CV wiring (review 2026-06-23).

The cv-options consolidation added time_series_cv-style windowing to every
CV-bearing selection step via the shared ``resolve_cv_splitter``. The original
test batch verified the *params flow* (dataclass fields are set) and that the
steps *run end-to-end*, but those run-tests were non-discriminating: the dominant
signal ``x1`` survives selection with OR without windowing, so a step that
silently dropped its ``cv_*`` fields on the floor would still pass. These tests
close that gap with assertions that FAIL if the wiring regresses:

  1. The step actually forwards its ``cv_*`` fields into ``resolve_cv_splitter``
     during ``prep()`` (spied), not just stores them.
  2. ``BlockedTimeSeriesSplit`` honours ``gap`` in the EMITTED indices (the
     purge/embargo), not merely as a constructor attribute.
  3. ``resolve_cv_splitter`` maps its ``gap`` argument to the windowed splitter's
     ``lag`` so the embargo survives the resolver the steps actually call.
  4. The splitter constructors validate their bounds.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.recipe import recipe
from py_recipes.utils.cv_utils import (
    BlockedTimeSeriesSplit,
    WindowedTimeSeriesSplit,
    resolve_cv_splitter,
)


@pytest.fixture
def ts_df():
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.standard_normal(n).cumsum()
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 2.0 * x1 + 0.3 * x2 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


class TestStepForwardsCvParamsToResolver:
    """The STEP must thread its cv_* fields into resolve_cv_splitter during
    prep() — proven by spying on the resolver, not by observing selection output
    (which is non-discriminating because x1 dominates either way)."""

    def _spy(self, monkeypatch):
        import py_recipes.steps.filter_supervised as fs_mod

        real = fs_mod.resolve_cv_splitter
        calls = []

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(fs_mod, "resolve_cv_splitter", spy)
        return calls

    def test_permutation_forwards_window_params(self, ts_df, monkeypatch):
        from sklearn.ensemble import RandomForestRegressor

        calls = self._spy(monkeypatch)
        rf = RandomForestRegressor(n_estimators=10, random_state=0)
        rec = recipe(ts_df, "y ~ .").step_select_permutation(
            outcome="y",
            model=rf,
            top_n=2,
            cv_initial=50,
            cv_assess=10,
            cv_skip=5,
            cv_window="rolling",
        )
        rec.prep(ts_df)

        assert calls, "step prep() never called resolve_cv_splitter"
        kw = calls[-1]
        assert kw.get("initial") == 50
        assert kw.get("assess") == 10
        assert kw.get("skip") == 5
        # cv_window='rolling' must map to cumulative=False.
        assert kw.get("cumulative") is False

    def test_shap_forwards_window_params(self, ts_df, monkeypatch):
        pytest.importorskip("shap")
        from sklearn.ensemble import RandomForestRegressor

        calls = self._spy(monkeypatch)
        rf = RandomForestRegressor(n_estimators=10, random_state=0)
        rec = recipe(ts_df, "y ~ .").step_select_shap(
            outcome="y",
            model=rf,
            top_n=2,
            cv_initial=40,
            cv_assess=10,
            cv_slice_limit=3,
            cv_window="expanding",
        )
        rec.prep(ts_df)

        assert calls, "step prep() never called resolve_cv_splitter"
        kw = calls[-1]
        assert kw.get("initial") == 40
        assert kw.get("assess") == 10
        assert kw.get("slice_limit") == 3
        # cv_window='expanding' (default) => cumulative=True.
        assert kw.get("cumulative") is True


class TestBlockedGapEmbargoAtSplitLevel:
    """gap must be honoured in the emitted indices — a purging mechanism, not a
    cosmetic attribute. A regression dropping ``+ self.gap`` from test_start would
    pass an attribute check but fail here."""

    def test_blocked_split_leaves_exact_embargo(self):
        X = np.arange(60).reshape(60, 1)
        gap = 5
        cv = BlockedTimeSeriesSplit(n_splits=3, gap=gap)
        folds = list(cv.split(X))
        assert folds, "blocked split yielded no folds"
        for train_idx, test_idx in folds:
            assert len(train_idx) and len(test_idx)
            # Causal: every train row precedes every test row.
            assert train_idx.max() < test_idx.min()
            # The embargo between train-end and test-start is exactly `gap`.
            assert test_idx.min() - train_idx.max() - 1 == gap

    def test_blocked_zero_gap_is_contiguous(self):
        X = np.arange(60).reshape(60, 1)
        cv = BlockedTimeSeriesSplit(n_splits=3, gap=0)
        for train_idx, test_idx in cv.split(X):
            assert test_idx.min() - train_idx.max() - 1 == 0


class TestResolverGapToLagMapping:
    """resolve_cv_splitter(gap=g) on a windowed temporal path must produce a
    WindowedTimeSeriesSplit whose split() leaves a g-row embargo — the embargo
    must survive the resolver the steps actually call, not only direct
    construction."""

    def test_resolver_threads_gap_into_windowed_lag(self):
        cv = resolve_cv_splitter(
            cv_type="timeseries",
            initial=40,
            assess=10,
            gap=5,
        )
        assert isinstance(cv, WindowedTimeSeriesSplit)
        assert cv.lag == 5
        X = np.arange(100).reshape(100, 1)
        train_idx, test_idx = next(iter(cv.split(X)))
        assert train_idx.max() < test_idx.min()
        assert test_idx.min() - train_idx.max() - 1 == 5


class TestSplitterConstructorValidation:
    """The defensive bound checks must actually raise."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_splits": 0},
            {"gap": -1},
        ],
    )
    def test_blocked_rejects_bad_bounds(self, kwargs):
        with pytest.raises(ValueError):
            BlockedTimeSeriesSplit(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_splits": 0},
            {"skip": -1},
            {"lag": -1},
            {"slice_limit": 0},
        ],
    )
    def test_windowed_rejects_bad_bounds(self, kwargs):
        with pytest.raises(ValueError):
            WindowedTimeSeriesSplit(**kwargs)

    def test_resolver_rejects_unknown_cv_type(self):
        with pytest.raises(ValueError, match="unknown cv_type"):
            resolve_cv_splitter(cv_type="totally_made_up")
