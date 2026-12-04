"""Policy regression tests for the leak-safe default-selector policy on the
NON-impute recipe steps (finding §6.1, ultra review 2026-06-12).

~11 feature-engineering steps still defaulted their ``columns`` to ALL numeric
columns INCLUDING the outcome, leaking the target in the primary
``Workflow.fit()`` path (value transforms that rewrite the target, decompositions
that turn the target into predictor modes, or selection filters that could drop
the target). Each now routes its omitted-``columns`` default through
``py_recipes.selectors.resolve_step_columns`` (numeric predictors, outcome
excluded, with the univariate ``all_numeric()`` fallback) — exactly like the
already-fixed impute family and the compliant Group A steps (lag/rolling/
normalize).

Companion to ``test_impute_outcome_default_r2.py``.

Steps covered here (all defaulting ``columns=None``):
  * timeseries_transformations: StepCleanAnomalies, StepStationary,
    StepDeseasonalize, StepDetrend
  * vmd: StepVMD
  * feature_engine_steps: StepWinsorizer, StepOutlierTrimmer, StepSelectPsi
  * breakpoint_dummies: StepBreakpointDummies
  * practical_selection: StepSelectVarianceThreshold, StepSelectStationary,
    StepSelectSeasonal
  * filters: StepFilterMissing
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selectors import all_numeric, all_numeric_predictors, resolve_step_columns

OUTCOME = "outcome"


@pytest.fixture
def mv_df():
    """Multivariate frame: a clear ``outcome`` + numeric predictors + a date.

    ~60 rows so the time-series steps (which need >= 20 obs and >= 2 full
    seasonal periods) have enough data.
    """
    n = 60
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    t = np.arange(n)
    season = np.sin(2 * np.pi * t / 7.0)
    return pd.DataFrame(
        {
            "date": dates,
            # outcome: trend + season + noise (anything but flat so TS steps run)
            OUTCOME: 100 + 0.5 * t + 5 * season + rng.normal(0, 1, n),
            "x1": 10 + 0.2 * t + rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n) + season,
            "x3": rng.normal(5, 2, n),
        }
    )


def _resolved_columns(prepared):
    """Best-effort extraction of the columns a prepared step actually touched."""
    for attr in ("_selected_columns", "_resolved_columns"):
        cols = getattr(prepared, attr, None)
        if cols:
            return list(cols)
    return None


# --------------------------------------------------------------------------- #
# Value-transforming feature steps: the outcome must NOT be transformed.
# --------------------------------------------------------------------------- #


class TestValueTransformsExcludeOutcome:
    """Steps that rewrite column values must leave the outcome untouched."""

    def test_clean_anomalies_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_clean_anomalies(date_column="date")
        prepared = rec.prep(mv_df)
        step = prepared.steps[-1]
        cols = _resolved_columns(step)
        assert cols is not None
        assert OUTCOME not in cols, "clean_anomalies cleaned the outcome by default"
        assert any(c in cols for c in ("x1", "x2", "x3"))

    def test_stationary_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_stationary(max_diff=1)
        baked = rec.prep(mv_df).bake(mv_df)
        # Differencing the outcome would replace its values with diffs; verify
        # the observed outcome values are byte-for-byte preserved.
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])

    def test_stationary_explicit_predictors_excludes_outcome(self, mv_df):
        """The dashboard sends all_numeric_predictors() explicitly. That must
        still leave a multivariate outcome untouched."""
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_stationary(
            all_numeric_predictors(), max_diff=1
        )
        baked = rec.prep(mv_df).bake(mv_df)
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])
        assert "x1_diff" in baked.columns

    def test_deseasonalize_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_deseasonalize(period=7)
        baked = rec.prep(mv_df).bake(mv_df)
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])

    def test_detrend_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_detrend()
        baked = rec.prep(mv_df).bake(mv_df)
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])

    def test_winsorizer_excludes_outcome(self, mv_df):
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_winsorizer()
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols is not None
        assert OUTCOME not in cols, "winsorizer capped the outcome by default"
        baked = prepared.bake(mv_df)
        # Capping replaces extreme values; the observed outcome must be intact.
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])

    def test_outlier_trimmer_excludes_outcome(self, mv_df):
        """OutlierTrimmer DROPS ROWS by value -> trimming on the outcome would
        introduce evaluation selection bias. Must default to predictors only."""
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_outlier_trimmer()
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols is not None
        assert OUTCOME not in cols, "outlier_trimmer trimmed rows by the outcome"

    def test_vmd_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_vmd(K=2)
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols is not None
        assert OUTCOME not in cols, "VMD decomposed the outcome into predictor modes"
        baked = prepared.bake(mv_df)
        # The decomposition emits new mode columns; none may be derived from the
        # outcome, and the outcome itself stays unchanged.
        assert not any(c.startswith(f"{OUTCOME}_vmd") for c in baked.columns)
        pd.testing.assert_series_equal(baked[OUTCOME], mv_df[OUTCOME])

    def test_breakpoint_dummies_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_breakpoint_dummies(n_breakpoints=1)
        prepared = rec.prep(mv_df)
        bp = prepared.steps[-1].get_breakpoints()
        assert OUTCOME not in bp, "breakpoint_dummies built dummies from the outcome"


# --------------------------------------------------------------------------- #
# Selection / filter steps: the outcome must never be a candidate (so it can
# never be screened or dropped) and must survive baking.
# --------------------------------------------------------------------------- #


class TestSelectionFiltersExcludeOutcome:
    def _assert_outcome_safe(self, prepared, baked):
        kept = getattr(prepared, "_selected_features", None)
        if kept is not None:
            assert OUTCOME not in kept, "outcome was screened as a candidate feature"
        assert OUTCOME in baked.columns, "outcome column was dropped by selection"

    def test_select_variance_threshold_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_select_variance_threshold()
        prepared = rec.prep(mv_df)
        self._assert_outcome_safe(prepared.steps[-1], prepared.bake(mv_df))

    def test_select_stationary_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_select_stationary()
        prepared = rec.prep(mv_df)
        self._assert_outcome_safe(prepared.steps[-1], prepared.bake(mv_df))

    def test_select_seasonal_excludes_outcome(self, mv_df):
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_select_seasonal()
        prepared = rec.prep(mv_df)
        self._assert_outcome_safe(prepared.steps[-1], prepared.bake(mv_df))

    def test_select_psi_excludes_outcome(self, mv_df):
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_select_psi()
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols is not None
        assert OUTCOME not in cols, "PSI screened the outcome as a candidate feature"
        assert OUTCOME in prepared.bake(mv_df).columns

    def test_filter_missing_excludes_outcome(self):
        """FilterMissing DROPS columns above a missing-fraction threshold. The
        outcome (here mostly NaN, as a sparse forecast target would be) must
        NOT be a candidate, so it survives even past the threshold."""
        n = 20
        df = pd.DataFrame(
            {
                # outcome >50% missing — would be dropped if it were a candidate
                OUTCOME: [1.0, 2.0, 3.0] + [np.nan] * (n - 3),
                "x1": np.arange(n, dtype=float),
                # a predictor that genuinely should be dropped
                "x_sparse": [1.0] + [np.nan] * (n - 1),
            }
        )
        rec = recipe(f"{OUTCOME} ~ x1 + x_sparse", df).step_filter_missing(threshold=0.5)
        baked = rec.prep(df).bake(df)
        assert OUTCOME in baked.columns, "filter_missing dropped the outcome by default"
        assert "x_sparse" not in baked.columns, "sparse predictor was not filtered"
        assert "x1" in baked.columns


# --------------------------------------------------------------------------- #
# Explicit selections are never overridden.
# --------------------------------------------------------------------------- #


class TestExplicitSelectionsHonored:
    def test_explicit_all_numeric_includes_outcome(self, mv_df):
        """Passing all_numeric() forces the outcome in (caller's choice)."""
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_winsorizer(columns=all_numeric())
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols is not None
        assert OUTCOME in cols, "explicit all_numeric() should include the outcome"

    def test_explicit_named_outcome_honored(self, mv_df):
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ x1 + x2 + x3", mv_df).step_winsorizer(columns=[OUTCOME])
        prepared = rec.prep(mv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols == [OUTCOME]


# --------------------------------------------------------------------------- #
# Univariate fallback: only the outcome is numeric -> the steps must still
# select it (so autoregressive / univariate features build).
# --------------------------------------------------------------------------- #


class TestUnivariateFallback:
    @pytest.fixture
    def uv_df(self):
        n = 60
        rng = np.random.default_rng(1)
        t = np.arange(n)
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                OUTCOME: 100 + 0.5 * t + 5 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 1, n),
                # only non-numeric predictor -> no numeric predictors at all
                "cat": (["a", "b"] * (n // 2)),
            }
        )

    def test_stationary_falls_back_to_outcome(self, uv_df):
        """No numeric predictors -> fallback to all_numeric() selects the
        outcome so the univariate transform actually runs."""
        rec = recipe(f"{OUTCOME} ~ cat", uv_df).step_stationary(max_diff=1)
        prepared = rec.prep(uv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols == [OUTCOME], "univariate fallback should select the outcome, got %r" % cols

    def test_explicit_predictors_falls_back_to_outcome(self, uv_df):
        """An explicit all_numeric_predictors() is predictors-style too.
        On a univariate series it must take the same fallback as omitted
        columns, not raise or select nothing."""
        rec = recipe(f"{OUTCOME} ~ cat", uv_df).step_stationary(
            all_numeric_predictors(), max_diff=1
        )
        prepared = rec.prep(uv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols == [OUTCOME], (
            "explicit predictors selector should fall back to the outcome, got %r" % cols
        )

        rec = recipe(f"{OUTCOME} ~ cat", uv_df).step_detrend(all_numeric_predictors())
        prepared = rec.prep(uv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols == [OUTCOME]

    def test_winsorizer_falls_back_to_outcome(self, uv_df):
        pytest.importorskip("feature_engine")
        rec = recipe(f"{OUTCOME} ~ cat", uv_df).step_winsorizer()
        prepared = rec.prep(uv_df)
        cols = _resolved_columns(prepared.steps[-1])
        assert cols == [OUTCOME]


# --------------------------------------------------------------------------- #
# Truly-empty resolution must warn loudly (R-2 recipes-side).
# --------------------------------------------------------------------------- #


class TestEmptyResolutionWarns:
    def test_no_numeric_columns_warns(self):
        """No numeric columns at all: predictors AND the all_numeric() fallback
        are both empty -> resolve_step_columns must warn, not silently return []."""
        df = pd.DataFrame({"cat": ["a", "b", "c"], "txt": ["x", "y", "z"]})
        df._recipe_outcome = "cat"  # type: ignore[attr-defined]
        # Intercept ``warnings.warn`` at the selectors module directly rather
        # than via ``pytest.warns`` / ``catch_warnings``. Earlier tests in this
        # file prep statsmodels-backed TS steps (stationary/deseasonalize/…)
        # that mutate global ``warnings`` state and never restore it, which
        # poisons the standard warning-capture machinery for subsequent tests
        # (verified: this assertion passes in isolation, fails only after those
        # preps run). Patching the exact call site is immune to that pollution.
        import py_recipes.selectors as _sel

        captured: list[str] = []
        original_warn = _sel.warnings.warn

        def _capture(message, *args, **kwargs):
            captured.append(str(message))

        _sel.warnings.warn = _capture
        try:
            cols = resolve_step_columns(None, df)
        finally:
            _sel.warnings.warn = original_warn
        assert cols == []
        assert any(
            "ZERO columns" in m for m in captured
        ), f"expected a 'ZERO columns' warning from resolve_step_columns; got {captured}"
