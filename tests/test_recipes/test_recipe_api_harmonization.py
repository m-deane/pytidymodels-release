"""Regression tests for the recipe API harmonization + fabrication-policy fixes.

Covers:
- USE-02..05: deprecated-alias harmonization for TS-step param names
  (stats/statistics, lags/lag/periods, columns default, closed/exclude_current).
- HSTAT-1: StepHStat computes a real pairwise Friedman H-statistic (not a
  product of marginal importances).
- STABSEL-1: stability-selection bootstrap narrows the swallowed exception and
  excludes failed fits from the selection-frequency denominator.
- ARCH-02: the Step base declares the supervised/requires_outcome contract and
  the relevant steps set it; py_workflows honours the declared attribute.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.base import Step
from py_recipes.steps.timeseries_transformations import StepHStat
from py_recipes.steps.advanced_selection import StepSelectStability, _run_one_bootstrap


@pytest.fixture
def ts_frame():
    rng = np.random.RandomState(7)
    n = 80
    return pd.DataFrame(
        {
            "sales": np.arange(n, dtype=float) + rng.normal(0, 1, n),
            "price": np.arange(n, dtype=float) * 0.5 + rng.normal(0, 1, n),
        }
    )


def _deprecation_messages(fn):
    """Run ``fn`` and return the list of DeprecationWarning messages raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    return result, msgs


# --------------------------------------------------------------------------- #
# USE-03: lags / lag / periods harmonization
# --------------------------------------------------------------------------- #
class TestUse03LagAliases:
    def test_step_lag_lag_alias_warns(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_lag(["sales"], lag=2))
        assert any("'lag' is deprecated" in m and "'lags'" in m for m in msgs)

    def test_step_lag_periods_alias_warns(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_lag(["sales"], periods=3))
        assert any("'periods' is deprecated" in m for m in msgs)

    def test_step_lag_canonical_no_warning(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_lag(["sales"], lags=[1, 2]))
        assert msgs == []

    def test_scalar_lag_normalized_to_list(self, ts_frame):
        rec = recipe().step_lag(["sales"], lag=2)
        step = rec.steps[-1]
        assert step.lags == [2]

    def test_step_diff_lags_alias(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_diff(["sales"], lags=2))
        assert any("'lags' is deprecated" in m for m in msgs)
        rec = recipe().step_diff(["sales"], lags=2)
        assert rec.steps[-1].lag == 2

    def test_step_pct_change_lag_alias(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_pct_change(["sales"], lag=2))
        assert any("'lag' is deprecated" in m for m in msgs)
        rec = recipe().step_pct_change(["sales"], lag=2)
        assert rec.steps[-1].periods == 2

    def test_step_lead_lags_alias(self, ts_frame):
        _, msgs = _deprecation_messages(lambda: recipe().step_lead(["sales"], lags=[1, 2]))
        assert any("'lags' is deprecated" in m for m in msgs)
        rec = recipe().step_lead(["sales"], lags=[1, 2])
        assert rec.steps[-1].leads == [1, 2]


# --------------------------------------------------------------------------- #
# USE-02: stats / statistics harmonization
# --------------------------------------------------------------------------- #
class TestUse02StatAliases:
    def test_step_rolling_statistics_alias(self, ts_frame):
        rec, msgs = _deprecation_messages(
            lambda: recipe().step_rolling(["sales"], window=3, statistics=["mean", "std"])
        )
        assert any("'statistics' is deprecated" in m for m in msgs)
        assert sorted(rec.steps[-1].stats) == ["mean", "std"]

    def test_step_rolling_canonical_no_warning(self, ts_frame):
        _, msgs = _deprecation_messages(
            lambda: recipe().step_rolling(["sales"], window=3, stats=["mean"])
        )
        assert msgs == []

    def test_step_ewm_stats_alias(self, ts_frame):
        rec, msgs = _deprecation_messages(lambda: recipe().step_ewm(["sales"], stats=["mean"]))
        assert any("'stats' is deprecated" in m for m in msgs)
        assert rec.steps[-1].statistics == ["mean"]

    def test_step_expanding_stats_alias(self, ts_frame):
        rec, msgs = _deprecation_messages(lambda: recipe().step_expanding(["sales"], stats=["sum"]))
        assert any("'stats' is deprecated" in m for m in msgs)
        assert rec.steps[-1].statistics == ["sum"]


# --------------------------------------------------------------------------- #
# USE-04: consistent columns default (None = all-numeric) across TS family
# --------------------------------------------------------------------------- #
class TestUse04ColumnsDefault:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: recipe().step_lag(lags=[1]),
            lambda: recipe().step_rolling(window=3, stats=["mean"]),
            lambda: recipe().step_ewm(statistics=["mean"]),
            lambda: recipe().step_expanding(statistics=["mean"]),
            lambda: recipe().step_diff(),
            lambda: recipe().step_pct_change(),
            lambda: recipe().step_lead(leads=[1]),
        ],
    )
    def test_columns_optional_runs(self, build, ts_frame):
        rec = build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = rec.prep(ts_frame).bake(ts_frame)
        assert out.shape[0] == ts_frame.shape[0]


# --------------------------------------------------------------------------- #
# USE-05: closed / exclude_current harmonization
# --------------------------------------------------------------------------- #
class TestUse05LeakageGuardAliases:
    def test_rolling_exclude_current_true_maps_to_left(self, ts_frame):
        rec, msgs = _deprecation_messages(
            lambda: recipe().step_rolling(["sales"], window=3, exclude_current=True)
        )
        assert rec.steps[-1].closed == "left"
        assert any("'exclude_current' is deprecated" in m for m in msgs)

    def test_rolling_exclude_current_false_maps_to_both(self, ts_frame):
        rec, _ = _deprecation_messages(
            lambda: recipe().step_rolling(["sales"], window=3, exclude_current=False)
        )
        assert rec.steps[-1].closed == "both"

    def test_expanding_closed_left_maps_to_true(self, ts_frame):
        rec, msgs = _deprecation_messages(lambda: recipe().step_expanding(["sales"], closed="left"))
        assert rec.steps[-1].exclude_current is True
        assert any("'closed' is deprecated" in m for m in msgs)

    def test_expanding_closed_both_maps_to_false(self, ts_frame):
        rec, _ = _deprecation_messages(lambda: recipe().step_expanding(["sales"], closed="both"))
        assert rec.steps[-1].exclude_current is False

    def test_expanding_closed_invalid_raises(self, ts_frame):
        with pytest.raises(ValueError):
            recipe().step_expanding(["sales"], closed="right")


# --------------------------------------------------------------------------- #
# Conflict detection between canonical name and deprecated alias
# --------------------------------------------------------------------------- #
class TestAliasConflictDetection:
    def test_conflicting_lag_values_raise(self, ts_frame):
        with pytest.raises(ValueError, match="conflicting"):
            recipe().step_lag(["sales"], lags=[1], lag=2)

    def test_conflicting_stats_values_raise(self, ts_frame):
        with pytest.raises(ValueError, match="conflicting"):
            recipe().step_rolling(["sales"], window=3, stats=["mean"], statistics=["std"])

    def test_equal_values_no_conflict(self, ts_frame):
        # Same value via both names is allowed (still warns about the alias).
        rec = recipe().step_rolling(["sales"], window=3, stats=["mean"], statistics=["mean"])
        assert rec.steps[-1].stats == ["mean"]


# --------------------------------------------------------------------------- #
# HSTAT-1: real pairwise Friedman H-statistic
# --------------------------------------------------------------------------- #
class TestHStatRealHStatistic:
    @pytest.fixture
    def interaction_data(self):
        rng = np.random.RandomState(0)
        n = 600
        x1 = rng.uniform(-2, 2, n)
        x2 = rng.uniform(-2, 2, n)
        x3 = rng.uniform(-2, 2, n)
        # Strong x1*x2 interaction; x3 purely additive (no interaction).
        y = 3 * x1 * x2 + 0.5 * x3 + rng.normal(0, 0.05, n)
        return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "target": y})

    def test_detects_true_interaction_over_additive(self, interaction_data):
        step = StepHStat(
            outcome="target",
            columns=["x1", "x2", "x3"],
            top_n=3,
            n_estimators=80,
            max_depth=3,
            random_state=0,
        )
        prepared = step.prep(interaction_data)
        hstats = prepared._h_statistics
        # The interacting pair must score highest.
        assert max(hstats, key=hstats.get) == ("x1", "x2")
        h_interaction = hstats[("x1", "x2")]
        h_additive = max(hstats[("x1", "x3")], hstats[("x2", "x3")])
        assert h_interaction > h_additive

    def test_h_statistic_in_unit_range(self, interaction_data):
        step = StepHStat(
            outcome="target",
            columns=["x1", "x2", "x3"],
            top_n=3,
            n_estimators=60,
            max_depth=3,
            random_state=1,
        )
        prepared = step.prep(interaction_data)
        for value in prepared._h_statistics.values():
            assert 0.0 <= value <= 1.0

    def test_not_product_of_marginal_importances(self, interaction_data):
        # The old fabricated implementation returned 2 * imp_i * imp_j, which for
        # the additive feature x3 (which is genuinely important on its own) would
        # produce a non-trivial value. The real H-statistic for an additive
        # feature should be markedly lower than for the true interaction.
        step = StepHStat(
            outcome="target",
            columns=["x1", "x2", "x3"],
            top_n=3,
            n_estimators=80,
            max_depth=3,
            random_state=0,
        )
        prepared = step.prep(interaction_data)
        hstats = prepared._h_statistics
        assert hstats[("x1", "x2")] > 0.5  # genuine strong interaction


# --------------------------------------------------------------------------- #
# STABSEL-1: failed bootstraps excluded from the denominator
# --------------------------------------------------------------------------- #
class TestStabselDenominator:
    @pytest.fixture
    def stable_data(self):
        rng = np.random.RandomState(0)
        n = 120
        df = pd.DataFrame({c: rng.normal(size=n) for c in "abcd"})
        df["target"] = 2 * df["a"] + 1.5 * df["b"] + rng.normal(0, 0.1, n)
        return df

    def test_worker_returns_none_on_fit_failure(self, stable_data):
        class FailingEst:
            def get_params(self, deep=True):
                return {}

            def set_params(self, **kw):
                return self

            def fit(self, X, y):
                raise ValueError("boom")

        out = _run_one_bootstrap(
            seed=0,
            X_clean_values=stable_data[["a", "b"]].values,
            y_clean_values=stable_data["target"].values,
            col_names=["a", "b"],
            sample_fraction=0.5,
            n_select=1,
            estimator=FailingEst(),
            cv_type="kfold",
            block_size=None,
        )
        assert out is None

    def test_worker_raises_on_no_importances(self, stable_data):
        class NoImpEst:
            def get_params(self, deep=True):
                return {}

            def set_params(self, **kw):
                return self

            def fit(self, X, y):
                return self

        with pytest.raises(TypeError):
            _run_one_bootstrap(
                seed=0,
                X_clean_values=stable_data[["a", "b"]].values,
                y_clean_values=stable_data["target"].values,
                col_names=["a", "b"],
                sample_fraction=0.5,
                n_select=1,
                estimator=NoImpEst(),
                cv_type="kfold",
                block_size=None,
            )

    def test_denominator_excludes_failures(self, stable_data):
        from sklearn.base import BaseEstimator, RegressorMixin

        class FlakyEst(BaseEstimator, RegressorMixin):
            def fit(self, X, y):
                # Fail on ~half the resamples (seed-dependent), always select col 0.
                if X[:, 0].mean() > 0:
                    raise ValueError("flaky failure")
                self.feature_importances_ = np.array([1.0] + [0.0] * (X.shape[1] - 1))
                return self

        step = StepSelectStability(
            outcome="target",
            n_bootstrap=40,
            threshold=0.99,
            cv_type="kfold",
            random_state=3,
            sample_fraction=0.5,
            estimator=FlakyEst(),
            n_features_per_bootstrap=1,
            columns=["a", "b"],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepared = step.prep(stable_data)
            msgs = [str(w.message) for w in caught]
        # 'a' is selected in EVERY successful resample -> frequency must be ~1.0
        # despite many fit failures. Under the old (deflated) denominator this
        # would be < 1.0.
        assert prepared._selection_frequencies["a"] == pytest.approx(1.0)
        assert any("excluded from the selection-frequency denominator" in m for m in msgs)

    def test_normal_operation_unchanged(self, stable_data):
        step = StepSelectStability(
            outcome="target",
            n_bootstrap=30,
            threshold=0.5,
            cv_type="kfold",
            random_state=1,
            sample_fraction=0.6,
        )
        prepared = step.prep(stable_data)
        # The two true predictors should be retained.
        assert "a" in prepared._selected_features
        assert "b" in prepared._selected_features


# --------------------------------------------------------------------------- #
# ARCH-02: Step base declares supervised contract
# --------------------------------------------------------------------------- #
class TestArch02SupervisedContract:
    def test_step_base_default_unsupervised(self):
        assert Step.is_supervised is False
        assert Step().requires_outcome is False

    def test_hstat_declares_supervised(self):
        assert StepHStat.is_supervised is True
        assert StepHStat(outcome="target").is_supervised is True

    def test_stability_declares_supervised(self):
        assert StepSelectStability.is_supervised is True
        assert StepSelectStability(outcome="target").is_supervised is True

    def test_is_supervised_not_a_dataclass_field(self):
        import dataclasses

        hstat_fields = {f.name for f in dataclasses.fields(StepHStat)}
        stab_fields = {f.name for f in dataclasses.fields(StepSelectStability)}
        assert "is_supervised" not in hstat_fields
        assert "is_supervised" not in stab_fields

    def test_workflow_honours_declared_attribute(self):
        # The workflow-side resolver must trust the declared attribute.
        from py_workflows.workflow import _step_is_supervised
        from py_recipes.steps.normalize import StepNormalize

        assert _step_is_supervised(StepHStat(outcome="target")) is True
        assert _step_is_supervised(StepSelectStability(outcome="target")) is True
        # An unsupervised step without the attribute falls back to False.
        assert _step_is_supervised(StepNormalize(columns=["x"])) is False
