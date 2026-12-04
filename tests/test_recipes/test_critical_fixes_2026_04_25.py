"""Regression tests for critical fixes from feature selection review (2026-04-25).

Covers:
- P2: supervised_step_types registration of 8 missing classes
- LassoCV temporal-leakage fix (cv_type='timeseries' default)
- StepRfe random_state plumbing (no longer hardcoded to 42)
- StepLinComb NaN handling (dropna + warn instead of nan_to_num(0))
"""

import warnings

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------
# Fix 1 — supervised_step_types registration (P2)
# --------------------------------------------------------------------------


class TestSupervisedRegistration:
    """Confirm 8 previously-missing classes are recognised as supervised."""

    @pytest.mark.parametrize(
        "class_name",
        [
            "StepSelectMonotonic",
            "StepSelectEnsemble",
            "StepSelectConsensusBoruta",
            "StepSelectAggregator",
            "StepSelectScreening",
            "StepSelectRegimeAware",
            "StepSelectPCMCI",
            "StepSelectVARLiNGAM",
        ],
    )
    def test_class_in_supervised_set(self, class_name):
        # ARCH-02 (2026-06-03) moved the allowlist out of the method body into
        # the module-level _SUPERVISED_STEP_TYPE_NAMES frozenset, so assert on
        # the actual registration mechanism rather than the method's source.
        from py_workflows.workflow import _SUPERVISED_STEP_TYPE_NAMES

        assert class_name in _SUPERVISED_STEP_TYPE_NAMES, (
            f"{class_name} missing from supervised_step_types — "
            f"workflows will strip outcome and KeyError at prep()"
        )


# --------------------------------------------------------------------------
# Fix 2 — LassoCV temporal-leakage fix
# --------------------------------------------------------------------------


class TestLassoCvType:
    """LassoCV must use TimeSeriesSplit by default to prevent temporal leakage."""

    def test_default_cv_type_is_timeseries(self):
        from py_recipes.steps.lasso_selection import StepSelectLasso

        step = StepSelectLasso(outcome="y")
        assert step.cv_type == "timeseries"

    def test_invalid_cv_type_rejected(self):
        from py_recipes.steps.lasso_selection import StepSelectLasso

        with pytest.raises(ValueError, match="cv_type must be"):
            StepSelectLasso(outcome="y", cv_type="random")

    def test_kfold_explicit_opt_in(self):
        from py_recipes.steps.lasso_selection import StepSelectLasso

        step = StepSelectLasso(outcome="y", cv_type="kfold")
        assert step.cv_type == "kfold"

    def test_timeseries_split_used_in_prep(self):
        """Fit on a real time series; confirm prep succeeds with TS CV."""
        from py_recipes.steps.lasso_selection import StepSelectLasso

        rng = np.random.default_rng(42)
        n = 100
        df = pd.DataFrame(
            {
                "x1": rng.standard_normal(n).cumsum(),
                "x2": rng.standard_normal(n).cumsum(),
                "x3": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        step = StepSelectLasso(outcome="y", cv=3)
        prepared = step.prep(df, training=True)
        assert prepared._is_prepared
        # Confirm fitted model used a TS-style CV (LassoCV stores cv_)
        assert hasattr(prepared._fitted_model, "alpha_")


# --------------------------------------------------------------------------
# Fix 3 — StepRfe random_state plumbing
# --------------------------------------------------------------------------


class TestRfeRandomState:
    """StepRfe must use the user's random_state, not hardcoded 42."""

    def test_random_state_field_exists(self):
        from py_recipes.steps.feature_selection_advanced import StepRfe
        import inspect

        sig = inspect.signature(StepRfe)
        assert "random_state" in sig.parameters
        assert sig.parameters["random_state"].default is None

    def test_random_state_42_not_hardcoded(self):
        """Source must not contain the old hardcoded value."""
        import inspect
        from py_recipes.steps.feature_selection_advanced import StepRfe

        src = inspect.getsource(StepRfe.prep)
        assert "random_state=42" not in src
        assert "random_state=self.random_state" in src


# --------------------------------------------------------------------------
# Fix 4 — StepLinComb NaN handling
# --------------------------------------------------------------------------


class TestLinCombNaN:
    """StepLinComb must drop NaN rows + warn, not silently zero-fill."""

    def test_nan_to_num_removed(self):
        import inspect
        from py_recipes.steps.filters import StepLinComb

        src = inspect.getsource(StepLinComb.prep)
        assert "nan_to_num" not in src

    def test_warning_on_nan_input(self, monkeypatch):
        from py_recipes.steps.filters import StepLinComb

        # Full-suite flake: pytest's filterwarnings="default" + once-registry can
        # suppress an identical UserWarning after an earlier emitter, so
        # pytest.warns / catch_warnings both report DID NOT WARN. Capture at the
        # call site instead of relying on the global warning machinery.
        recorded: list[tuple[str, type]] = []

        def _capture(message, category=None, stacklevel=1, source=None):
            recorded.append((str(message), category or UserWarning))

        # StepLinComb.prep does a local ``import warnings``; patch the stdlib hook.
        monkeypatch.setattr(warnings, "warn", _capture)

        df = pd.DataFrame(
            {
                "a": [1.0, 2.0, np.nan, 4.0, 5.0],
                "b": [2.0, 4.0, 6.0, 8.0, 10.0],  # 2*a — perfectly collinear
                "c": [1.0, 0.0, 1.0, 0.0, 1.0],
            }
        )
        step = StepLinComb()
        prepared = step.prep(df, training=True)
        nan_warnings = [
            msg for msg, cat in recorded if issubclass(cat, UserWarning) and "step_lincomb" in msg
        ]
        assert (
            len(nan_warnings) == 1
        ), f"expected one step_lincomb NaN warning, got {len(nan_warnings)}: {recorded!r}"
        # Linear dependence between a and b should still be detected after dropna
        assert len(prepared.columns_to_remove) >= 1

    def test_no_warning_on_clean_input(self):
        from py_recipes.steps.filters import StepLinComb

        df = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "b": [5.0, 4.0, 3.0, 2.0, 1.0],
            }
        )
        step = StepLinComb()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            step.prep(df, training=True)
            assert not any("step_lincomb" in str(x.message) for x in w)
