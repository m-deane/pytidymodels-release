"""MissingOutcomeError and the declared ``is_supervised`` contract (W10).

A supervised recipe step prepped on predictors only used to be a silent no-op
(or an error downgraded to a warning in the nested path). Recipe.prep now
raises a typed ``MissingOutcomeError`` (a ``ValueError``), and supervision is
declared on every step class instead of coming from the name allowlist.
"""

import importlib
import inspect
import pkgutil

import numpy as np
import pandas as pd
import pytest

import py_recipes.steps as steps_pkg
from py_recipes import MissingOutcomeError, recipe
from py_workflows.supervised_steps import (
    _SUPERVISED_STEP_TYPE_NAMES,
    _step_is_supervised,
)


def _all_step_classes():
    found = {}
    for mod in pkgutil.iter_modules(steps_pkg.__path__):
        try:
            module = importlib.import_module(f"py_recipes.steps.{mod.name}")
        except Exception:  # optional-dependency modules
            continue
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if name.startswith("Step") and cls.__module__ == module.__name__:
                found[name] = cls
    return found


STEP_CLASSES = _all_step_classes()


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    x1, x2, x3 = rng.normal(size=(3, 60))
    y = 2 * x1 - x2 + rng.normal(scale=0.1, size=60)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


class TestErrorType:
    def test_is_value_error(self):
        assert issubclass(MissingOutcomeError, ValueError)

    def test_exported_from_py_workflows(self):
        import py_workflows

        assert py_workflows.MissingOutcomeError is MissingOutcomeError


class TestDeclaredContract:
    def test_every_allowlisted_step_declares_is_supervised(self):
        missing = []
        for name in sorted(_SUPERVISED_STEP_TYPE_NAMES):
            cls = STEP_CLASSES.get(name)
            if cls is None:
                missing.append(f"{name} (class not found)")
                continue
            declared = inspect.getattr_static(cls, "is_supervised", None)
            if declared is None or declared is False:
                missing.append(name)
        assert not missing, f"allowlisted steps without is_supervised: {missing}"

    def test_steps_with_a_required_outcome_field_declare_supervision(self):
        import dataclasses

        # StepVif keeps ``outcome`` only to exclude it from the VIF columns.
        exempt = {"StepVif"}
        undeclared = []
        for name, cls in sorted(STEP_CLASSES.items()):
            if not dataclasses.is_dataclass(cls) or name in exempt:
                continue
            fields = {f.name: f for f in dataclasses.fields(cls)}
            f = fields.get("outcome")
            if f is None or f.default is not dataclasses.MISSING:
                continue
            if not inspect.getattr_static(cls, "is_supervised", False):
                undeclared.append(name)
        assert not undeclared, f"required-outcome steps without is_supervised: {undeclared}"

    def test_declared_flag_beats_allowlist(self):
        class StepNotOnTheList:
            is_supervised = True

        class StepStillUnsupervised:
            is_supervised = False

        assert _step_is_supervised(StepNotOnTheList()) is True
        assert "StepNotOnTheList" not in _SUPERVISED_STEP_TYPE_NAMES
        assert _step_is_supervised(StepStillUnsupervised()) is False

    def test_allowlist_is_only_a_fallback(self):
        class StepFilterAnova:  # allowlisted name, no declaration
            pass

        assert _step_is_supervised(StepFilterAnova()) is True


class TestRecipePrepRaises:
    def test_supervised_step_without_outcome_raises(self, df):
        rec = recipe("y ~ x1 + x2 + x3", df).step_filter_anova(outcome="y", threshold=0.5)
        with pytest.raises(MissingOutcomeError, match="StepFilterAnova"):
            rec.prep(df.drop(columns=["y"]))

    def test_error_is_catchable_as_value_error(self, df):
        rec = recipe("y ~ x1 + x2 + x3", df).step_filter_anova(outcome="y", threshold=0.5)
        with pytest.raises(ValueError):
            rec.prep(df.drop(columns=["y"]))

    def test_undeclared_custom_supervised_step_raises(self, df):
        class StepCustomSup:
            is_supervised = True

            def prep(self, data, training=True):
                raise AssertionError("prep must not run without the outcome")

        rec = recipe("y ~ x1 + x2 + x3", df)
        rec.steps.append(StepCustomSup())
        with pytest.raises(MissingOutcomeError):
            rec.prep(df.drop(columns=["y"]))

    def test_training_false_prep_is_not_checked(self, df):
        # prep(training=False) asks steps not to fit, so there is nothing that
        # needs the outcome and the guard must stay out of the way.
        class StepCustomSup:
            is_supervised = True

            def prep(self, data, training=True):
                assert training is False
                return self

            def bake(self, data):
                return data

        rec = recipe("y ~ x1 + x2 + x3", df)
        rec.steps.append(StepCustomSup())
        rec.prep(df.drop(columns=["y"]), training=False)

    def test_unsupervised_step_is_unaffected(self, df):
        rec = recipe("y ~ x1 + x2 + x3", df).step_normalize(["x1", "x2"])
        prepared = rec.prep(df.drop(columns=["y"]))
        assert prepared is not None

    def test_supervised_step_with_outcome_still_preps(self, df):
        rec = recipe("y ~ x1 + x2 + x3", df).step_filter_anova(outcome="y", threshold=0.5)
        assert rec.prep(df) is not None

    def test_step_with_explicit_outcome_field_still_preps(self, df):
        from py_recipes.steps.reduction import StepPls

        rec = recipe(df)
        rec.steps.append(StepPls(columns=["x1", "x2", "x3"], outcome="y", num_comp=2))
        assert rec.prep(df) is not None


class TestOutcomeOptionalConfigurations:
    """Supervised steps whose current configuration does not read the outcome."""

    def test_select_corr_multicollinearity_preps_without_outcome(self, df):
        from py_recipes.steps.feature_selection import StepSelectCorr

        rec = recipe("y ~ x1 + x2 + x3", df)
        rec.steps.append(
            StepSelectCorr(outcome="y", method="multicollinearity", drop_policy="higher_index")
        )
        assert rec.prep(df.drop(columns=["y"])) is not None

    def test_degree_days_with_fixed_base_preps_without_outcome(self, df):
        from py_recipes.steps.degree_days import StepDegreeDays

        data = df.drop(columns=["y"]).assign(temperature=np.linspace(-5, 25, len(df)))
        rec = recipe("y ~ x1 + x2 + x3", df)
        rec.steps.append(StepDegreeDays(temperature_column="temperature", base=15.5))
        assert rec.prep(data) is not None

    def test_degree_days_base_search_still_requires_outcome(self, df):
        from py_recipes.steps.degree_days import StepDegreeDays

        data = df.drop(columns=["y"]).assign(temperature=np.linspace(-5, 25, len(df)))
        rec = recipe("y ~ x1 + x2 + x3", df)
        rec.steps.append(StepDegreeDays(temperature_column="temperature"))
        with pytest.raises(MissingOutcomeError):
            rec.prep(data)

    def test_nested_outcome_name_is_honoured(self, df):
        # A wrapper step that names its outcome one level down (as
        # StepSelectGeneticRL does through ga_step / ga_config) must not raise
        # when that column is present, even if the recipe formula names another.
        class Inner:
            outcome = "sales"

        class StepWrapper:
            is_supervised = True

            def __init__(self):
                self.inner = Inner()
                self.config = {"outcome": "sales"}

            def prep(self, data, training=True):
                assert "sales" in data.columns
                return self

            def bake(self, data):
                return data

        data = df.rename(columns={"y": "sales"})
        rec = recipe(data.drop(columns=["sales"]))
        rec.steps.append(StepWrapper())
        assert rec.prep(data) is not None
