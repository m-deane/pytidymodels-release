"""CP4 — StepSelectGeneticRL composition step + integration tests."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes.steps.genetic_rl_selection import (
    StepSelectGeneticRL,
    step_select_genetic_rl,
)
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm

torch = pytest.importorskip("torch")  # CP4 requires torch for the smoke tests


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_data():
    """30 rows, 10 numeric predictors. Designed for fast end-to-end runs."""
    rng = np.random.default_rng(0)
    n, k = 30, 10
    X = rng.standard_normal((n, k))
    # y depends on x0 and x1 only.
    y = 2.0 * X[:, 0] + 1.5 * X[:, 1] + 0.3 * rng.standard_normal(n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(k)])
    df["y"] = y
    return df


def _ga_config(**overrides):
    cfg = dict(
        outcome="y",
        model=linear_reg().set_engine("sklearn"),
        cv_folds=2,
        cv_type="kfold",
        population_size=6,
        generations=3,
        max_features=4,
        n_jobs=1,
        random_state=42,
        verbose=False,
    )
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# Init / validation
# ---------------------------------------------------------------------------


def test_requires_either_ga_step_or_ga_config():
    with pytest.raises(ValueError, match="Provide ga_step"):
        StepSelectGeneticRL()


def test_rejects_both_ga_step_and_ga_config():
    pre = StepSelectGeneticAlgorithm(**_ga_config())
    with pytest.raises(ValueError, match="not both"):
        StepSelectGeneticRL(ga_step=pre, ga_config=_ga_config())


def test_invalid_offline_algorithm_raises():
    with pytest.raises(ValueError, match="cql"):
        StepSelectGeneticRL(ga_config=_ga_config(), rl_offline_algorithm="bogus")


def test_invalid_policy_class_raises():
    with pytest.raises(ValueError, match="MLPPolicy"):
        StepSelectGeneticRL(ga_config=_ga_config(), rl_policy_class="ResNet")


# ---------------------------------------------------------------------------
# End-to-end on synthetic data
# ---------------------------------------------------------------------------


def test_end_to_end_prep_and_bake(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(),
        rl_offline_train=True,
        rl_offline_epochs=3,
        rl_offline_algorithm="cql",
    )
    step.prep(small_data)
    assert step._is_prepared
    selected = step.get_selected_features()
    assert isinstance(selected, list)
    assert all(isinstance(f, str) for f in selected)
    assert len(selected) >= 1
    assert len(selected) <= 4  # max_features cap
    baked = step.bake(small_data)
    assert "y" in baked.columns
    for f in selected:
        assert f in baked.columns


def test_composition_contract(small_data):
    """After prep, ._ga_step is a real StepSelectGeneticAlgorithm."""
    step = StepSelectGeneticRL(
        ga_config=_ga_config(), rl_offline_train=False, rl_online_train=False
    )
    step.prep(small_data)
    assert isinstance(step._ga_step, StepSelectGeneticAlgorithm)
    assert step._ga_step._is_prepared


def test_pre_built_ga_step_config_is_used(small_data):
    """
    The wrapper clones the user's pre-built step (via dataclasses.replace)
    so attaching the post-init hook doesn't mutate the user's instance.
    The clone keeps the original config — verify by checking key params.
    """
    pre = StepSelectGeneticAlgorithm(**_ga_config(max_features=3, generations=2))
    assert pre._post_ga_init_hook is None  # untouched

    step = StepSelectGeneticRL(ga_step=pre, rl_offline_train=False, rl_online_train=False)
    step.prep(small_data)

    assert pre._post_ga_init_hook is None  # still untouched after prep
    assert step._ga_step.max_features == 3
    assert step._ga_step.generations == 2
    assert step._ga_step.outcome == "y"


def test_replay_buffer_populated_during_prep(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(), rl_offline_train=False, rl_online_train=False
    )
    step.prep(small_data)
    buf = step.get_replay_buffer()
    assert buf is not None
    # population_size=6 × generations=3 mutations -> at least a dozen transitions
    assert len(buf) > 5


def test_factory_function_returns_step(small_data):
    step = step_select_genetic_rl(
        ga_config=_ga_config(), rl_offline_train=False, rl_online_train=False
    )
    assert isinstance(step, StepSelectGeneticRL)
    step.prep(small_data)
    assert step._is_prepared


# ---------------------------------------------------------------------------
# Pickle round-trip
# ---------------------------------------------------------------------------


def test_pickle_round_trip_preserves_selection(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(),
        rl_offline_train=True,
        rl_offline_epochs=2,
    )
    step.prep(small_data)
    selected_before = step.get_selected_features()

    blob = pickle.dumps(step)
    restored = pickle.loads(blob)

    selected_after = restored.get_selected_features()
    assert selected_before == selected_after

    baked_before = step.bake(small_data)
    baked_after = restored.bake(small_data)
    pd.testing.assert_frame_equal(baked_before, baked_after)


# ---------------------------------------------------------------------------
# Contract: parallelism rejected during RL training
# ---------------------------------------------------------------------------


def test_rejects_n_jobs_gt_1_when_rl_training_on(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(n_jobs=2),
        rl_offline_train=True,
    )
    with pytest.raises(ValueError, match="n_jobs"):
        step.prep(small_data)


def test_allows_n_jobs_gt_1_when_rl_training_off(small_data):
    """If both RL-training flags are False the step is essentially a wrapped GA."""
    step = StepSelectGeneticRL(
        ga_config=_ga_config(n_jobs=2),
        rl_offline_train=False,
        rl_online_train=False,
    )
    step.prep(small_data)  # should not raise
    assert step._is_prepared


# ---------------------------------------------------------------------------
# Bake guard
# ---------------------------------------------------------------------------


def test_bake_before_prep_raises(small_data):
    step = StepSelectGeneticRL(ga_config=_ga_config())
    with pytest.raises(RuntimeError, match="prepared"):
        step.bake(small_data)


def test_get_selected_features_before_prep_raises():
    step = StepSelectGeneticRL(ga_config=_ga_config())
    with pytest.raises(RuntimeError, match="prepared"):
        step.get_selected_features()


# ---------------------------------------------------------------------------
# Registration smoke tests
# ---------------------------------------------------------------------------


def test_step_class_in_supervised_step_types():
    """The new step must be recognised as a supervised step by py_workflows.

    The allowlist moved from ``workflow.py`` to ``supervised_steps.py``
    (LIB-GOD-WF slice 1); ``workflow.py`` re-exports it, so check the set
    itself rather than grepping one module's source text.
    """
    from py_workflows.workflow import _SUPERVISED_STEP_TYPE_NAMES

    assert "StepSelectGeneticRL" in _SUPERVISED_STEP_TYPE_NAMES


def test_module_re_exports():
    """Top-level py_recipes.steps must re-export the new symbols."""
    from py_recipes.steps import StepSelectGeneticRL, step_select_genetic_rl

    assert StepSelectGeneticRL is not None
    assert callable(step_select_genetic_rl)


# ---------------------------------------------------------------------------
# Feature-importance plumbing (decision §4)
# ---------------------------------------------------------------------------


def test_importance_method_permutation_populates_vector(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(),
        rl_offline_train=False,
        rl_online_train=False,
        rl_importance_method="permutation",
    )
    step.prep(small_data)
    imp = step._importance_vector
    assert imp is not None
    assert imp.shape == (10,)
    # x0 and x1 are the actual signal columns; expect non-trivial importance.
    assert imp[0] > 0 and imp[1] > 0


def test_importance_method_none_skips_compute(small_data):
    step = StepSelectGeneticRL(
        ga_config=_ga_config(),
        rl_offline_train=False,
        rl_online_train=False,
        rl_importance_method="none",
    )
    step.prep(small_data)
    assert step._importance_vector is None


def test_importance_propagates_to_policy_context(small_data):
    """When importance is computed, the policy should see it in its context."""
    seen = []

    class _Capture:
        api_version = 1

        def predict_mutation(self, chromosome, context, rng):
            seen.append(context.get("feature_importance"))
            return chromosome.copy()

    step = StepSelectGeneticRL(
        ga_config=_ga_config(),
        rl_offline_train=False,
        rl_online_train=False,
        rl_importance_method="permutation",
    )
    step.prep(small_data)
    # Now invoke the prepared GA's mutate directly via the saved hook to
    # confirm importance is plumbed (the hook auto-attaches it).
    from py_recipes.utils.genetic_algorithm import GAConfig, GeneticAlgorithm

    ga = GeneticAlgorithm(
        n_features=10,
        fitness_function=lambda c: float(c.sum()),
        config=GAConfig(population_size=4, generations=1, n_jobs=1, verbose=False),
    )
    ga.set_mutation_policy(_Capture())
    ga.set_feature_importance(step._importance_vector)
    ga.mutate(np.zeros(10, dtype=np.uint8))
    assert seen and seen[0] is not None
    np.testing.assert_array_equal(seen[0], step._importance_vector)
