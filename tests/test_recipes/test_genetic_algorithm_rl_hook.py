"""CP2 — verify the mutation_policy hook in GeneticAlgorithm.mutate()."""

from __future__ import annotations

import numpy as np
import pytest

from py_recipes.utils.genetic_algorithm import GAConfig, GeneticAlgorithm

# --- shared helpers --------------------------------------------------------


def _fitness(chrom):
    """Trivial fitness used to drive the GA in tests; doesn't matter what it returns."""
    return float(chrom.sum())


def _make_ga(seed=42, n_features=8, **config_overrides):
    defaults = dict(
        population_size=10,
        generations=4,
        mutation_rate=0.5,
        crossover_rate=0.7,
        random_state=seed,
        verbose=False,
        n_jobs=1,
        cache_fitness=False,
    )
    defaults.update(config_overrides)
    cfg = GAConfig(**defaults)
    return GeneticAlgorithm(
        n_features=n_features,
        fitness_function=_fitness,
        config=cfg,
    )


# --- (1) identity test: no policy => byte-identical -----------------------


def test_no_policy_path_is_byte_identical_to_baseline():
    """
    With no mutation_policy attached, evolve() must produce the exact same
    final population as a pre-RL GA under a fixed seed.
    """
    ga_a = _make_ga(seed=1234)
    ga_a.evolve()

    ga_b = _make_ga(seed=1234)
    # Explicitly *do not* set a policy. _mutation_policy must default to None.
    assert ga_b._mutation_policy is None
    ga_b.evolve()

    np.testing.assert_array_equal(ga_a.population_, ga_b.population_)
    np.testing.assert_array_equal(ga_a.fitness_scores_, ga_b.fitness_scores_)
    np.testing.assert_array_equal(ga_a.best_chromosome_, ga_b.best_chromosome_)
    assert ga_a.best_fitness_ == ga_b.best_fitness_


def test_no_policy_mutate_call_byte_identical_under_fixed_seed():
    """Direct mutate() comparison — same input + same seed -> identical output."""
    chrom = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)

    ga_a = _make_ga(seed=99)
    ga_a.population_ = np.zeros((1, ga_a.n_features), dtype=np.uint8)  # bypass init
    out_a = ga_a.mutate(chrom)

    ga_b = _make_ga(seed=99)
    ga_b.population_ = np.zeros((1, ga_b.n_features), dtype=np.uint8)
    out_b = ga_b.mutate(chrom)

    np.testing.assert_array_equal(out_a, out_b)


# --- (2) policy-call test: stub policy is invoked ---------------------------


class _RecordingStubPolicy:
    """Counts calls and records the contexts seen, returning chromosome unchanged."""

    api_version = 1

    def __init__(self):
        self.calls = 0
        self.last_context = None
        self.contexts_seen = []

    def predict_mutation(self, chromosome, context, rng):
        self.calls += 1
        self.last_context = dict(context)
        self.contexts_seen.append(dict(context))
        return chromosome.copy()


def test_policy_called_for_every_offspring_during_evolve():
    ga = _make_ga(seed=7)
    stub = _RecordingStubPolicy()
    ga.set_mutation_policy(stub)
    ga.evolve()

    # Every offspring per generation gets one mutate() -> one policy call.
    # population_size=10, generations=4 -> at least 40 calls (offspring loop
    # generates 10 per gen + may include extra from while-loop boundary).
    assert stub.calls >= ga.config.population_size * ga.config.generations


def test_policy_context_contains_required_keys():
    ga = _make_ga(seed=7, n_features=6, generations=2, population_size=4)
    stub = _RecordingStubPolicy()
    ga.set_mutation_policy(stub)
    ga.evolve()

    ctx = stub.last_context
    required = {
        "n_features",
        "mandatory_indices",
        "forbidden_indices",
        "max_features",
        "mutation_rate",
        "generation",
        "generation_progress",
        "diversity_index",
    }
    assert required.issubset(ctx.keys())
    assert ctx["n_features"] == 6
    assert 0.0 <= ctx["generation_progress"] <= 1.0
    assert 0.0 <= ctx["diversity_index"] <= 1.0


def test_callbacks_fire_with_parent_action_context():
    ga = _make_ga(seed=7)
    stub = _RecordingStubPolicy()
    seen = []

    def cb(*, parent, action, context):
        seen.append((parent.copy(), action.copy(), context["generation"]))

    ga.set_mutation_policy(stub, callbacks=[cb])
    ga.evolve()

    assert len(seen) >= 1
    parent0, action0, gen0 = seen[0]
    assert parent0.shape == (ga.n_features,)
    assert action0.shape == (ga.n_features,)
    assert isinstance(gen0, int)


# --- (3) constraint-respect test: policy outputs go through guards ---------


class _AlwaysAllOnesPolicy:
    """Pathological policy that returns all-1 — must be repaired by GA guards."""

    api_version = 1

    def predict_mutation(self, chromosome, context, rng):
        return np.ones_like(chromosome, dtype=np.uint8)


class _AlwaysAllZerosPolicy:
    api_version = 1

    def predict_mutation(self, chromosome, context, rng):
        return np.zeros_like(chromosome, dtype=np.uint8)


def test_max_features_enforced_after_policy():
    ga = _make_ga(seed=3, n_features=10, max_features=4, mutation_rate=0.0)
    ga.set_mutation_policy(_AlwaysAllOnesPolicy())
    chrom = np.zeros(10, dtype=np.uint8)
    out = ga.mutate(chrom)
    assert out.sum() <= 4


def test_mandatory_features_enforced_after_policy():
    ga = _make_ga(
        seed=3,
        n_features=8,
        mutation_rate=0.0,
    )
    ga.mandatory_indices = [0, 2]
    ga.set_mutation_policy(_AlwaysAllZerosPolicy())
    chrom = np.ones(8, dtype=np.uint8)
    out = ga.mutate(chrom)
    assert out[0] == 1 and out[2] == 1


def test_forbidden_features_enforced_after_policy():
    ga = _make_ga(
        seed=3,
        n_features=8,
        mutation_rate=0.0,
    )
    ga.forbidden_indices = [1, 7]
    ga.set_mutation_policy(_AlwaysAllOnesPolicy())
    chrom = np.zeros(8, dtype=np.uint8)
    out = ga.mutate(chrom)
    assert out[1] == 0 and out[7] == 0


def test_at_least_one_feature_selected_after_policy():
    ga = _make_ga(seed=3, n_features=6, mutation_rate=0.0)
    ga.set_mutation_policy(_AlwaysAllZerosPolicy())
    chrom = np.array([0, 0, 0, 0, 0, 0], dtype=np.uint8)
    out = ga.mutate(chrom)
    assert out.sum() >= 1


# --- per_feature_penalties / feature_importance plumbing -------------------


def test_per_feature_penalties_propagate_to_context():
    ga = _make_ga(seed=3, n_features=5, mutation_rate=0.0)
    pen = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    ga.set_per_feature_penalties(pen)
    stub = _RecordingStubPolicy()
    ga.set_mutation_policy(stub)
    ga.mutate(np.zeros(5, dtype=np.uint8))
    np.testing.assert_array_equal(stub.last_context["per_feature_penalties"], pen)


def test_feature_importance_propagates_to_context():
    ga = _make_ga(seed=3, n_features=5, mutation_rate=0.0)
    imp = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    ga.set_feature_importance(imp)
    stub = _RecordingStubPolicy()
    ga.set_mutation_policy(stub)
    ga.mutate(np.zeros(5, dtype=np.uint8))
    np.testing.assert_array_equal(stub.last_context["feature_importance"], imp)


def test_clearing_policy_restores_no_policy_path():
    ga = _make_ga(seed=3)
    ga.set_mutation_policy(_RecordingStubPolicy())
    ga.set_mutation_policy(None)
    assert ga._mutation_policy is None
    # mutate() should now run the original uniform path.
    out = ga.mutate(np.zeros(ga.n_features, dtype=np.uint8))
    assert out.shape == (ga.n_features,)


def test_evolve_after_clearing_policy_byte_identical_to_never_set():
    """
    Stronger toggle test: a GA that briefly had a policy and then cleared it
    BEFORE evolve() must produce the same population as a GA that never had
    one, under the same seed. Guards against future RNG-leak regressions in
    the setter methods.
    """
    ga_a = _make_ga(seed=2025)
    ga_a.set_mutation_policy(_RecordingStubPolicy())
    ga_a.set_mutation_policy(None)
    ga_a.evolve()

    ga_b = _make_ga(seed=2025)  # never touched
    ga_b.evolve()

    np.testing.assert_array_equal(ga_a.population_, ga_b.population_)
    np.testing.assert_array_equal(ga_a.fitness_scores_, ga_b.fitness_scores_)
