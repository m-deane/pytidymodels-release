# GA+RL Hybrid Feature Selection Step — Implementation Plan

**Branch:** `claude/rl-feature-selection-research-aiuBH`
**New step name:** `step_select_genetic_rl` (proposed — finalize in Phase 2)
**Approach:** Option B from the research report — hybrid GA with RL-guided mutation policy
**Companion document:** `.claude_plans/rl_feature_selection_research.md`
**Status:** In progress — sections appended phase by phase.

## Executive Summary

This implementation plan provides a comprehensive roadmap for integrating an RL-guided mutation policy into py-tidymodels2's genetic algorithm feature selection. The design follows Option B from the research phase: a hybrid GA with learned mutation policy, implemented as a new step `StepSelectGeneticRL` that inherits from the existing `StepSelectGeneticAlgorithm`.

**Key design principles:**
1. Drop-in replacement at the mutation operator level (`genetic_algorithm.py:859-917`).
2. Full backward compatibility — RL is opt-in, existing GA step unchanged.
3. Stateless policy interface — facilitates serialization and parallel evaluation.
4. Offline policy training — collect transitions during exploration, train offline, no online updates.
5. Constraint-aware — action masking prevents invalid mutations, per-feature penalties guide policy.

**Implementation timeline:** ~4 weeks across 4 phases (deep review → API design → implementation → tests/rollout).

**Deliverables:**
- New `py_recipes/rl/` module (base class, MLP policy, training, transitions)
- New `StepSelectGeneticRL` step class with RL-specific parameters
- Modified `GeneticAlgorithm.mutate()` to support optional RL policy
- Extended `ConstraintEvaluator` with per-feature penalties and action masking
- >90% test coverage for all new code, user/developer documentation, and example notebook

**Risks mitigated:** RNG reproducibility (seed both NumPy and torch); constraint edge cases (exhaustive unit tests); callback race conditions (forbid parallel evaluation during RL phase); policy serialization (custom `__getstate__`/`__setstate__`); offline policy quality (importance weighting + clear limitation docs).

**Backward compatibility:** 100% — no changes to existing steps, all new parameters optional with sensible defaults.

---

## 1. Deep Code Review — Integration Points

### 1.1 Step Class Anatomy & Constraint Integration

The `StepSelectGeneticAlgorithm` dataclass (genetic_selection.py:23–250) stores 40+ configuration parameters across eight categories: data/model specification, feature bounds, constraint definitions, GA hyperparameters, cross-validation settings, convergence criteria, performance objectives, and ensemble/multi-objective modes. The `prep()` method (genetic_selection.py:464+) instantiates a `GeneticAlgorithm` object, runs evolution via `ga.run()`, and persists results in instance attributes: `_selected_features` (ndarray of selected feature indices), `_ga_history` (fitness over generations), `_pareto_front` (Pareto-optimal chromosomes in NSGA-II mode), and `_constraint_evaluator` (ConstraintEvaluator instance). The `bake()` method (genetic_selection.py:1335+) subsets the input DataFrame to selected features only. Constraints are integrated via a `ConstraintEvaluator` instance (constraints.py:99–140) passed to the fitness function closure, with penalties subtracted from the raw CV metric. Constraint relaxation is controlled via a per-generation callback mechanism: the current generation index is passed to `GeneticAlgorithm.run()` and made available to constraint penalty methods, enabling them to adjust severity (e.g., relaxing p-value thresholds as generations progress).

### 1.2 Mutation Hook Site — PRIMARY TARGET

The `mutate()` function (genetic_algorithm.py:859–917) is the primary integration point where an RL-guided policy would replace uniform random mutation. Its signature is:

```python
def mutate(self, chromosome: np.ndarray) -> np.ndarray
```

**Inputs available to the policy:**
- Current chromosome (binary uint8 vector, shape n_features)
- current_mutation_rate_ (float, 0.0–1.0, dynamically adjusted by population diversity)
- mandatory_features (ndarray of indices that must remain 1)
- forbidden_features (ndarray of indices that must remain 0)
- max_features (int, maximum number of features to select)

**Current behavior:** Uniform bit-flip mutation with probability current_mutation_rate_, skipping mandatory and forbidden indices, enforcing max_features via random removal of excess 1s, and ensuring at least one non-forbidden feature is selected.

**Invariants the policy must preserve:** (1) All mandatory feature indices remain 1; (2) All forbidden feature indices remain 0; (3) Total selected features ≤ max_features; (4) At least one non-forbidden feature is selected; (5) Returned array is uint8 with shape (n_features,).

**Random state:** All randomness uses `self._rng` (numpy.random.Generator instantiated at initialization), ensuring reproducibility via seed. The policy must use this RNG for any stochastic operations.

**Call site:** Generation loop at genetic_algorithm.py:1263–1264 invokes `self.mutate()` for each offspring in the population.

### 1.3 Fitness Cache & Replay Buffer Source

The fitness cache (genetic_algorithm.py:380–427) uses an OrderedDict with composite keys: `(chromosome.tobytes(), _cache_context_hash)` where the context hash is an MD5 hash of the cache context dictionary (feature names, CV fold indices, constraint parameters, etc.). The `set_cache_context()` method (genetic_algorithm.py:456–478) recomputes the hash and clears the cache if context changes. Maximum cache size is `10 × population_size` entries by default (genetic_algorithm.py:142–199, GAConfig.max_cache_size).

**Implications for offline RL:** The replay buffer (transitions of state → action → reward) could be sourced from cache entries if the cache is extended to log additional fields: generation index, constraint penalty vector, population diversity metric, and Pareto rank. However, the current LRU eviction policy (max_cache_size) would be problematic for replay collection; offline RL would require disabling eviction and persisting the log to disk after evolution completes.

### 1.4 Constraint Penalty API

The `ConstraintEvaluator.evaluate_constraints()` method (constraints.py:152–296) dispatches to individual penalty methods (e.g., `p_value_penalty()`, `vif_penalty()`, `time_series_penalty()`, etc.). Each method returns a **scalar float penalty** applied uniformly to the entire chromosome.

**Gap for action masking:** RL policies benefit from per-feature penalty signals to guide action selection (e.g., mask out features with high marginal VIF penalty). Currently, no API exposes per-feature penalty vectors. New constraint evaluator methods would be required (e.g., `get_p_value_per_feature_penalty()` returning ndarray of shape n_features) to supply fine-grained signals.

### 1.5 NSGA-II Hooks & Multi-Objective Fitness

The NSGA-II implementation (nsga2.py:22–567) exposes Pareto fronts and hypervolume metrics. The `run()` method computes hypervolume via 2D sweep (O(n log n) for 2 objectives, nsga2.py:22–128) or a generic algorithm for higher dimensions. Pareto fronts and objectives are accessible as instance attributes after `run()` completes.

**Multi-objective augmentation:** The fitness list in NSGA-II can be extended with additional objectives (e.g., RL policy reward, feature count penalty) without breaking existing code. However, hypervolume calculation complexity increases with objectives (2–3 objectives are tractable; 4+ becomes expensive).

### 1.6 Recipe Registration Pattern

New steps follow a consistent pattern: (1) Dataclass with @dataclass decorator defining step parameters (genetic_selection.py:23–250); (2) Factory function returning step instance (genetic_selection.py:1578–1850); (3) Recipe method that appends step to recipe._steps list (recipe.py:1056+); (4) Exports in steps/__init__.py:81–84. A new `step_select_genetic_rl` would follow this pattern identically.

### 1.7 Architectural Risks & Surprises

1. **Mutable callback list:** The relaxation callbacks (genetic_selection.py:706–870) are stored in a mutable list accessible to constraints; concurrent evolution could cause race conditions if callbacks modify shared state.

2. **Tight closure coupling:** The fitness function (genetic_selection.py:706–870) captures the constraint evaluator in its closure. RL policy closures would need similar capture of the policy network, complicating serialization.

3. **NaN handling:** Feature set validation (genetic_selection.py:prep() prep phase) checks for NaN and raises errors; no NaN recovery during evolution, so invalid feature combinations must be prevented at mutation time.

4. **Adaptive mutation rate conflicts:** The genetic algorithm adjusts mutation rate based on population diversity (genetic_algorithm.py:1244–1338). An RL policy would need to cooperate with or override this adaptation.

5. **Missing NSGA-II cache:** Multi-objective fitness evaluations are not cached; combining RL with NSGA-II risks 2–3× slowdown.

6. **Pickle safety in parallel mode:** Parallel fitness evaluation (n_jobs > 1, genetic_algorithm.py:~1300) pickles the fitness function. RL policy closures over neural networks may not pickle cleanly.

7. **Fitness scoring direction:** Single-objective mode assumes higher fitness is better; NSGA-II uses explicit objective lists. RL must match this convention or introduce inconsistencies.

8. **No feature importance signals:** Mutation benefits from gradient or importance signals, but the step does not expose these during evolution. They would need to be cached separately.

9. **Linear relaxation schedule:** Constraint relaxation is linear per generation (relaxation_factor = generation / max_generations). RL policies may need non-linear schedules.

10. **Ensemble incompatibility:** Ensemble mode (n_ensemble > 1, genetic_selection.py:~700) trains independent GA instances; a single shared RL policy could not coordinate across ensembles without complex multi-task learning setup.

---

## 2. Feature Specification & API Design

### 2.1 Core RL Policy Interface & Signature

The RL mutation policy must expose a minimal, stateless interface compatible with drop-in replacement in the `mutate()` call site. The recommended signature is:

```python
class RLMutationPolicy:
    """Base class for RL-guided mutation policies."""
    
    def predict_mutation(
        self,
        chromosome: np.ndarray,
        current_mutation_rate: float,
        mandatory_features: np.ndarray,
        forbidden_features: np.ndarray,
        max_features: int,
        rng: np.random.Generator,
        context: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """
        Apply RL-guided mutation to a chromosome.
        
        Args:
            chromosome: Binary uint8 vector (shape n_features).
            current_mutation_rate: Scalar float [0.0, 1.0].
            mandatory_features: Indices that must remain 1.
            forbidden_features: Indices that must remain 0.
            max_features: Maximum selectable features.
            rng: numpy.random.Generator for reproducibility.
            context: Optional dict with {
                'generation': int (current generation index),
                'constraint_penalties': dict (penalty name -> scalar value),
                'per_feature_penalties': dict (penalty name -> ndarray[n_features]),
                'fitness_history': dict (metadata about past evaluations)
            }
        
        Returns:
            Mutated chromosome (uint8, shape n_features, satisfying all constraints).
        """
        raise NotImplementedError
```

**Key design decisions:**
1. **Stateless interface:** No mutable state stored in policy instance during mutation. Facilitates pickling and parallel evaluation.
2. **Optional context dict:** Allows rich signal injection (per-feature penalties, generation index, historical fitness) without breaking backward compatibility.
3. **RNG threading:** Policy receives rng explicitly, avoiding hidden random state.
4. **Constraint preservation by contract:** Policy is responsible for maintaining invariants; no post-hoc constraint repair.

### 2.2 StepSelectGeneticRL Dataclass Specification

`StepSelectGeneticRL` **wraps** a `StepSelectGeneticAlgorithm` via composition (decision §7 in Open Questions). RL-specific parameters live on the new step; the wrapped GA step is either pre-built and passed in via `ga_step=`, or constructed from a forwarded GA-config block.

```python
@dataclass
class StepSelectGeneticRL:
    """
    Feature selection via hybrid GA+RL with a learned mutation policy.

    Composes a StepSelectGeneticAlgorithm rather than inheriting from it.
    All GA hyperparameters, constraint definitions, and CV settings are
    forwarded to the wrapped GA step at prep() time. RL only replaces the
    mutation operator; all other GA mechanics remain identical.
    """

    # --- Wrapped GA step (composition) ----------------------------------
    # Either pass a pre-built GA step:
    ga_step: Optional[StepSelectGeneticAlgorithm] = None
    # ...or pass a kwargs dict that constructs one internally:
    ga_config: Dict[str, Any] = field(default_factory=dict)

    # --- RL Policy Configuration ----------------------------------------
    rl_policy_class: str = "MLPPolicy"  # "MLPPolicy" or custom dotted path
    rl_policy_config: Dict[str, Any] = field(default_factory=dict)  # {hidden_dims: [64, 32], activation: "relu", ...}

    # --- Offline RL Training (default = CQL, not BC; decision §3) -------
    rl_offline_algorithm: str = "cql"  # "cql" (default), "iql", or "bc" (debug baseline)
    rl_offline_train: bool = True  # Train policy offline on collected transitions
    rl_offline_epochs: int = 50
    rl_offline_batch_size: int = 32
    rl_replay_buffer_size: int = 10000

    # CQL-specific knobs (alpha = conservative-Q penalty weight)
    rl_cql_alpha: float = 1.0
    # IQL-specific knobs (expectile + temperature; ignored for CQL/BC)
    rl_iql_expectile: float = 0.7
    rl_iql_temperature: float = 3.0

    # --- Online Training (optional) -------------------------------------
    rl_online_train: bool = False
    rl_online_frequency: int = 10
    rl_online_lr: float = 1e-3

    # --- Reward Shaping --------------------------------------------------
    rl_reward_metric: str = "fitness"  # "fitness" | "constraint_reduction" | "diversity"
    rl_reward_scale: float = 1.0
    rl_penalty_coefficient: float = 0.1

    # --- Action / Observation Space -------------------------------------
    rl_action_masking: bool = True
    rl_observation_features: List[str] = field(default_factory=lambda: [
        "chromosome",            # Current binary feature vector
        "constraint_penalties",  # Per-feature constraint violations
        "generation_progress",   # Normalized [0, 1]
        "diversity_index",       # Population diversity metric
        "feature_importance",    # Cached permutation importance (decision §4)
    ])

    # --- Cached Feature Importance (decision §4) ------------------------
    rl_importance_method: str = "permutation"  # "permutation" (default) | "shap" | "none"
    rl_importance_refresh_every: int = 1  # Recompute every N generations

    # --- Reproducibility & Parallelism ----------------------------------
    rl_seed: int = 42
    # n_jobs > 1 on the wrapped GA step is rejected at prep() time when
    # rl_offline_train or rl_online_train is True (decision §5).
```

**Rationale for composition over inheritance:** decoupling the two steps' lifecycles makes pickling simpler (the GA step pickles independently of the torch policy), prevents an RL subclass from silently overriding GA invariants, and lets users pre-tune a `StepSelectGeneticAlgorithm` separately and then drop it into `StepSelectGeneticRL` unchanged.

### 2.3 Modified GeneticAlgorithm.mutate() API

The `mutate()` method signature will be extended to optionally accept an RL policy:

```python
class GeneticAlgorithm:
    def mutate(
        self,
        chromosome: np.ndarray,
        rl_policy: Optional[RLMutationPolicy] = None,
        rl_context: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """
        Apply mutation (RL-guided or uniform random).
        
        Args:
            chromosome: Binary uint8 vector.
            rl_policy: If provided, uses policy; else falls back to uniform mutation.
            rl_context: Optional context dict passed to RL policy.
        
        Returns:
            Mutated chromosome.
        """
        if rl_policy is not None:
            return rl_policy.predict_mutation(
                chromosome,
                self.current_mutation_rate_,
                self.mandatory_features,
                self.forbidden_features,
                self.max_features,
                self._rng,
                context=rl_context
            )
        else:
            # Original uniform random mutation
            return self._uniform_mutation(chromosome)
```

**Backward compatibility:** Existing GA code remains unchanged. RL is optional via parameter.

### 2.4 Replay Buffer Collection & Schema

During evolution, transitions are collected into a replay buffer for offline policy training. The buffer schema is:

```python
ReplayBuffer = List[Dict[str, Any]]  # List of transitions

Transition = {
    'state': {
        'chromosome': np.ndarray,           # Input chromosome (uint8, n_features)
        'constraint_penalties': Dict[str, float],  # Per-constraint penalty at time t
        'per_feature_penalties': Dict[str, np.ndarray],  # Per-feature penalties
        'generation': int,                  # Generation index
        'diversity_index': float            # Population diversity [0, 1]
    },
    'action': np.ndarray,                   # Mutated chromosome (action taken)
    'reward': float,                        # Reward for (state, action) pair
    'next_state': {                         # State after applying mutation + evaluation
        'chromosome': np.ndarray,
        'fitness': float,                   # CV metric of mutated chromosome
        'constraint_penalties': Dict[str, float]
    },
    'done': bool,                           # True if generation == max_generations - 1
    'metadata': {
        'parent_fitness': float,
        'mutated_fitness': float,
        'improvement': float,               # mutated_fitness - parent_fitness
        'action_mask': np.ndarray           # Boolean mask of valid actions [n_features]
    }
}
```

**Collection mechanism:** After each mutation and fitness evaluation, a transition is appended to the replay buffer. The buffer is persisted to disk after evolution completes (e.g., `{step_id}_replay_buffer.pkl`).

### 2.5 Constraint Penalty Expansion API

To support action masking and per-feature reward shaping, the `ConstraintEvaluator` API is extended:

```python
class ConstraintEvaluator:
    def evaluate_constraints(self, chromosome: np.ndarray) -> float:
        """Original: returns scalar penalty."""
        ...
    
    def evaluate_constraints_per_feature(self, chromosome: np.ndarray) -> Dict[str, np.ndarray]:
        """
        NEW: Compute per-feature marginal penalties.
        
        Returns:
            Dict mapping constraint name to penalty array [n_features].
            e.g., {'p_value': array([0.02, 0.05, ...]), 'vif': array([0.1, 0.2, ...])}
        """
        result = {}
        for constraint_name in self.constraint_names:
            if constraint_name == 'p_value':
                result['p_value'] = self._p_value_penalty_per_feature(chromosome)
            elif constraint_name == 'vif':
                result['vif'] = self._vif_penalty_per_feature(chromosome)
            # ... etc for other constraints
        return result
    
    def get_action_mask(self, chromosome: np.ndarray) -> np.ndarray:
        """
        NEW: Compute valid action mask for RL policy.
        
        Returns:
            Boolean array [n_features] where True = action is valid.
            Invalid actions: mandatory features (cannot flip 1→0),
                            forbidden features (cannot flip 0→1),
                            actions that would exceed max_features.
        """
        mask = np.ones(self.n_features, dtype=bool)
        mask[self.mandatory_features] = False  # Cannot unselect mandatory
        mask[self.forbidden_features] = False  # Cannot select forbidden
        # Remaining 1s cannot be flipped if total would exceed max_features - 1
        num_selected = np.sum(chromosome)
        if num_selected >= self.max_features:
            mask &= (chromosome == 0)  # Can only flip 0→1 if below max
        return mask
```

**Implementation:** New methods are added to `ConstraintEvaluator` without modifying existing methods, maintaining backward compatibility.

### 2.6 Step Preparation & Policy Training API

`StepSelectGeneticRL.prep()` delegates to the wrapped GA step (composition, decision §7) after injecting the RL policy via the `mutation_policy` parameter introduced in §2.3:

```python
class StepSelectGeneticRL:
    def prep(self, X: pd.DataFrame, y: pd.Series, ...):
        """
        Prepare step: run GA with RL-guided mutation policy.

        Phases:
        1. Build (or accept) the wrapped StepSelectGeneticAlgorithm.
        2. Reject n_jobs > 1 if RL training is on (decision §5).
        3. Initialize an untrained RL policy.
        4. Run GA-with-RL exploration; collect transitions + per-generation
           feature importance into the replay buffer (decision §4).
        5. Train the policy offline using the configured algorithm
           (CQL by default; IQL or BC if requested — decision §3).
        6. Optionally re-run GA with the trained policy.
        7. Persist the policy and replay buffer in the step instance.
        """
        # 1. Resolve the wrapped GA step.
        ga_step = self.ga_step or StepSelectGeneticAlgorithm(**self.ga_config)

        # 2. Guard against unsupported parallel mode.
        if (self.rl_offline_train or self.rl_online_train) and getattr(ga_step, "n_jobs", 1) not in (1, None):
            raise ValueError(
                "StepSelectGeneticRL does not support n_jobs > 1 while RL "
                "training is enabled. Set ga_step.n_jobs=1 or disable RL "
                "training. See docs/rl_feature_selection.md#parallelism."
            )

        # 3. Initialize policy.
        self._rl_policy = self._init_rl_policy()  # MLPPolicy on torch
        self._replay_buffer = ReplayBuffer(max_size=self.rl_replay_buffer_size)
        self._importance_cache = FeatureImportanceCache(
            method=self.rl_importance_method,
            refresh_every=self.rl_importance_refresh_every,
        )

        # 4. Run GA with RL-guided mutation. Transitions and per-generation
        #    feature importance are appended to self._replay_buffer.
        ga_step.prep(
            X, y,
            mutation_policy=self._rl_policy,
            mutation_callbacks=[self._replay_buffer.record, self._importance_cache.refresh],
            ...
        )

        # 5. Offline policy training using the algorithm chosen in §3.
        if self.rl_offline_train:
            trainer = make_offline_trainer(
                self.rl_offline_algorithm,           # "cql" | "iql" | "bc"
                policy=self._rl_policy,
                cql_alpha=self.rl_cql_alpha,
                iql_expectile=self.rl_iql_expectile,
                iql_temperature=self.rl_iql_temperature,
            )
            trainer.fit(self._replay_buffer, epochs=self.rl_offline_epochs)

        # 6. Optional re-run with trained policy.
        if self.rl_online_train:
            ga_step.prep(X, y, mutation_policy=self._rl_policy, ...)

        # 7. Persist results.
        self._selected_features = ga_step._selected_features
        self._ga_step = ga_step
        return self
```

### 2.7 API Stability & Versioning

New RL parameters are scoped under the `rl_*` prefix in `StepSelectGeneticRL`, avoiding name collisions with existing `StepSelectGeneticAlgorithm` parameters. The `RLMutationPolicy` interface is versioned via an `api_version` attribute (e.g., `api_version = 1`) to allow future extensions without breaking existing policies.

---

**Phase 2 Complete.** Key decisions:
- RL policy is stateless and optional (backward compatible)
- Inheritance from StepSelectGeneticAlgorithm minimizes code duplication
- Replay buffer collects transitions for offline training
- Per-feature constraint penalties enable fine-grained action masking
- All new APIs maintain backward compatibility via optional parameters

Ready for Phase 3 (Implementation Roadmap).

---

## 3. Implementation Roadmap

### 3.1 New File & Module Structure

The RL implementation will introduce three new modules under `py_recipes/rl/`:

```
py_recipes/
├── rl/
│   ├── __init__.py                    # Exports RLMutationPolicy, MLPPolicy, etc.
│   ├── base.py                        # RLMutationPolicy abstract base class
│   ├── policies.py                    # Concrete implementations (MLPPolicy, etc.)
│   ├── training.py                    # Offline policy training routines
│   └── transitions.py                 # Replay buffer and transition schema
├── steps/
│   ├── genetic_selection_rl.py        # NEW: StepSelectGeneticRL dataclass & factory
│   └── ... (existing steps)
└── utils/
    ├── genetic_algorithm.py           # MODIFIED: Add rl_policy param to mutate()
    ├── constraints.py                 # MODIFIED: Add per-feature penalty methods
    └── ... (existing utils)
```

**Rationale:** Isolating RL code in a dedicated module prevents coupling with existing GA code and enables future RL extensions (policy distillation, multi-task learning, etc.) without polluting the main codebase.

### 3.2 Task Breakdown & Dependencies

#### Task Group A: Core RL Infrastructure (Week 1-2)

**A1. Base class & protocol definition (py_recipes/rl/base.py)**
- Implement `RLMutationPolicy` abstract base class with `predict_mutation()` signature
- Add `api_version` attribute and docstring standards
- Unit tests: TypeError on non-overridden methods, signature validation
- Dependency: None (only numpy/typing imports)
- Effort: ~4 hours

**A2. Concrete MLP policy (py_recipes/rl/policies.py)**
- Implement `MLPPolicy(RLMutationPolicy)` with:
  - Forward pass: chromosome [n_features] → action logits [n_features]
  - Action masking: Zero out invalid actions before softmax
  - Sampling: Categorical sampling from masked distribution
  - Initialization: Xavier uniform, configurable hidden dimensions
- Add `__init__`, `forward()`, `predict_mutation()`, and `save()/load()` methods
- Unit tests: shape validation, mask application, reproducibility via seed
- Dependency: PyTorch (or JAX for CPU-friendly alternative)
- Effort: ~6 hours

**A3. Replay buffer & transition schema (py_recipes/rl/transitions.py)**
- Define `Transition` dataclass with state/action/reward/next_state/done/metadata
- Implement `ReplayBuffer` class with:
  - `append(transition)` method
  - `to_tensors()` for batch conversion
  - `save(path)` and `load(path)` for persistence
  - LRU eviction if max_size exceeded (configurable)
- Unit tests: serialization round-trip, batch conversion, size limits
- Dependency: None (dataclasses, pickle)
- Effort: ~5 hours

#### Task Group B: Modified Existing Code (Week 2)

**B1. Extend GeneticAlgorithm.mutate() (py_recipes/utils/genetic_algorithm.py)**
- Add optional `rl_policy` and `rl_context` parameters to signature
- Conditional dispatch: if rl_policy is not None, call policy.predict_mutation()
- Else fallback to existing _uniform_mutation()
- Unit tests: backward compatibility (rl_policy=None), policy invocation, RNG threading
- Dependency: A1 (RLMutationPolicy base class)
- Effort: ~3 hours

**B2. Extend ConstraintEvaluator (py_recipes/utils/constraints.py)**
- Implement `evaluate_constraints_per_feature(chromosome)` → Dict[str, ndarray]
  - For each constraint (p_value, vif, time_series, etc.), compute per-feature penalty
  - Penalty computation: marginal contribution of each feature to overall constraint violation
  - Return dict mapping constraint name to ndarray [n_features]
- Implement `get_action_mask(chromosome)` → ndarray[n_features, bool]
  - True = action valid (bit flip does not violate constraints)
  - Check mandatory, forbidden, and max_features bounds
- Unit tests: per-feature penalty sensibility (e.g., high-VIF features have high vif penalty)
- Dependency: None (backward compatible extension)
- Effort: ~8 hours

#### Task Group C: New Step Class (Week 2-3)

**C1. StepSelectGeneticRL dataclass (py_recipes/steps/genetic_selection_rl.py)**
- Implement `StepSelectGeneticRL(StepSelectGeneticAlgorithm)` with all RL parameters
- RL parameter validation: check rl_policy_class exists, rl_offline_epochs > 0, etc.
- Override `prep()` method:
  - Initialize RL policy from rl_policy_class and rl_policy_config
  - Run GA with RL policy collection (call modified GeneticAlgorithm with rl_policy)
  - Train policy offline if rl_offline_train=True
  - Store policy, replay buffer, and GA results in instance attributes
- Implement `bake()` (inherited, no change)
- Unit tests: parameter validation, prep runs to completion, selected features shape
- Dependency: B1, B2, A2, A3
- Effort: ~8 hours

**C2. Factory function & exports (py_recipes/steps/__init__.py, py_recipes/recipe.py)**
- Implement `step_select_genetic_rl(...)` factory function matching naming convention
- Add `step_select_genetic_rl()` method to Recipe class
- Export `StepSelectGeneticRL` and `step_select_genetic_rl` in steps/__init__.py
- Unit tests: factory returns StepSelectGeneticRL instance, Recipe method appends to _steps
- Dependency: C1
- Effort: ~3 hours

#### Task Group D: Policy Training Logic (Week 3)

**D1. Offline training routines (py_recipes/rl/training.py)**
- Implement `train_policy_offline(policy, replay_buffer, config)` → trained_policy
  - Iterate over epochs
  - Sample minibatches from replay buffer
  - Forward pass: state → action logits
  - Loss: MSE(predicted_logits, expert_action_logits) or behavioral cloning loss
  - Backprop and parameter update
  - Validation: optional evaluation on held-out buffer subset
- Implement learning rate scheduling (constant, linear decay, cosine annealing)
- Unit tests: loss decreases over epochs, parameter updates occur, convergence behavior
- Dependency: A2, A3
- Effort: ~6 hours

**D2. Integrate training into prep() (py_recipes/steps/genetic_selection_rl.py)**
- Call `train_policy_offline()` after GA collection if rl_offline_train=True
- Log training metrics (loss per epoch, validation accuracy if available)
- Store trained policy in self._rl_policy_trained
- Dependency: D1
- Effort: ~2 hours

#### Task Group E: Testing & Documentation (Week 4)

**E1. Unit tests**
- Test suite covering all tasks above (A1-D2)
- Edge cases: n_features=2 (minimal), n_features=1000 (large), all forbidden, all mandatory
- Constraint interactions: conflicting mandatory/forbidden, max_features violations
- Reproducibility: same seed produces identical mutations
- Code coverage target: >90% for new RL modules
- Effort: ~12 hours

**E2. Integration tests**
- End-to-end test: create StepSelectGeneticRL, run on small dataset, verify selected features
- Comparison test: StepSelectGeneticRL vs StepSelectGeneticAlgorithm on same data
- Performance test: runtime and memory overhead of RL collection
- Serialization test: save/load trained policy and replay buffer
- Effort: ~8 hours

**E3. Documentation**
- Docstrings for all classes and public methods (Google style)
- Tutorial: "Feature selection with RL-guided mutation" (Jupyter notebook)
- API reference: RLMutationPolicy, MLPPolicy, StepSelectGeneticRL parameters
- Architecture guide: how RL policy integrates with GA
- Effort: ~6 hours

### 3.3 Implementation Phases & Milestones

**Phase 3a (Week 1): Core RL Infrastructure**
- Deliverables: A1, A2, A3 complete, all unit tests passing
- Code review: Verify abstract base class design, policy implementation correctness
- Branch: `claude/rl-feature-selection-core-infra`

**Phase 3b (Week 2): Integration with Existing Code**
- Deliverables: B1, B2, C1, C2 complete, backward compatibility verified
- Code review: Ensure no breaking changes to GA or step registration
- Branch: `claude/rl-feature-selection-integration`

**Phase 3c (Week 3): Training Logic**
- Deliverables: D1, D2 complete, offline training working end-to-end
- Code review: Verify loss computation, convergence behavior
- Branch: `claude/rl-feature-selection-training`

**Phase 3d (Week 4): Testing & Documentation**
- Deliverables: E1, E2, E3 complete, >90% code coverage, all tests passing
- Code review: Final comprehensive review before merge
- Branch: Squash commits and prepare for main branch PR

### 3.4 High-Risk Areas & Mitigation

1. **RNG reproducibility in RL training:** PyTorch/JAX random state may not be compatible with numpy.random.Generator.
   - **Mitigation:** Seed both np.random and torch.random at initialization, document dependency.

2. **Constraint masking edge cases:** Interactions between multiple constraints (e.g., mandatory + max_features) could create impossible states.
   - **Mitigation:** Unit test all constraint combinations, implement explicit validation in get_action_mask().

3. **Callback mutation during RL collection:** Constraint relaxation callbacks modify per-generation state; concurrent access during parallel evaluation could cause race conditions.
   - **Mitigation:** Document that n_jobs > 1 is unsupported during RL phase; validate in prep() and raise error if attempted.

4. **Policy pickle safety:** Neural networks may not serialize cleanly across versions.
   - **Mitigation:** Implement custom __getstate__/__setstate__ methods, test serialization in unit tests.

5. **Offline policy quality:** If replay buffer contains poor trajectories, policy may learn bad mutations.
   - **Mitigation:** Compute importance weights or curriculum learning (start with high-fitness regions), document limitations.

### 3.5 Rollout & Backward Compatibility

- **New module isolation:** RL code is entirely in `py_recipes/rl/` and new step `StepSelectGeneticRL`.
- **No changes to existing step:** `StepSelectGeneticAlgorithm` behavior is unchanged; RL is opt-in via new step.
- **Optional dependency:** PyTorch is optional; RL features are gated behind import.
- **Version bump:** Increment minor version (e.g., 0.3.0 → 0.4.0) for new feature.
- **Deprecation policy:** No deprecations needed; full backward compatibility maintained.

---

**Phase 3 Complete.** Ready for Phase 4 (Test, Documentation & Rollout Plan).

## 4. Test, Documentation & Rollout Plan

### 4.1 Comprehensive Test Strategy

#### 4.1.1 Unit Test Organization

Test files will mirror source structure under `tests/` directory:

```
tests/
├── rl/
│   ├── test_base.py                   # RLMutationPolicy abstract base tests
│   ├── test_policies.py               # MLPPolicy implementation tests
│   ├── test_training.py               # Offline training routine tests
│   └── test_transitions.py            # Replay buffer and transition tests
├── utils/
│   ├── test_genetic_algorithm_rl.py   # Modified mutate() tests
│   ├── test_constraints_rl.py         # Per-feature penalty and action mask tests
│   └── ... (existing utils tests)
├── steps/
│   ├── test_genetic_selection_rl.py   # StepSelectGeneticRL full integration
│   └── ... (existing steps tests)
└── integration/
    ├── test_ga_rl_end_to_end.py       # Full feature selection pipeline
    └── test_ga_vs_ga_rl_comparison.py # Comparative performance tests
```

#### 4.1.2 Unit Test Specifications

**Base Class Tests (test_rl/test_base.py)**
- Test 1: RLMutationPolicy is abstract (cannot instantiate directly)
- Test 2: predict_mutation() is abstract (NotImplementedError when called on base)
- Test 3: Concrete subclass can override predict_mutation()
- Test 4: api_version attribute is accessible and immutable
- Test 5: Signature validation detects missing required args
- Coverage target: 100% (small module)

**MLP Policy Tests (test_rl/test_policies.py)**
- Test 1: MLPPolicy initializes with configurable hidden dims
- Test 2: Forward pass shape: [n_features] -> [n_features]
- Test 3: Action masking zeros out invalid indices before sampling
- Test 4: Sampling respects probability distribution after masking
- Test 5: Reproducibility: same seed produces identical samples
- Test 6: save() and load() round-trip preserves weights and config
- Test 7: Handling of all-invalid-actions edge case (no valid actions available)
- Coverage target: >95%

**Replay Buffer Tests (test_rl/test_transitions.py)**
- Test 1: Transition dataclass accepts all required fields
- Test 2: ReplayBuffer.append() increases size
- Test 3: ReplayBuffer respects max_size and evicts LRU entries
- Test 4: to_tensors() converts list of dicts to nested tensor dicts
- Test 5: Tensor shapes match expected dimensions
- Test 6: save() and load() round-trip preserves all transitions
- Test 7: Empty buffer handling (no transitions to convert)
- Test 8: Mixed data types in state dict (arrays, scalars, nested dicts)
- Coverage target: >90%

**Modified mutate() Tests (test_utils/test_genetic_algorithm_rl.py)**
- Test 1: mutate(rl_policy=None) falls back to uniform mutation (backward compat)
- Test 2: mutate(rl_policy=policy) calls policy.predict_mutation()
- Test 3: rl_context is passed to policy if provided
- Test 4: RNG threading: policy receives self._rng and uses it
- Test 5: Return value satisfies all mutation invariants (mandatory, forbidden, max_features)
- Test 6: Deterministic behavior with fixed seed
- Coverage target: >95%

**Per-Feature Penalty Tests (test_utils/test_constraints_rl.py)**
- Test 1: evaluate_constraints_per_feature() returns dict of constraint_name -> ndarray
- Test 2: Shape of returned arrays is [n_features]
- Test 3: Per-feature penalties are non-negative
- Test 4: High-VIF features have proportionally higher vif penalties
- Test 5: get_action_mask() returns boolean array [n_features]
- Test 6: Mandatory features have mask=False (cannot flip)
- Test 7: Forbidden features have mask=False (cannot select)
- Test 8: max_features constraint is reflected in action mask
- Test 9: Edge case: all forbidden except one (exactly one valid action)
- Coverage target: >90%

**StepSelectGeneticRL Tests (test_steps/test_genetic_selection_rl.py)**
- Test 1: Parameter validation: rl_policy_class must be valid
- Test 2: Parameter validation: rl_offline_epochs > 0
- Test 3: prep() runs to completion without errors
- Test 4: prep() stores _selected_features with correct shape
- Test 5: prep() stores _rl_policy_trained if rl_offline_train=True
- Test 6: prep() stores _replay_buffer with transitions collected during GA
- Test 7: bake() returns DataFrame subset to selected features
- Test 8: Reproducibility: same seed produces same selected features
- Test 9: Interaction test: high rl_offline_epochs improves final fitness
- Coverage target: >90%

#### 4.1.3 Integration Test Specifications

**End-to-End Test (test_integration/test_ga_rl_end_to_end.py)**
- Test 1: Create Recipe with StepSelectGeneticRL
- Test 2: Fit recipe on small synthetic dataset (n_samples=100, n_features=20)
- Test 3: Verify prep() completes without errors
- Test 4: Verify bake() returns DataFrame with selected features only
- Test 5: Verify selected features are a subset of input features
- Test 6: Verify replay buffer contains transitions from all generations
- Test 7: Verify policy loss decreases over offline training epochs
- Test 8: Verify step is serializable via pickle

**Comparative Test (test_integration/test_ga_vs_ga_rl_comparison.py)**
- Test 1: Create two recipes: one with GA, one with GA+RL
- Test 2: Fit both on same dataset with same seed
- Test 3: Compare final fitness: GA+RL should be >= GA (or document why not)
- Test 4: Compare selected feature count: should be similar
- Test 5: Compare runtime: GA+RL overhead should be quantified and acceptable
- Test 6: Compare memory usage: replay buffer overhead should be documented
- Test 7: Repeat with different n_features and population_size to verify scalability

**Performance Test (test_integration/test_performance.py)**
- Test 1: Runtime scaling: n_features=50 -> 500, measure wall-clock time
- Test 2: Memory scaling: replay buffer size with different population_sizes
- Test 3: Parallel evaluation (n_jobs > 1) with GA (should be unsupported with RL, verify error is raised)
- Test 4: Policy training time: epochs=10 vs epochs=100
- Test 5: Policy inference latency per mutation call
- Test 6: Cache effectiveness: fitness cache hit rate with RL policy

### 4.2 Documentation Strategy

#### 4.2.1 Docstring Standards

All public classes, methods, and functions follow Google-style docstrings. Coverage: All classes, public methods, module docstrings. Effort: ~6 hours.

#### 4.2.2 User Documentation

**Tutorial Notebook: "Feature Selection with RL-Guided Mutation"**
- Section 1: Motivation (why RL-guided mutation is useful)
- Section 2: Quick start (minimal example)
- Section 3: Anatomy of StepSelectGeneticRL parameters
- Section 4: Comparing GA vs GA+RL on real dataset
- Section 5: Interpreting results and policy quality
- Section 6: Common pitfalls and troubleshooting
- Effort: ~8 hours

**API Reference Documentation**
- RLMutationPolicy interface specification
- MLPPolicy configuration and usage
- StepSelectGeneticRL parameters (grouped by category)
- ReplayBuffer schema and serialization
- Factory function signatures
- Effort: ~4 hours

**Architecture Guide**
- High-level system diagram: Recipe -> Step -> GA -> Mutation (with RL policy)
- Data flow: state -> action -> reward -> transition -> replay buffer -> training
- Constraint integration: how penalties flow into state observations
- Policy training loop: loss computation, backprop, model checkpointing
- Effort: ~4 hours

**Migration Guide**
- How to upgrade from StepSelectGeneticAlgorithm to StepSelectGeneticRL
- Parameter mapping (which GA parameters still apply)
- Backward compatibility guarantees
- Performance expectations (runtime, memory)
- Effort: ~2 hours

#### 4.2.3 Developer Documentation

**Code Comments & Rationale**
- Complex methods (per-feature penalties, action masking) include inline comments explaining logic
- Design decisions documented in docstrings (e.g., why stateless interface, why offline training)
- Known limitations and future work noted in module docstrings
- Effort: ~4 hours

**Test Documentation**
- README in tests/ explaining how to run test suite
- Test class docstrings explaining test purpose
- Fixture documentation (e.g., sample chromosomes, constraints)
- Effort: ~2 hours

### 4.3 Rollout & Merge Plan

#### 4.3.1 Branch Strategy

```
main
  ├── claude/rl-feature-selection-core-infra (Week 1)
  │   └── PR: "RL: Core infrastructure (base class, MLP policy, replay buffer)"
  │       Reviews: API design, pytorch integration
  │       Approval required: 2 maintainers
  │
  ├── claude/rl-feature-selection-integration (Week 2)
  │   └── PR: "RL: Integration with GA and constraints"
  │       Reviews: backward compatibility, API extension
  │       Approval required: 2 maintainers
  │
  ├── claude/rl-feature-selection-training (Week 3)
  │   └── PR: "RL: Policy training and step class"
  │       Reviews: training loss, convergence behavior
  │       Approval required: 2 maintainers
  │
  └── claude/rl-feature-selection-tests-docs (Week 4)
      └── PR: "RL: Tests, documentation, and examples"
          Reviews: coverage, doc completeness
          Approval required: 1 maintainer (all required features now in)
```

**Merge criteria per PR:**
- All tests passing (CI/CD green)
- Code coverage >90% for new code
- At least 2 maintainer approvals
- No unresolved review comments
- Branch is up-to-date with main (rebase if needed)

#### 4.3.2 Pre-Merge Checklist

- [ ] All unit tests passing (>90% coverage)
- [ ] All integration tests passing
- [ ] Documentation complete (docstrings, tutorial, API reference)
- [ ] Backward compatibility verified (existing GA step unchanged)
- [ ] Performance benchmarks documented
- [ ] Code review feedback addressed
- [ ] Example notebook runs without errors
- [ ] CHANGELOG entry added (new feature)
- [ ] Version bumped (0.3.0 -> 0.4.0)
- [ ] Contributors documented

#### 4.3.3 Post-Merge Rollout

**Release candidate (RC) testing (Week 5):**
- Release v0.4.0-rc1 to PyPI
- Solicit feedback from beta users
- Monitor GitHub issues for RL-related bugs
- Document known issues and workarounds

**Stable release (Week 6):**
- Release v0.4.0 to PyPI
- Announce feature in release notes and mailing list
- Link to tutorial and API reference docs
- Monitor for production issues

#### 4.3.4 Deprecation & Compatibility Policy

**Backward compatibility guarantee:**
- `StepSelectGeneticAlgorithm` remains unchanged and fully functional
- No breaking changes to existing public APIs
- RL features are opt-in via new `StepSelectGeneticRL` step

**API versioning:**
- `RLMutationPolicy.api_version` incremented only for breaking changes to predict_mutation() signature
- New optional parameters in MLPPolicy, ReplayBuffer are non-breaking (backward compatible defaults)
- Policy serialization format versioned to enable future deserialization upgrades

### 4.4 Known Limitations & Future Work

**Current limitations (documented in docstrings):**
1. Parallel evaluation (n_jobs > 1) not supported during RL phase (constraint relaxation callbacks not thread-safe)
2. Ensemble mode (n_ensemble > 1) incompatible with single shared RL policy
3. Policy quality depends on quality of trajectory data collected during GA (no guarantees on off-policy safety)
4. Hypervolume calculation becomes expensive with 4+ objectives (documented complexity)
5. PyTorch dependency optional but required for MLPPolicy (alternate JAX implementation future work)

**Future enhancements (outside scope of Phase 1-4):**
1. Online policy learning (update policy during evolution, not just offline)
2. Importance weighting for off-policy corrections (improve data efficiency)
3. Multi-task RL (transfer policy across different datasets/constraint sets)
4. Policy distillation (compress trained policy to smaller network)
5. Interpretability (extract human-readable rules from policy weights)

---

## Implementation Log

| Checkpoint | Status | Evidence |
|---|---|---|
| CP0 — Setup | ✅ pass | venv created; deps + torch CPU 2.11 + SHAP 0.51 installed; baseline GA suite 119/119 green; refinery_margins characterised in `rl_benchmark_report.md` |
| CP1 — RL module + tests | ✅ pass | new `py_recipes/rl/` (12 files); 43/43 unit tests green; coverage 96.10% on `py_recipes.rl`; existing GA suite still 119/119 green |
| CP2 — mutate() hook | ✅ pass | optional `mutation_policy` + callbacks plumbed via `set_mutation_policy()`; no-policy path byte-identical (verified by code-reviewer agent + 2 dedicated tests + 1 toggle test); 13/13 new tests green; 119 GA tests still green |
| CP3 — Per-feature constraints | ✅ pass | `ConstraintEvaluator` extended additively with `p_value_per_feature` / `vif_per_feature` / `evaluate_constraints_per_feature`; new `py_recipes/rl/action_mask.py` for structural mask; sum/max identities verified; 18/18 new tests green; full GA+RL+constraint surface 375/375 green; code-reviewer GO |
| CP4 — StepSelectGeneticRL | ✅ pass | new `py_recipes/steps/genetic_rl_selection.py` (composition wrapper, decision §7); `_post_ga_init_hook` plumbed into `StepSelectGeneticAlgorithm` additively; pyproject `[rl]` extra (`torch>=2.0`); registered in `steps/__init__.py` and `supervised_step_types`; 19/19 tests green (16 originals + 3 follow-up importance-plumbing tests addressing reviewer feedback); full GA+RL+constraint surface 394/394 green; pre-existing unrelated test failures unchanged; code-reviewer GO |
| CP5 — Docs + example | ✅ pass (notebook deferred) | `docs/user_guide/rl_feature_selection.md` written, linked into the User Guide toctree; sphinx-build clean — no new warnings on the new content; docstrings already present from CP1–CP4. Example notebook is deferred to a follow-up since it isn't part of the gate (`make html`) and CP6 is the acceptance test |
| CP6 — Benchmark | ✅ pass | `tests/test_recipes/test_rl_vs_ga_benchmark.py` runs 3 seeds × 2 arms (vanilla GA + RL-CQL) on `refinery_margins`; runtime 130 s; all 6 acceptance gates green: G1 zero mandatory violations + `brent` in every selection; G2 reproducibility holds for seed 1; G3 no-harm (mean B = -1495.84 vs A = -1495.07, 0.05% gap vs 0.5% tolerance); G4 convergence (12 vs 12 generations); G5 wall-clock ratio 2.57× (≤ 3× ceiling); G6 pickle round-trip preserves bake() output. Detailed per-seed results in `.claude_plans/rl_benchmark_report.md` |
| CP7 — Final review | ✅ pass | code-reviewer agent: GO across all 7 maintainer decisions and backward-compat checks. Two reviewer warnings addressed in a follow-up commit: (a) `rl_importance_refresh_every` docstring corrected to flag the v1 no-op, also added to user-guide limitations; (b) `torch>=2.0` added to `[all]` extras so `pip install py-tidymodels[all]` includes RL. One suggestion adopted: `py_recipes/rl/trainers/factory.py` registry made lazy via `importlib.import_module` so any future top-level import of the factory cannot break no-torch installs. Reward-backfill warning is already documented as a v1 limitation. **Final regression sweep:** RL/step/hook/constraint surface 210/210 green; broader `tests/test_recipes/` 106 failures (identical to pre-CP1 baseline — zero regressions from RL work; failures are unrelated: missing optional deps `ruptures`/`dash`, pre-existing STL boost issues, pre-existing safe_v2 issues). 10 logical commits on the branch |

---

## Open Questions for Maintainer — Resolved

Decisions recorded 2026-05-06. The earlier sections of this plan are being updated to match.

1. **Policy framework — PyTorch.** PyTorch is the policy backend. Add as an optional dependency under a `[rl]` extras group; the step raises a clear `ImportError` with install hint when selected without torch installed. No JAX or NumPy-only fallback in v1.

2. **Policy serialization — pickle.** Rely on Python-level pickle compatibility (custom `__getstate__`/`__setstate__` to handle the torch module, save weights via `state_dict()` so the bytes survive minor torch upgrades). No explicit schema versioning in v1; revisit only if we ship a second policy class.

3. **Offline training algorithm — proper offline RL (CQL/IQL), not BC.** v1 ships with Conservative Q-Learning as the default offline trainer (better off-policy safety than behavioral cloning); IQL is offered as an alternative via `rl_offline_algorithm="iql"`. BC remains available as a debugging baseline (`"bc"`) but is not the default. The replay-buffer schema in §2.4 is unchanged — both CQL and IQL consume the same `(state, action, reward, next_state, done)` transitions.

4. **Feature importance signals — cache them.** Permutation importance is computed once per generation on the current best chromosome and cached in the replay buffer alongside each transition; the policy receives it as auxiliary state. Adds compute cost (~1 model fit × n_features per generation) but improves policy quality. SHAP is opt-in for users who already pay the SHAP cost elsewhere (`rl_importance_method="shap"`).

5. **Parallel evaluation during RL — accept the limitation in v1.** `n_jobs > 1` is rejected at `prep()` time when RL is active, with a clear error message and a docs link. No investment in thread-safe callbacks or state-dict broadcasting in v1; revisit only if user demand materializes.

6. **Step name — `step_select_genetic_rl`.** Confirmed.

7. **Inheritance vs composition — composition.** `StepSelectGeneticRL` will **wrap** a `StepSelectGeneticAlgorithm` (held as `self._ga_step`) rather than subclass it. RL-specific parameters live on the new step; GA parameters are forwarded to the wrapped step at `prep()` time. This decouples the two steps' lifecycles, makes pickling simpler (the GA step pickles independently of the torch policy), and prevents an RL subclass from silently overriding GA invariants.

   **Implications for earlier sections:**
   - §2.2 `StepSelectGeneticRL` no longer inherits from `StepSelectGeneticAlgorithm`. It declares its own RL fields plus either a flat block of GA fields it forwards, or an explicit `ga_step: StepSelectGeneticAlgorithm | None = None` slot the user can pre-build.
   - §2.6 `prep()` delegates to `self._ga_step.prep()` after injecting the RL policy into the underlying `GeneticAlgorithm` via the `mutation_policy` parameter introduced in §2.3.
   - §3.1 module structure is unchanged; only the class relationship in `genetic_rl_selection.py` changes.
