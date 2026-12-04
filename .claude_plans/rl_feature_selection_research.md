# Reinforcement Learning for Genetic Feature Selection — Research Report

**Branch:** `claude/rl-feature-selection-research-aiuBH`
**Target step:** `step_select_genetic_algorithm` in `py_recipes/steps/genetic_selection.py`
**Status:** In progress — sections appended phase by phase.

## Executive Summary

This report investigates how reinforcement learning could improve feature selection in `step_select_genetic_algorithm` (`py_recipes/steps/genetic_selection.py:1578`). The existing GA uses binary chromosome encoding, supports NSGA-II multi-objective optimization, and enforces 8 categories of soft-penalty constraints; Phase 1 identified five plug-in points where heuristics could be replaced by learned policies. Phase 2 surveyed the RL-for-feature-selection literature (12 papers, 2016–2026) and mapped seven algorithm families against the cost profile of CV-driven fitness. Phase 3 proposed three integration designs ordered by invasiveness: (A) contextual bandit for adaptive operator selection inside the existing GA, (B) hybrid GA+RL with a learned mutation policy, (C) a pure-RL sibling step. **The recommendation is Option A for v1**: a DYTS/LinUCB bandit chooses crossover/mutation/selection settings per generation. It adds no new dependencies, cannot regress the existing GA contract (it only picks among already-supported operators), is compatible with NSGA-II via hypervolume-delta reward, and produces the telemetry needed to decide whether Option B is worth a `torch` dependency later. Phased rollout: prototype in `py_recipes/utils/rl_operator_selector.py` (~260 LOC) + minimal hooks → tests in `tests/test_recipes/test_rl_operator_selection.py` → docs and a new `examples/43_rl_operator_selection_demo.ipynb`. Six open questions are listed for the user to resolve before implementation begins.

---

## 1. Current Implementation

### Encoding
Individual chromosomes are **binary bit vectors** of length `n_features`, where bit `i = 1` indicates feature `i` is selected, and `i = 0` indicates exclusion (py_recipes/steps/genetic_selection.py:1222, genetic_algorithm.py:426). Mandatory features are always set to 1; forbidden features to 0 (genetic_algorithm.py:888–894). Constraints are enforced at initialization and mutation to ensure min_features ≤ selected count ≤ max_features (genetic_algorithm.py:431–454, 902–915).

### GA Loop
**Pseudocode for one generation** (genetic_algorithm.py:1244–1333):
1. **Selection**: Call `select_parent()` twice using configured method (tournament, roulette, rank, or SUS) to pick two parent chromosomes from the population based on fitness scores.
2. **Crossover**: Apply crossover (single-point, two-point, or uniform) with probability `crossover_rate` to generate two offspring.
3. **Mutation**: Bit-flip mutation on each offspring with probability `mutation_rate`, respecting mandatory/forbidden indices and max_features constraints.
4. **Evaluation**: Call `evaluate_population()` on new offspring in parallel (optional joblib) or sequentially, using fitness cache to skip redundant evaluations (genetic_algorithm.py:403–454).
5. **Replacement & Elitism**: Apply elitism by preserving top `elitism × population_size` individuals from old generation into worst individuals of new generation (genetic_algorithm.py:919–959).
6. **Diversity management** (optional): If enabled, calculate population diversity and apply fitness sharing if diversity drops below threshold, temporarily replacing fitness scores for selection in the next generation (genetic_algorithm.py:1280–1303).
7. **Convergence check**: Stop early if best fitness improvement drops below `convergence_threshold` for `convergence_patience` generations, or reach max generations.

### Fitness Evaluation
**Model fitness** is computed via cross-validation (CV) across specified folds (genetic_algorithm.py calls create_model_fitness_evaluator() and create_raw_fitness_evaluator()). For each chromosome's feature subset:
1. Build a formula `outcome ~ feature1 + feature2 + ...` from selected features.
2. For each CV fold: fit the model on training fold using Parsnip's model spec, predict on test fold.
3. Compute the specified metric (rmse, mae, r_squared, accuracy, f1, auc_roc, log_loss, brier_score, or custom callable; model_fitness.py:206–318).
4. Average metric across folds; transform to higher-is-better (negate for minimization metrics, py_recipes/steps/genetic_selection.py:1335+).
5. **Caching**: If `cache_fitness=True`, store (chromosome_bytes, context_hash) → fitness in an OrderedDict LRU cache (max_cache_size=10×population_size) to skip re-evaluation of duplicates (genetic_algorithm.py:380–427, set_cache_context() invalidates on metric/data/fold changes).

CV types supported: 'timeseries' (default, TimeSeriesSplit prevents temporal leakage), 'blocked' (TimeSeriesSplit with gap between train/test), 'kfold' (shuffled KFold for non-temporal data; model_fitness.py:68–100).

### NSGA-II Objectives
When `use_nsga2=True`, the step optimizes up to 3 objectives simultaneously using NSGA-II (nsga2.py:342–). Default objectives: `['performance', 'sparsity']`. Supported objective functions:
- **'performance'**: The primary fitness metric (RMSE, R², etc.; minimization by convention).
- **'sparsity'**: Number of selected features (minimize to reduce model complexity). Computed as `np.sum(chromosome)`.
- **'cost'**: Total cost of selected features if `feature_costs` dict is provided. Computed as `sum(feature_costs[f] for f in selected_features)`.

Multi-objective fitness function is a list of three callables, each returning a scalar (nsga2.py:388–396, evaluate_population:458–478). NSGA-II maintains a Pareto front via fast non-dominated sorting (nsga2.py:505–567) and crowding distance (nsga2.py:569–). Final solution selected from Pareto front via `nsga2_selection_method`: 'knee_point' (elbow detection), 'min_features', 'best_performance', or 'index'.

### Constraints
Constraints are evaluated as **soft penalties** (multiplied by a relaxation factor) and subtracted from fitness; solutions violating constraints may still be selected if they score well (constraints.py:152+). Supported constraint types and enforcement strategy:

1. **Statistical**: `p_value` (penalize features with high p-values; Bonferroni/FDR correction), `coef_stability` (penalize unstable coefficients across CV folds; correlation or CV-based), `vif` (penalize multicollinearity, soft or hard exclusion), `effect_size` (penalize low Cohen's f²), `outcome_correlation` (penalize low correlation to outcome).

2. **Structural**: `feature_groups` (enforce group membership rules), `mutual_exclusion` (penalize features selected together), `conditional_inclusion` (penalize if feature A is selected without B).

3. **Robustness** (original): `redundancy` (penalize highly correlated feature pairs), `bootstrap_stability` (penalize features unstable across bootstrap resamples), `monotonicity` (penalize non-monotonic relationships).

4. **Time Series**: `max_lag_depth` (penalize deeply-lagged features), `stationarity` (ADF/KPSS tests, penalize non-stationary), `forecast_horizon_alignment` (penalize features unavailable at prediction time).

5. **Information-Theoretic**: `min_mutual_information` (penalize low MI with outcome), `max_feature_entropy` (penalize noisy features), `conditional_independence` (penalize redundant pairs).

6. **Interpretability**: `feature_name_patterns` (include/exclude by regex), `coefficient_magnitude_bounds` (enforce coefficient bounds/sign).

7. **Robustness** (advanced): `outlier_influence` (Cook's D sensitivity), `distribution_shift_sensitivity` (KS/PSI drift), `variance_stability` (unstable variance over time), `scale_sensitivity` (scale-dependent coefficients).

8. **Causal/Fairness**: `causal_ordering` (enforce DAG-based dependencies), `protected_attributes` (forbid sensitive attributes).

All penalties are multiplied by a `relaxation_factor` that optionally increases from generation `relax_constraints_after` onward (relaxation_rate per generation; genetic_selection.py:126–130) to escape local optima when constraints are too restrictive.

### Public API
**`step_select_genetic_algorithm(recipe, ...)`** (genetic_selection.py:1578–1631). Full kwarg list:

- **Data**: `outcome`, `model`, `columns` (selector for candidate features)
- **Optimization**: `metric` (string or callable), `maximize` (bool), `top_n` (exact count, triggers ablation), `min_features`, `max_features`
- **Constraints**: `constraints` (dict of {type: {params}}), `mandatory_features`, `forbidden_features`, `feature_costs`, `max_total_cost`, `cost_weight`, `sparsity_weight`
- **Initialization**: `warm_start` (None/'importance'/'low_correlation'/ndarray)
- **GA parameters**: `population_size`, `generations`, `mutation_rate`, `crossover_rate`, `elitism`, `tournament_size`, `crossover_method` (single_point/two_point/uniform), `selection_method` (tournament/roulette/rank/sus), `initial_selection_rate`
- **CV**: `cv_folds`, `cv_type` (timeseries/blocked/kfold), `cv_gap`
- **Convergence**: `convergence_threshold`, `convergence_patience`, `adaptive_mutation`, `adaptive_crossover`, `relax_constraints_after`, `relaxation_rate`
- **Performance**: `n_jobs`, `cache_fitness`, `maintain_diversity` (fitness sharing), `diversity_threshold`, `fitness_sharing_sigma`
- **Ensemble**: `n_ensemble` (# GA runs), `ensemble_strategy` (voting/union/intersection), `ensemble_threshold`
- **Multi-objective**: `use_nsga2` (bool), `nsga2_objectives` (list of 2–3 objective names), `nsga2_selection_method`, `nsga2_selection_index`
- **Other**: `nan_handling` (error/drop/impute), `random_state`, `verbose`, `skip`, `id`

### RL Plug-in Points
**Five decision points where an RL policy or bandit could replace fixed heuristics:**

1. **Selection method choice** (genetic_algorithm.py:531–627). Currently fixed at initialization (`selection_method ∈ {tournament, roulette, rank, sus}`). RL could learn to switch methods per generation based on population diversity and convergence rate. Reward signal: improvement in best fitness or Pareto hypervolume per generation. State: diversity, convergence stagnation count, population entropy.

2. **Crossover method & rate** (genetic_algorithm.py:772–857, current_crossover_rate_). Currently fixed or adaptive only by diversity. RL could learn when to apply single-point vs. uniform crossover and dynamically adjust crossover_rate to balance exploration (high rate, more mixing) vs. exploitation (low rate, preserve good solutions). Reward: fitness improvement or hypervolume; penalize divergence from best.

3. **Mutation rate tuning** (genetic_algorithm.py:859–917, current_mutation_rate_). Currently fixed or adaptive by diversity. RL could learn instance-specific mutation rates (per feature or per generation) accounting for problem hardness, constraint violations, and stagnation. State: feature importance distribution, constraint violation frequency, recent fitness improvements. Reward: exploration vs. exploitation trade-off.

4. **Constraint relaxation scheduling** (genetic_algorithm.py generation_callback; genetic_selection.py:126–130). Currently linear relaxation starts at fixed generation. RL could learn when to relax constraints (and by how much) based on convergence stagnation, constraint satisfaction rate, and performance trade-offs. Reward: balance feasibility (constraint satisfaction) with performance gains.

5. **Tournament size & parent selection intensity** (genetic_algorithm.py:517–529, tournament_size). Currently fixed. RL could learn optimal tournament size per generation—small sizes for exploration (weaker selection pressure), large sizes for exploitation (strong elitism). Reward: fitness progress; penalize over-convergence. State: population variance, best-to-average fitness ratio, generation count.

---

---

## 2. Literature & Approaches

### 2.1 MDP Formulations for Feature Selection

Treating feature selection as a sequential decision problem requires defining three components: a state space that describes "where we are" in the search, an action space that encodes moves through the feature subset lattice, and a reward function that shapes learning toward both predictive quality and parsimony.

**State representations.** The most direct state is the current binary feature mask — a vector of length `n_features` where each bit records whether a feature is currently in the candidate subset. This works cleanly with DQN and policy gradient methods because the state is already a fixed-length numeric input. However, a flat binary vector carries no information about the features themselves, so a richer alternative appends summary statistics: columns from the correlation matrix, pairwise mutual information with the outcome, individual VIF scores, or p-values from marginal regressions. Liu et al. (2021) encode state through three routes — raw statistical descriptions, an autoencoder embedding, and a graph convolutional network over feature co-occurrence — and find GCN-based states most informative for multi-agent convergence. A third class of representations learns a latent embedding jointly with the policy, analogous to representation learning in game-playing agents; the embedding can compress high-dimensional metadata (dataset size, feature types, distributional statistics) into a dense state fed to any downstream RL algorithm.

**Action spaces.** Three action granularities appear in the literature. The finest-grained actions are single-feature toggles — add one feature, remove one feature, or swap one feature for another. This keeps the action space linear in `n_features` and allows Q-networks to be tractable, but it extends episode length: reaching a good subset from a random initialization may require O(n) steps. An intermediate option is multi-feature actions that flip a small batch of bits per step, used in evolutionary-RL hybrids where RL proposes the mutation mask. The coarsest option is sampling the full subset in a single shot — a policy outputs a probability over each feature independently and a Bernoulli draw determines inclusion. This subset-sampling formulation is natural for REINFORCE-style methods (Yermekov & Herrera-Marti, 2026; Khadka & Paudel, 2025) and avoids multi-step credit assignment, but sacrifices the ability to build subsets incrementally.

**Reward structures.** Four reward designs appear repeatedly:
- **Terminal CV score:** The agent receives a non-zero reward only at the end of an episode when a full subset has been assembled. Reward equals the cross-validated metric (e.g., RMSE, accuracy). Simple but suffers from extreme sparsity when subsets are built incrementally.
- **Incremental score delta:** Each step yields the change in metric value produced by the latest toggle — effectively a dense shaping reward. Allows faster credit assignment but can be misleading early in an episode when the current partial subset is not yet evaluable.
- **Parsimony penalty:** A negative term proportional to the number of selected features (or to a cost vector if features have differing acquisition costs) is added to the performance reward. This directly encodes the sparsity objective without requiring multi-objective infrastructure.
- **Stability bonus:** A positive bonus for selecting features that were also selected in nearby chromosomes (or bootstrapped replicas), computed cheaply as a selection-frequency count across the current population. Useful when the downstream goal is reproducibility across datasets.

### 2.2 Algorithm Families

**Tabular Q-learning and SARSA.** Tabular methods store a Q-value for every (state, action) pair explicitly. For feature selection the state is the binary mask of length `n`, giving a state space of size 2^n — completely intractable beyond roughly 15 features. An early line of work (Farahat et al., 2012; Raza et al., 2021) side-steps this by defining state only over aggregate statistics (current subset size, cumulative metric) and using Q-learning on small feature spaces, reporting competitive accuracy on UCI benchmarks with fewer than 30 features. In the py-tidymodels GA context, where `n_features` routinely exceeds 50 and the GA chromosome is the state, tabular methods are fundamentally unsuitable without extreme state aggregation.

**DQN and Double DQN with feature-mask state.** Deep Q-networks replace the lookup table with a neural network, making state size tractable. The binary mask is passed through one or more fully-connected layers to produce Q-values for each toggle action (add feature i or remove feature i). Double DQN (van Hasselt et al., 2016) eliminates the overestimation bias of vanilla DQN by decoupling action selection from action evaluation — important because feature selection rewards can be noisy. The ID-RDRL intrusion-detection system (2022) demonstrates DQN-based feature selection outperforming filter methods in high-dimensional cyber-security data with a mask-valued state. The key DQN limitation for expensive CV evaluation is sample inefficiency: each environment step triggers one cross-validation run, and DQN's random experience replay does not prioritize near-optimal subsets, wasting budget on poor configurations.

**Policy gradient / REINFORCE with subset sampling.** REINFORCE treats the feature selection policy as a stochastic binary distribution parameterized by a neural network; a forward pass produces per-feature inclusion probabilities and a Bernoulli sample gives the subset. The log-probability of the sampled subset times the received reward forms the gradient. Because the subset is generated in a single forward pass, episode length is always one, which avoids the multi-step credit assignment problem. StackFeat-RL (Yermekov & Herrera-Marti, 2026) uses REINFORCE to meta-learn hyperparameters of an iterative feature-selection algorithm for high-dimensional genomic data, achieving 3-4x sparsity improvement over Boruta and mRMR. Khadka & Paudel (2025) extend REINFORCE to a multi-component reward combining predictive performance and fairness penalties. The core weakness of vanilla REINFORCE is high gradient variance; baselines and reward normalization are standard mitigations.

**Actor-critic (A2C / PPO) on combinatorial action space.** Actor-critic methods maintain a separate critic network that estimates state-value or advantage, reducing gradient variance relative to REINFORCE. PPO's clipped surrogate objective further stabilizes training by constraining the size of each policy update. In the NeuroCrossover framework (Li et al., 2023), an n-step PPO agent trained on a Cross Information Synergistic Attention (CISA) model selects crossover loci for a GA, significantly improving solution quality and convergence speed on combinatorial optimization benchmarks. For direct feature selection, PPO works best when action spaces are factored — one Bernoulli head per feature, with a shared encoder over the state — rather than treating all 2^n subsets as discrete actions. Off-policy PPO has been applied to feature selection in imbalanced datasets specifically because off-policy data reuse reduces the number of costly CV evaluations required (2025 survey). The practical challenge is that PPO's trust-region constraint requires multiple gradient steps per batch of environment interactions, which translates to multiple CV evaluations per policy update, raising wall-clock cost.

**Multi-armed bandits (UCB, Thompson sampling) — per-feature or per-operator.** Bandits treat each candidate action (feature i, or GA operator j) as an arm and balance exploration-exploitation without requiring state transitions. Per-feature bandits assign one arm to each feature, accumulating CV reward signal for every evaluation in which that feature was included. UCB-based selection (MOTiFS, 2018; Vasile et al., 2020) is mature, interpretable, and requires no neural network. The limitation is that bandits assume arm independence — selecting feature A does not affect the expected reward of feature B — which is violated whenever features interact. Dynamic Thompson sampling (DYTS) addresses the non-stationarity of operator selection inside an EA (Li et al., 2020): each reproduction operator is assigned a Beta prior and updated when applied, with a forgetting mechanism to track distribution drift across generations. MOEA/D-DYTS outperformed four state-of-the-art MOEA/D variants on 19 test functions.

**Monte Carlo Tree Search (MCTS) for subset construction.** MCTS builds a decision tree where each node represents a (partial) feature subset, edges represent add/skip decisions for one feature, and backpropagation propagates classification accuracy from simulation leaf-nodes. MOTiFS (Gaudel & Sebag, 2018) reformulates feature selection as a single-player game and modifies the UCT formula to use max reward rather than win counts, achieving accuracy superior to 19 of 25 UCI benchmarks while reducing dimensionality by more than 50% on high-dimensional datasets. The recursive extension R-MOTiFS (2020) applies MCTS within a feature-elimination loop, gaining scalability on datasets with thousands of features. MCTS is naturally anytime — it can be interrupted at any budget and still return the best leaf seen — which is valuable when CV evaluation cost is unpredictable. The main weakness is that the tree grows exponentially with `n_features` without strong domain priors.

**Contextual bandits for adaptive operator selection inside an evolutionary loop.** Contextual bandits extend MABs with a context vector — here, the current state of the GA population (diversity, fitness variance, stagnation counter). The bandit selects among GA operators (crossover types, mutation probabilities, selection methods) using this context, then observes a reward (per-generation fitness improvement). This is the approach closest to the existing py-tidymodels GA. The adaptive operator selection (AOS) literature (Fialho et al., 2009; Li et al., 2020) demonstrates that replacing static operator probabilities with bandit-guided selection consistently improves convergence quality on evolutionary benchmarks. Song et al. (2023) directly embed Q-learning into a GA for a satellite scheduling problem, with the RL agent choosing among evolutionary operators at each generation — an architecture directly applicable to the five RL plug-in points identified in Phase 1.

### 2.3 Hybrid GA+RL Designs

Since the py-tidymodels genetic step is an existing GA, the integration question is specifically where an RL component replaces or augments a fixed heuristic inside the GA loop — not how to build a pure RL feature selector from scratch. Five design patterns dominate the literature.

**RL-guided mutation.** Instead of flipping bits uniformly at random, an RL policy selects which features to add or remove based on their individual histories. The policy input can be per-feature statistics (selection frequency across generations, correlation with outcome, VIF, p-value) and the output is a probability distribution over bits to flip. This recovers the LRU-caching advantage in the current GA — the RL policy accumulates knowledge about which bits consistently improve fitness without requiring a full CV re-evaluation. Irmouli et al. (2023) use Q-learning or SARSA(0) to control mutation probability per generation, showing the RL+GA approach preserves diversity while improving solution quality versus static mutation rates.

**RL-guided crossover.** NeuroCrossover (Li et al., 2023) is the canonical example: a PPO-trained transformer selects crossover loci given the two parent chromosomes, rather than picking them uniformly. For binary chromosome feature selection, the crossover loci determine which parent contributes each feature, so RL can learn to preserve "good blocks" (clusters of co-selected features that jointly contribute to fitness) and avoid breaking beneficial combinations. RL-GA (Song et al., 2022) uses Q-learning to pick both crossover and mutation operator types per generation, encoding the current best fitness and diversity as state.

**RL as adaptive operator selector (bandit picks crossover/mutation/selection method per generation).** This is the lightest-weight integration — the GA structure is untouched; only the parameter-selection subroutine is replaced by a bandit. At each generation the bandit observes a context (population diversity, stagnation counter, constraint violation rate) and picks among the four existing crossover methods or four selection methods. It receives a scalar reward (delta in best fitness or Pareto hypervolume) and updates its arm estimates. The MOEA/D-DYTS architecture (Li et al., 2020) fits this pattern exactly. Because the bandit acts once per generation and the GA does all the expensive work, this design adds essentially zero overhead in wall-clock time.

**RL as a learned surrogate for fitness (avoids expensive CV).** Rather than skipping individual chromosomes via the LRU cache, a learned surrogate — typically a Gaussian process, random forest, or light neural network trained on all past (chromosome, fitness) pairs — predicts fitness for new chromosomes before deciding whether to run the full CV evaluation. The surrogate is most accurate near previously evaluated chromosomes, so the agent can confidently skip or cheaply rank candidates in well-explored regions. Surrogate-assisted evolutionary algorithms (SAEAs) form a mature sub-field: GP surrogates are sample-efficient and provide uncertainty estimates for active learning, while random forests handle discrete binary inputs better and scale to higher feature counts. The practical integration pattern is: evaluate the surrogate first; run CV only if the surrogate predicts fitness above a threshold or uncertainty is high (active learning acquisition).

**RL for adaptive hyperparameter scheduling (mutation rate, tournament size).** The current GA has `adaptive_mutation` and `adaptive_crossover` booleans that trigger rule-based rate adjustment tied to population diversity. Replacing these rules with an RL policy trained to minimize total wall-clock time to a target fitness level is a direct drop-in. The state for this policy is compact (generation number, best fitness, diversity index, constraint violation rate) and the action space is low-dimensional (continuous or bucketed rate), making even tabular or linear Q-learning viable. Fialho et al. (2009) showed bandit-based AOS reliably outperforms fixed parameter schedules on MOEA/D variants.

### 2.4 Sample Efficiency

The central practical constraint for RL in this setting is that every chromosome evaluation costs one CV training run. For a 5-fold CV with a moderate model, this is 5-20 seconds per chromosome evaluation; a population of 100 evaluated for 200 generations yields 20,000 evaluations in the worst case. Standard RL algorithms budget thousands to millions of environment steps for convergence, which is completely infeasible here.

**Surrogate fitness models.** The most impactful single intervention is a surrogate model that maps chromosome binary vectors to predicted fitness. Historical GA evaluations serve as training data — after as few as 50-100 CV runs, a random forest regressor trained on these pairs can predict fitness for new chromosomes with error below 5% on held-out subsets in low-to-moderate dimensionality settings (reviewed in Jin 2011 and later). The surrogate gates full CV: candidates predicted to be clearly suboptimal are rejected without evaluation, while candidates near the Pareto front trigger a full CV evaluation to update the surrogate. This can reduce CV calls by 60-90% in surrogate-assisted GAs without degrading final solution quality.

**Off-policy data reuse and experience replay.** DQN-style methods store all (state, action, reward, next_state) transitions from every past GA generation in a replay buffer and sample them uniformly or with priority for RL updates. For an RL operator-selector, each generation produces one transition (operator chosen, population state before and after, fitness delta). With 200 generations of history, the replay buffer contains 200 transitions — small, but because the GA generates new data at every generation, the buffer is continuously refreshed. Off-policy methods (Q-learning, DQN) can learn from all historical transitions, not just the current generation's, making them better suited than on-policy methods (PPO, A2C) for small-sample settings.

**Reward shaping with cheap proxies.** When CV reward is sparse (terminal only) or too expensive to compute at every step, cheap information-theoretic proxies can densify the reward signal. Mutual information between a feature and the outcome, computed in O(n log n) via k-nearest-neighbor estimators, provides a principled measure of marginal relevance. Paired with redundancy (pairwise correlation or conditional MI), this gives a free per-step reward that correlates well with eventual CV fitness. Chen et al. (2023, ICML) show that greedily maximizing conditional mutual information nearly recovers the optimal dynamic feature selection policy when the model is well-calibrated. In a hybrid GA+RL setting, the agent can be shaped on MI signals between expensive CV calls, converging faster while still targeting the true CV objective.

**Warm-starting RL with GA population history.** The GA already runs for tens of generations before any RL policy is trained. The history of (chromosome, fitness) pairs from those early generations is a ready-made offline dataset for initializing both the surrogate and the RL policy. Offline RL techniques (behavioral cloning from the best GA solutions, conservative Q-learning to avoid overestimating unseen states) can pre-train the RL operator-selector before the first online step, dramatically cutting the number of generations the RL agent needs to explore. The WSRL framework (2024) formalizes this three-phase approach: offline pre-train, warmup with frozen policy, then online fine-tuning — directly applicable to a GA that is already running before the RL component is activated.

---

## 3. Design Options

### Option A — RL as adaptive operator selector inside the existing GA (least invasive)

A contextual bandit (DYTS or LinUCB) running alongside the GA loop chooses which crossover method, mutation rate, and selection method to use each generation. GA structure is untouched; the bandit picks from existing options at each plug-in point identified in Phase 1.

- **MDP formulation:** state = generation features (mean fitness, fitness variance, diversity index, generation index, stagnation count); action = discrete choice over operator combinations (crossover_method × selection_method × mutation_rate bucket); reward = best-fitness improvement this generation.
- **Files changed:** new `py_recipes/utils/rl_operator_selector.py`; small hooks added to `py_recipes/utils/genetic_algorithm.py` at the generation loop (~line 1244) and to `step_select_genetic_algorithm` in `py_recipes/steps/genetic_selection.py:1578` for kwarg pass-through.
- **New kwargs:** `use_rl_operator_selection=False`, `rl_bandit_method='dyts'|'linucb'`, `rl_warm_start=True`.
- **NSGA-II compatibility:** trivial — reward becomes hypervolume improvement on the Pareto front (uses existing `nsga2.py` machinery).
- **Constraints:** unchanged — bandit only selects operators, never touches chromosomes, so all 8 constraint categories continue to apply via existing soft-penalty path in `constraints.py`.
- **Compute cost:** ~negligible (bandit update is O(actions) per generation; no neural net).
- **Risks:** non-stationary reward (DYTS forgetting factor mitigates), cold-start in early generations (warm-start from uniform priors over operator history).

### Option B — Hybrid GA+RL with learned mutation policy (medium invasive)

A small policy network (PPO or REINFORCE) proposes which bits to flip during mutation, replacing uniform random bit-flip in `mutate()` at `genetic_algorithm.py:859`. GA loop and crossover untouched. NeuroCrossover-style approach (Li et al. 2023) but applied to mutation rather than crossover.

- **MDP formulation:** state = current chromosome ⊕ per-feature stats (MI with target, current fitness contribution estimate from cache, generation index); action = vector of flip probabilities per feature, sampled to produce offspring; reward = fitness of resulting offspring (with optional MI-shaped intermediate reward per Chen 2023 to densify sparse signal).
- **Files changed:** new `py_recipes/rl/` subpackage (`mutation_policy.py`, `rl_trainer.py`, `__init__.py`); modify `mutate()` in `genetic_algorithm.py` (~line 902) to delegate to policy when enabled; new optional dependency on `torch`.
- **New kwargs:** `rl_mutation_policy=None|'ppo'|'reinforce'`, `rl_pretrain_episodes=0`, `rl_state_features=['mi','fitness_delta','gen']`, `rl_reward_shaping='mi'|'none'`.
- **NSGA-II compatibility:** reward becomes scalarized (weighted sum of objectives) or hypervolume contribution of the offspring.
- **Constraints:** action masking — policy logits are masked for forbidden/mandatory features and rejection-sampled (or top-k truncated) to respect `min_features`/`max_features` at sample time, preserving the existing constraint contract.
- **Compute cost:** policy forward pass O(n_features × hidden); training cost amortized over generations; surrogate fitness model optional but recommended (cuts CV by 60–90% per Phase 2.4).
- **Risks:** new `torch` dep, sample efficiency, policy collapse on degenerate masks; mitigated by warm-starting from random GA population (WSRL pattern) and entropy regularization.

### Option C — Pure RL replacement: new sibling step (most invasive)

New `step_select_rl` step alongside `step_select_genetic_algorithm`. Sequential MDP: agent adds/removes features one at a time until a stopping action. Shares `model_fitness.py` (CV evaluator) and `constraints.py` (penalty functions) with the GA step for API parity.

- **MDP formulation:** state = (binary mask, dataset stats vector, step counter); action = {add feature i, remove feature i, stop}; reward = terminal CV score − parsimony penalty (or per-step delta with MI shaping); episode horizon = 2×`max_features`.
- **Files changed:** new `py_recipes/steps/rl_selection.py` (~600 lines), new `py_recipes/utils/rl_environment.py` (Gymnasium env wrapping `model_fitness.py`), new `py_recipes/utils/rl_agents.py` (DQN/PPO wrappers); reuse `constraints.py` unchanged.
- **New kwargs:** `algorithm='dqn'|'ppo'|'mcts'`, `episodes`, `surrogate_model=None|'gp'|'rf'`, `replay_buffer_size`, plus all CV/constraint kwargs from the GA step (kept consistent with the 38 existing kwargs for API parity).
- **NSGA-II compatibility:** N/A in single-policy form; for multi-objective use scalarization or train a population of policies along the Pareto front (out of scope for v1).
- **Constraints:** action masking per step; mandatory features pre-set in initial mask, forbidden actions masked from policy output; soft penalty constraints folded into reward via the existing `constraints.py` evaluator.
- **Compute cost:** highest — full RL training run plus per-episode CV calls; surrogate model strongly recommended (per Phase 2.4 a RF surrogate cuts 60–90% of CV calls).
- **Risks:** new optional deps (`gymnasium`, `stable-baselines3`), training instability, hardest to test against existing recipe semantics; benefits from offline pretraining on archived GA run logs.

### Comparison

| Aspect | Option A (Operator Bandit) | Option B (RL Mutation) | Option C (Pure RL Step) |
| --- | --- | --- | --- |
| Files changed | 1 new + 2 hooks | 3 new + 1 hook + 1 dep | 3 new files + new step |
| New deps | none | `torch` (optional) | `gymnasium`, `stable-baselines3`, `torch` |
| Compute overhead | negligible | moderate (policy forward + training) | high (full RL training + CV) |
| API breakage | none (3 new kwargs, default off) | none (4 new kwargs, default off) | additive (new sibling step) |
| NSGA-II compatible | yes (hypervolume reward) | yes (scalarized) | no in v1 |
| Constraint integration | unchanged (operates above chromosomes) | logit masking + sample rejection | per-step action masking + reward penalty |
| Best when | user wants free improvement with zero new deps | user has GPU and tolerates `torch` for higher-quality offspring | user wants a fundamentally different paradigm and accepts the maintenance cost |

---

## 4. Recommendation

**Recommendation: Option A (operator bandit) for v1.** A contextual bandit (DYTS/LinUCB) wrapping the existing GA loop is the highest-leverage move because it delivers value without introducing any new runtime dependencies, cannot break the existing GA contract (it only chooses among already-supported operator settings), and adds essentially zero compute overhead — the bandit fires once per generation while the GA does all the expensive CV work. It is also the only option that is trivially compatible with NSGA-II (hypervolume-delta reward) and with all eight constraint categories in `constraints.py` (the bandit operates above the chromosome layer, so the existing soft-penalty path is untouched). Critically, the per-generation telemetry it emits — which operator combinations win under which population states — is the exact data needed to decide later whether Option B's `torch`-backed mutation policy is worth the maintenance cost.

### File-by-file changes (Option A)

- `py_recipes/utils/rl_operator_selector.py` — **NEW**, ~260 LOC. Houses `DYTSBandit` and `LinUCBBandit` classes, a `BanditState` dataclass capturing per-generation context (mean fitness, fitness variance, diversity index, generation index, stagnation count, constraint violation rate), and a `compose_action_space()` helper that builds the discrete arm set as the cross-product of `selection_method × crossover_method × mutation_rate_bucket`. Pure-Python/NumPy; no torch.
- `py_recipes/utils/genetic_algorithm.py` — **MODIFY**, ~40 LOC added near the generation loop at line 1244 and the operator-selection sites at 531 (selection), 772 (crossover), and 859 (mutation). New optional `_rl_selector` attribute on `GeneticAlgorithm`; if non-None, each generation calls `selector.select_arm(state)` before the operator dispatch and `selector.update(state, action, reward)` after fitness evaluation. Reward = best-fitness delta (single-objective) or hypervolume delta from `nsga2.py` (multi-objective).
- `py_recipes/steps/genetic_selection.py` — **MODIFY**, ~25 LOC added at the kwarg list (line 1578) and inside `step_select_genetic_algorithm` to instantiate the bandit when `use_rl_operator_selection=True` and pass it into `GeneticAlgorithm`. New kwargs: `use_rl_operator_selection: bool = False`, `rl_bandit_method: Literal['dyts','linucb'] = 'dyts'`, `rl_warm_start: bool = True`, `rl_action_buckets: dict | None = None`.
- `py_recipes/utils/__init__.py` — **MODIFY**, ~3 LOC re-exporting `DYTSBandit` and `LinUCBBandit` for downstream tests.

### Minimal MDP spec + reward function

```python
# py_recipes/utils/rl_operator_selector.py (signatures only)
@dataclass
class BanditState:
    gen_idx: int; mean_fitness: float; fitness_var: float
    diversity: float; stagnation: int; constraint_viol_rate: float

class OperatorBandit(Protocol):
    def select_arm(self, state: BanditState) -> int: ...      # arm index in action space
    def update(self, state: BanditState, arm: int, reward: float) -> None: ...

# Reward (single-objective, maximize):  r_t = best_fitness_t - best_fitness_{t-1}
# Reward (NSGA-II):                     r_t = hypervolume_t - hypervolume_{t-1}
# Optional shaping (off by default):    r_t += lambda_div * (diversity_t - diversity_{t-1})
# DYTS update: per-arm Beta(alpha, beta) with forgetting factor gamma in (0.9, 1.0]
# LinUCB update: theta_a += A_a^{-1} * (state_features) * reward, with UCB bonus alpha*sqrt(x' A^{-1} x)
```

### New optional dependencies

None beyond the current install. Option A uses only NumPy (already required) and Python stdlib. **No new `pyproject.toml` extras group needed for v1.** Reserve the name `rl = [...]` (mirroring the existing `sensitivity = ["SALib", "PyALE"]` pattern at `pyproject.toml:119`) for a future Option B/C rollout that pulls in `torch` and/or `gymnasium` + `stable-baselines3`.

### Phased rollout

1. **Prototype.** Implement `py_recipes/utils/rl_operator_selector.py` (DYTS + LinUCB + `BanditState`); stub the three hooks in `py_recipes/utils/genetic_algorithm.py` behind an `if self._rl_selector is not None:` guard so the default path is byte-identical to today; add the four kwargs in `py_recipes/steps/genetic_selection.py:1578`. Run a single GA on the existing `test_genetic_algorithm.py` fixtures to confirm no regression when the flag is off.
2. **Tests.** Add `tests/test_recipes/test_rl_operator_selection.py` covering: (a) bandit unit tests (DYTS forgetting factor, LinUCB UCB bonus computation, action-space composition); (b) integration with `step_select_genetic_algorithm` mirroring patterns in `test_genetic_selection.py`; (c) NSGA-II path mirroring `test_nsga2_multiobjective.py` with hypervolume-delta reward; (d) constraint compatibility — re-run a representative subset of `test_genetic_enhancements.py` constraint cases with the flag on; (e) determinism: identical `random_state` produces identical arm sequences and identical final selection. Extend `test_genetic_coverage.py` to keep coverage at parity.
3. **Documentation.** Add an "Adaptive operator selection (RL)" section to `docs/user_guide/genetic_algorithm_selection.rst` documenting the four new kwargs, the bandit telemetry interface, and when to enable it. Append a section to `textbook/textbook/chapters/33-genetic-algorithm-feature-selection.md` describing the AOS literature (Fialho 2009, Li 2020 DYTS, Song 2022 RL-GA) and the reward formulation. Add example notebook `examples/43_rl_operator_selection_demo.ipynb` (next free number after `42_mcp_tools_eda_feature_selection.ipynb`).
4. **Example notebook.** Use the Ames Housing or California Housing dataset (already cited in `examples/`) with ~50–80 candidate features. Compare four runs at fixed `random_state`: GA-only (default), GA + DYTS, GA + LinUCB, GA + NSGA-II + DYTS. Plots: best-fitness-vs-generation curves overlaid; per-generation arm-pull frequency heatmap (operator combination × generation); final selected-feature stability (Jaccard across 5 seeds); wall-clock parity. Headline metric: generations-to-converge and final CV score.

### Open questions

- Commit to Option A only for v1, or stage Option A then Option B once telemetry justifies the `torch` dep?
- Default behavior of `use_rl_operator_selection`: off (additive, conservative) or on (opinionated)? Current draft assumes off.
- New subpackage `py_rl/` for future-proofing Options B/C, or keep everything inside `py_recipes/utils/` as the v1 plan currently does?
- Should bandit telemetry (per-generation arm pulls, reward trace) be surfaced through the existing React dashboard, or written only to the `verbose=True` log stream for v1?
- Is a new `rl` extras group desired now (empty for Option A, expanded later), or only added when a `torch` dep actually lands?
- For NSGA-II reward, accept hypervolume-delta or prefer a cheaper proxy (Pareto-front size delta) to avoid recomputing reference points each generation?

---

## References

- [2016] van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning." AAAI 2016. Foundational paper eliminating Q-value overestimation bias; the Double DQN architecture is the standard baseline for discrete-action RL on feature-mask states. (https://arxiv.org/abs/1509.06461)

- [2018] Gaudel & Sebag, "MOTiFS: Monte Carlo Tree Search Based Feature Selection." MDPI Entropy 20(5):385, 2018. Maps feature selection as a single-player MCTS game with UCT-max reward; outperforms competing methods on 19 of 25 UCI benchmarks while cutting dimensionality by more than 50%. (https://pmc.ncbi.nlm.nih.gov/articles/PMC7512904/)

- [2020] Li et al., "Adaptive Operator Selection Based on Dynamic Thompson Sampling for MOEA/D." PPSN 2020 / arXiv:2004.10874. Introduces Dynamic Thompson Sampling (DYTS) for non-stationary operator-arm reward distributions inside multi-objective evolutionary algorithms; directly applicable to bandit-based crossover/mutation selection in a GA. (https://arxiv.org/abs/2004.10874)

- [2021] Liu et al., "Automated Feature Selection: A Reinforcement Learning Perspective." IEEE TKDE, 2021. Multi-agent MARL framework where each feature is an agent; encodes state via autoencoder and GCN; introduces GMM-based generative rectified sampling to accelerate convergence. (https://ieeexplore.ieee.org/document/9547816)

- [2021] Gao et al., "Feature Selection Using Reinforcement Learning." arXiv:2101.09460. Frames feature subset search as an MDP and applies Temporal Difference (TD) learning; provides accessible baseline MDP formulation for binary-mask states. (https://arxiv.org/abs/2101.09460)

- [2022] Song et al., "RL-GA: A Reinforcement Learning-Based Genetic Algorithm for Electromagnetic Detection Satellite Scheduling Problem." Swarm and Evolutionary Computation, 2022 / arXiv:2206.05694. Embeds Q-learning inside a GA for operator selection; demonstrates that RL-guided operator choice outperforms static GA on scheduling benchmarks; architecture mirrors the five RL plug-in points identified in Phase 1. (https://arxiv.org/abs/2206.05694)

- [2023] Li et al., "NeuroCrossover: An Intelligent Genetic Locus Selection Scheme for Genetic Algorithm Using Reinforcement Learning." Applied Soft Computing 146, 2023. PPO-trained transformer model selects crossover loci based on parent chromosome content; significantly improves solution quality and convergence speed on TSP, CVRP, and bin packing. (https://www.sciencedirect.com/science/article/abs/pii/S1568494623006981)

- [2023] Irmouli et al., "Genetic Algorithm Enhanced by Deep Reinforcement Learning in Parent Selection Mechanism and Mutation." arXiv:2311.05937. Hybrid RL+GA for flow-shop scheduling; Q-learning or SARSA(0) controls selection method, parent selection probability, and mutation probability per generation; proves RL+GA outperforms static-parameter GA while preserving diversity. (https://arxiv.org/abs/2311.05937)

- [2023] Chen et al., "Learning to Maximize Mutual Information for Dynamic Feature Selection." ICML 2023 / arXiv:2301.00557. Shows that greedily selecting features by conditional mutual information nearly recovers the optimal sequential policy; provides theoretical grounding for MI-based reward shaping as a cheap proxy for CV-based reward. (https://arxiv.org/abs/2301.00557)

- [2023] Wang et al., "Reinforcement Learning-Assisted Evolutionary Algorithm: A Survey and Research Opportunities." arXiv:2308.13420. Comprehensive taxonomy of RL-EA hybrids across solution generation, operator selection, parameter adaptation, and learnable fitness; identifies open research directions applicable to GA-based feature selection. (https://arxiv.org/abs/2308.13420)

- [2025] Khadka & Paudel, "A Multi-Component Reward Function with Policy Gradient for Automated Feature Selection with Dynamic Regularization and Bias Mitigation." arXiv:2510.09705. REINFORCE-based agent with multi-component reward combining predictive accuracy and fairness penalties; demonstrates that policy gradient methods with composite rewards can jointly optimize performance and equity objectives. (https://arxiv.org/abs/2510.09705)

- [2026] Yermekov & Herrera-Marti, "StackFeat-RL: Reinforcement Learning over Iterative Dual-Criterion Feature Selection for Stable Biomarker Discovery." arXiv:2604.22892. REINFORCE meta-learning framework tuning hyperparameters of a dual-criterion (coefficient consistency + selection frequency) feature selector; achieves highest accuracy among ElasticNet/Boruta/mRMR/stability-selection baselines with 3-4x fewer features on genomic data. (https://arxiv.org/abs/2604.22892)
