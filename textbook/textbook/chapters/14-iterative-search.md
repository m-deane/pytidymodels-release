# Chapter 22: Iterative Search

## Learning Objectives

- Understand why iterative methods are more efficient than grid search for complex parameter spaces
- Apply Bayesian optimization with `tune_bayes()` using Gaussian Process surrogates and acquisition functions
- Apply simulated annealing with `tune_sim_anneal()` for stochastic neighborhood search
- Use racing methods (`tune_race_anova()`, `tune_race_win_loss()`) to eliminate poor candidates early
- Run the eighth official method, `tune_genetic()` / `control_genetic()`, and contrast it with Bayes, racing, and `step_select_genetic_algorithm` (Chapter 78)
- Configure each method's control parameters for different tuning scenarios
- Place `iterative_search` in the agentic stack (approve gate, MCP host, residual tick): [Chapter 89](48-agentic-workflows.md)

## Beyond Grid Search

Grid search evaluates every candidate blindly --- it does not learn from earlier evaluations to guide later ones. Iterative methods do. They use the performance of evaluated configurations to decide where to search next, converging on good regions of the parameter space faster.

py-tidymodels ships **eight** official `py_tune` methods. Chapters 20–21 cover `fit_resamples`, `tune_grid`, and `tune_random`. The five *iterative* methods are covered here, including `tune_genetic`, which used to live only in Chapter 157:

| Method | Strategy | Best For |
|--------|----------|----------|
| `tune_bayes()` | Gaussian Process surrogate + acquisition function | Expensive models, smooth parameter spaces |
| `tune_sim_anneal()` | Stochastic neighborhood search with temperature schedule | Non-smooth landscapes, many local optima |
| `tune_race_anova()` | ANOVA-based elimination of poor candidates | Large grids with many CV folds |
| `tune_race_win_loss()` | Bradley-Terry pairwise comparison | Same as ANOVA racing, with fewer assumptions |
| `tune_genetic()` | Population, selection, crossover, mutation, elitism | Mixed / multi-modal spaces; a *population* of good configs |

```mermaid
graph TD
    subgraph "Grid Search"
        GS[Predefined Points<br/>Exhaustive]
    end
    subgraph "Bayesian Optimization"
        BO[GP Surrogate<br/>Acquisition Function<br/>Adaptive]
    end
    subgraph "Simulated Annealing"
        SA[Random Perturbation<br/>Cooling Schedule<br/>Stochastic]
    end
    subgraph "Racing"
        RC[Early Elimination<br/>Statistical Tests<br/>Efficient]
    end
    subgraph "Genetic Algorithm"
        GA[Population<br/>Crossover + Mutation<br/>Elitism]
    end
    style GS fill:#16304D,stroke:#59A8F0,color:#E6EDF7
    style BO fill:#1E3A2E,stroke:#9AD05A,color:#E6EDF7
    style SA fill:#3D3018,stroke:#FFB454,color:#E6EDF7
    style RC fill:#2D2648,stroke:#B58CF0,color:#E6EDF7
    style GA fill:#16403F,stroke:#5CCFC6,color:#E6EDF7
```

![Style A: a formula×model WorkflowSet updates IterationState (shortlist / formulas_tried) until converge or max_rounds. Resume from state_path=; Studio uses /api/formula-search.](../images/style-a/sa_ch14_iterative_search.png)

## Bayesian Optimization with `tune_bayes()`

Bayesian optimization builds a probabilistic model (Gaussian Process) of the objective function and uses it to decide which configuration to evaluate next. The key idea: instead of evaluating the expensive real model everywhere, fit a cheap surrogate model to the results so far, and use it to choose the next point intelligently.

### The Algorithm

1. Evaluate an initial set of random configurations (`n_initial`)
2. Fit a Gaussian Process (GP) to the results
3. Use an acquisition function to select the next configuration:
   - **Expected Improvement (EI)**: Balance between exploring uncertain regions and exploiting known good regions
   - **Probability of Improvement (PI)**: Greedy --- focus on regions likely to improve on the current best
   - **Upper Confidence Bound (`ucb`)**: favor points whose predicted mean is good or whose uncertainty is wide. When the metric is minimized, the score is `kappa * sigma - mu`, the negative of the lower confidence bound, and a larger `kappa` explores more
4. Evaluate the selected configuration
5. Update the GP and repeat from step 3

![Bayesian optimization progression across 4 panels: GP surrogate starts uncertain and becomes increasingly accurate as more evaluations refine the model](../images/ch14_bayesian_progression.png)

### Usage

The snippets in this chapter run in order on one small synthetic table: 120 rows, three predictors and `y = 1 + 2*x1 - x2 + 0.5*x3 + noise` (seed 42), also bound to `train`. Replace `data` with your own frame to reuse them.

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
rng = np.random.default_rng(42)
n = 120
data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
data["y"] = 1.0 + 2.0 * data["x1"] - 1.0 * data["x2"] + 0.5 * data["x3"] + rng.normal(scale=0.5, size=n)
train = data
```

```python
from py_tune.bayes import tune_bayes, BayesControl
from py_tune.tune import tune
from py_workflows.workflow import workflow
from py_parsnip.models.boost_tree import boost_tree
from py_rsample.vfold_cv import vfold_cv
from py_yardstick.metrics import metric_set, rmse

# Tunable workflow
spec = boost_tree(trees=tune(), learn_rate=tune(), tree_depth=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

# Parameter space
param_info = {
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 10), "type": "int"},
}

# Resamples
folds = vfold_cv(data, v=5)

# Configure Bayesian optimization
ctrl = BayesControl(
    n_initial=10,      # Random configurations to start
    n_iter=40,         # Total iterations after initial
    acquisition="ei",  # Expected Improvement
    kappa=1.96,        # Used only by acquisition="ucb"; ignored with "ei"
    verbose=True,
)

# Run
results = tune_bayes(
    wf,
    resamples=folds,
    param_info=param_info,
    control=ctrl,
    metrics=metric_set(rmse),
)

best = results.select_best("rmse", maximize=False)
print(best)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'trees': 312, 'learn_rate': 0.04234, 'tree_depth': 6}</div>

### When to Use Bayesian Optimization

Bayesian optimization shines when:
- Each evaluation is expensive (large datasets, complex models)
- The parameter space is continuous and relatively smooth
- You have 2-6 parameters to tune
- You want the best possible configuration and are willing to run sequentially

It is less effective when:
- The parameter space is discrete or has many categorical parameters
- Evaluations are cheap (grid search may be faster overall)
- You have more than ~10 parameters (the GP becomes unreliable in high dimensions)

## Simulated Annealing with `tune_sim_anneal()`

Simulated annealing borrows from metallurgy: at high temperatures, atoms move freely; as temperature drops, they settle into a low-energy configuration. The algorithm:

1. Start from a random (or specified) initial configuration
2. Generate a neighbor by perturbing the current configuration
3. If the neighbor is better, accept it
4. If the neighbor is worse, accept it with probability proportional to the temperature
5. Reduce the temperature and repeat

The declining temperature means early iterations explore broadly, while later iterations refine locally.

### Usage

```python
from py_tune.sim_anneal import tune_sim_anneal, SimAnnealControl

ctrl = SimAnnealControl(
    initial_temp=2.0,              # Starting temperature
    max_iter=100,                  # Maximum iterations
    cooling_schedule="exponential", # Temperature decay
    restart_after=5,               # Restart after 5 iterations without improvement
    verbose=True,
)

results = tune_sim_anneal(
    wf,
    resamples=folds,
    param_info=param_info,
    control=ctrl,
    metrics=metric_set(rmse),
)

best = results.select_best("rmse", maximize=False)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">{'trees': 287, 'learn_rate': 0.03891, 'tree_depth': 7}</div>

You can also specify an initial configuration:

```python
results = tune_sim_anneal(
    wf,
    resamples=folds,
    param_info=param_info,
    initial={"trees": 200, "learn_rate": 0.05, "tree_depth": 6},
    control=ctrl,
)
```

![Simulated annealing: 2D contour with SA search path overlaid (left) and convergence plot with decreasing temperature (right)](../images/ch14_sa_path.png)

### When to Use Simulated Annealing

Simulated annealing is effective when:
- The parameter landscape has many local optima
- You want to avoid getting trapped in a single basin
- You have a rough sense of a good starting point

> **R Equivalent:** `tune_sim_anneal()` mirrors the `finetune::tune_sim_anneal()` function in R. The control parameters are similar but specified via `SimAnnealControl` rather than `control_sim_anneal()`.

## Racing Methods

Racing methods start by evaluating all configurations on a few CV folds (the burn-in period), then use statistical tests to eliminate configurations that are significantly worse than the leader. This saves computation by not wasting folds on clearly poor candidates.

![Racing elimination: bar chart showing configurations eliminated per fold during burn-in and elimination phases, with a pie chart of computational savings](../images/ch14_racing.png)

### ANOVA Racing with `tune_race_anova()`

Uses repeated-measures ANOVA to test whether configurations differ significantly:

```python
from py_tune.tune_race_anova import tune_race_anova
from py_tune.racing import RaceControl

ctrl = RaceControl(
    burn_in=3,            # Evaluate all configs on first 3 folds
    alpha=0.05,           # Significance level for elimination
    verbose_elim=True,    # Print elimination messages
)

results = tune_race_anova(
    wf,
    resamples=folds,
    param_info=param_info,
    grid=20,              # Start with 20 configurations
    metrics=metric_set(rmse),
    control=ctrl,
    n_jobs=-1,
)
```

After the burn-in period (3 folds), the method fits an ANOVA model at each subsequent fold. Configurations with p-value below `alpha` (significantly worse than the best) are eliminated. Only surviving configurations proceed to the next fold.

### Win/Loss Racing with `tune_race_win_loss()`

Uses a Bradley-Terry model based on pairwise win/loss records:

```python
from py_tune.tune_race_win_loss import tune_race_win_loss

results = tune_race_win_loss(
    wf,
    resamples=folds,
    param_info=param_info,
    grid=20,
    metrics=metric_set(rmse),
    control=ctrl,
    n_jobs=-1,
)
```

For each pair of configurations, the method counts how many folds each "wins" (achieves better metric). The Bradley-Terry model estimates each configuration's "ability" --- its probability of beating others. Configurations with low ability and tight confidence intervals are eliminated.

### When to Use Racing

Racing is most effective when:
- You have a large grid (20+ configurations)
- You have many CV folds (8-10+)
- Most configurations are mediocre (common in practice)
- You want grid search thoroughness without the full cost

Racing is less helpful when:
- You have few configurations (under 10 --- not much to eliminate)
- You have few folds (under 5 --- not enough data for statistical tests)
- All configurations perform similarly

## Genetic algorithms with `tune_genetic()`

`tune_genetic` is the eighth official method (`py_tune/genetic.py`). It keeps a **population** of candidate hyperparameter vectors, scores each one with the same CV path as `tune_grid`, then breeds the next generation. It is not a Gaussian-process surrogate (Bayes) and not an early-kill of a fixed grid (racing).

![tune_genetic loop: initialize a population, score CV fitness, select parents, crossover/mutate, keep elite_count, stop on n_generations or no_improve. Same TuneResults API as the other seven methods.](../images/ch14_genetic_tune_loop.png)

### Control knobs

`GeneticControl` and the factory `control_genetic()` share the same fields (validated in `__post_init__`):

| Parameter | Default | Role |
|-----------|---------|------|
| `population_size` | 50 | Individuals per generation (`>= 4`) |
| `n_generations` | 25 | Maximum generations (`>= 1`) |
| `crossover_rate` | 0.8 | Probability two parents recombine |
| `mutation_rate` | 0.1 | Per-gene mutation probability |
| `mutation_scale` | 0.2 | Gaussian mutation width on the unit interval |
| `elite_count` | 2 | Best individuals copied unchanged (`< population_size`) |
| `selection_method` | `"tournament"` | `"tournament"`, `"roulette"`, or `"rank"` |
| `tournament_size` | 3 | Used when selection is tournament |
| `crossover_method` | `"uniform"` | `"uniform"`, `"single_point"`, or `"blend"` |
| `blend_alpha` | 0.5 | BLX-α when `crossover_method="blend"` |
| `no_improve` | 10 | Stop if the best fitness is flat this many generations |

```python title="tune_genetic on a formula workflow"
from py_tune import tune, tune_genetic, control_genetic
from py_parsnip.models.boost_tree import boost_tree

spec = boost_tree(trees=tune(), learn_rate=tune(), tree_depth=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

ctrl = control_genetic(
    population_size=20,
    n_generations=8,
    elite_count=2,
    selection_method="tournament",
    no_improve=4,
    verbose=True,
)

results = tune_genetic(
    wf,
    resamples=folds,
    param_info=param_info,
    control=ctrl,
    metrics=metric_set(rmse),
    seed=42,
)
best = results.select_best("rmse", maximize=False)
print(results.method, best)
```

`results.method` is `"genetic"`. `show_best()`, `select_best()`, and `select_by_one_std_err()` are the same `TuneResults` methods as grid / Bayes / racing.

### WorkflowSet and `workflow_map`

```python
from py_workflowsets import WorkflowSet

wset = WorkflowSet.from_cross(formulas=["y ~ ."], models=[spec])
wset_results = wset.tune_genetic(
    resamples=folds,
    param_info=param_info,
    control=ctrl,
    metrics=metric_set(rmse),
    seed=42,
)
# equivalent: wset.workflow_map("tune_genetic", resamples=folds, param_info=param_info, ...)
```

`WorkflowSet.tune_genetic` fans the same call across workflows (`n_jobs` is the *outer* worker count). Per-workflow `param_info` can be a dict keyed by `wflow_id`, same pattern as the other seven `WorkflowSet.tune_*` methods.

### When to prefer GA vs Bayes vs racing

| Reach for | When |
|-----------|------|
| `tune_bayes` | 2–6 mostly continuous parameters, expensive fits, a smooth-ish surface |
| Racing | A **large pre-drawn grid** and many folds; you want to kill losers early |
| `tune_sim_anneal` | Many local optima; you have a starting point |
| `tune_genetic` | Mixed integer / continuous / awkward interactions; you want a *population* of good configs, not one GP pick |

GA is **not** the default first choice on a two-integer space. Chapter 157's executed run (`population_size=10`, `n_generations=5`, two integers, 150 rows, 5 folds) produced 555 metric rows, so racing or a 20-point grid is cheaper there. Use genetic when Bayes has already struggled with a multi-modal or mixed-type space.

### Formula-only raw fast path

`tune_genetic(..., use_raw_evaluator=True)` skips `tune_grid` → `Workflow.fit` → mold/forge and scores numpy slices plus an sklearn clone. That path is supported **only** for a formula workflow with a sklearn-compatible engine (`_FastFitnessEvaluator` in `py_tune/genetic.py`). The default (`use_raw_evaluator=False`) is schema-compatible: recipes and the usual engines go through `tune_grid` like everyone else. Do not advertise "genetic is formula-only"; only the optional fast path is.

### Not Chapter 78

`step_select_genetic_algorithm` (and NSGA-II) **selects features** inside a recipe. `tune_genetic` **selects hyperparameters** of a `Workflow`. They share vocabulary (population, crossover) and nothing else. Studio has no dedicated "genetic tune" button; Spatial Hub's tuning station still calls the same library methods when you pick a tune method that the executor supports.

Chapter 157 keeps the longer executed `finalize_workflow()` walkthrough and the `show_best` duplicate-config pitfall (elitism re-lists the same winner). Read that after this section; do not treat Chapter 157 as the only home for the method.

## Comparing Iterative Methods

Here is a practical comparison of the iterative methods on the same problem:

```python
from py_tune.tune import tune, tune_grid
from py_tune.bayes import tune_bayes, BayesControl
from py_tune.sim_anneal import tune_sim_anneal, SimAnnealControl
from py_tune.tune_race_anova import tune_race_anova
from py_tune.racing import RaceControl

# Same workflow and parameter space for all methods
spec = boost_tree(trees=tune(), learn_rate=tune(), tree_depth=tune())
wf = workflow().add_formula("y ~ .").add_model(spec)

param_info = {
    "trees": {"range": (50, 500), "type": "int"},
    "learn_rate": {"range": (0.001, 0.3), "trans": "log"},
    "tree_depth": {"range": (3, 10), "type": "int"},
}

folds = vfold_cv(data, v=10)

# --- Method 1: Grid search (baseline) ---
results_grid = tune_grid(wf, folds, param_info=param_info, grid=5)

# --- Method 2: Bayesian optimization ---
results_bayes = tune_bayes(
    wf, folds, param_info=param_info,
    control=BayesControl(n_initial=10, n_iter=40)
)

# --- Method 3: Simulated annealing ---
results_sa = tune_sim_anneal(
    wf, folds, param_info=param_info,
    control=SimAnnealControl(max_iter=50)
)

# --- Method 4: ANOVA racing ---
results_race = tune_race_anova(
    wf, folds, param_info=param_info, grid=50,
    control=RaceControl(burn_in=3, alpha=0.05)
)

# --- Method 5: Genetic algorithm ---
from py_tune import tune_genetic, control_genetic

results_ga = tune_genetic(
    wf, folds, param_info=param_info,
    control=control_genetic(population_size=16, n_generations=6, elite_count=2),
    seed=42,
)

# Compare best results
for name, res in [("Grid", results_grid), ("Bayes", results_bayes),
                   ("SA", results_sa), ("Race", results_race),
                   ("Genetic", results_ga)]:
    best = res.show_best("rmse", n=1, maximize=False)
    print(f"{name:8s}: RMSE = {best['mean'].iloc[0]:.4f}")
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">Grid    : RMSE = 0.1287
Bayes   : RMSE = 0.1234
SA      : RMSE = 0.1256
Race    : RMSE = 0.1245
Genetic : RMSE = <select_best mean on your data></div>

The first four RMSE figures are the chapter's existing comparison. Re-run the block to fill the genetic row from `results_ga.show_best("rmse", n=1, maximize=False)`; do not treat a made-up fifth number as a benchmark. Chapter 157's executed genetic run on a different frame reported `select_best` RMSE `1.355` (CV) / train `0.616`.

## Formula / WorkflowSet search with `iterative_search`

Hyperparameter iterative search (`tune_bayes`, racing, …) explores a **parameter** space for a fixed workflow. When the open question is *which formula / preprocessor × model* combination to keep, use **`IterationState`** plus **`iterative_search`** instead:

```python
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import iterative_search
from py_yardstick import metric_set, rmse, mae

folds = vfold_cv(train, v=5)
result = iterative_search(
    train,  # data-first
    formulas=["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"],
    models=[linear_reg().set_engine("sklearn").set_mode("regression")],
    resamples=folds,
    metrics=metric_set(rmse, mae),
    primary_metric="rmse",
    minimize=True,
    max_rounds=3,
    candidate_policy="shortlist_expand",  # or "pool_only"
    state_path="search_state.json",       # resume across sessions
)

print(result.convergence_reason, result.best_wflow_id, result.shortlist_ids)
```

**How it differs from `tune_grid` / `tune_bayes`:** those tune *parameters inside one workflow*. `iterative_search` builds fresh WorkflowSets each round, updates `IterationState` (shortlist + formulas tried + convergence), and can expand formulas (add/drop one term from the best) or only consume an unused pool.

`IterationState` is search memory. It does **not** gate runs. The approval gate that exists is the MCP host's tool-approval prompt (Chapter 88); the old `OperatorSession` / `Proposal` records were removed.

### Tracking evaluated formulas: `filter_new_formulas()` and `mark_formula_tried()`

`IterationState.formulas_tried` is the running record of every formula string already
evaluated, accumulated across rounds. `iterative_search`'s two built-in policies
(`shortlist_expand`, `pool_only`) already consult and update this list for you internally;
see the loop above filtering candidates round over round. Two small `IterationState`
methods drive that bookkeeping, and they are public API in their own right for anyone writing
a **custom `candidate_fn=`** that needs the same "don't re-test what's already been tried"
logic without adopting either built-in policy:

- **`filter_new_formulas(candidates: List[str]) -> List[str]`** --- returns the subset of
  `candidates` not already present in `formulas_tried`.
- **`mark_formula_tried(formula: str) -> None`** --- appends `formula` to `formulas_tried`.
  Idempotent: calling it twice with the same string does not create a duplicate entry.

```python
from py_workflows import IterationState

state = IterationState()
pool = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]

unused = state.filter_new_formulas(pool)
print("round 1 unused:", unused)

for f in unused[:2]:
    state.mark_formula_tried(f)
print("formulas_tried after round 1:", state.formulas_tried)

print("round 2 unused:", state.filter_new_formulas(pool))

state.mark_formula_tried("y ~ x1")  # already tried -- no-op
print("formulas_tried after re-marking:", state.formulas_tried)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">round 1 unused: ['y ~ x1', 'y ~ x1 + x2', 'y ~ x1 + x2 + x3']
formulas_tried after round 1: ['y ~ x1', 'y ~ x1 + x2']
round 2 unused: ['y ~ x1 + x2 + x3']
formulas_tried after re-marking: ['y ~ x1', 'y ~ x1 + x2']</div>

The realistic use case is a custom `candidate_fn=(state, round_idx) -> WorkflowSet | list[Workflow] | None`
passed to `iterative_search`, implementing a policy neither `shortlist_expand` nor
`pool_only` covers --- e.g. "evaluate exactly one never-before-tried pool formula per round,
in order":

```python
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet, iterative_search
from py_yardstick import metric_set, rmse

pool = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]
model = linear_reg().set_engine("sklearn").set_mode("regression")
folds = vfold_cv(train, v=3)

def one_new_formula_per_round(state, round_idx):
    unused = state.filter_new_formulas(pool)
    if not unused:
        return None  # pool exhausted -- iterative_search stops with reason "no_candidates"
    chosen = unused[0]
    state.mark_formula_tried(chosen)  # record it yourself -- see pitfall below
    return WorkflowSet.from_cross(formulas=[chosen], models=[model])

result = iterative_search(
    train, formulas=pool, models=[model], resamples=folds,
    metrics=metric_set(rmse), primary_metric="rmse", minimize=True,
    max_rounds=5, candidate_fn=one_new_formula_per_round,
)
print(result.convergence_reason, len(result.formulas_by_round), result.state.formulas_tried)
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">no_candidates 3 ['y ~ x1', 'formula', 'y ~ x1 + x2', 'y ~ x1 + x2 + x3']</div>

**Pitfall (OBSERVED).** When `candidate_fn` is supplied, `iterative_search` tries to
auto-record `used_formulas` from the returned `WorkflowSet.info["preprocessor"]` column so
you don't have to call `mark_formula_tried()` yourself. That inference is unreliable in
practice: for a `WorkflowSet` built via `WorkflowSet.from_cross(formulas=[...])` (the normal
way to build one inside a `candidate_fn`), the `preprocessor` column holds the literal
type-tag string `"formula"` (distinguishing formula-based rows from recipe-based rows), not
the formula text itself --- visible above as the bogus `'formula'` entry that leaked into
`state.formulas_tried`. It is harmless here (it never collides with a real formula string, so
it does not block progress), but it means the list no longer only contains real formula
expressions if you inspect it afterward. **Do not rely on `iterative_search` to populate
`formulas_tried` for you inside a custom `candidate_fn`** --- call `state.mark_formula_tried()`
yourself for every formula you actually evaluate, exactly as the example above does.

**Studio:** the React dashboard's Formula search panel calls this same
`iterative_search` helper through `/api/formula-search/*` (date-aware
`time_series_cv(date_column=, initial=, assess=, slice_limit=)` when a date
column is set). The old `/api/iteration/*` routes stay gone --- do not
reintroduce them. A custom `candidate_fn` is still library-only; the Studio
panel evaluates the formulas you type, it does not run an arbitrary expander.

### Reading `IterativeSearchResults` on real data

`iterative_search()` returns an `IterativeSearchResults`. The run below searches formulas for the Brent cracking margin in north-west Europe (US dollars per barrel) from `_md/__data/refinery_margins.csv`. The file has 192 monthly rows per country, and the margins are the same for every country, so one country's rows are enough. The resamples are `time_series_cv()` with 8 years of initial training and 12-month assessment windows. The search and the recipe block that follows each run in under 5 seconds.

```python
import warnings
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_workflowsets import iterative_search
from py_yardstick import metric_set, rmse, mae
warnings.filterwarnings("ignore", category=UserWarning)

margins = pd.read_csv("_md/__data/refinery_margins.csv", parse_dates=["date"])
de = margins[margins["country"] == "Germany"].reset_index(drop=True)
cols = ["date", "brent_cracking_nw_europe", "brent", "wti", "dubai",
        "urals_cracking_nw_europe", "es_sider_cracking_med", "dubai_cracking_singapore"]
de = de[cols]
folds = time_series_cv(de, date_column="date", initial="96 months", assess="12 months",
                       skip="12 months", slice_limit=5)
print(len(de), len(folds))

res = iterative_search(
    de,
    formulas=["brent_cracking_nw_europe ~ brent",
              "brent_cracking_nw_europe ~ urals_cracking_nw_europe"],
    models=[linear_reg()],
    resamples=folds,
    metrics=metric_set(rmse, mae),
    primary_metric="rmse",
    max_rounds=4,
    max_new_formulas=4,
)
print(type(res).__name__, res.convergence_reason, res.converged, res.no_improvement)
print(res.best_formula, res.best_round, round(res.best_score, 3), round(res.best_se, 3),
      res.n_near_ties)
print([len(f) for f in res.formulas_by_round])
```

```text
192 4
IterativeSearchResults no_improvement False True
brent_cracking_nw_europe ~ urals_cracking_nw_europe + es_sider_cracking_med 2 0.634 0.076 4
[2, 4, 4, 1]
```

`slice_limit=5` asked for up to five folds, and 96 months of initial training leave room for four. The search ran 11 formulas over four rounds (`formulas_by_round` lists each round's formulas). It stopped with `convergence_reason="no_improvement"`: rounds 3 and 4 did not beat round 2, and `patience` defaults to 2. `converged` and `no_improvement` are the two stop reasons as booleans.

The best formula is the Urals cracking margin plus the Es Sider Mediterranean margin, found in round 2, with a mean RMSE of 0.634 dollars per barrel over the 4 folds. `best_se` is its standard error across folds, 0.076. `n_near_ties` counts the other candidates within one `best_se` of the best: 4 here. The selection uses the mean only. `best_se` and `n_near_ties` are there so you can see how close the race was.

`score_table` lists every evaluated candidate:

```python
pd.set_option("display.width", 120)
table = res.score_table.sort_values("mean")
table["formula"] = table["formula"].str.replace("brent_cracking_nw_europe ~ ", "", regex=False)
print(len(table))
print(table.head(6)[["round", "formula", "mean", "std_err", "n"]].round(3).to_string(index=False))
print(res.best_wflow_id)
print(res.shortlist_ids[:3])
print(len(res.round_metrics), list(res.round_metrics[0].columns)[:6])
print(type(res.last_results).__name__)
```

```text
11
 round                                                                     formula  mean  std_err  n
     2                            urals_cracking_nw_europe + es_sider_cracking_med 0.634    0.076  4
     3 urals_cracking_nw_europe + es_sider_cracking_med + dubai_cracking_singapore 0.644    0.080  4
     3                    urals_cracking_nw_europe + es_sider_cracking_med + dubai 0.671    0.085  4
     3                    urals_cracking_nw_europe + es_sider_cracking_med + brent 0.675    0.086  4
     3                      urals_cracking_nw_europe + es_sider_cracking_med + wti 0.679    0.092  4
     2                                            urals_cracking_nw_europe + dubai 0.757    0.177  4
r2_formula_4_linear_reg
['r4_formula_1_linear_reg']
4 ['wflow_id', 'metric', 'mean', 'std', 'n', 'preprocessor']
WorkflowSetResults
```

The four near ties are the round-3 formulas that add one more price or margin to the best pair. They score 0.644 to 0.679, all within 0.076 of 0.634. Adding a fourth variable did not help on these folds.

- `best_wflow_id` carries the round prefix: `r2_` is round 2.
- `shortlist_ids` is the shortlist of the latest round only. Round 4 had one candidate, so it holds that one. Use `best_wflow_id` or `score_table` for the search-wide answer.
- `round_metrics` holds one metrics frame per round, and `last_results` is the `WorkflowSetResults` of the final round.
- `state` is the `IterationState` behind all of these.

### Crossing recipe options with `generate_recipe_combinations`

`iterative_search()` varies formulas. To compare preprocessing choices instead, `generate_recipe_combinations(formula, step_groups, group_names=None, recipe_prefix="recipe", include_none_options=False, template_data=None, validate=True)` builds the cross-product of step options. Each inner list of `step_groups` is one stage. Each entry in it is one option: a step instance, a list of steps applied together, or `None` to skip the stage. A parameter grid is the same step class with different arguments in one group. `count_recipe_combinations(step_groups)` gives the count before anything is built. The result is a dict of `Recipe` objects, which `WorkflowSet.from_cross(recipes=...)` takes directly. This continues with the margin data and folds from the search above:

```python
from py_recipes.steps import StepNormalize, StepPCA
from py_workflowsets import (WorkflowSet, count_recipe_combinations,
                             generate_recipe_combinations)

step_groups = [
    [StepNormalize()],
    [StepPCA(num_comp=1), StepPCA(num_comp=2), StepPCA(num_comp=4), None],
]
print(count_recipe_combinations(step_groups))
recipes = generate_recipe_combinations(
    "brent_cracking_nw_europe ~ .", step_groups, group_names=["scale", "reduce"])
for name, rec in recipes.items():
    print(name, [type(s).__name__ + (f"({s.num_comp})" if isinstance(s, StepPCA) else "")
                 for s in rec.steps])

wset = WorkflowSet.from_cross(recipes=recipes, models=[linear_reg()])
cv = wset.fit_resamples(resamples=folds, metrics=metric_set(rmse))
print(cv.rank_results(metric="rmse").round(3).to_string(index=False))
baked = recipes["recipe_scale_reduce_1"].prep(de).bake(de)
print(list(baked.columns))
```

```text
4
recipe_scale_reduce ['StepNormalize', 'StepPCA(1)']
recipe_scale_reduce_1 ['StepNormalize', 'StepPCA(2)']
recipe_scale_reduce_2 ['StepNormalize', 'StepPCA(4)']
recipe_scale ['StepNormalize']
 rank                         wflow_id preprocessor      model  rmse_mean  rmse_n  rmse_std
    1 recipe_scale_reduce_2_linear_reg       recipe linear_reg      0.680     4.0     0.180
    2          recipe_scale_linear_reg       recipe linear_reg      0.713     4.0     0.129
    3 recipe_scale_reduce_1_linear_reg       recipe linear_reg      0.880     4.0     0.262
    4   recipe_scale_reduce_linear_reg       recipe linear_reg      2.962     4.0     1.190
['date', 'brent_cracking_nw_europe', 'PC1', 'PC2']
```

The names come from `group_names`. Three variants of the same step get the same name, so the generator adds `_1` and `_2`, and the names don't say which `num_comp` each holds. Print the steps, as above, before you read the ranking. The `None` option produced `recipe_scale`, which skips the PCA stage. The baked frame of the two-component recipe keeps `date` and the outcome next to `PC1` and `PC2`. PCA runs on the six numeric predictors.

Four components (RMSE 0.680) beat all six scaled predictors (0.713) by less than either fold spread, and one component (2.962) loses most of the signal. None of the recipes beats the two-predictor formula that `iterative_search()` found (0.634). The two tables come from the same four folds, but the formula search picked its winner from 11 candidates, so its 0.634 is the best of 11 and somewhat optimistic.

## Summary

Iterative search methods extend grid search for scenarios where exhaustive evaluation is too expensive:

| Method | Evaluations | Sequential? | Best For |
|--------|------------|-------------|----------|
| `tune_grid()` | All grid points | Parallelizable | Small grids, few parameters |
| `tune_random()` | Fixed random sample | Parallelizable | Quick baseline, moderate parameters |
| `tune_bayes()` | Feedback-driven, guided | Sequential (per iteration) | Expensive models, smooth spaces |
| `tune_sim_anneal()` | Feedback-driven, stochastic | Sequential | Many local optima |
| `tune_race_anova()` | Grid with elimination | Partially parallel | Large grids, many folds |
| `tune_race_win_loss()` | Grid with elimination | Partially parallel | Large grids, fewer assumptions |
| `tune_genetic()` | Population × generations | Parallelizable per candidate (inner `n_jobs`) | Mixed / multi-modal spaces |

All eight methods return a `TuneResults` object with the same `show_best()`, `select_best()`, and `select_by_one_std_err()` interface (`WorkflowSet.tune_*` wraps that in `WorkflowSetResults`).

## Exercises

1. **Bayesian vs. Grid**: Tune a `boost_tree` with 3 parameters. Run `tune_grid(grid=5)` (125 evaluations) and `tune_bayes(n_initial=10, n_iter=40)` (50 evaluations). Which achieves lower RMSE? How do the total number of model fits compare?

2. **Racing Efficiency**: Run `tune_race_anova()` with 50 initial configurations and 10 CV folds. How many configurations survive to the final fold? What fraction of the total evaluations (50 configs x 10 folds = 500) were actually performed?

3. **Simulated Annealing Temperature**: Run `tune_sim_anneal()` with `initial_temp=0.5`, `2.0`, and `10.0`. How does starting temperature affect the best RMSE found? Higher temperatures allow more exploration early on.

4. **Acquisition Functions**: Run `tune_bayes()` with `control=control_bayes(acquisition=...)` set to `"ei"`, `"pi"` and `"ucb"`. Compare the configurations selected. Does one acquisition function consistently find better results?

5. **Method Stability**: Run each of the five iterative methods (`tune_bayes`, `tune_sim_anneal`, both racing methods, `tune_genetic`) 3 times with different random seeds. Which method has the smallest variance in the best RMSE found across runs?

6. **Genetic vs feature-selection GA**: Fit a recipe that includes `step_select_genetic_algorithm` (Chapter 78) and, separately, call `tune_genetic` on `boost_tree(trees=tune())`. What is being evolved in each case? Why is `use_raw_evaluator=True` illegal on the recipe workflow?
